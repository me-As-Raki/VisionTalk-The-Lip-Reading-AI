#!/usr/bin/env python3
"""
app.py - Flask server that accepts video uploads, runs inference (using inference.py),
and returns a JSON response containing the predicted text and an optional debug
payload that shows preprocessing/inference steps (base64 images + logs).

This version:
 - Defaults debug to OFF (client must pass debug=1 or debug=true to enable visuals).
 - Defaults max_debug_frames to 8 (keeps JSON payloads reasonable).
 - Otherwise preserves your original flow and lazy model loading.
"""
import os
import tempfile
import traceback
import logging
import uuid
import threading
from pathlib import Path
from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename

# -------------------------
# Project paths & config
# -------------------------
ROOT = Path(__file__).resolve().parent
CHECKPOINT = ROOT / "checkpoints" / "best_wer.pth"
DLIB_PREDICTOR = ROOT / "checkpoints" / "shape_predictor_68_face_landmarks.dat"
LABELS_MAP = ROOT / "data" / "labels_map.json"
KENLM = ROOT / "datasets" / "gram4.arpa"
# default device to attempt to use for model loading
DEVICE = os.environ.get("LIP_MODEL_DEVICE", "cpu")  # "cuda" or "cpu"

# Flask app - templates/static under frontend/
app = Flask(
    __name__,
    template_folder=str(ROOT / "frontend" / "templates"),
    static_folder=str(ROOT / "frontend" / "static"),
)
app.config["MAX_CONTENT_LENGTH"] = 250 * 1024 * 1024  # 250MB

# Allowed extensions (simple filter)
ALLOWED_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".mpeg", ".mpg", ".ts"}

# Configure logging
logging.basicConfig(level=logging.INFO)
log = logging.getLogger("inference-app")

# --- Import inference helpers ---
try:
    # inference.py (expects load_model_and_decoder, predict_file, CFG)
    from inference import load_model_and_decoder, predict_file
    from configs.grid_config import CFG
except Exception as e:
    log.exception("Failed to import inference helpers — make sure inference.py & configs exist.")
    raise

# Globals to hold model & decoder
model = None
model_device = DEVICE
labels_map = None
inv_map = None
pyctc_decoder = None

# protect lazy reloads / concurrent loads
_model_lock = threading.Lock()


def _allowed_file(filename: str) -> bool:
    if not filename:
        return False
    suff = Path(filename).suffix.lower()
    return suff in ALLOWED_EXTENSIONS


def summarize_logits(logits):
    """
    Return a small safe summary dict for logits (T,V) arrays so we don't JSON-dump huge numpy arrays.
    """
    try:
        import numpy as _np
        arr = _np.asarray(logits)
        shape = list(arr.shape)
        argmax_preview = []
        if arr.ndim == 2:
            argmax_preview = _np.argmax(arr, axis=1).tolist()[:200]
        preview = None
        if arr.size <= 1000:
            preview = arr.tolist()
        return {"shape": shape, "argmax_preview": argmax_preview, "preview": preview}
    except Exception:
        return {"shape": None}


def _load_model_once():
    """Load model & decoder if not loaded. Thread-safe. Returns (model, device, labels_map, inv_map, decoder)."""
    global model, model_device, labels_map, inv_map, pyctc_decoder
    with _model_lock:
        if model is not None:
            return model, model_device, labels_map, inv_map, pyctc_decoder

        log.info("Loading model and decoder (startup / lazy). This may take a while...")
        kenlm_path = str(KENLM) if KENLM.exists() else None
        labels_map_path = str(LABELS_MAP) if LABELS_MAP.exists() else None
        try:
            model, model_device, labels_map, inv_map, pyctc_decoder = load_model_and_decoder(
                checkpoint_path=str(CHECKPOINT),
                labels_map_path=labels_map_path,
                kenlm_path=kenlm_path,
                device=DEVICE,
            )
            log.info("Model loaded successfully.")
            log.info(f"Device: {model_device}, labels_map loaded: {labels_map is not None}, LM decoder: {pyctc_decoder is not None}")
            return model, model_device, labels_map, inv_map, pyctc_decoder
        except Exception as e:
            log.exception("Failed to load model & decoder at startup/lazy load.")
            # leave model as None so callers can return 503
            model = None
            model_device = DEVICE
            labels_map = None
            inv_map = None
            pyctc_decoder = None
            raise


# Try initial load at startup but don't crash the server if it fails — allow lazy reload on first request.
try:
    _load_model_once()
except Exception:
    log.warning("Model failed to load at startup. It will be attempted again on first /upload request.")


# -------------------------
# Routes: pre_loader -> home -> index
# -------------------------
@app.route("/")
def pre_loader():
    return render_template("pre_loader.html")


@app.route("/home")
def home():
    return render_template("home.html")


@app.route("/index")
def index():
    return render_template("index.html")


# -------------------------
# Upload + inference
# -------------------------
@app.route("/upload", methods=["POST"])
def upload():
    global model, model_device, labels_map, inv_map, pyctc_decoder

    # ensure model is loaded (try lazy load if not)
    if model is None:
        try:
            _load_model_once()
        except Exception as e:
            return jsonify({"status": "error", "message": "Model not loaded on server. Check server logs for details."}), 503

    # file check
    if "video" not in request.files:
        return jsonify({"status": "error", "message": "No file field named 'video' uploaded."}), 400

    f = request.files["video"]
    if f.filename == "":
        return jsonify({"status": "error", "message": "Empty filename"}), 400

    if not _allowed_file(f.filename):
        return jsonify({"status": "error", "message": f"Unsupported file type. Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}"}), 400

    # allow client to pass flags: debug true/false, max_debug_frames
    # DEFAULT: debug is OFF unless client explicitly requests it
    return_debug = False
    try:
        val = request.form.get("debug", request.args.get("debug", None))
        if val is not None:
            if str(val).lower() in ("1", "true", "yes", "on"):
                return_debug = True
            else:
                return_debug = False
    except Exception:
        return_debug = False

    # default max_debug_frames to 8 (matches inference.py default)
    try:
        max_debug_frames = int(request.form.get("max_debug_frames", request.args.get("max_debug_frames", 8)))
        max_debug_frames = max(0, min(200, max_debug_frames))
    except Exception:
        max_debug_frames = 8

    # save temporary file with uuid prefix to avoid collisions
    tmp_dir = Path(tempfile.gettempdir()) / "3dcvt_uploads"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    unique_prefix = uuid.uuid4().hex[:8]
    safe_name = secure_filename(f.filename)
    tmp_path = tmp_dir / f"{unique_prefix}_{safe_name}"

    try:
        f.save(str(tmp_path))
    except Exception as e:
        log.exception("Failed to save uploaded file.")
        return jsonify({"status": "error", "message": f"Failed to save uploaded file: {e}"}), 500

    # run inference synchronously (predict_file does all heavy lifting)
    try:
        # blank index from CFG
        blank_idx = int(CFG.get("ctc_blank", 0))

        log.info("Starting inference: file=%s debug=%s max_debug_frames=%d", tmp_path.name, return_debug, max_debug_frames)

        result = predict_file(
            model=model,
            video_path=str(tmp_path),
            device=model_device,
            dlib_predictor=str(DLIB_PREDICTOR) if DLIB_PREDICTOR.exists() else None,
            labels_map=labels_map,
            inv_map=inv_map,
            pyctc_decoder=pyctc_decoder,
            blank_index=blank_idx,
            use_lm=(pyctc_decoder is not None),
            beam_width=100,
            lm_weight=0.2,
            word_score=0.0,
            return_debug=return_debug,
            max_debug_frames=max_debug_frames,
        )

        # normalize result
        if isinstance(result, tuple) and len(result) == 3:
            text, logits, debug = result
        elif isinstance(result, tuple) and len(result) == 2:
            text, logits = result
            debug = {}
        else:
            log.error("Unexpected result format from predict_file(): %s", type(result))
            return jsonify({"status": "error", "message": "Inference returned unexpected format."}), 500

        logits_summary = summarize_logits(logits)

        response = {
            "status": "success",
            "prediction": str(text) if text is not None else "",
            "debug": debug or {},
            "logits_summary": logits_summary,
        }

        # helpful logging
        log.info("Inference complete — file=%s, pred=%s", tmp_path.name, str(text))
        if return_debug and debug:
            # don't spam logs with images; only print textual logs
            for entry in (debug.get("logs") or [])[:10]:
                log.info("DEBUG: %s", entry)

        return jsonify(response), 200

    except Exception as e:
        tb = traceback.format_exc()
        log.exception("Inference error:")
        return jsonify({"status": "error", "message": str(e), "trace": tb}), 500

    finally:
        # best-effort cleanup
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except Exception:
            pass


if __name__ == "__main__":
    # Keep default host: 127.0.0.1 for local dev; set env VAR if you need 0.0.0.0
    host = os.environ.get("FLASK_RUN_HOST", "127.0.0.1")
    port = int(os.environ.get("FLASK_RUN_PORT", "5000"))
    debug_mode = bool(os.environ.get("FLASK_DEBUG", "1") in ("1", "true", "True"))
    log.info("Starting Flask server on %s:%s (debug=%s)", host, port, debug_mode)
    app.run(host=host, port=port, debug=debug_mode)
