#!/usr/bin/env python3
"""
inference.py - Robust inference helpers with advanced CTC postprocessing
and a frontend-friendly 12-step debug payload when return_debug=True.

Updated:
 - Returns data:image/jpeg;base64,... URIs for images so frontend shows thumbnails.
 - Populates images for steps 2,3,4,5,6 (preview, sampled frames, mouth crops, grayscale/resized pairs).
 - Heatmaps for steps 9/10 are also included as data URIs.
 - Removed log accumulation (no debug['logs'] entries).
"""
from pathlib import Path
from typing import Optional, Tuple, Dict, List, Sequence, Any
import os
import json
import time
import traceback
import math
import sys
import base64
from io import BytesIO

import numpy as np
import torch

# optional heavy deps
try:
    import cv2
except Exception:
    cv2 = None

try:
    import dlib
except Exception:
    dlib = None

# optional LM decoder
try:
    from pyctcdecode import build_ctcdecoder
    PYCTCDEC_AVAILABLE = True
except Exception:
    build_ctcdecoder = None
    PYCTCDEC_AVAILABLE = False

# Project imports (adjust as needed)
from models.lipreading_model import create_model
from configs.grid_config import CFG

# -------------------------
# Custom exception(s)
# -------------------------
class NoMouthDetectedError(Exception):
    """Raised when no mouth crops could be extracted from the video."""
    def __init__(self, message: str, code: str = "no_mouth_detected", details: Optional[dict] = None):
        super().__init__(message)
        self.message = message
        self.code = code
        self.details = details or {}
    def __str__(self):
        return f"{self.message} (code={self.code}, details={self.details})"

# -------------------------
# Constants
# -------------------------
FINAL_SIZE = 88
T_FRAMES = 75
BBOX_MARGIN = 1.3

# -------------------------
# Small utilities
# -------------------------
def _img_to_base64_jpeg(img: np.ndarray, quality: int = 80) -> str:
    """
    Encode a BGR or grayscale numpy image to a full data URI JPEG string.
    Returns empty string on failure or if cv2 not available.
    """
    if cv2 is None or img is None:
        return ""
    try:
        # If single-channel, convert to BGR for consistent JPEG saving
        if img.ndim == 2:
            save_img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        else:
            save_img = img
        ok, buf = cv2.imencode('.jpg', save_img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if not ok:
            return ""
        b64 = base64.b64encode(buf.tobytes()).decode('ascii')
        return f"data:image/jpeg;base64,{b64}"
    except Exception:
        return ""

def _array_to_heatmap_b64(arr2d: np.ndarray, resize_to=(320, 64)):
    """
    Turn a 2D float array into a JPEG heatmap data URI string (small by default).
    """
    if cv2 is None or arr2d is None:
        return ""
    try:
        a = np.array(arr2d, dtype=np.float32)
        if a.size == 0:
            return ""
        a_min, a_max = float(a.min()), float(a.max())
        if math.isclose(a_max, a_min):
            norm = np.zeros_like(a, dtype=np.uint8)
        else:
            norm = ((a - a_min) / (a_max - a_min) * 255).astype(np.uint8)
        target_w, target_h = resize_to
        try:
            vis = cv2.resize(norm, (max(1, target_w), max(1, target_h)), interpolation=cv2.INTER_NEAREST)
        except Exception:
            vis = norm
        vis = cv2.applyColorMap(vis, cv2.COLORMAP_JET)
        ok, buf = cv2.imencode('.jpg', vis, [int(cv2.IMWRITE_JPEG_QUALITY), 65])
        if not ok:
            return ""
        b64 = base64.b64encode(buf.tobytes()).decode('ascii')
        return f"data:image/jpeg;base64,{b64}"
    except Exception:
        return ""

def _safe_get_video_props(video_path: str):
    """Return (fps, duration_seconds, total_frames) or (None, None, None) if fails."""
    if cv2 is None:
        return None, None, None
    try:
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or None
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        duration = (total / fps) if (fps and total) else None
        cap.release()
        return fps, duration, total
    except Exception:
        return None, None, None

def _overlay_bbox_on_image(img: np.ndarray, bbox: Tuple[int,int,int,int], thickness: int = 2):
    """Returns BGR image with rectangle overlay (copy)."""
    if img is None or getattr(img, "size", 0) == 0 or cv2 is None:
        return img
    out = img.copy()
    try:
        x1, y1, x2, y2 = bbox
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), thickness)
    except Exception:
        pass
    return out

def _compute_word_timing_from_logits(logits_np: np.ndarray, inv_map: Optional[Dict[int, str]], fps: Optional[float], blank_idx: int = 0):
    """Heuristic word timing from collapsed argmax (same as before)."""
    if logits_np is None or logits_np.size == 0:
        return []
    argmax = np.argmax(logits_np, axis=1).tolist()
    T = len(argmax)
    seq = []
    prev = None
    start_idx = 0
    for i, v in enumerate(argmax):
        if v == prev:
            continue
        if prev is not None and prev != blank_idx:
            token = inv_map.get(prev, "") if inv_map else str(prev)
            seq.append((token, start_idx, i - 1))
        if v == blank_idx:
            start_idx = i
        else:
            start_idx = i
        prev = v
    if prev is not None and prev != blank_idx:
        token = inv_map.get(prev, "") if inv_map else str(prev)
        seq.append((token, start_idx, T - 1))
    out = []
    for token, s, e in seq:
        s_time = (s / fps) if fps else None
        e_time = ((e + 1) / fps) if fps else None
        out.append({
            "word": token,
            "start_frame": int(s),
            "end_frame": int(e),
            "start_time": float(s_time) if s_time is not None else None,
            "end_time": float(e_time) if e_time is not None else None,
        })
    return out

def _avg_confidence_for_prediction(probs_np: np.ndarray, argmax_idxs: np.ndarray):
    """Mean max-prob along chosen argmax indexes."""
    if probs_np is None or probs_np.size == 0:
        return 0.0
    try:
        idxs = np.arange(probs_np.shape[0])
        max_probs = probs_np[idxs, argmax_idxs]
        return float(np.clip(np.mean(max_probs), 0.0, 1.0))
    except Exception:
        return 0.0

# -------------------------
# Preprocessing (dlib-based)
# -------------------------
def mouth_square_bbox_from_landmarks(landmarks, img_w: int, img_h: int, margin: float = BBOX_MARGIN):
    mouth_points = np.array([(landmarks.part(i).x, landmarks.part(i).y) for i in range(48, 68)])
    x_min, y_min = mouth_points.min(axis=0)
    x_max, y_max = mouth_points.max(axis=0)
    width = x_max - x_min
    height = y_max - y_min
    if width <= 0 or height <= 0:
        return 0, 0, img_w, img_h
    cx = int((x_min + x_max) / 2)
    cy = int((y_min + y_max) / 2)
    box_size = int(max(width, height) * margin)
    if box_size < 10:
        box_size = int(max(width, height) * 2)
    half = box_size // 2
    x1 = max(0, cx - half)
    y1 = max(0, cy - half)
    x2 = min(img_w, cx + half)
    y2 = min(img_h, cy + half)
    if x2 - x1 <= 0 or y2 - y1 <= 0:
        return 0, 0, img_w, img_h
    return int(x1), int(y1), int(x2), int(y2)

def temporal_normalize_frames(frames: List[np.ndarray], T: int = T_FRAMES) -> List[np.ndarray]:
    L = len(frames)
    if L == 0:
        return []
    if L == T:
        return frames
    if L < T:
        last = frames[-1]
        return frames + [last] * (T - L)
    indices = np.linspace(0, L - 1, T)
    indices = np.round(indices).astype(int)
    return [frames[i] for i in indices]

def preprocess_video_dlib(
    video_path: str,
    dlib_shape_predictor_path: Optional[str] = None,
    final_size: int = FINAL_SIZE,
    T_frames: int = T_FRAMES,
    bbox_margin: float = BBOX_MARGIN,
    debug_out: Optional[dict] = None,
    max_debug_frames: int = 8,
) -> Tuple[np.ndarray, List[np.ndarray], List[np.ndarray], List[np.ndarray], Optional[float], Optional[float]]:
    """
    Preprocess a single video using dlib landmarks to produce:
      - arr: np.ndarray shape (T, 1, H, W), dtype float32, values [0,1]
      - orig_frames: list of original small color frames (BGR)
      - mouth_frames: list of grayscale mouth crops before resize
      - resized_frames: list of final resized grayscale frames (final_size x final_size)
      - fps: float or None
      - duration: seconds or None

    Also populates debug_out["steps"] with keys:
      - original_frames (sampled small thumbnails)
      - mouth_crops (grayscale)
      - resized_frames (final resized)
      - orig_resize_pairs (side-by-side)
      - video_preview (single thumbnail)
      - meta (counts + fps/duration)
    """
    if cv2 is None:
        raise RuntimeError("opencv-python (cv2) not installed in environment.")
    if dlib is None:
        raise RuntimeError("dlib not installed in environment.")
    if dlib_shape_predictor_path is None or not os.path.exists(dlib_shape_predictor_path):
        raise FileNotFoundError(f"dlib shape predictor not found at: {dlib_shape_predictor_path}")

    detector = dlib.get_frontal_face_detector()
    predictor = dlib.shape_predictor(dlib_shape_predictor_path)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or None
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = (frame_count / fps) if (fps and frame_count) else None

    orig_frames: List[np.ndarray] = []
    mouth_frames: List[np.ndarray] = []
    resized_frames: List[np.ndarray] = []

    last_bbox = None
    detection_failures = 0
    total_frames = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        total_frames += 1

        # keep a copy of original (resized smaller for debug to reduce size)
        try:
            small_orig = cv2.resize(frame, (320, int(frame.shape[0] * (320 / frame.shape[1]))), interpolation=cv2.INTER_AREA)
        except Exception:
            small_orig = frame.copy()
        orig_frames.append(small_orig)

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        img_h, img_w = gray.shape[:2]

        faces = detector(gray, 1)
        bbox = None
        if faces:
            areas = [(r.right() - r.left()) * (r.bottom() - r.top()) for r in faces]
            idx = int(np.argmax(areas))
            rect = faces[idx]
            try:
                landmarks = predictor(gray, rect)
                x1, y1, x2, y2 = mouth_square_bbox_from_landmarks(landmarks, img_w, img_h, margin=bbox_margin)
                bbox = (x1, y1, x2, y2)
                last_bbox = bbox
            except Exception:
                bbox = None

        if bbox is None and last_bbox is not None:
            bbox = last_bbox
            detection_failures += 1
        elif bbox is None:
            detection_failures += 1
            continue

        x1, y1, x2, y2 = bbox
        mouth_crop = gray[y1:y2, x1:x2]
        if mouth_crop.size == 0:
            detection_failures += 1
            continue

        try:
            resized = cv2.resize(mouth_crop, (final_size, final_size), interpolation=cv2.INTER_LINEAR)
        except Exception:
            resized = cv2.resize(mouth_crop, (final_size, final_size), interpolation=cv2.INTER_NEAREST)

        mouth_frames.append(mouth_crop)
        resized_frames.append(resized)

    cap.release()

    if len(resized_frames) == 0:
        details = {
            "detection_failures": int(detection_failures),
            "total_frames": int(total_frames),
            "dlib_predictor": dlib_shape_predictor_path,
        }
        msg = (
            "No mouth crops were detected in the uploaded video. "
            "Possible reasons: face not visible, face turned away or rotated, occlusion (hand/mask), low resolution, "
            "mouth outside frame, very dark/overexposed lighting, or the video is extremely short. "
            "Suggestion: upload a frontal-facing video with clear lighting and ensure the speaker's mouth is visible."
        )
        raise NoMouthDetectedError(msg, details=details)

    # Temporal normalization
    frames_T = temporal_normalize_frames(resized_frames, T_frames)
    arr = np.stack(frames_T, axis=0).astype(np.float32)  # (T, H, W)
    arr = arr / 255.0
    arr = arr[:, None, :, :]  # (T, 1, H, W)

    # If debug requested, sample and convert to base64 (lightweight)
    if debug_out is not None:
        debug_out.setdefault("steps", {})

        n_frames = len(resized_frames)
        max_samples = min(max_debug_frames, max(1, n_frames))
        if max_samples <= 0:
            selected_indices = []
        else:
            selected_indices = np.round(np.linspace(0, n_frames - 1, max_samples)).astype(int).tolist()

        debug_out["meta"] = {
            "total_frames_raw": int(total_frames),
            "mouth_frames_extracted": int(n_frames),
            "detection_failures": int(detection_failures),
            "selected_indices": selected_indices,
            "final_T_frames": int(T_frames),
            "fps": float(fps) if fps is not None else None,
            "duration_seconds": float(duration) if duration is not None else None,
        }

        # Step 2: preview (use first sampled frame as thumbnail)
        try:
            thumb_idx = selected_indices[0] if selected_indices else 0
            thumb_img = orig_frames[min(thumb_idx, len(orig_frames)-1)] if orig_frames else None
            debug_out["steps"]["video_preview"] = _img_to_base64_jpeg(thumb_img) if thumb_img is not None else ""
        except Exception:
            debug_out["steps"]["video_preview"] = ""

        # Step 3: sampled original frames (small thumbnails)
        orig_b64 = []
        for i in selected_indices:
            idx = min(i, len(orig_frames) - 1)
            try:
                b64 = _img_to_base64_jpeg(orig_frames[idx])
            except Exception:
                b64 = ""
            orig_b64.append(b64)
        debug_out["steps"]["original_frames"] = orig_b64

        # Step 4: mouth crops before resizing (grayscale)
        mouth_b64 = []
        for i in selected_indices:
            idx = min(i, len(mouth_frames) - 1)
            try:
                mouth_img = mouth_frames[idx]
                b64 = _img_to_base64_jpeg(mouth_img)
            except Exception:
                b64 = ""
            mouth_b64.append(b64)
        debug_out["steps"]["mouth_crops"] = mouth_b64

        # Step 5/6: resized final frames and pairs (before/after)
        resized_b64 = []
        pairs_b64 = []
        for i in selected_indices:
            idx = min(i, len(resized_frames) - 1)
            try:
                res_img = resized_frames[idx]
                resized_b64.append(_img_to_base64_jpeg(res_img))
                # create small side-by-side pair of original thumbnail and resized (for quick UX)
                left = orig_frames[min(i, len(orig_frames)-1)] if orig_frames else None
                right = res_img
                if left is None and right is None:
                    pairs_b64.append("")
                else:
                    if left is None:
                        left = np.zeros((right.shape[0], right.shape[1], 3), dtype=np.uint8)
                    if left.ndim == 2:
                        left = cv2.cvtColor(left, cv2.COLOR_GRAY2BGR)
                    if right.ndim == 2:
                        rcolor = cv2.cvtColor(right, cv2.COLOR_GRAY2BGR)
                    else:
                        rcolor = right
                    # resize right to match left height
                    try:
                        rcolor_resized = cv2.resize(rcolor, (left.shape[1], left.shape[0]), interpolation=cv2.INTER_AREA)
                    except Exception:
                        rcolor_resized = rcolor
                    pair_canvas = np.hstack([left, rcolor_resized])
                    pairs_b64.append(_img_to_base64_jpeg(pair_canvas))
            except Exception:
                resized_b64.append("")
                pairs_b64.append("")
        debug_out["steps"]["resized_frames"] = resized_b64
        debug_out["steps"]["orig_resize_pairs"] = pairs_b64

    return arr, orig_frames, mouth_frames, resized_frames, float(fps) if fps is not None else None, float(duration) if duration is not None else None

# -------------------------
# helpers: labels, decoder, model loading
# -------------------------
def load_labels_map(labels_map_path: Optional[str]) -> Tuple[Optional[Dict[str, int]], Optional[Dict[int, str]]]:
    if labels_map_path is None:
        return None, None
    p = Path(labels_map_path)
    if not p.exists():
        raise FileNotFoundError(f"labels_map not found: {labels_map_path}")
    d = json.loads(p.read_text(encoding="utf-8"))
    inv = {int(v): k for k, v in d.items()}
    return d, inv

def build_pyctc_decoder_from_map(labels_map: Dict[str, int], kenlm_path: Optional[str], blank_idx: int):
    if not PYCTCDEC_AVAILABLE:
        return None
    if kenlm_path is None or not Path(kenlm_path).exists():
        return None
    inv_map = {int(v): k for k, v in labels_map.items()}
    max_idx = max(inv_map.keys())
    labels_list = []
    for i in range(max_idx + 1):
        if i == blank_idx:
            labels_list.append("")  # pyctcdecode expects empty string for blank
        else:
            labels_list.append(inv_map.get(i, ""))
    try:
        decoder = build_ctcdecoder(labels_list, str(kenlm_path))
        return decoder
    except TypeError:
        try:
            decoder = build_ctcdecoder(labels_list, kenlm_model_path=str(kenlm_path))
            return decoder
        except Exception:
            return None
    except Exception:
        return None

def decode_with_pyctc_decoder(pyctc_decoder, probs_np: np.ndarray, beam_width: int = 100, lm_weight: float = 0.2, word_score: float = 0.0) -> str:
    if pyctc_decoder is None:
        return ""
    try:
        beams = pyctc_decoder.decode_beams(probs_np, beam_width=beam_width, alpha=float(lm_weight), beta=float(word_score), return_all_top_n=5)
        if not beams:
            return ""
        top = beams[0]
        if isinstance(top, (tuple, list)):
            return str(top[0])
        return str(top)
    except TypeError:
        try:
            beams = pyctc_decoder.decode_beams(probs_np, beam_width=beam_width, return_all_top_n=1)
            if beams:
                top = beams[0]
                if isinstance(top, (tuple, list)):
                    return str(top[0])
                return str(top)
            return ""
        except Exception:
            return ""
    except Exception:
        return ""

# -------------------------
# New CTC postprocessing helpers (advanced)
# -------------------------
def ctc_argmax_indices_from_logits(logits_np: np.ndarray, blank_idx: int = 0) -> List[int]:
    argmax_idxs = np.argmax(logits_np, axis=1).tolist()
    collapsed: List[int] = []
    prev = None
    for i in argmax_idxs:
        if i == prev:
            continue
        prev = i
        if i == blank_idx:
            continue
        collapsed.append(int(i))
    return collapsed

def _segment_chars_with_vocab(chars: str, vocab_set: set) -> Optional[List[str]]:
    n = len(chars)
    dp: List[Optional[List[str]]] = [None] * (n + 1)
    dp[0] = []
    max_wlen = max((len(w) for w in vocab_set), default=0)
    for i in range(1, n + 1):
        best = None
        start_j = max(0, i - max_wlen)
        for j in range(start_j, i):
            if dp[j] is None:
                continue
            word = chars[j:i]
            if word in vocab_set:
                cand = dp[j] + [word]
                if best is None or len(cand) < len(best):
                    best = cand
        dp[i] = best
    return dp[n]

def indices_to_text_using_invmap(idxs: Sequence[int], inv_map: Optional[Dict[int, str]], blank_idx: int = 0) -> str:
    if inv_map is None:
        return " ".join(str(i) for i in idxs)
    tokens = [inv_map.get(int(i), "") for i in idxs]
    token_lengths = [len(t) for t in inv_map.values() if t is not None]
    avg_len = sum(token_lengths) / max(1, len(token_lengths))
    if avg_len > 1.1 or any(len(t) > 1 for t in tokens):
        words = [t for t in tokens if t != ""]
        return " ".join(words)
    space_candidates = set()
    for v in set(inv_map.values()):
        if v is None:
            continue
        if v in (" ", "_", "<space>", "<SPACE>", "<sp>"):
            space_candidates.add(v)
        if isinstance(v, str) and v.strip() == "":
            space_candidates.add(v)
    if space_candidates:
        words: List[str] = []
        cur: List[str] = []
        for t in tokens:
            if t in space_candidates or (isinstance(t, str) and t.strip() == ""):
                if cur:
                    words.append("".join(cur))
                    cur = []
            else:
                cur.append(t)
        if cur:
            words.append("".join(cur))
        return " ".join(words)
    vocab_candidates = set([v for v in inv_map.values() if isinstance(v, str) and len(v) > 1])
    if vocab_candidates:
        chars = "".join(tokens)
        seg = _segment_chars_with_vocab(chars, vocab_candidates)
        if seg:
            return " ".join(seg)
    return "".join(tokens)

def ctc_logits_to_text(logits_np: np.ndarray, inv_map: Optional[Dict[int, str]], blank_idx: int = 0) -> str:
    idxs = ctc_argmax_indices_from_logits(logits_np, blank_idx=blank_idx)
    return indices_to_text_using_invmap(idxs, inv_map, blank_idx=blank_idx)

def clean_prediction_text(pred: str) -> str:
    return " ".join(pred.strip().split())

def greedy_decode_logits_np(logits_np: np.ndarray, inv_map: Optional[Dict[int, str]], blank_idx: int) -> str:
    idxs = np.argmax(logits_np, axis=1).tolist()
    collapsed = []
    prev = None
    for i in idxs:
        if i == prev:
            continue
        prev = i
        if i == blank_idx:
            continue
        collapsed.append(i)
    if inv_map:
        tokens = [inv_map.get(i, "") for i in collapsed]
        if any(" " in t for t in tokens) or any(len(t) > 1 for t in tokens):
            return " ".join([t for t in tokens if t != ""])
        else:
            return "".join(tokens)
    else:
        return " ".join(str(i) for i in collapsed)

# -------------------------
# Robust checkpoint & model loading
# -------------------------
def safe_torch_load(path: Path):
    import pathlib as _pathlib
    import torch.serialization
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    try:
        ckpt = torch.load(str(path), map_location="cpu")
        return ckpt
    except Exception:
        try:
            if hasattr(torch.serialization, "add_safe_globals"):
                try:
                    torch.serialization.add_safe_globals([_pathlib.WindowsPath])
                except Exception:
                    pass
        except Exception:
            pass
        try:
            ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
            return ckpt
        except Exception:
            ckpt = torch.load(str(path), map_location="cpu")
            return ckpt

def infer_checkpoint_vocab_size(ckpt: dict) -> Optional[int]:
    if isinstance(ckpt, dict) and "vocab_size" in ckpt:
        return int(ckpt["vocab_size"])
    state = None
    if isinstance(ckpt, dict) and "state_dict" in ckpt and isinstance(ckpt["state_dict"], dict):
        state = ckpt["state_dict"]
    elif isinstance(ckpt, dict):
        state = ckpt
    if state:
        for k, v in state.items():
            if k.endswith("final_fc.weight"):
                try:
                    return int(v.shape[0])
                except Exception:
                    pass
    return None

def load_model(checkpoint_path: str, device: Optional[str] = None, vocab_size: Optional[int] = None, frontend_cfg: dict = None, backend_cfg: dict = None):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    ckpt = safe_torch_load(Path(checkpoint_path))
    inferred = infer_checkpoint_vocab_size(ckpt)
    if vocab_size is None and inferred is not None:
        vocab_size = inferred
    if vocab_size is None:
        raise ValueError("vocab_size could not be inferred; pass vocab_size or include 'vocab_size' in checkpoint. ")
    model = create_model(vocab_size=vocab_size, frontend_cfg=frontend_cfg, backend_cfg=backend_cfg)
    model.to(device)
    model.eval()
    state_dict = None
    if isinstance(ckpt, dict):
        if "model_state_dict" in ckpt:
            state_dict = ckpt["model_state_dict"]
        elif "state_dict" in ckpt:
            state_dict = ckpt["state_dict"]
        else:
            state_dict = ckpt
    else:
        state_dict = ckpt
    new_state = {}
    try:
        for k, v in state_dict.items():
            nk = k[len("module."): ] if k.startswith("module.") else k
            new_state[nk] = v
        model.load_state_dict(new_state, strict=False)
    except Exception:
        try:
            model.load_state_dict(state_dict, strict=False)
        except Exception as e:
            raise RuntimeError(f"Failed to load checkpoint into model: {e}")
    return model, device

# -------------------------
# Convenience: load model + decoder
# -------------------------
def load_model_and_decoder(
    checkpoint_path: str,
    labels_map_path: Optional[str] = None,
    kenlm_path: Optional[str] = None,
    device: Optional[str] = None,
    frontend_cfg: dict = None,
    backend_cfg: dict = None,
):
    if labels_map_path is None:
        labels_map_path = CFG.get("labels_map", None)
    labels_map, inv_map = (None, None)
    if labels_map_path is not None:
        labels_map, inv_map = load_labels_map(labels_map_path)
    vocab_size = len(labels_map) if labels_map else None
    model, device = load_model(checkpoint_path, device=device, vocab_size=vocab_size, frontend_cfg=frontend_cfg, backend_cfg=backend_cfg)
    blank_idx = int(CFG.get("ctc_blank", 0))
    pyctc_decoder = None
    if kenlm_path is None:
        kenlm_path = CFG.get("lm_binary", None)
    if labels_map and kenlm_path and PYCTCDEC_AVAILABLE:
        pyctc_decoder = build_pyctc_decoder_from_map(labels_map, kenlm_path, blank_idx)
    return model, device, labels_map, inv_map, pyctc_decoder

# -------------------------
# Evaluation-style decoding helper (ensures correct word spacing)
# -------------------------
def greedy_decode_tensor_logits_torch(logits_tensor: torch.Tensor, inv_map: Dict[int, str], blank: int = 0) -> List[str]:
    preds = torch.argmax(logits_tensor, dim=2)
    preds_cpu = preds.cpu().numpy().tolist()
    decoded: List[str] = []
    for seq in preds_cpu:
        out_chars: List[str] = []
        prev = None
        for idx in seq:
            if idx == prev:
                continue
            prev = idx
            if idx == blank:
                continue
            out_chars.append(inv_map.get(int(idx), ""))
        decoded.append("".join(out_chars))
    return decoded

def evaluate_style_decode(
    logits_np: np.ndarray,
    labels_map: Optional[Dict[str, int]],
    inv_map: Optional[Dict[int, str]],
    pyctc_decoder,
    blank_idx: int,
    probs_np: Optional[np.ndarray] = None,
    beam_width: int = 100,
    lm_weight: float = 0.2,
    word_score: float = 0.0,
) -> str:
    if pyctc_decoder is not None and labels_map is not None and PYCTCDEC_AVAILABLE:
        try:
            if probs_np is None:
                probs_np = torch.softmax(torch.from_numpy(logits_np), dim=1).numpy()
            txt = decode_with_pyctc_decoder(pyctc_decoder, probs_np, beam_width=beam_width, lm_weight=lm_weight, word_score=word_score)
            if txt:
                return txt
            sample_logits = torch.from_numpy(probs_np).unsqueeze(0)
            if inv_map is not None:
                greedy_list = greedy_decode_tensor_logits_torch(sample_logits, inv_map, blank=blank_idx)
                if greedy_list:
                    return greedy_list[0]
            return ctc_logits_to_text(logits_np, inv_map, blank_idx)
        except Exception:
            return ctc_logits_to_text(logits_np, inv_map, blank_idx)
    return ctc_logits_to_text(logits_np, inv_map, blank_idx)

# -------------------------
# Frontend debug builder
# -------------------------
def build_frontend_debug_steps(
    debug: Dict[str, Any],
    video_path: str,
    model: Optional[torch.nn.Module],
    arr: np.ndarray,
    orig_frames: Optional[List[np.ndarray]],
    mouth_frames: Optional[List[np.ndarray]],
    resized_frames: Optional[List[np.ndarray]],
    fps: Optional[float],
    duration: Optional[float],
    dlib_predictor: str,
    logits_np: np.ndarray,
    probs_np: np.ndarray,
    text: str,
    pyctc_decoder,
    labels_map,
    inv_map,
    blank_index: int,
    beam_width: int,
    lm_weight: float,
    word_score: float,
    max_debug_frames: int = 8,
):
    """
    Build a frontend-friendly 'frontend_steps' list with 12 named stages (images + meta).
    Steps 2-6 include images (data URIs).
    """
    try:
        debug.setdefault("frontend_steps", [])
        if fps is None or duration is None:
            fps_f, duration_f, total_frames = _safe_get_video_props(video_path)
            fps = fps or fps_f
            duration = duration or duration_f
        else:
            total_frames = None

        # Step 1: Upload Stage (meta only)
        try:
            size_bytes = Path(video_path).stat().st_size
        except Exception:
            size_bytes = None
        upload_stage = {
            "id": 1,
            "title": "Upload Stage",
            "status": "complete",
            "file": {
                "filename": Path(video_path).name,
                "size_bytes": int(size_bytes) if size_bytes is not None else None,
                "duration_seconds": float(duration) if duration is not None else None,
            }
        }

        # Step 2: Video Preview (single thumbnail)
        thumbnail_b64 = debug.get("steps", {}).get("video_preview", "")
        video_preview = {
            "id": 2,
            "title": "Video Preview",
            "thumbnail": thumbnail_b64,
            "meta": {"fps": float(fps) if fps else None, "total_frames": int(total_frames) if total_frames else None}
        }

        # selected indices (consistent with preprocess)
        n_frames = len(resized_frames) if resized_frames is not None else (arr.shape[0] if arr is not None else 0)
        max_samples = min(max_debug_frames, max(1, n_frames)) if n_frames>0 else 0
        selected_indices = np.round(np.linspace(0, n_frames - 1, max_samples)).astype(int).tolist() if n_frames>0 else []

        # Step 3: Frame Extraction (small thumbnails)
        frame_extraction = {
            "id": 3,
            "title": "Frame Extraction",
            "status": "complete",
            "sampled_frames": debug.get("steps", {}).get("original_frames", []),
            "meta": {"total_frames_raw": int(total_frames) if total_frames else None, "sampled_indices": selected_indices}
        }

        # Step 4: Face & Mouth Detection (side-by-side original + mouth crop)
        face_mouth = {
            "id": 4,
            "title": "Face & Mouth Detection",
            "status": "complete",
            "sample_pairs": debug.get("steps", {}).get("orig_resize_pairs", []),
            "meta": {"detection_failures": int(debug.get("meta", {}).get("detection_failures", 0)),
                     "mouth_frames_extracted": int(debug.get("meta", {}).get("mouth_frames_extracted", n_frames))}
        }

        # Step 5: Grayscale Conversion (before/after)
        grayscale_stage = {
            "id": 5,
            "title": "Grayscale Conversion",
            "status": "complete",
            "pairs": [
                {"before": b64_before, "after": b64_after} for b64_before, b64_after in zip(
                    debug.get("steps", {}).get("mouth_crops", []),
                    debug.get("steps", {}).get("resized_frames", [])
                )
            ],
            "meta": {"dtype": "uint8", "note": "grayscale mouth crops saved as JPEGs"}
        }

        # Step 6: Resize & Normalize (final frames)
        resize_stage = {
            "id": 6,
            "title": "Resize & Normalize",
            "status": "complete",
            "resized_frames": debug.get("steps", {}).get("resized_frames", []),
            "meta": {"output_tensor_shape": list(arr.shape) if arr is not None else None, "final_size": (arr.shape[2], arr.shape[3]) if arr is not None and arr.ndim==4 else None}
        }

        # Step 7: Temporal Normalization (meta only)
        temporal_stage = {
            "id": 7,
            "title": "Temporal Normalization",
            "status": "complete",
            "meta": {"final_T": int(arr.shape[0]) if arr is not None else None, "requested_T": int(arr.shape[0] if arr is not None else None), "original_mouth_frame_count": int(len(resized_frames) if resized_frames else 0)}
        }

        # Step 8: Model Loading (meta only)
        model_meta = debug.get("model", {})
        model_stage = {
            "id": 8,
            "title": "Model Loading",
            "status": "complete",
            "meta": {
                "checkpoint": model_meta.get("checkpoint") if model_meta else None,
                "device": model_meta.get("device"),
                "logits_shape": model_meta.get("logits_shape"),
                "blank_index": model_meta.get("blank_index"),
                "vocab_size": model_meta.get("vocab_size"),
            }
        }

        # Step 9: Feature Extraction (small heatmap)
        feature_b64 = ""
        feature_meta = {}
        try:
            if model is not None and hasattr(model, "frontend"):
                with torch.no_grad():
                    dev = next(model.parameters()).device if any(True for _ in model.parameters()) else torch.device("cpu")
                    t = torch.from_numpy(arr).unsqueeze(0).to(dev)  # (1,T,1,H,W)
                    per_time_emb, _ = model.frontend(t)
                    per_time_np = per_time_emb.squeeze(0).cpu().numpy()  # (T, C)
                    feature_meta["per_time_shape"] = list(per_time_np.shape)
                    hm = per_time_np.T if per_time_np.ndim == 2 else per_time_np
                    feature_b64 = _array_to_heatmap_b64(hm, resize_to=(320, 64))
        except Exception:
            feature_meta["error"] = "feature extraction failed"
        feature_stage = {
            "id": 9,
            "title": "Feature Extraction",
            "status": "complete" if feature_b64 else "skipped",
            "heatmap": feature_b64,
            "meta": feature_meta
        }

        # Step 10: Sequence Modeling (logits heatmap)
        seq_meta = {}
        seq_stage_heatmap = ""
        try:
            seq_meta["logits_shape"] = list(logits_np.shape) if logits_np is not None else None
            seq_stage_heatmap = _array_to_heatmap_b64(logits_np.T, resize_to=(320, 64)) if logits_np is not None else ""
        except Exception:
            seq_meta["error"] = "sequence visualization failed"
        seq_stage = {
            "id": 10,
            "title": "Sequence Modeling",
            "status": "complete" if seq_stage_heatmap else "skipped",
            "heatmap": seq_stage_heatmap,
            "meta": seq_meta
        }

        # Step 11: Decoding (top candidates)
        candidates = []
        try:
            if pyctc_decoder is not None and probs_np is not None:
                try:
                    beams = pyctc_decoder.decode_beams(probs_np, beam_width=min(8, beam_width), alpha=float(lm_weight), beta=float(word_score), return_all_top_n=5)
                    if beams:
                        for b in beams[:5]:
                            if isinstance(b, (list, tuple)):
                                candidates.append({"text": str(b[0]), "score": float(b[1]) if len(b)>1 and isinstance(b[1], (int,float)) else None})
                            else:
                                candidates.append({"text": str(b)})
                except Exception:
                    pass
            # fallback: greedy candidate
            if not candidates and inv_map is not None:
                greedy_text = ctc_logits_to_text(logits_np, inv_map, blank_index)
                candidates.append({"text": greedy_text, "score": None})
        except Exception:
            pass
        decode_stage = {
            "id": 11,
            "title": "Decoding",
            "status": "complete",
            "candidates": candidates,
            "meta": {"using_lm": bool(pyctc_decoder is not None and PYCTCDEC_AVAILABLE and labels_map is not None)}
        }

        # Step 12: Final Prediction
        argmax_idxs = np.argmax(logits_np, axis=1) if logits_np is not None else np.array([])
        confidence = _avg_confidence_for_prediction(probs_np, argmax_idxs) if probs_np is not None else 0.0
        word_timing = _compute_word_timing_from_logits(logits_np, inv_map, fps if fps else None, blank_idx=blank_index) if logits_np is not None else []
        final_stage = {
            "id": 12,
            "title": "Final Prediction",
            "status": "complete",
            "prediction": text,
            "confidence": float(confidence),
            "word_timing": word_timing
        }

        # attach steps in order
        debug["frontend_steps"].extend([
            upload_stage, video_preview, frame_extraction, face_mouth, grayscale_stage,
            resize_stage, temporal_stage, model_stage, feature_stage, seq_stage, decode_stage, final_stage
        ])

        # summary
        debug.setdefault("frontend_summary", {})
        debug["frontend_summary"].update({
            "pred_text": text,
            "confidence": float(confidence),
            "frames_extracted": int(n_frames),
            "fps": float(fps) if fps else None,
            "duration_seconds": float(duration) if duration else None,
            "vocab_size": (len(labels_map) if labels_map else None),
        })

    except Exception as e:
        # don't add logs; place minimal error info
        debug.setdefault("error", {"message": f"build_frontend_debug_steps failed: {str(e)}"})
    return debug

# -------------------------
# Predict a single video file
# -------------------------
def predict_file(
    model: torch.nn.Module,
    video_path: str,
    device: Optional[torch.device] = None,
    dlib_predictor: Optional[str] = None,
    labels_map: Optional[Dict[str, int]] = None,
    inv_map: Optional[Dict[int, str]] = None,
    pyctc_decoder = None,
    blank_index: Optional[int] = None,
    use_lm: bool = True,
    final_size: int = FINAL_SIZE,
    T_frames: int = T_FRAMES,
    bbox_margin: float = BBOX_MARGIN,
    beam_width: int = 100,
    lm_weight: float = 0.2,
    word_score: float = 0.0,
    *,
    return_debug: bool = False,
    max_debug_frames: int = 8,
) -> Tuple[str, np.ndarray]:
    """
    Run preprocess -> model -> decode for a single video file.

    By default returns (clean_text, logits_np).
    If return_debug=True, returns (clean_text, logits_np, debug_dict).
    """
    debug: Dict[str, Any] = {}

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif isinstance(device, str):
        device = torch.device(device)

    if blank_index is None:
        blank_index = int(CFG.get("ctc_blank", 0))

    if dlib_predictor is None:
        dlib_predictor = CFG.get("dlib_predictor", "checkpoints/shape_predictor_68_face_landmarks.dat")

    # 1) preprocess
    try:
        debug_in = debug if return_debug else None
        arr, orig_frames, mouth_frames, resized_frames, fps, duration = preprocess_video_dlib(
            video_path,
            dlib_shape_predictor_path=dlib_predictor,
            final_size=final_size,
            T_frames=T_frames,
            bbox_margin=bbox_margin,
            debug_out=debug_in,
            max_debug_frames=max_debug_frames,
        )
    except NoMouthDetectedError as e:
        user_msg = (
            "ERROR : No mouth detected in the uploaded video."
        )
        if return_debug:
            debug["error"] = {"message": str(e.message), "details": e.details}
            return user_msg, np.zeros((0, 0), dtype=np.float32), debug
        return user_msg, np.zeros((0, 0), dtype=np.float32)
    except Exception as e:
        if return_debug:
            debug["error"] = {"message": f"Preprocessing failed: {str(e)}"}
            return f"Preprocessing failed: {e}", np.zeros((0, 0), dtype=np.float32), debug
        return f"Preprocessing failed: {e}", np.zeros((0, 0), dtype=np.float32)

    tensor = torch.from_numpy(arr).unsqueeze(0).to(device)  # (1,T,1,H,W)

    # 2) forward
    model = model.to(device)
    model.eval()
    try:
        with torch.no_grad():
            logits = model(tensor)  # expecting (1,T,V)
    except Exception:
        try:
            with torch.no_grad():
                per_time_emb, _ = model.frontend(tensor)
                backend_expected = CFG["backend"]["input_dim"] - 1
                frontend_dim = int(per_time_emb.shape[-1])
                if frontend_dim != backend_expected:
                    proj = torch.nn.Linear(frontend_dim, backend_expected).to(device)
                    per_time_emb = proj(per_time_emb)
                btoken = torch.ones((per_time_emb.shape[0], per_time_emb.shape[1], 1), device=per_time_emb.device, dtype=per_time_emb.dtype)
                inp = torch.cat([per_time_emb, btoken], dim=2)
                backend_out = model.backend(inp)
                logits = model.final_fc(backend_out)
        except Exception as e:
            if return_debug:
                debug["error"] = {"message": f"Model forward failed: {str(e)}"}
                return f"Model forward failed: {e}", np.zeros((0,0), dtype=np.float32), debug
            raise RuntimeError(f"Model forward failed (and fallback pipeline failed): {e}")

    logits_np = logits.cpu().squeeze(0).numpy()  # (T,V)
    probs_np = torch.softmax(torch.from_numpy(logits_np), dim=1).numpy()

    if return_debug:
        debug["model"] = {
            "device": str(device),
            "logits_shape": logits_np.shape,
            "blank_index": int(blank_index),
            "vocab_size": int(logits_np.shape[-1]) if logits_np.ndim == 2 else None,
        }

    # decode
    text = ""
    do_lm = (pyctc_decoder is not None) and (labels_map is not None) and PYCTCDEC_AVAILABLE

    try:
        text = evaluate_style_decode(logits_np, labels_map, inv_map, pyctc_decoder if do_lm else None, blank_index,
                                     probs_np=probs_np, beam_width=beam_width, lm_weight=lm_weight, word_score=word_score)
    except Exception:
        try:
            text = ctc_logits_to_text(logits_np, inv_map, blank_index)
        except Exception:
            try:
                text = greedy_decode_logits_np(logits_np, inv_map, blank_index)
            except Exception:
                text = ""

    text = clean_prediction_text(text)

    # Build frontend debug steps (full 12-stage payload, lightweight)
    if return_debug:
        try:
            built = build_frontend_debug_steps(
                debug=debug,
                video_path=video_path,
                model=model,
                arr=arr,
                orig_frames=orig_frames,
                mouth_frames=mouth_frames,
                resized_frames=resized_frames,
                fps=fps,
                duration=duration,
                dlib_predictor=dlib_predictor,
                logits_np=logits_np,
                probs_np=probs_np,
                text=text,
                pyctc_decoder=pyctc_decoder,
                labels_map=labels_map,
                inv_map=inv_map,
                blank_index=blank_index,
                beam_width=beam_width,
                lm_weight=lm_weight,
                word_score=word_score,
                max_debug_frames=max_debug_frames,
            )
            # ensure debug contains built frontend steps
            debug.update(built)
        except Exception as e:
            debug["error"] = {"message": f"Failed to attach frontend debug steps: {str(e)}"}

        debug["prediction"] = text
        # remove any accidental logs key if present (we purposely don't emit logs)
        if "logs" in debug:
            debug.pop("logs", None)
        return text, logits_np, debug

    return text, logits_np

# If run as script: quick demo CLI
if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Run inference on a single video (CLI).")
    p.add_argument("checkpoint", help="checkpoint path")
    p.add_argument("video", help="video file path")
    p.add_argument("--labels_map", help="labels_map json (token->index)", default=str(CFG.get("labels_map", "")))
    p.add_argument("--kenlm", help="kenlm arpa/bin path (optional)", default=str(CFG.get("kenlm_path", "")))
    p.add_argument("--dlib", help="dlib predictor path", default="checkpoints/shape_predictor_68_face_landmarks.dat")
    p.add_argument("--device", help="cpu or cuda", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--use_lm", action="store_true", help="Use pyctcdecode+KenLM if available (ignored if decoder is present — LM will be used automatically)")
    p.add_argument("--beam", type=int, default=100)
    p.add_argument("--lm_weight", type=float, default=0.2)
    p.add_argument("--word_score", type=float, default=0.0)
    p.add_argument("--return_debug", action="store_true", help="Return debug dict with base64 images and minimal metadata")
    p.add_argument("--max_debug_frames", type=int, default=8, help="Max sampled debug frames per visual step")
    args = p.parse_args()

    labels_map_path = args.labels_map if args.labels_map else None
    kenlm_path = args.kenlm if args.kenlm else None

    labels_map, inv_map = (None, None)
    if labels_map_path:
        labels_map, inv_map = load_labels_map(labels_map_path)

    vocab_size = len(labels_map) if labels_map else None
    model, dev = load_model(args.checkpoint, device=args.device, vocab_size=vocab_size, frontend_cfg=CFG.get("frontend"), backend_cfg=CFG.get("backend"))

    pyctc_decoder = None
    if args.use_lm and labels_map and kenlm_path and PYCTCDEC_AVAILABLE:
        pyctc_decoder = build_pyctc_decoder_from_map(labels_map, kenlm_path, int(CFG.get("ctc_blank", 0)))

    if args.return_debug:
        pred_text, logits, debug = predict_file(
            model,
            args.video,
            device=dev,
            dlib_predictor=args.dlib,
            labels_map=labels_map,
            inv_map=inv_map,
            pyctc_decoder=pyctc_decoder,
            blank_index=int(CFG.get("ctc_blank", 0)),
            use_lm=args.use_lm,
            beam_width=args.beam,
            lm_weight=args.lm_weight,
            word_score=args.word_score,
            return_debug=True,
            max_debug_frames=args.max_debug_frames,
        )
        print("FINAL:", pred_text)
        print("DEBUG KEYS:", list(debug.keys()))
    else:
        pred_text, logits = predict_file(
            model,
            args.video,
            device=dev,
            dlib_predictor=args.dlib,
            labels_map=labels_map,
            inv_map=inv_map,
            pyctc_decoder=pyctc_decoder,
            blank_index=int(CFG.get("ctc_blank", 0)),
            use_lm=args.use_lm,
            beam_width=args.beam,
            lm_weight=args.lm_weight,
            word_score=args.word_score,
        )
        print("FINAL:", pred_text)
