#!/usr/bin/env python3
"""
train/evaluate_single_report_all_splits.py

Simplified to evaluate ONLY the TEST split and write a single report file.
"""
from pathlib import Path
from datetime import datetime
import json
import logging
import sys
from typing import Dict, List, Optional, Tuple
from tqdm import tqdm

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

# Ensure repo root importable
sys.path.append(str(Path(__file__).parent.parent))

# Project imports
from configs.grid_config import CFG
from datasets.grid_dataset import GridDataset, collate_fn
from models.lipreading_model import create_model, init_weights
from utils.train_utils import EMA
from utils.decoding import GreedyCTCDecoder, compute_wer, compute_cer

# optional pyctcdecode (beam + kenlm)
try:
    from pyctcdecode import build_ctcdecoder
    PYCTCDEC_AVAILABLE = True
except Exception:
    PYCTCDEC_AVAILABLE = False

import pathlib as _pathlib  # used for safe globals handling

# -------------------------
# CONFIG - edit these only
# -------------------------
CONFIG = {
    # checkpoint to evaluate
    "checkpoint_path": Path("checkpoints") / "best_wer.pth",

    # split json (test only)
    "split_test": CFG.get("split_test", CFG.get("split_json", Path("splits") / "test_files.json")),

    # device / dataloader
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "batch_size": 8,
    "num_workers": 4,
    "prefetch_factor": 2,
    "pin_memory": True,

    # optionally limit number of test samples (None = full)
    "max_samples_per_split": None,  # can set e.g. 200 for quick runs

    # EMA: if True, evaluation will apply EMA shadow (if present in checkpoint)
    "use_ema": True,

    # lowercase both GT/pred before computing WER/CER
    "lowercase": False,

    # output folder
    "save_dir": Path("tests") / "report",

    # Path to your KenLM file (.binary preferred) or .arpa
    # Set to None to skip LM decoding.
    "kenlm_path": Path(r"C:\Users\Rakesh\Documents\3dcvt-lipreading_bigru\3dcvt-lipreading\datasets\gram4.arpa"),

    # beam decoding settings (used by pyctcdecode)
    "beam_width": 100,
    "lm_weight": 0.20,   # alpha
    "word_score": 0.0,   # beta

    # ctc blank idx from CFG
    "blank_index": CFG.get("ctc_blank", 0),
}
# -------------------------

# logger
logger = logging.getLogger("eval_test_only")
logger.setLevel(logging.INFO)
if not logger.handlers:
    ch = logging.StreamHandler()
    ch.setFormatter(logging.Formatter("%(asctime)s %(levelname)s: %(message)s"))
    logger.addHandler(ch)


def safe_load_checkpoint(path: Path, model: torch.nn.Module = None,
                         ema: Optional[EMA] = None, proj_layer: torch.nn.Module = None) -> dict:
    """
    Robust checkpoint loader that handles the PyTorch 2.6+ 'weights_only' behavior
    and the safe globals policy (pathlib.WindowsPath unpickling).

    NOTE: Only use with checkpoints you trust (own training outputs).
    """
    if path is None or not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    logger.info(f"Loading checkpoint: {path}")

    ckpt = None
    load_errors = []

    # First attempt: default torch.load (most secure)
    try:
        ckpt = torch.load(str(path), map_location="cpu")
    except Exception as e:
        load_errors.append(("default", e))
        logger.warning(f"Standard torch.load failed: {repr(e)}. Will attempt controlled fallbacks.")

        # Try to allowlist pathlib.WindowsPath if torch.serialization provides API
        try:
            if hasattr(torch.serialization, "add_safe_globals"):
                try:
                    torch.serialization.add_safe_globals([_pathlib.WindowsPath])
                    logger.info("Added pathlib.WindowsPath to torch.serialization safe globals.")
                except Exception as add_err:
                    logger.debug(f"add_safe_globals call failed: {add_err}")
            else:
                logger.debug("torch.serialization.add_safe_globals not present in this torch version.")
        except Exception as _err:
            logger.debug(f"Could not modify safe globals: {_err}")

        # Next: try torch.load with weights_only=False (newer torch supports it)
        try:
            ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
            logger.info("Loaded checkpoint using torch.load(..., weights_only=False).")
        except TypeError as te:
            load_errors.append(("weights_only_false_typeerror", te))
            logger.debug(f"weights_only=False not supported: {te}, trying fallback load without weights_only.")
            try:
                ckpt = torch.load(str(path), map_location="cpu")
                logger.info("Loaded checkpoint with fallback torch.load(...).")
            except Exception as final_exc:
                load_errors.append(("final_fallback", final_exc))
                logger.exception("All attempts to load checkpoint failed.")
                raise final_exc from None
        except Exception as other_exc:
            load_errors.append(("weights_only_false_other", other_exc))
            logger.exception("Attempt to load with weights_only=False failed; aborting.")
            raise other_exc from None

    if ckpt is None:
        logger.error("Checkpoint could not be loaded. Errors: %s", load_errors)
        raise RuntimeError("Failed to load checkpoint; see logs for details.")

    # Populate model / ema / proj_layer safely
    try:
        if model is not None and isinstance(ckpt, dict):
            if "model_state_dict" in ckpt:
                try:
                    model.load_state_dict(ckpt["model_state_dict"])
                except Exception:
                    model.load_state_dict(ckpt["model_state_dict"], strict=False)
            elif "state_dict" in ckpt:
                try:
                    model.load_state_dict(ckpt["state_dict"])
                except Exception:
                    model.load_state_dict(ckpt["state_dict"], strict=False)
            else:
                try:
                    model.load_state_dict(ckpt)
                except Exception:
                    logger.debug("Couldn't directly load checkpoint dict into model (shapes/keys mismatch).")

        if proj_layer is not None and isinstance(ckpt, dict) and "proj_state_dict" in ckpt:
            try:
                proj_layer.load_state_dict(ckpt["proj_state_dict"])
            except Exception:
                logger.warning("Could not load proj_state_dict from checkpoint (shape mismatch?)")

        if ema is not None and isinstance(ckpt, dict) and "ema_shadow" in ckpt:
            try:
                shadow = ckpt["ema_shadow"]
                for k, v in shadow.items():
                    if k in ema.shadow:
                        ema.shadow[k].data.copy_(v.to(ema.shadow[k].device))
                logger.info("EMA shadow loaded into EMA object.")
            except Exception:
                logger.exception("Failed to load EMA shadow from checkpoint.")
    except Exception:
        logger.exception("Error when applying checkpoint weights to model/ema/proj_layer.")

    return ckpt


def greedy_decode_tensor_logits(logits: torch.Tensor, inv_map: Dict[int, str], blank: int = 0) -> List[str]:
    """
    Greedy argmax decode on logits tensor (B, T, V), collapse repeats and remove blanks.
    """
    preds = torch.argmax(logits, dim=2)  # (B, T)
    preds_cpu = preds.cpu().numpy().tolist()
    decoded = []
    for seq in preds_cpu:
        out_chars: List[str] = []
        prev = None
        for idx in seq:
            if idx == prev:
                continue
            prev = idx
            if idx == blank:
                continue
            out_chars.append(inv_map.get(idx, ""))
        decoded.append("".join(out_chars))
    return decoded


def build_pyctc_decoder_from_labels(labels_map: Dict[str, int], kenlm_path: Optional[Path], blank: int):
    """
    Build pyctcdecode decoder if kenlm_path provided and pyctcdecode is installed.
    Returns decoder object or None.
    """
    if kenlm_path is None:
        logger.info("No kenlm_path specified; skipping LM decoder build.")
        return None
    if not PYCTCDEC_AVAILABLE:
        logger.warning("pyctcdecode not available; cannot build LM decoder.")
        return None

    inv_map = {v: k for k, v in labels_map.items()}
    max_idx = max(inv_map.keys())
    labels_list = []
    for i in range(max_idx + 1):
        if i == blank:
            labels_list.append("")  # pyctcdecode blank token must be empty string
        else:
            labels_list.append(inv_map.get(i, ""))

    logger.info(f"Building pyctcdecode CTC decoder with KenLM model: {kenlm_path}")
    try:
        try:
            decoder = build_ctcdecoder(labels_list, str(kenlm_path))
        except TypeError:
            decoder = build_ctcdecoder(labels_list, kenlm_model_path=str(kenlm_path))
        return decoder
    except Exception:
        logger.exception("Failed to build pyctcdecode decoder. Falling back to greedy.")
        return None


def decode_with_pyctc_decoder(pyctc_decoder, probs_np: np.ndarray, beam_width: int, lm_weight: float, word_score: float) -> str:
    """
    Decode a single (T, V) probs array via pyctc_decoder with robust handling of API variations.
    Returns best hypothesis string (or empty string on failure).
    """
    if pyctc_decoder is None:
        return ""

    try:
        beams = pyctc_decoder.decode_beams(probs_np, beam_width=beam_width, alpha=float(lm_weight), beta=float(word_score), return_all_top_n=5)
        if not beams:
            return ""
        top = beams[0]
        if isinstance(top, (tuple, list)):
            return str(top[0])
        else:
            return str(top)
    except TypeError:
        try:
            beams = pyctc_decoder.decode_beams(probs_np, beam_width=beam_width, return_all_top_n=1)
            if beams and len(beams) > 0:
                top = beams[0]
                if isinstance(top, (tuple, list)):
                    return str(top[0])
                return str(top)
            return ""
        except TypeError:
            try:
                beams = pyctc_decoder.decode_beams(probs_np, beam_width=beam_width)
                if beams and len(beams) > 0:
                    top = beams[0]
                    if isinstance(top, (tuple, list)):
                        return str(top[0])
                    return str(top)
                return ""
            except Exception:
                logger.exception("pyctcdecode decode_beams failed for sample.")
                return ""
    except Exception:
        logger.exception("pyctcdecode decode failed for a sample.")
        return ""


def _evaluate_loader_for_split(name: str,
                               split_json: Path,
                               model: torch.nn.Module,
                               proj_layer: Optional[torch.nn.Module],
                               ema_obj: Optional[EMA],
                               labels_map: Dict[str, int],
                               cfg: Dict) -> Tuple[List[Tuple[str, str, bool, float, float]], Dict[str, float]]:
    """
    Evaluate model on a split defined by split_json.
    Returns (rows, metrics_dict)
    rows: list of tuples (gt, pred, correct, wer, cer)
    metrics_dict: {'wer','cer','exact_acc','n_samples'}
    """
    if not split_json.is_file():
        raise FileNotFoundError(f"Split JSON not found: {split_json}")
    ds = GridDataset(CFG["processed_dir"], CFG["file2text"], CFG["labels_map"], split_json)
    total_samples = len(ds)
    logger.info(f"[{name}] Full samples: {total_samples}")

    # optionally limit
    max_s = cfg.get("max_samples_per_split", None)
    if max_s is not None:
        n_use = min(max_s, total_samples)
        ds = Subset(ds, list(range(n_use)))
        logger.info(f"[{name}] Limiting to first {n_use} samples for quick run.")

    prefetch = None if cfg["num_workers"] == 0 else cfg.get("prefetch_factor", 2)
    loader = DataLoader(ds, batch_size=cfg["batch_size"], shuffle=False,
                        collate_fn=collate_fn, num_workers=cfg["num_workers"],
                        pin_memory=cfg.get("pin_memory", True),
                        persistent_workers=(cfg["num_workers"] > 0),
                        prefetch_factor=prefetch)

    inv_map = {v: k for k, v in labels_map.items()}
    greedy_decoder = GreedyCTCDecoder(labels_map)

    pyctc_decoder = None
    if cfg.get("kenlm_path", None) is not None:
        if Path(cfg["kenlm_path"]).is_file() and PYCTCDEC_AVAILABLE:
            pyctc_decoder = build_pyctc_decoder_from_labels(labels_map, Path(cfg["kenlm_path"]), cfg["blank_index"])
            if pyctc_decoder is None:
                logger.warning(f"[{name}] Failed to build pyctc decoder - LM disabled for this split.")
        else:
            if not PYCTCDEC_AVAILABLE:
                logger.warning(f"[{name}] pyctcdecode not available - LM decode skipped.")
            else:
                logger.warning(f"[{name}] kenlm_path not found ({cfg['kenlm_path']}) - LM decode skipped.")

    rows: List[Tuple[str, str, bool, float, float]] = []
    total_wer = 0.0
    total_cer = 0.0
    exact = 0
    n = 0

    logger.info(f"[{name}] Running inference on {len(loader.dataset)} samples ...")
    pbar = tqdm(loader, desc=f"Eval {name}", ncols=120)
    for batch in pbar:
        videos, _, _, _, transcripts = batch
        videos = videos.to(cfg["device"], non_blocking=True)

        with torch.no_grad():
            try:
                logits = model(videos)  # (B, T, V)
            except Exception:
                per_time_emb, _ = model.frontend(videos)
                if proj_layer is not None:
                    per_time_emb = proj_layer(per_time_emb)
                btoken = torch.ones((per_time_emb.shape[0], per_time_emb.shape[1], 1),
                                    device=per_time_emb.device, dtype=per_time_emb.dtype)
                inp = torch.cat([per_time_emb, btoken], dim=2)
                backend_out = model.backend(inp)
                logits = model.final_fc(backend_out)

        logits_f32 = logits.float()  # (B, T, V)

        # decode per sample
        if pyctc_decoder is not None:
            probs = torch.softmax(logits_f32, dim=2).cpu().numpy()  # (B, T, V)
            preds = []
            for b in range(probs.shape[0]):
                probs_np = probs[b]  # (T, V)
                txt = decode_with_pyctc_decoder(pyctc_decoder, probs_np, cfg["beam_width"], cfg["lm_weight"], cfg["word_score"])
                if not txt:
                    sample_logits = torch.from_numpy(probs_np).unsqueeze(0)
                    txt = greedy_decode_tensor_logits(sample_logits, inv_map, blank=cfg["blank_index"])[0]
                preds.append(txt)
        else:
            try:
                preds = greedy_decoder(logits_f32)
            except Exception:
                preds = greedy_decode_tensor_logits(logits_f32, inv_map, blank=cfg["blank_index"])

        for ref, hyp in zip(transcripts, preds):
            ref_s = ref.strip()
            hyp_s = hyp.strip()
            if cfg.get("lowercase", False):
                ref_s = ref_s.lower()
                hyp_s = hyp_s.lower()

            wer = compute_wer(ref_s, hyp_s)
            cer = compute_cer(ref_s, hyp_s)
            corr = (ref_s == hyp_s)

            rows.append((ref, hyp, corr, wer, cer))
            total_wer += wer
            total_cer += cer
            exact += 1 if corr else 0
            n += 1

        pbar.set_postfix(processed=n)

    metrics = {
        "wer": total_wer / n if n else 0.0,
        "cer": total_cer / n if n else 0.0,
        "exact_acc": exact / n if n else 0.0,
        "n_samples": n,
    }
    logger.info(f"[{name}] Finished: WER={metrics['wer']:.6f} CER={metrics['cer']:.6f} Exact={metrics['exact_acc']:.6f} n={n}")
    return rows, metrics


def evaluate_and_write_report_all():
    cfg = CONFIG
    device = torch.device(cfg["device"])
    logger.info(f"Device: {device}; batch_size: {cfg['batch_size']}; workers: {cfg['num_workers']}")

    # load labels_map
    labels_map_path = Path(CFG["labels_map"])
    if not labels_map_path.is_file():
        raise FileNotFoundError(f"labels_map not found: {labels_map_path}")
    labels_map = json.loads(labels_map_path.read_text(encoding="utf-8"))
    logger.info(f"Vocab size: {len(labels_map)}; blank_index={cfg['blank_index']}")

    # model + possible proj layer
    model = create_model(vocab_size=len(labels_map), frontend_cfg=CFG["frontend"], backend_cfg=CFG["backend"])
    model.apply(init_weights)
    model.to(device)
    model.eval()
    logger.info("Model created. Running frontend dim check...")

    with torch.no_grad():
        dummy = torch.zeros((1, CFG["frontend"].get("max_T", 75), CFG["frontend"]["in_channels"], 88, 88), device=device)
        try:
            per_time_emb, _ = model.frontend(dummy)
            frontend_dim = int(per_time_emb.shape[-1])
        except Exception:
            from models.lipreading_model import create_model as _create_model_cpu
            model_cpu = _create_model_cpu(vocab_size=len(labels_map), frontend_cfg=CFG["frontend"], backend_cfg=CFG["backend"])
            model_cpu.apply(init_weights)
            per_time_emb, _ = model_cpu.frontend(torch.zeros((1, CFG["frontend"].get("max_T", 75), CFG["frontend"]["in_channels"], 88, 88)))
            frontend_dim = int(per_time_emb.shape[-1])
            del model_cpu
    logger.info(f"Frontend dim detected: {frontend_dim}")

    backend_expected = CFG["backend"]["input_dim"] - 1
    proj_layer = None
    if frontend_dim != backend_expected:
        logger.info(f"Creating projection layer {frontend_dim} -> {backend_expected}")
        proj_layer = torch.nn.Linear(frontend_dim, backend_expected).to(device)

    # EMA handling
    ema_obj = EMA(model, decay=CFG.get("ema_decay", 0.999)) if cfg["use_ema"] else None

    # load checkpoint (robust loader)
    ckpt_path = Path(cfg["checkpoint_path"])
    safe_load_checkpoint(ckpt_path, model=model, ema=ema_obj if cfg["use_ema"] else None, proj_layer=proj_layer)

    # apply EMA if requested
    if cfg["use_ema"] and ema_obj is not None:
        try:
            ema_obj.apply_shadow(model)
            logger.info("Applied EMA shadow for evaluation.")
        except Exception:
            logger.exception("EMA apply_shadow failed; continuing with raw model weights.")

    # Evaluate TEST only
    test_split = Path(cfg["split_test"])
    test_rows, test_metrics = _evaluate_loader_for_split("TEST", test_split, model, proj_layer, ema_obj, labels_map, cfg)

    # restore model from EMA if used
    if cfg["use_ema"] and ema_obj is not None:
        try:
            ema_obj.restore(model)
        except Exception:
            pass

    # prepare output: single txt file (test-only report)
    now = datetime.utcnow().isoformat().replace(":", "-").replace(".", "-")
    out_dir = Path(cfg["save_dir"]) / f"eval_test_{now}"
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "evaluation_report_test_only.txt"

    # write single text report
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("EVALUATION REPORT (TEST ONLY)\n")
        f.write("=============================\n\n")
        f.write(f"timestamp: {datetime.utcnow().isoformat()}Z\n")
        f.write(f"checkpoint: {str(ckpt_path)}\n")
        f.write(f"test_split: {str(test_split)}\n")
        f.write(f"device: {str(device)}\n")
        f.write(f"batch_size: {cfg['batch_size']}\n")
        f.write(f"use_ema: {cfg['use_ema']}\n")
        f.write(f"decoder: {'pyctcdecode+KenLM' if cfg.get('kenlm_path') and PYCTCDEC_AVAILABLE else 'greedy'}\n")
        if cfg.get("kenlm_path") is not None:
            f.write(f"kenlm_path: {str(cfg['kenlm_path'])}\n")
            f.write(f"beam_width: {cfg['beam_width']}, lm_weight (alpha): {cfg['lm_weight']}, word_score (beta): {cfg['word_score']}\n")
        f.write("\n")

        # TEST summary
        f.write("TEST SUMMARY\n")
        f.write("------------\n")
        f.write(f"n_samples: {test_metrics['n_samples']}\n")
        f.write(f"WER: {test_metrics['wer']:.6f}\n")
        f.write(f"CER: {test_metrics['cer']:.6f}\n")
        f.write(f"Exact match accuracy: {test_metrics['exact_acc']:.6f}\n\n")

        # Per-sample outputs (TEST)
        f.write("PER-SAMPLE PREDICTIONS (TEST)\n")
        f.write("-----------------------------\n")
        for i, (gt, pred, corr, wer, cer) in enumerate(test_rows):
            f.write(f"[TEST {i}] GT: {gt}\n")
            f.write(f"         PRED: {pred}\n")
            f.write(f"         Correct: {int(bool(corr))}   WER: {wer:.6f}   CER: {cer:.6f}\n\n")

    logger.info(f"Test evaluation finished. Report written to: {report_path}")
    logger.info(f"TEST WER={test_metrics['wer']:.6f} TEST n={test_metrics['n_samples']}")


if __name__ == "__main__":
    evaluate_and_write_report_all()
