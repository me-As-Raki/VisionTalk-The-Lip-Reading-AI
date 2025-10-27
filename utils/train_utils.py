"""
Pro train utilities: EMA, checkpointing, flatten_targets, metrics logger, LR scaling helper.

Drop-in helpers:
 - EMA(model, decay)
 - flatten_targets(labels_padded, label_lengths) -> 1D LongTensor (on CPU)
 - save_checkpoint(state, path)
 - load_json_safe(path)
 - MetricsLogger(log_file)
 - scale_lr_for_effective_batch(base_lr, base_batch=256, effective_batch)
"""

import json
from pathlib import Path
from typing import Dict, Any, Optional
import torch
import torch.nn as nn
import math
import logging

logger = logging.getLogger("train_utils")
logger.setLevel(logging.INFO)

# -----------------------
# EMA
# -----------------------
class EMA:
    """
    CPU-backed EMA shadow for model parameters.
    Usage:
      ema = EMA(model, decay=0.999)
      ema.update(model)  # every step
      ema.apply_shadow(model)  # for eval
      ema.restore(model)  # restore
      s = ema.state_dict(); ema.load_state_dict(s)
    """
    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = float(decay)
        self.shadow = {}
        for name, p in model.named_parameters():
            if p.requires_grad:
                # store CPU tensor copy to keep checkpoints small & portable
                self.shadow[name] = p.detach().clone().cpu()

    def update(self, model: nn.Module):
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            v = p.detach().cpu()
            if name not in self.shadow:
                self.shadow[name] = v.clone()
            else:
                self.shadow[name].mul_(self.decay).add_(v * (1.0 - self.decay))

    def apply_shadow(self, model: nn.Module):
        self._backup = {}
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            self._backup[name] = p.detach().clone()
            if name in self.shadow:
                p.data.copy_(self.shadow[name].to(p.device))

    def restore(self, model: nn.Module):
        if not hasattr(self, "_backup"):
            return
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if name in self._backup:
                p.data.copy_(self._backup[name].to(p.device))
        self._backup = {}

    def state_dict(self):
        return {"decay": self.decay, "shadow": {k: v.clone().cpu() for k, v in self.shadow.items()}}

    def load_state_dict(self, sdict: Dict[str, Any]):
        self.decay = float(sdict.get("decay", self.decay))
        shadow = sdict.get("shadow", {})
        for k, v in shadow.items():
            self.shadow[k] = v.clone().cpu()

# -----------------------
# Target flattening
# -----------------------
def flatten_targets(labels_padded: torch.Tensor, label_lengths: torch.Tensor) -> torch.Tensor:
    """
    Efficiently convert (B, Lmax) labels_padded + (B,) lengths -> 1D CPU tensor of targets (long).
    Returns CPU tensor (so CTC loss on GPU needs to .to(device) later).
    """
    if labels_padded is None or label_lengths is None:
        return torch.tensor([], dtype=torch.long)
    B, Lmax = labels_padded.shape
    device = labels_padded.device
    # make boolean mask then index
    arange = torch.arange(Lmax, device=device).unsqueeze(0).expand(B, Lmax)
    mask = arange < label_lengths.unsqueeze(1).to(device)
    flat = labels_padded[mask]
    return flat.to(torch.long).cpu()

# -----------------------
# Checkpointing
# -----------------------
def save_checkpoint(state: Dict[str, Any], path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    # make sure EMA shadow (if present) is serializable
    if "ema" in state and hasattr(state["ema"], "state_dict"):
        try:
            state["ema_state"] = state["ema"].state_dict()
            del state["ema"]
        except Exception:
            logger.warning("Could not serialize EMA directly; skipping embedding EMA object.")
    # safe save
    try:
        torch.save(state, str(path))
    except Exception as e:
        logger.exception("Full checkpoint save failed: %s. Trying minimal save.", e)
        minimal = {k: state[k] for k in ("epoch", "model_state_dict", "optimizer_state_dict") if k in state}
        torch.save(minimal, str(path))
        logger.info("Saved minimal checkpoint to %s", path)

def load_json_safe(path: Path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None

# -----------------------
# Metrics logger
# -----------------------
class MetricsLogger:
    """
    Writes jsonlines to a log file and also writes a CSV summary (append).
    Use to persist epoch metrics and for resume analysis.
    """
    def __init__(self, jsonl_file: Path, csv_file: Optional[Path] = None):
        self.jsonl_file = Path(jsonl_file)
        self.jsonl_file.parent.mkdir(parents=True, exist_ok=True)
        self.csv_file = Path(csv_file) if csv_file is not None else None
        if self.csv_file:
            self.csv_file.parent.mkdir(parents=True, exist_ok=True)
            if not self.csv_file.exists():
                # write header lazily when first entry added
                with open(self.csv_file, "w", encoding="utf-8") as fh:
                    fh.write("epoch,train_loss,val_loss,val_wer,val_cer,val_acc,lr,timestamp\n")

    def log(self, d: Dict[str, Any]):
        with open(self.jsonl_file, "a+", encoding="utf-8") as f:
            f.write(json.dumps(d) + "\n")
        logger.info("Metrics: %s", ", ".join(f"{k}={v}" for k, v in d.items() if isinstance(v, (int, float))))
        if self.csv_file:
            # attempt to append CSV row if common keys exist
            try:
                row = [
                    d.get("epoch", ""),
                    f"{d.get('train_loss','')}",
                    f"{d.get('val_loss','')}",
                    f"{d.get('val_wer','')}",
                    f"{d.get('val_cer','')}",
                    f"{d.get('val_exact_acc','')}",
                    f"{d.get('lr','')}",
                    d.get("timestamp","")
                ]
                with open(self.csv_file, "a", encoding="utf-8") as fh:
                    fh.write(",".join(str(x) for x in row) + "\n")
            except Exception:
                logger.warning("Failed to append metrics to CSV.")

# -----------------------
# Utility: LR scaling helper
# -----------------------
def scale_lr_for_effective_batch(base_lr: float, effective_batch: int, reference: int = 256) -> float:
    """
    Scale base_lr by sqrt(effective_batch / reference) as suggested for many large-batch recipes.
    """
    return float(base_lr) * math.sqrt(max(1, effective_batch) / float(reference))
