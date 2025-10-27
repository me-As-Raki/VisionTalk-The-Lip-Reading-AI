#!/usr/bin/env python3
# train/train.py -- speed-first, robust training loop with AMP, checkpoints, logs, greedy decoding.
import argparse
import csv
import json
import math
import time
from copy import deepcopy
from datetime import datetime
from pathlib import Path
import logging
import platform
import sys

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

# Make project importable when running this module
sys.path.append(str(Path(__file__).parent.parent))

from configs.grid_config import CFG
from datasets.grid_dataset import GridDataset, collate_fn
from models.lipreading_model import create_model, init_weights
from utils.train_utils import EMA, flatten_targets, save_checkpoint, load_json_safe, MetricsLogger
from utils.decoding import GreedyCTCDecoder, compute_wer, compute_cer

# ----------------------------
# Logging setup
# ----------------------------
def setup_logger(log_dir: Path, name="train"):
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    # avoid duplicate handlers
    if not logger.handlers:
        fmt = logging.Formatter("%(asctime)s %(levelname)s: %(message)s")
        ch = logging.StreamHandler()
        ch.setFormatter(fmt)
        logger.addHandler(ch)
        fh = logging.FileHandler(log_dir / f"{name}.log")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    return logger

# ----------------------------
# Safe checkpoint load
# ----------------------------
def safe_load_checkpoint(path: Path, model=None, optimizer=None, scaler=None, ema=None, proj_layer=None, device="cpu"):
    if path is None:
        return None
    if not Path(path).is_file():
        return None
    ckpt = torch.load(str(path), map_location="cpu", weights_only=False)

    if model is not None and "model_state_dict" in ckpt:
        model.load_state_dict(ckpt["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if scaler is not None and ckpt.get("scaler_state_dict") and hasattr(scaler, "load_state_dict"):
        scaler.load_state_dict(ckpt["scaler_state_dict"])
    if proj_layer is not None and "proj_state_dict" in ckpt:
        try:
            proj_layer.load_state_dict(ckpt["proj_state_dict"])
        except Exception:
            pass
    # restore EMA shadow if present
    if ema is not None and "ema_shadow" in ckpt:
        ema_shadow = ckpt["ema_shadow"]
        # move shadow tensors to ema expected device & dtype
        for k, v in ema_shadow.items():
            ema.shadow[k].copy_(v.to(ema.shadow[k].device))
    return ckpt

# ----------------------------
# Warmup + Cosine LR (epoch-level)
# ----------------------------
class WarmupCosineScheduler:
    """
    Simple epoch-level warmup + cosine decay scheduler.
    - warmup_epochs: linear warmup from start_factor*base_lr to base_lr
    - total_epochs: total number of epochs for cosine schedule (after warmup)
    This scheduler sets optimizer.param_groups[0]['lr'] directly on step().
    """
    def __init__(self, optimizer, base_lr, warmup_epochs=5, total_epochs=100, start_factor=1e-3, eta_min=1e-7):
        self.optimizer = optimizer
        self.base_lr = base_lr
        self.warmup_epochs = max(0, warmup_epochs)
        self.total_epochs = max(1, total_epochs)
        self.start_factor = float(start_factor)
        self.eta_min = eta_min
        self.last_epoch = 0

    def step(self, epoch=None):
        if epoch is None:
            epoch = self.last_epoch
        else:
            self.last_epoch = epoch
        if epoch < self.warmup_epochs and self.warmup_epochs > 0:
            t = (epoch + 1) / float(self.warmup_epochs)
            factor = self.start_factor + t * (1.0 - self.start_factor)
            lr = self.base_lr * factor
        else:
            # cosine portion (after warmup)
            t = (epoch - self.warmup_epochs) / max(1, (self.total_epochs - self.warmup_epochs))
            cos_factor = 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, t))))
            lr = self.eta_min + (self.base_lr - self.eta_min) * cos_factor
        for g in self.optimizer.param_groups:
            g['lr'] = lr
        self.last_epoch = epoch

# ----------------------------
# Adaptive forward (fallback)
# ----------------------------
def forward_adaptive(model, videos, proj_layer=None):
    """
    Robust forward: try model(videos), else run frontend->proj->boundary->backend->fc.
    """
    try:
        return model(videos)
    except Exception:
        per_time_emb, _ = model.frontend(videos)  # (B, T, Df)
        Df = int(per_time_emb.shape[-1])
        backend_expected = model.backend.input_dim - 1
        if Df != backend_expected:
            if proj_layer is None:
                raise RuntimeError(f"Frontend dim {Df} != backend expected {backend_expected} and no proj_layer provided.")
            per_time_emb = proj_layer(per_time_emb)
        btoken = torch.ones((per_time_emb.shape[0], per_time_emb.shape[1], 1), device=per_time_emb.device, dtype=per_time_emb.dtype)
        inp = torch.cat([per_time_emb, btoken], dim=2)
        backend_out = model.backend(inp)
        logits = model.final_fc(backend_out)
        return logits

# ----------------------------
# Training / Validation
# ----------------------------
def train_one_epoch(epoch, model, dataloader, optimizer, scaler, device, cfg, ema, proj_layer, logger, scheduler=None, onecycle=False, log_every=20):
    model.train()
    total_loss = 0.0
    n_batches = 0
    ctc_loss = nn.CTCLoss(blank=cfg["ctc_blank"], zero_infinity=True)
    use_amp = bool(cfg.get("use_amp", True))

    pbar = tqdm(enumerate(dataloader), total=len(dataloader), desc=f"Epoch {epoch}/{cfg['epochs']} train", ncols=120)
    for batch_idx, batch in pbar:
        videos, labels_padded, video_lengths, label_lengths, transcripts = batch
        videos = videos.to(device, non_blocking=True)
        # keep labels on CPU for flatten_targets (avoid extra transfers)
        labels_padded_cpu = labels_padded
        label_lengths_cpu = label_lengths

        optimizer.zero_grad(set_to_none=True)

        # Forward under autocast (may be fp16)
        with torch.amp.autocast(enabled=use_amp, device_type=device.type):
            logits = forward_adaptive(model, videos, proj_layer=proj_layer)  # (B, T', V)

        # cast logits to float32 for stable softmax/log_softmax & CTCLoss
        logits_f32 = logits.float()
        B, Tprime, V = logits_f32.shape
        logp = nn.functional.log_softmax(logits_f32, dim=2).permute(1, 0, 2).contiguous()  # (T', B, V)
        targets = flatten_targets(labels_padded_cpu, label_lengths_cpu).to(device)
        input_lengths = torch.full((B,), Tprime, dtype=torch.long, device=device)

        # compute CTCLoss (in fp32)
        loss = ctc_loss(logp, targets, input_lengths, label_lengths.to(device))

        # backward & step using scaler (works even if scaler disabled)
        scaler.scale(loss).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.get("grad_clip", 2.0))
        scaler.step(optimizer)
        scaler.update()

        # OneCycleLR requires per-batch stepping
        if onecycle and scheduler is not None:
            try:
                scheduler.step()
            except Exception:
                pass

        if ema is not None:
            ema.update(model)

        total_loss += float(loss.item())
        n_batches += 1

        lr = optimizer.param_groups[0]["lr"]
        pbar.set_postfix({"loss": f"{loss.item():.4f}", "lr": f"{lr:.2e}"})

        if batch_idx % log_every == 0:
            logger.info(f"[Epoch {epoch}][Batch {batch_idx}/{len(dataloader)}] loss={loss.item():.4f} lr={lr:.2e}")

    avg_loss = total_loss / max(1, n_batches)
    return avg_loss

@torch.no_grad()
def validate(epoch, model, dataloader, device, cfg, labels_map, logger, ema=None, proj_layer=None):
    model.eval()
    if ema is not None:
        ema.apply_shadow(model)

    inv_map = {v: k for k, v in labels_map.items()}
    ctc = nn.CTCLoss(blank=cfg["ctc_blank"], zero_infinity=True)
    total_loss = 0.0
    total_wer = 0.0
    total_cer = 0.0
    exact = 0
    n_samples = 0

    pbar = tqdm(enumerate(dataloader), total=len(dataloader), desc=f"Epoch {epoch} validate", ncols=120)
    for idx, batch in pbar:
        videos, labels_padded, video_lengths, label_lengths, transcripts = batch
        videos = videos.to(device, non_blocking=True)
        labels_padded_cpu = labels_padded
        label_lengths_cpu = label_lengths

        with torch.amp.autocast(enabled=cfg.get("use_amp", True), device_type=device.type):
            logits = forward_adaptive(model, videos, proj_layer=proj_layer)  # (B, T', V)

        logits_f32 = logits.float()
        B, Tprime, V = logits_f32.shape
        logp = nn.functional.log_softmax(logits_f32, dim=2).permute(1, 0, 2).contiguous()
        targets = flatten_targets(labels_padded_cpu, label_lengths_cpu).to(device)
        input_lengths = torch.full((B,), Tprime, dtype=torch.long, device=device)
        loss = ctc(logp, targets, input_lengths, label_lengths.to(device))
        total_loss += float(loss.item())

        # greedy decode
        probs = torch.softmax(logits_f32, dim=2).detach().cpu().numpy()
        try:
            from utils.decoding import greedy_decode_batch
            hyps = greedy_decode_batch(probs, inv_map, blank=cfg["ctc_blank"])
        except Exception:
            hyps = []
            blank = cfg["ctc_blank"]
            for b in range(probs.shape[0]):
                seq = probs[b].argmax(axis=1).tolist()
                collapsed = []
                prev = None
                for s in seq:
                    if s != prev:
                        collapsed.append(s)
                        prev = s
                chars = [inv_map[i] for i in collapsed if i != blank and i in inv_map]
                hyps.append("".join(chars))

        for ref, hyp in zip(transcripts, hyps):
            total_wer += compute_wer(ref, hyp)
            total_cer += compute_cer(ref, hyp)
            exact += 1 if ref.strip() == hyp.strip() else 0
            n_samples += 1

        pbar.set_postfix({"loss": f"{loss.item():.4f}"})

    if ema is not None:
        ema.restore(model)

    metrics = {
        "val_loss": total_loss / max(1, len(dataloader)),
        "val_wer": total_wer / max(1, n_samples) if n_samples else 0.0,
        "val_cer": total_cer / max(1, n_samples) if n_samples else 0.0,
        "val_exact_acc": exact / max(1, n_samples) if n_samples else 0.0,
        "n_samples": n_samples
    }
    logger.info(f"[Epoch {epoch}] Validation: loss={metrics['val_loss']:.4f} WER={metrics['val_wer']:.4f} CER={metrics['val_cer']:.4f} Acc={metrics['val_exact_acc']:.3f}")
    return metrics

# ----------------------------
# Main entry
# ----------------------------
def main():
    parser = argparse.ArgumentParser(description="Train the lipreading model (speed-first).")
    parser.add_argument("--device", type=str, default=CFG["device"])
    parser.add_argument("--batch_size", type=int, default=CFG.get("batch_size", 4))
    parser.add_argument("--workers", type=int, default=CFG.get("num_workers", 0))
    parser.add_argument("--prefetch", type=int, default=CFG.get("prefetch_factor", 2))
    parser.add_argument("--epochs", type=int, default=CFG.get("epochs", 100))
    parser.add_argument("--onecycle", action="store_true")
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--debug", action="store_true", help="debug quick run")
    parser.add_argument("--smoke", action="store_true", help="Very small quick end-to-end smoke test (fast)")
    parser.add_argument("--log_every", type=int, default=20)
    args = parser.parse_args()

    cfg = deepcopy(CFG)
    # CLI overrides and debug/smoke adjustments
    cfg["batch_size"] = args.batch_size
    cfg["num_workers"] = args.workers
    cfg["prefetch_factor"] = args.prefetch
    cfg["epochs"] = args.epochs

    if args.debug:
        cfg["batch_size"] = min(4, cfg["batch_size"])
        cfg["epochs"] = min(2, cfg["epochs"])
        cfg["num_workers"] = 0

    device = torch.device(args.device)
    Path(cfg["save_dir"]).mkdir(parents=True, exist_ok=True)
    Path(cfg["log_dir"]).mkdir(parents=True, exist_ok=True)
    logger = setup_logger(Path(cfg["log_dir"]), name="train")
    logger.info("Starting training (speed-first)")
    logger.info(f"Device: {device}; batch_size: {cfg['batch_size']}; workers: {cfg['num_workers']}")

    # Data & vocab
    labels_map = load_json_safe(cfg["labels_map"])
    if labels_map is None:
        logger.error("labels_map not found. Aborting.")
        return
    vocab_size = len(labels_map)
    logger.info(f"Vocab size: {vocab_size}")

    # full dataset objects
    train_ds_full = GridDataset(cfg["processed_dir"], cfg["file2text"], cfg["labels_map"], cfg["split_train"])
    val_ds_full = GridDataset(cfg["processed_dir"], cfg["file2text"], cfg["labels_map"], cfg["split_val"])
    logger.info(f"Full Train samples: {len(train_ds_full)}, Full Val samples: {len(val_ds_full)}")

    # If smoke mode requested, take very small subsets for a quick end-to-end run
    if args.smoke:
        train_n = min(128, len(train_ds_full))
        val_n = min(32, len(val_ds_full))
        logger.info(f"SMOKE MODE ENABLED: Using {train_n} train samples and {val_n} val samples (very small, quick run).")
        train_ds = Subset(train_ds_full, list(range(train_n)))
        val_ds = Subset(val_ds_full, list(range(val_n)))
        # make training faster and device-safe
        cfg["batch_size"] = min(cfg["batch_size"], 4)
        cfg["num_workers"] = 0
    else:
        train_ds = train_ds_full
        val_ds = val_ds_full

    num_workers = cfg["num_workers"]
    prefetch_factor = None if num_workers == 0 else cfg.get("prefetch_factor", 2)
    persistent_workers = (num_workers > 0)
    logger.info(f"num_workers={num_workers}, prefetch_factor={prefetch_factor}, persistent_workers={persistent_workers}")

    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True,
                              num_workers=num_workers, collate_fn=collate_fn,
                              pin_memory=cfg.get("pin_memory", True),
                              persistent_workers=persistent_workers,
                              prefetch_factor=prefetch_factor)
    val_loader = DataLoader(val_ds, batch_size=cfg["batch_size"], shuffle=False,
                            num_workers=num_workers, collate_fn=collate_fn,
                            pin_memory=cfg.get("pin_memory", True),
                            persistent_workers=persistent_workers,
                            prefetch_factor=prefetch_factor)

    # Model
    model = create_model(vocab_size=vocab_size, frontend_cfg=cfg["frontend"], backend_cfg=cfg["backend"])
    model.apply(init_weights)
    model.to(device)
    logger.info(f"Model created. frontend.embed_dim={cfg['frontend']['embed_dim']}, backend.input_dim={cfg['backend']['input_dim']}")

    # Dummy forward on device to determine frontend dim and projection need
    model.eval()
    with torch.no_grad():
        dummy = torch.zeros((1, cfg["frontend"].get("max_T", 75), cfg["frontend"]["in_channels"], 88, 88), device=device)
        try:
            per_time_emb, _ = model.frontend(dummy)
            frontend_dim = int(per_time_emb.shape[-1])
            logger.info(f"Checking frontend output dim... OK (frontend_dim={frontend_dim})")
        except Exception:
            logger.info("Frontend dummy forward failed on device; attempting CPU fallback.")
            model_cpu = create_model(vocab_size=vocab_size, frontend_cfg=cfg["frontend"], backend_cfg=cfg["backend"])
            model_cpu.apply(init_weights)
            per_time_emb, _ = model_cpu.frontend(torch.zeros((1, cfg["frontend"].get("max_T", 75), cfg["frontend"]["in_channels"], 88, 88)))
            frontend_dim = int(per_time_emb.shape[-1])
            logger.info(f"Frontend CPU-dummy forward OK. frontend_dim={frontend_dim}")
            del model_cpu

    backend_expected = cfg["backend"]["input_dim"] - 1
    proj_layer = None
    if frontend_dim != backend_expected:
        logger.info(f"Frontend dim {frontend_dim} != backend expected {backend_expected}. Creating projection.")
        proj_layer = nn.Linear(frontend_dim, backend_expected).to(device)

    # Optimizer, scheduler, amp, ema
    base_lr = cfg.get("base_lr", 6e-4)
    # scale lr modestly with batch size (paper scaling: sqrt or linear variant). Keep conservative scale.
    scaled_lr = base_lr * math.sqrt(max(1, cfg["batch_size"]) / 256.0)
    optimizer = optim.AdamW(model.parameters(), lr=scaled_lr, weight_decay=cfg.get("weight_decay", 0.01))

    # Scheduler
    warmup_epochs = cfg.get("warmup_epochs", 5)
    total_epochs = cfg.get("epochs", 100)
    if args.onecycle:
        # OneCycleLR (per-batch) - compute total steps = num_batches * epochs
        total_steps = max(1, math.ceil(len(train_loader) * total_epochs))
        scheduler_onecycle = optim.lr_scheduler.OneCycleLR(optimizer, max_lr=scaled_lr, total_steps=total_steps)
        scheduler = scheduler_onecycle
        logger.info("Using OneCycleLR (per-batch).")
    else:
        scheduler = WarmupCosineScheduler(optimizer, base_lr=scaled_lr, warmup_epochs=warmup_epochs, total_epochs=total_epochs)
        logger.info("Using Warmup+Cosine scheduler (epoch-level).")

    scaler = torch.amp.GradScaler(enabled=bool(cfg.get("use_amp", True)))
    ema = EMA(model, decay=cfg.get("ema_decay", 0.999)) if cfg.get("ema_enabled", False) else None
    decoder = GreedyCTCDecoder(labels_map)

    # Checkpoints & logs
    save_dir = Path(cfg["save_dir"])
    last_ckpt = save_dir / "last_checkpoint.pth"
    best_ckpt = save_dir / "best_wer.pth"
    metrics_json = save_dir / "metrics.json"
    metrics_csv = save_dir / "metrics.csv"

    start_epoch = 1
    if args.resume:
        ck = safe_load_checkpoint(Path(args.resume), model=model, optimizer=optimizer, scaler=scaler, ema=ema, proj_layer=proj_layer, device=device)
        if ck and "epoch" in ck:
            start_epoch = int(ck["epoch"]) + 1
            logger.info(f"Resumed from {args.resume}, starting epoch {start_epoch}")

    # create metrics file
    with open(metrics_csv, "w", newline="", encoding="utf-8") as cf:
        writer = csv.writer(cf)
        writer.writerow(["epoch", "train_loss", "val_loss", "val_wer", "val_cer", "val_exact_acc", "lr", "timestamp"])

    best_wer = 1.0
    for epoch in range(start_epoch, cfg["epochs"] + 1):
        t0 = time.time()
        current_lr = optimizer.param_groups[0]["lr"]
        logger.info(f"Epoch {epoch} starting. LR: {current_lr:.2e}")

        # train (pass onecycle flag & scheduler for per-batch stepping)
        train_loss = train_one_epoch(epoch, model, train_loader, optimizer, scaler, device, cfg, ema, proj_layer, logger, scheduler=(scheduler if args.onecycle else None), onecycle=args.onecycle, log_every=args.log_every)

        # epoch-level scheduler step if not OneCycle (our WarmupCosineScheduler)
        if not args.onecycle:
            try:
                scheduler.step(epoch)
            except Exception:
                pass

        val_metrics = validate(epoch, model, val_loader, device, cfg, labels_map, logger, ema=ema, proj_layer=proj_layer)
        t1 = time.time()

        lr = optimizer.param_groups[0]["lr"]
        logger.info(f"Epoch {epoch} done. train_loss={train_loss:.4f} val_loss={val_metrics['val_loss']:.4f} val_wer={val_metrics['val_wer']:.4f} time={(t1-t0):.1f}s")

        # save checkpoint (include EMA shadow)
        state = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scaler_state_dict": scaler.state_dict() if hasattr(scaler, "state_dict") else None,
            "proj_state_dict": proj_layer.state_dict() if proj_layer is not None else None,
            "cfg": cfg
        }
        if ema is not None:
            # copy shadow tensors to cpu for robust saving
            try:
                state["ema_shadow"] = {k: v.detach().cpu() for k, v in ema.shadow.items()}
            except Exception:
                pass

        save_checkpoint(state, last_ckpt)

        # save best by WER
        if val_metrics["val_wer"] < best_wer:
            best_wer = val_metrics["val_wer"]
            save_checkpoint(state, best_ckpt)
            logger.info(f"Saved best WER checkpoint -> {best_ckpt}")  # <-- this line saves best_wer.pth

        # append metrics
        now = datetime.utcnow().isoformat() + "Z"
        try:
            metrics_log = json.loads(metrics_json.read_text())
        except Exception:
            metrics_log = []
        metrics_log.append({"epoch": epoch, "train_loss": train_loss, **val_metrics, "lr": lr, "timestamp": now})
        metrics_json.write_text(json.dumps(metrics_log, indent=2))

        with open(metrics_csv, "a", newline="", encoding="utf-8") as cf:
            writer = csv.writer(cf)
            writer.writerow([epoch, f"{train_loss:.6f}", f"{val_metrics['val_loss']:.6f}", f"{val_metrics['val_wer']:.6f}", f"{val_metrics['val_cer']:.6f}", f"{val_metrics['val_exact_acc']:.6f}", f"{lr:.6e}", now])

    logger.info("Training finished. Last checkpoint: %s", str(last_ckpt))

if __name__ == "__main__":
    main()
