# configs/grid_config.py
"""
Default configuration for GRID 3DCvT + BiGRU training.
Edit values here or override from CLI in train/train.py.
"""

from pathlib import Path

CFG = {
    # Paths
    "processed_dir": Path(r"C:\Users\Rakesh\.cache\kagglehub\datasets\jedidiahangekouakou\grid-corpus-dataset-for-training-lipnet\versions\1\processed"),
    "file2text": Path("data/file2text.json"),
    "labels_map": Path("data/labels_map.json"),
    "split_train": Path("splits/train_files.json"),
    "split_val": Path("splits/val_files.json"),

    # Training
    "batch_size": 32,
    "epochs": 120,
    "base_lr": 6e-4,
    "weight_decay": 0.01,
    "grad_clip": 2.0,
    "optimizer": "AdamW",
    "scheduler": "CosineAnnealingLR",  # or "OneCycleLR"
    "save_dir": Path("checkpoints"),
    "log_dir": Path("logs"),   # <-- added this to fix KeyError
    "device": "cuda" if __import__("torch").cuda.is_available() else "cpu",

    # Model
    "frontend": {
        "in_channels": 1,
        "embed_dim": 512,
        "num_blocks": 6,
        "num_heads": 8,
        "max_T": 75,
    },
    "backend": {
        "input_dim": 513,
        "hidden_size": 1024,
        "num_layers": 3,
        "dropout": 0.2,
        "bidirectional": True,
    },

    # CTC / decoding
    "ctc_blank": 0,
    "beam_width": 10,
    "lm_binary": "C:/Users/Rakesh/Documents/3dcvt-lipreading_bigru/3dcvt-lipreading/datasets/gram4.arpa",  # path to kenlm binary if availabl

    # AMP / EMA / checkpointing
    "use_amp": True,
    "ema_enabled": True,
    "ema_decay": 0.999,

    # Debug / quick run
    "debug_run": {
        "enabled": False,
        "num_samples": 8,
        "batch_size": 2,
        "epochs": 2
    }
}
