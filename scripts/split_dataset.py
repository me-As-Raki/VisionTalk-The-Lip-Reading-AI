#!/usr/bin/env python3
"""
split_dataset.py

Create train/val/test split JSON files from data/file2text.json.

Two modes:
 1) speaker_holdout : speaker-level holdout. Provide --val_speakers and --test_speakers (comma separated)
    If not provided, default picks the last two speakers after sorting unique speaker names.
 2) random : random utterance-level split with fractions (train_frac, val_frac, test_frac).
    Optionally group by speaker (--group_by_speaker) so speakers (and their utterances)
    are assigned wholly to one split.

Outputs:
  splits/train_files.json
  splits/val_files.json
  splits/test_files.json

Each file contains a JSON list of keys (relative posix paths) that match entries in data/file2text.json.

Examples:
  # speaker holdout with defaults (deterministic)
  python split_dataset.py --mode speaker_holdout

  # speaker holdout specifying val/test speakers
  python split_dataset.py --mode speaker_holdout --val_speakers s34 --test_speakers s35

  # random 80/10/10 utterance split (deterministic by seed)
  python split_dataset.py --mode random --train_frac 0.8 --val_frac 0.1 --seed 42

  # random, but group by speaker (entire speakers assigned to splits)
  python split_dataset.py --mode random --group_by_speaker --train_frac 0.8 --val_frac 0.1 --seed 42
"""

import json
import argparse
import random
from pathlib import Path
from collections import defaultdict

DEFAULT_FILE2TEXT = "data/file2text.json"
OUTPUT_DIR = Path("splits")

def load_keys(file2text_path):
    with open(file2text_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    keys = sorted(list(data.keys()))
    return keys

def speakers_from_keys(keys):
    # speaker is directory prefix before the first '/'
    speakers = sorted({k.split("/", 1)[0] for k in keys})
    return speakers

def speaker_holdout_split(keys, val_speakers=None, test_speakers=None):
    speakers = speakers_from_keys(keys)
    if val_speakers is None or test_speakers is None:
        if len(speakers) < 3:
            raise ValueError("Need at least 3 different speakers for automatic speaker_holdout default.")
        # deterministic choice: last two speakers are val & test
        val_speakers = [speakers[-2]] if val_speakers is None else val_speakers
        test_speakers = [speakers[-1]] if test_speakers is None else test_speakers
    # allow comma-separated strings as input
    if isinstance(val_speakers, str):
        val_speakers = [s.strip() for s in val_speakers.split(",") if s.strip()]
    if isinstance(test_speakers, str):
        test_speakers = [s.strip() for s in test_speakers.split(",") if s.strip()]
    val_set = set(val_speakers)
    test_set = set(test_speakers)
    train, val, test = [], [], []
    for k in keys:
        spk = k.split("/", 1)[0]
        if spk in val_set:
            val.append(k)
        elif spk in test_set:
            test.append(k)
        else:
            train.append(k)
    # basic sanity: ensure no overlap and all keys assigned
    assigned = set(train) | set(val) | set(test)
    assert set(keys) == assigned, "Some keys were not assigned to splits (speaker_holdout)."
    return train, val, test

def random_split(keys, train_frac=0.8, val_frac=0.1, test_frac=0.1, seed=1234, group_by_speaker=False):
    if abs(train_frac + val_frac + test_frac - 1.0) > 1e-6:
        raise ValueError("train_frac + val_frac + test_frac must sum to 1.0")
    random.seed(seed)
    if group_by_speaker:
        # group utterances by speaker and shuffle speakers
        by_speaker = defaultdict(list)
        for k in keys:
            by_speaker[k.split("/", 1)[0]].append(k)
        speakers = list(by_speaker.keys())
        speakers.sort()  # deterministic start
        random.shuffle(speakers)
        total_utts = len(keys)
        train, val, test = [], [], []
        acc = 0
        for spk in speakers:
            utts = by_speaker[spk]
            # decide where to put this speaker: greedily fill train until train_frac reached, then val, then test
            train_target = int(round(train_frac * total_utts))
            val_target = int(round(val_frac * total_utts))
            # current sizes
            if len(train) < train_target:
                train.extend(utts)
            elif len(val) < val_target:
                val.extend(utts)
            else:
                test.extend(utts)
        # If small rounding errors leave unassigned, assign remaining randomly
        assigned = set(train) | set(val) | set(test)
        remaining = [k for k in keys if k not in assigned]
        for i, k in enumerate(remaining):
            if len(train) / total_utts < train_frac:
                train.append(k)
            elif len(val) / total_utts < val_frac:
                val.append(k)
            else:
                test.append(k)
        return train, val, test
    else:
        items = keys.copy()
        random.shuffle(items)
        N = len(items)
        n_train = int(round(train_frac * N))
        n_val = int(round(val_frac * N))
        # ensure at least 1 in each split if possible
        n_train = max(1, n_train) if N >= 3 else n_train
        n_val = max(1, n_val) if N >= 3 else n_val
        train = items[:n_train]
        val = items[n_train:n_train + n_val]
        test = items[n_train + n_val:]
        # if rounding left no items for test, move some from train
        if len(test) == 0 and len(train) > 1:
            test.append(train.pop())
        return train, val, test

def save_split(split_list, out_path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(split_list, f, indent=2)
    print(f"Saved {len(split_list)} entries to {out_path}")

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--file2text", type=str, default=DEFAULT_FILE2TEXT, help="Path to data/file2text.json")
    p.add_argument("--mode", type=str, default="speaker_holdout", choices=["speaker_holdout", "random"], help="Split mode")
    p.add_argument("--val_speakers", type=str, default=None, help="Comma-separated speaker names for validation (speaker_holdout mode)")
    p.add_argument("--test_speakers", type=str, default=None, help="Comma-separated speaker names for test (speaker_holdout mode)")
    p.add_argument("--train_frac", type=float, default=0.8, help="Train fraction (random mode)")
    p.add_argument("--val_frac", type=float, default=0.1, help="Val fraction (random mode)")
    p.add_argument("--test_frac", type=float, default=0.1, help="Test fraction (random mode)")
    p.add_argument("--seed", type=int, default=1234, help="Random seed")
    p.add_argument("--group_by_speaker", action="store_true", help="Group by speaker when doing random split")
    p.add_argument("--out_dir", type=str, default=str(OUTPUT_DIR), help="Output directory for splits JSONs")
    args = p.parse_args()

    keys = load_keys(args.file2text)
    print(f"Loaded {len(keys)} keys from {args.file2text}")
    if args.mode == "speaker_holdout":
        train, val, test = speaker_holdout_split(keys, val_speakers=args.val_speakers, test_speakers=args.test_speakers)
    else:
        train, val, test = random_split(keys, train_frac=args.train_frac, val_frac=args.val_frac, test_frac=args.test_frac, seed=args.seed, group_by_speaker=args.group_by_speaker)

    out_dir = Path(args.out_dir)
    save_split(train, out_dir / "train_files.json")
    save_split(val, out_dir / "val_files.json")
    save_split(test, out_dir / "test_files.json")

    # basic sanity
    all_assigned = set(train) | set(val) | set(test)
    assert len(all_assigned) == len(keys), "Not all samples were assigned!"
    assert set(train).isdisjoint(set(val)) and set(train).isdisjoint(set(test)) and set(val).isdisjoint(set(test)), "Splits overlap!"

    print("\nSplit summary:")
    print(f"  train: {len(train)}")
    print(f"  val  : {len(val)}")
    print(f"  test : {len(test)}")

if __name__ == "__main__":
    main()