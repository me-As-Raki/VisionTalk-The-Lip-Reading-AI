#!/usr/bin/env python3
"""
build_labels.py

Build data/labels_map.json from data/file2text.json.

Canonical GRID labels: space + a-z. Index 0 reserved for "<blank>" (CTC).
Usage:
    python build_labels.py
"""

import json
from pathlib import Path
import argparse

DEFAULT_FILE2TEXT_PATH = "data/file2text.json"
DEFAULT_OUTPUT_PATH = "data/labels_map.json"

# GRID canonical: space + lowercase letters a-z
CANONICAL_CHARS = [" "] + list("abcdefghijklmnopqrstuvwxyz")

def main(args):
    file2text_path = Path(args.file2text_path)
    output_path = Path(args.output_path)

    if not file2text_path.is_file():
        print(f"❌ Error: File not found at '{file2text_path}'. Run create_file2text.py first.")
        return

    print(f"Reading transcripts from: {file2text_path}")
    with open(file2text_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    all_text = "".join(data.values())
    found_chars = set(all_text)

    expected_chars_set = set(CANONICAL_CHARS)

    if found_chars == expected_chars_set:
        print("✅ Verification PASSED: transcript character set matches expected GRID chars.")
    else:
        print("❌ Verification FAILED.")
        missing = expected_chars_set - found_chars
        extra = found_chars - expected_chars_set
        if missing:
            print(f"   - Missing characters (expected but not present): {' '.join(sorted(missing))}")
        if extra:
            print(f"   - Unexpected characters present in transcripts: {' '.join(sorted(extra))}")
        # Stop here so you can fix transcripts
        raise SystemExit(1)

    # Build labels_map with deterministic ordering
    labels_map = {"<blank>": 0}
    for i, ch in enumerate(CANONICAL_CHARS, start=1):
        labels_map[ch] = i

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(labels_map, f, indent=2, ensure_ascii=False)

    print(f"\n✅ labels_map.json created with {len(labels_map)} tokens (including <blank>) at: {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build labels_map.json for GRID")
    parser.add_argument("--file2text_path", type=str, default=DEFAULT_FILE2TEXT_PATH)
    parser.add_argument("--output_path", type=str, default=DEFAULT_OUTPUT_PATH)
    args = parser.parse_args()
    main(args)
