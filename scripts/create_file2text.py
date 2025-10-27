#!/usr/bin/env python3
"""
create_file2text.py

Build data/file2text.json mapping processed .npy -> normalized transcript.

Fixes included:
 - Converts digit tokens (e.g. "7") -> spelled words ("seven")
 - Ignores 'sp' and 'sil' tokens in .align files
 - Normalizes text to lowercase and keeps only a-z and spaces (no digits remain)
 - Writes logs/missing_transcripts.log for skipped samples
 - Keys are POSIX relative paths from processed_dir (e.g. s1/utt.npy)

Run:
    python create_file2text.py
"""

import re
import json
import argparse
from pathlib import Path
from tqdm import tqdm

# ---------- CONFIG ----------
DEFAULT_PROCESSED_DIR = r"C:\Users\Rakesh\.cache\kagglehub\datasets\jedidiahangekouakou\grid-corpus-dataset-for-training-lipnet\versions\1\processed"
DEFAULT_OUTPUT_PATH = "data/file2text.json"
DEFAULT_LOG_PATH = "logs/missing_transcripts.log"
SUPPORTED_TRANSCRIPT_EXTS = [".align", ".txt", ".lab"]

# map digits to spelled words (GRID uses spelled words)
DIGIT2WORD = {
    "0": "zero", "1": "one", "2": "two", "3": "three", "4": "four",
    "5": "five", "6": "six", "7": "seven", "8": "eight", "9": "nine"
}

# keep only a-z and spaces after normalization
_RE_KEEP = re.compile(r"[^a-z ]+")
_RE_SPACES = re.compile(r"\s+")

# ---------- Helpers ----------
def normalize_transcript_text(text: str) -> str:
    """Lowercase, convert fancy apostrophes, remove unwanted chars, collapse spaces."""
    if text is None:
        return ""
    text = text.replace("’", "'").replace("‘", "'").replace("`", "'")
    text = text.lower()
    # Replace any isolated digit tokens (e.g. '7') should have already been converted
    # Remove any remaining characters not a-z or space
    text = _RE_KEEP.sub(" ", text)
    text = _RE_SPACES.sub(" ", text).strip()
    return text

def parse_align_file(path: Path) -> str:
    """
    Parse .align files: typical format "<start> <end> <word>"
    Ignore tokens 'sp' and 'sil'. Convert digits to spelled words.
    """
    words = []
    try:
        with open(path, "r", encoding="utf-8") as f:
            for raw in f:
                line = raw.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) >= 3:
                    word = parts[2].strip()
                    wl = word.lower()
                    # ignore short pause and silence markers
                    if wl in ("sp", "sil"):
                        continue
                    # convert pure-digit tokens
                    if wl.isdigit() and all(ch in DIGIT2WORD for ch in wl):
                        # if multi-digit (unlikely), map each digit to words joined by space
                        # e.g. "12" -> "one two"
                        mapped = " ".join(DIGIT2WORD[ch] for ch in wl)
                        words.extend(mapped.split())
                    else:
                        words.append(word)
                else:
                    # fallback: treat entire line content as words
                    for tk in parts:
                        if tk.lower() in ("sp", "sil"):
                            continue
                        if tk.isdigit() and all(ch in DIGIT2WORD for ch in tk):
                            words.extend(DIGIT2WORD[ch] for ch in tk)
                        else:
                            words.append(tk)
    except Exception:
        return ""
    return " ".join(words)

def parse_text_file(path: Path) -> str:
    """
    Parse plain transcript (.txt/.lab). Convert standalone digits to words.
    """
    try:
        with open(path, "r", encoding="utf-8") as f:
            text = f.read().strip()
            if not text:
                return ""
            # join multi-line into a single sentence
            if "\n" in text:
                lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
                text = " ".join(lines)

            # replace standalone digits with spelled words (word boundaries)
            def _digit_repl(m):
                d = m.group(0)
                return DIGIT2WORD.get(d, d)

            text = re.sub(r"\b([0-9])\b", _digit_repl, text)
            return text
    except Exception:
        return ""

def parse_grid_transcript(path: Path) -> str:
    ext = path.suffix.lower()
    if ext == ".align":
        raw = parse_align_file(path)
    else:
        raw = parse_text_file(path)
    norm = normalize_transcript_text(raw)
    return norm

# ---------- Main builder ----------
def build_file2text(processed_dir: Path, output_path: Path, log_path: Path):
    if not processed_dir.exists():
        raise FileNotFoundError(f"Processed directory not found: {processed_dir}")

    npy_files = sorted(processed_dir.rglob("*.npy"))
    if not npy_files:
        raise FileNotFoundError(f"No .npy files found in {processed_dir}")

    file2text = {}
    missing_entries = []

    log_path.parent.mkdir(parents=True, exist_ok=True)

    for npy_path in tqdm(npy_files, desc="Scanning .npy files"):
        base = npy_path.with_suffix("")
        transcript_path = None
        for ext in SUPPORTED_TRANSCRIPT_EXTS:
            p = base.with_suffix(ext)
            if p.exists():
                transcript_path = p
                break

        if transcript_path is None:
            missing_entries.append((str(npy_path), "missing_transcript"))
            continue

        norm = parse_grid_transcript(transcript_path)
        if not norm:
            missing_entries.append((str(npy_path), f"empty_after_normalize ({transcript_path.name})"))
            continue

        try:
            rel_key = npy_path.relative_to(processed_dir).as_posix()
        except Exception:
            rel_key = npy_path.name

        file2text[rel_key] = norm

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump({k: file2text[k] for k in sorted(file2text.keys())}, f, indent=2, ensure_ascii=False)

    with open(log_path, "w", encoding="utf-8") as lf:
        for path, reason in missing_entries:
            lf.write(f"{path}\t{reason}\n")

    return {
        "total_npy": len(npy_files),
        "mapped": len(file2text),
        "missing": len(missing_entries),
        "output_path": str(output_path),
        "log_path": str(log_path)
    }

def main():
    parser = argparse.ArgumentParser(description="Create file2text.json mapping processed .npy -> transcript string")
    parser.add_argument("--processed_dir", type=str, default=DEFAULT_PROCESSED_DIR, help="Processed directory with speaker subfolders")
    parser.add_argument("--output_path", type=str, default=DEFAULT_OUTPUT_PATH, help="Where to save file2text.json")
    parser.add_argument("--log_path", type=str, default=DEFAULT_LOG_PATH, help="Missing transcripts log")
    args = parser.parse_args()

    processed_dir = Path(args.processed_dir)
    output_path = Path(args.output_path)
    log_path = Path(args.log_path)

    print(f"Processed dir: {processed_dir}")
    print(f"Output file2text: {output_path}")
    print(f"Missing transcripts log: {log_path}\n")

    stats = build_file2text(processed_dir, output_path, log_path)

    print("\n=== Done ===")
    print(f"Total .npy files scanned : {stats['total_npy']}")
    print(f"Mapped (written)         : {stats['mapped']}")
    print(f"Missing / skipped        : {stats['missing']}")
    print(f"file2text.json saved to  : {stats['output_path']}")
    print(f"Missing log saved to     : {stats['log_path']}")

if __name__ == "__main__":
    main()
