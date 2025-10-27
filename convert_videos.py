#!/usr/bin/env python3
"""
convert_mpg_to_mp4.py

Convert .mpg -> .mp4 using GPU (NVENC) when available, otherwise fallback to libx264.
Skip conversion if a valid .mp4 already exists. Delete original .mpg only after
successful verification of the created .mp4.

Behavior:
 - Processes one speaker-folder at a time and shows a per-folder progress bar.
 - Uses multiprocessing Pool per-folder for speed.
 - Safe: verifies created mp4 via ffprobe (duration > 0 and file size > 1 KB).
"""

from __future__ import annotations
import os
import glob
import subprocess
import time
from multiprocessing import Pool, cpu_count
from pathlib import Path
from typing import Tuple, List
from tqdm import tqdm

# -------------------------
# CONFIG
# -------------------------
# Update to your base directory containing s1, s2 or s1_processed etc.
BASE_DATA_DIRECTORY = r"C:\Users\Rakesh\.cache\kagglehub\datasets\jedidiahangekouakou\grid-corpus-dataset-for-training-lipnet\versions\1\data"

# Match folder pattern. Change to 's*_processed' if you only want processed folders.
SPEAKER_GLOB = "s*"

# Video extension patterns inside each speaker folder.
INPUT_EXT = ".mpg"
OUTPUT_EXT = ".mp4"

# Minimum mp4 filesize considered valid (bytes)
MIN_VALID_SIZE = 1024

# Progress: number of parallel workers (leave 1 CPU free)
NUM_WORKERS = max(1, cpu_count() - 1)

# FFmpeg conversion options
NVENC_COMMAND_BASE = [
    'ffmpeg', '-y', '-loglevel', 'error', '-i'  # '-loglevel error' to keep output quiet unless failure
]
# NVENC args appended inside worker when used
NVENC_ARGS = ['-c:v', 'h264_nvenc', '-preset', 'fast', '-cq', '23', '-c:a', 'aac', '-b:a', '128k']

# Fallback CPU encoder
LIBX264_ARGS = ['-c:v', 'libx264', '-preset', 'fast', '-crf', '23', '-c:a', 'aac', '-b:a', '128k']

# -------------------------
# Helpers
# -------------------------
def ffprobe_duration(path: str) -> float:
    """
    Return duration in seconds for video file using ffprobe.
    Raises CalledProcessError on failure.
    """
    cmd = [
        'ffprobe', '-v', 'error',
        '-show_entries', 'format=duration',
        '-of', 'default=noprint_wrappers=1:nokey=1',
        path
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    out = proc.stdout.strip()
    try:
        return float(out)
    except Exception:
        return 0.0

def is_valid_mp4(path: str) -> bool:
    """
    Validate mp4 by checking file exists, size and ffprobe duration > 0.
    """
    try:
        if not os.path.exists(path):
            return False
        if os.path.getsize(path) < MIN_VALID_SIZE:
            return False
        dur = ffprobe_duration(path)
        return dur > 0.01
    except Exception:
        return False

def run_ffmpeg_convert(src: str, dst: str, use_nvenc: bool = True) -> Tuple[bool, str]:
    """
    Try converting using NVENC (if use_nvenc True), otherwise fallback to libx264.
    Returns (success, msg)
    """
    # attempt NVENC first if requested
    if use_nvenc:
        cmd = NVENC_COMMAND_BASE + [src] + NVENC_ARGS + [dst]
        try:
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return True, "nvenc"
        except subprocess.CalledProcessError:
            # fallthrough to try libx264
            pass
        except FileNotFoundError:
            # ffmpeg not found
            return False, "ffmpeg_not_found"

    # fallback to libx264 (CPU)
    cmd = NVENC_COMMAND_BASE + [src] + LIBX264_ARGS + [dst]
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return True, "libx264"
    except subprocess.CalledProcessError as e:
        return False, f"ffmpeg_failed: {e}"
    except FileNotFoundError:
        return False, "ffmpeg_not_found"

def convert_and_delete_single_video(mpg_path: str) -> Tuple[str, str]:
    """
    Worker function to convert a single MPG to MP4 and then delete the original.
    Returns (status, message)
    Status in {"SKIPPED", "SUCCESS", "ERROR"}
    """
    try:
        mp4_path = os.path.splitext(mpg_path)[0] + OUTPUT_EXT

        # If mp4 already exists and is valid -> skip
        if os.path.exists(mp4_path) and is_valid_mp4(mp4_path):
            return ("SKIPPED", f"MP4 exists and valid: {os.path.basename(mp4_path)}")

        # Convert (prefer NVENC, fallback to libx264)
        success, method = run_ffmpeg_convert(mpg_path, mp4_path, use_nvenc=True)
        if not success:
            return ("ERROR", f"Conversion failed for {os.path.basename(mpg_path)} ({method})")

        # Verify produced mp4
        if not is_valid_mp4(mp4_path):
            # remove possibly broken file
            try:
                if os.path.exists(mp4_path):
                    os.remove(mp4_path)
            except Exception:
                pass
            return ("ERROR", f"Output MP4 invalid after conversion: {os.path.basename(mp4_path)}")

        # Safe delete source
        try:
            os.remove(mpg_path)
            return ("SUCCESS", f"Converted & deleted: {os.path.basename(mpg_path)} (via {method})")
        except Exception as e:
            return ("ERROR", f"Converted but failed to delete source {os.path.basename(mpg_path)}: {e}")

    except Exception as e:
        return ("ERROR", f"Unexpected error for {os.path.basename(mpg_path)}: {e}")

# -------------------------
# Main flow
# -------------------------
def process_folder(folder: str):
    """
    Process a single folder: find all .mpg files, convert them in parallel and show per-folder progress.
    """
    mpgs = sorted(glob.glob(os.path.join(folder, f"*{INPUT_EXT}")))
    if not mpgs:
        print(f"[{os.path.basename(folder)}] No '{INPUT_EXT}' files found. Skipping.")
        return {"folder": folder, "total": 0, "success": 0, "skipped": 0, "errors": []}

    print(f"\nProcessing folder: {folder}  -> {len(mpgs)} files. Using {NUM_WORKERS} workers.")
    results = []
    errors = []
    success_count = 0
    skipped_count = 0

    # Use a worker pool limited to NUM_WORKERS for this folder
    with Pool(processes=min(NUM_WORKERS, max(1, len(mpgs)))) as pool:
        for status, msg in tqdm(pool.imap_unordered(convert_and_delete_single_video, mpgs), total=len(mpgs), desc=os.path.basename(folder), ncols=100):
            results.append((status, msg))
            if status == "SUCCESS":
                success_count += 1
            elif status == "SKIPPED":
                skipped_count += 1
            else:
                errors.append(msg)

    print(f"[{os.path.basename(folder)}] Done. Converted: {success_count}, Skipped: {skipped_count}, Errors: {len(errors)}")
    return {"folder": folder, "total": len(mpgs), "success": success_count, "skipped": skipped_count, "errors": errors}

def main():
    start = time.time()

    # discover speaker folders
    pattern = os.path.join(BASE_DATA_DIRECTORY, SPEAKER_GLOB)
    speaker_dirs = sorted([d for d in glob.glob(pattern) if os.path.isdir(d)])
    if not speaker_dirs:
        print(f"No speaker directories found at: {BASE_DATA_DIRECTORY} (pattern: {SPEAKER_GLOB})")
        return

    summary = []
    for folder in speaker_dirs:
        info = process_folder(folder)
        summary.append(info)

    # Summary
    total_files = sum(s["total"] for s in summary)
    total_success = sum(s["success"] for s in summary)
    total_skipped = sum(s["skipped"] for s in summary)
    total_errors = sum(len(s["errors"]) for s in summary)

    print("\n" + "="*60)
    print("All folders processed.")
    print(f"Total files found: {total_files}")
    print(f"Total converted & deleted: {total_success}")
    print(f"Total skipped (already valid): {total_skipped}")
    print(f"Total errors: {total_errors}")
    if total_errors > 0:
        print("\nErrors summary (up to 50 shown):")
        for s in summary:
            for e in s["errors"]:
                print("-", e)
    print("="*60)
    print(f"Elapsed time: {time.time() - start:.1f}s")

if __name__ == "__main__":
    # quick check ffmpeg/ffprobe availability
    try:
        subprocess.run(['ffmpeg', '-version'], check=True, capture_output=True)
        subprocess.run(['ffprobe', '-version'], check=True, capture_output=True)
    except Exception as e:
        print("ERROR: ffmpeg/ffprobe not found in PATH. Please install FFmpeg and ensure 'ffmpeg' and 'ffprobe' are on your PATH.")
        raise SystemExit(1)

    main()
