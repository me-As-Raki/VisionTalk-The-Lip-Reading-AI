#!/usr/bin/env python3
"""
preprocess_dlib.py

Dlib-based mouth-crop preprocessing for GRID (spec-compliant, ready-to-run).

Outputs:
 - data/processed/<speaker>/<utt_id>.npy        # shape (T=75, 1, 88, 88), dtype float32, values [0,1]
 - data/processed/<speaker>/<utt_id>.meta.json # metadata (orig_frames_count, orig_fps, detection_failures)
 - data/processed/<speaker>/<utt_id>.<ext>     # copied transcript (.align/.txt/.lab)

Default paths (can be overridden with CLI args):
 - RAW_DATA_DIR  = data/raw/grid
 - PROCESSED_DIR = data/processed
 - DLIB_MODEL_PATH = checkpoints/shape_predictor_68_face_landmarks.dat

"""

import os
import sys
import argparse
import json
import random
import math
from glob import glob
from multiprocessing import Pool, cpu_count

import cv2
import numpy as np
from tqdm import tqdm
import shutil

# -----------------------
# DEFAULT PATHS / HYPERPARAMS (edit here to hard-code)
# -----------------------
RAW_DATA_DIR = r"C:\Users\Rakesh\.cache\kagglehub\datasets\jedidiahangekouakou\grid-corpus-dataset-for-training-lipnet\versions\1\data"   # expected layout: data/raw/grid/s1/*.mp4 (or .mpg/.avi)
PROCESSED_DIR = r"C:\Users\Rakesh\.cache\kagglehub\datasets\jedidiahangekouakou\grid-corpus-dataset-for-training-lipnet\versions\1\processed" # output -> data/processed/<speaker>/
DLIB_MODEL_PATH = r"checkpoints/shape_predictor_68_face_landmarks.dat"

# spec parameters
FINAL_SIZE = 88           # final H,W per spec
T_FRAMES = 75             # temporal length per spec
BBOX_MARGIN = 1.3         # scale factor (1.3 = +30%)
VISUALIZE_DEBUG = 0       # set >0 to enable random debug visualizations (N)
LOG_FILE_PATH = "preprocessing_errors.log"
SUPPORTED_EXTS = (".mpg", ".mp4", ".avi", ".mov")
WRITE_METADATA = True

# -----------------------
# Globals for worker processes (populated in init_worker)
# -----------------------
_face_detector = None
_landmark_predictor = None

# Import dlib here; surface import error early
try:
    import dlib
except Exception as e:
    print("ERROR: failed to import dlib. Install dlib (prebuilt wheel recommended) and retry.")
    raise

# -----------------------
# Worker initializer
# -----------------------
def init_worker(dlib_model_path, worker_cfg):
    """
    Initialize dlib detector & predictor in each worker process.
    """
    global _face_detector, _landmark_predictor
    _face_detector = dlib.get_frontal_face_detector()
    if not os.path.exists(dlib_model_path):
        raise FileNotFoundError(f"dlib shape predictor not found at: {dlib_model_path}")
    _landmark_predictor = dlib.shape_predictor(dlib_model_path)

# -----------------------
# Helper: mouth square bbox from dlib landmarks
# -----------------------
def mouth_square_bbox_from_landmarks(landmarks, img_w, img_h, margin=BBOX_MARGIN):
    """
    landmarks: dlib.full_object_detection
    returns: x1,y1,x2,y2 (int, clamped to image bounds)

    Uses mouth landmarks [48..67], computes center and a square box of size
    max(width,height) * margin centered on mouth.
    """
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

# -----------------------
# Temporal normalization utilities
# -----------------------
def temporal_normalize_frames(frames, T=T_FRAMES):
    """
    frames: list of HxW numpy arrays (grayscale)
    returns: list of length T (each HxW)
    Behavior:
      - if len(frames) == T: identity
      - if len(frames) < T: repeat last frame until T
      - if len(frames) > T: uniform sampling to T frames
    """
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

# -----------------------
# Single-video worker
# -----------------------
def process_single_video(task):
    """
    task: (video_path, save_path, speaker, video_name)
    Returns None on success or an error string on failure.
    """
    video_path, save_path, speaker, video_name = task
    try:
        # 1) find transcript (.align preferred)
        align_path = None
        align_dir = os.path.join(os.path.dirname(video_path), "align")
        # sometimes align folder is under speaker/align; check RAW_DATA_DIR/<speaker>/align/<utt>.align
        possible_align = os.path.join(os.path.dirname(video_path), "align", f"{video_name}.align")
        if os.path.exists(possible_align):
            align_path = possible_align
        else:
            # fallback to RAW_DATA_DIR/<speaker>/align/<utt>.*
            speaker = os.path.basename(os.path.dirname(video_path))
            for ext in (".align", ".txt", ".lab"):
                alt = os.path.join(RAW_DATA_DIR, speaker, "align", f"{video_name}{ext}")
                if os.path.exists(alt):
                    align_path = alt
                    break

        if align_path is None:
            # per spec: skip files without transcripts (log and continue)
            return f"SKIPPED (Missing Transcript): {video_path}"

        # 2) open video and read frames
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return f"ERROR: cannot open video {video_path}"

        orig_fps = cap.get(cv2.CAP_PROP_FPS)
        if orig_fps is None or math.isnan(orig_fps) or orig_fps <= 0:
            orig_fps = None

        frames = []
        detection_failures = 0
        last_bbox = None

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            # convert to grayscale -> shape (H, W)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            img_h, img_w = gray.shape[:2]

            # face detection + landmarks using dlib loaded in worker
            faces = _face_detector(gray, 1)  # returns rectangles
            bbox = None
            if faces:
                areas = [(r.right()-r.left())*(r.bottom()-r.top()) for r in faces]
                idx = int(np.argmax(areas))
                rect = faces[idx]
                try:
                    landmarks = _landmark_predictor(gray, rect)
                    x1, y1, x2, y2 = mouth_square_bbox_from_landmarks(landmarks, img_w, img_h, margin=BBOX_MARGIN)
                    bbox = (x1, y1, x2, y2)
                    last_bbox = bbox
                except Exception:
                    bbox = None

            if bbox is None and last_bbox is not None:
                # reuse previous bbox (per-spec fallback)
                bbox = last_bbox
                detection_failures += 1
            elif bbox is None:
                detection_failures += 1
                # skip this frame but continue reading
                continue

            x1, y1, x2, y2 = bbox
            mouth_crop = gray[y1:y2, x1:x2]  # shape: (h, w)
            if mouth_crop.size == 0:
                detection_failures += 1
                continue

            # resize to FINAL_SIZE x FINAL_SIZE
            resized = cv2.resize(mouth_crop, (FINAL_SIZE, FINAL_SIZE), interpolation=cv2.INTER_LINEAR)  # (FINAL_SIZE, FINAL_SIZE)
            frames.append(resized)

        cap.release()

        if len(frames) == 0:
            return f"SKIPPED (No mouth crops saved): {video_path}"

        orig_frame_count = len(frames)

        # 3) temporal normalize -> frames_T: list length T; each array (FINAL_SIZE, FINAL_SIZE)
        frames_T = temporal_normalize_frames(frames, T_FRAMES)

        # 4) stack -> arr shape (T, H, W), then normalize to float32 [0,1], then add channel -> (T,1,H,W)
        arr = np.stack(frames_T, axis=0).astype(np.float32)   # (T, H, W)
        arr = arr / 255.0
        arr = arr[:, None, :, :]                              # (T, 1, H, W)  <-- final saved shape

        # 5) ensure output dir exists and save .npy
        save_dir = os.path.dirname(save_path)
        os.makedirs(save_dir, exist_ok=True)
        np.save(save_path, arr)  # saved dtype float32, shape (T,1,H,W)

        # 6) metadata
        if WRITE_METADATA:
            meta = {
                "orig_video_path": os.path.relpath(video_path),
                "orig_frames_count": int(orig_frame_count),
                "orig_fps": float(orig_fps) if orig_fps is not None else None,
                "saved_shape": list(arr.shape),
                "detection_failures": int(detection_failures),
            }
            meta_path = os.path.splitext(save_path)[0] + ".meta.json"
            with open(meta_path, "w", encoding="utf-8") as mf:
                json.dump(meta, mf, indent=2)

        # 7) copy transcript (.align/.txt/.lab) next to npy
        transcript_save_path = os.path.splitext(save_path)[0] + os.path.splitext(align_path)[1]
        try:
            shutil.copy2(align_path, transcript_save_path)
        except Exception:
            pass

        # 8) optional debug visuals (first, mid, last)
        if VISUALIZE_DEBUG and random.random() < min(1.0, float(VISUALIZE_DEBUG) / 200.0):
            debug_dir = os.path.join(save_dir, "debug_vis")
            os.makedirs(debug_dir, exist_ok=True)
            first = (frames_T[0] * 255).astype(np.uint8)
            mid = (frames_T[len(frames_T)//2] * 255).astype(np.uint8)
            last = (frames_T[-1] * 255).astype(np.uint8)
            cv2.imwrite(os.path.join(debug_dir, f"{video_name}_first.png"), first)
            cv2.imwrite(os.path.join(debug_dir, f"{video_name}_mid.png"), mid)
            cv2.imwrite(os.path.join(debug_dir, f"{video_name}_last.png"), last)

        return None

    except Exception as e:
        return f"ERROR: {video_path} -> {repr(e)}"

# -----------------------
# Main
# -----------------------
def main():
    # declare globals that we will assign inside main (prevents UnboundLocalError)
    global RAW_DATA_DIR, PROCESSED_DIR, DLIB_MODEL_PATH, FINAL_SIZE, T_FRAMES, BBOX_MARGIN, VISUALIZE_DEBUG, LOG_FILE_PATH

    parser = argparse.ArgumentParser(description="Preprocess GRID (dlib-based) -> mouth crops .npy (T,1,H,W)")
    parser.add_argument("--in", dest="raw", help="Raw GRID root directory (override default)")
    parser.add_argument("--out", dest="out", help="Processed output dir (override default)")
    parser.add_argument("--dlib", dest="dlib_model", help="Path to dlib shape_predictor_68_face_landmarks.dat (override default)")
    parser.add_argument("--T", dest="T", type=int, help="Temporal length (default 75)")
    parser.add_argument("--final_size", dest="final_size", type=int, help="Final H,W (default 88)")
    parser.add_argument("--bbox_margin", dest="bbox_margin", type=float, help="Square bbox margin scale factor (default 1.3)")
    parser.add_argument("--visualize_debug", dest="visualize_debug", type=int, help="Enable debug visuals (N)")
    parser.add_argument("--log", dest="logfile", default=LOG_FILE_PATH, help="Global log file for errors")
    parser.add_argument("--workers", dest="workers", type=int, default=max(1, cpu_count()-1), help="Number of worker processes")
    args = parser.parse_args()

    # CLI overrides (optional)
    if args.raw:
        RAW_DATA_DIR = os.path.abspath(args.raw)
    else:
        RAW_DATA_DIR = os.path.abspath(RAW_DATA_DIR)

    if args.out:
        PROCESSED_DIR = os.path.abspath(args.out)
    else:
        PROCESSED_DIR = os.path.abspath(PROCESSED_DIR)

    if args.dlib_model:
        DLIB_MODEL_PATH = os.path.abspath(args.dlib_model)
    else:
        DLIB_MODEL_PATH = os.path.abspath(DLIB_MODEL_PATH)

    if args.T:
        T_FRAMES = int(args.T)

    if args.final_size:
        FINAL_SIZE = int(args.final_size)

    if args.bbox_margin:
        BBOX_MARGIN = float(args.bbox_margin)

    if args.visualize_debug is not None:
        VISUALIZE_DEBUG = int(args.visualize_debug)

    LOG_FILE_PATH = args.logfile

    print("=== Preprocessing (dlib) configuration ===")
    print(f"RAW_DATA_DIR : {RAW_DATA_DIR}")
    print(f"PROCESSED_DIR : {PROCESSED_DIR}")
    print(f"DLIB_MODEL_PATH : {DLIB_MODEL_PATH}")
    print(f"T_FRAMES : {T_FRAMES}, FINAL_SIZE : {FINAL_SIZE}, BBOX_MARGIN : {BBOX_MARGIN}")
    print(f"VISUALIZE_DEBUG : {VISUALIZE_DEBUG}")
    print("=========================================")

    # validate dlib model
    if not os.path.exists(DLIB_MODEL_PATH):
        print(f"ERROR: dlib model path not found: {DLIB_MODEL_PATH}")
        print("Download shape_predictor_68_face_landmarks.dat and place it at that path.")
        sys.exit(1)

    # find speaker dirs (s*)
    speaker_dirs = [d for d in glob(os.path.join(RAW_DATA_DIR, "s*")) if os.path.isdir(d)]
    if not speaker_dirs:
        print(f"No speaker directories found under {RAW_DATA_DIR}. Expected structure: {RAW_DATA_DIR}/s1/*.mp4")
        sys.exit(1)
    print(f"Found {len(speaker_dirs)} speaker directories.")

    # build tasks -> each saved at PROCESSED_DIR/<speaker>/<video_name>.npy
    tasks = []
    for spk_dir in sorted(speaker_dirs):
        speaker = os.path.basename(spk_dir)
        out_spk_dir = os.path.join(PROCESSED_DIR, speaker)
        os.makedirs(out_spk_dir, exist_ok=True)
        for ext in SUPPORTED_EXTS:
            for video_path in sorted(glob(os.path.join(spk_dir, f"*{ext}"))):
                video_name = os.path.splitext(os.path.basename(video_path))[0]
                save_path = os.path.join(out_spk_dir, f"{video_name}.npy")
                if os.path.exists(save_path):
                    # already processed
                    continue
                tasks.append((video_path, save_path, speaker, video_name))

    if not tasks:
        print("No new videos to process. Exiting.")
        return

    workers = max(1, cpu_count() - 1)
    print(f"Processing {len(tasks)} videos with {workers} workers...")

    worker_cfg = {"final_size": FINAL_SIZE, "T_frames": T_FRAMES, "bbox_margin": BBOX_MARGIN, "visualize_debug": VISUALIZE_DEBUG}
    with Pool(processes=workers, initializer=init_worker, initargs=(DLIB_MODEL_PATH, worker_cfg)) as pool:
        results = list(tqdm(pool.imap_unordered(process_single_video, tasks), total=len(tasks)))

    # collect errors & write global log
    errors = [r for r in results if r is not None]
    if errors:
        with open(LOG_FILE_PATH, "w", encoding="utf-8") as f:
            for e in errors:
                f.write(e + "\n")
        print(f"Completed with {len(errors)} issues — see {LOG_FILE_PATH}")
    else:
        print("All processed successfully.")

if __name__ == "__main__":
    main()
