"""
Military Object Tracking Visualization
=======================================
Runs BoTSORT tracking on a video using the refined YOLO26m TensorRT engine
and produces a richly annotated output video with:
  - Persistent trail lines per track (last 60 frames, fading)
  - Per-class fixed colors (not per-ID)
  - Bounding boxes with track ID + class label + lifetime counter
  - Live summary overlay (active tracks per class)
  - FPS counter

Usage:
    python track_visualize.py --source <video_path> [--output <output_path>]

Example:
    python track_visualize.py \
        --source /home/vishnu/Internship_Project/test_videos/military_fixed.mp4 \
        --output /home/vishnu/Internship_Project/runs/track/viz_output.mp4
"""
import os
import cv2
import numpy as np
import argparse
import time
from collections import defaultdict, deque
from ultralytics import YOLO
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(ROOT))

from config import *

os.makedirs(RESULTS_DIR, exist_ok=True)

# ── Configuration ─────────────────────────────────────────────────────────────

MODEL_PATH   = TENSORRT_ENGINE
TRACKER_CFG  = BOTSORT_CONFIG
CONF         = 0.20
IOU          = 0.45
IMGSZ        = 640
TRAIL_LEN    = 60       # frames of trail history to draw
TRAIL_THICK  = 2        # trail line thickness
BOX_THICK    = 2        # bounding box thickness
FONT         = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE   = 0.55
FONT_THICK   = 1

# ── Class definitions ──────────────────────────────────────────────────────────

CLASS_NAMES = {
    0: "tank",
    1: "armored_vehicle",
    2: "military_aircraft",
    3: "artillery",
    4: "military_truck",
    5: "weapon_emplacement",
}

# Fixed BGR colors per class — visually distinct, military-themed palette
CLASS_COLORS = {
    0: (0,   60,  255),   # tank            — deep red
    1: (0,   165, 255),   # armored_vehicle — orange
    2: (255, 200,   0),   # military_aircraft — cyan-blue
    3: (0,   255, 200),   # artillery        — green-yellow
    4: (200,   0, 255),   # military_truck   — purple
    5: (255,  50,  50),   # weapon_emplacement — light blue
}

# ── Helpers ───────────────────────────────────────────────────────────────────

def draw_trail(frame, trail, color):
    """Draw a fading trail line for a track."""
    pts = list(trail)
    if len(pts) < 2:
        return
    for i in range(1, len(pts)):
        # Fade: older points are more transparent (darker)
        alpha = i / len(pts)          # 0.0 (oldest) → 1.0 (newest)
        thickness = max(1, int(TRAIL_THICK * alpha))
        faded_color = tuple(int(c * alpha) for c in color)
        cv2.line(frame, pts[i - 1], pts[i], faded_color, thickness)


def draw_box_label(frame, x1, y1, x2, y2, track_id, class_id, lifetime, color):
    """Draw bounding box + label badge above the box."""
    # Bounding box
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, BOX_THICK)

    label = f"ID{track_id} {CLASS_NAMES[class_id]} [{lifetime}f]"
    (tw, th), baseline = cv2.getTextSize(label, FONT, FONT_SCALE, FONT_THICK)

    # Badge background
    badge_y1 = max(0, y1 - th - baseline - 4)
    badge_y2 = y1
    badge_x2 = min(frame.shape[1], x1 + tw + 6)
    cv2.rectangle(frame, (x1, badge_y1), (badge_x2, badge_y2), color, -1)

    # Text (white on colored badge)
    cv2.putText(frame, label,
                (x1 + 3, y1 - baseline - 2),
                FONT, FONT_SCALE, (255, 255, 255), FONT_THICK, cv2.LINE_AA)


def draw_summary_overlay(frame, active_class_counts, fps, frame_idx):
    """Draw semi-transparent summary panel in top-left corner."""
    panel_w = 260
    lines   = ["  ACTIVE TRACKS"] + \
              [f"  {CLASS_NAMES[c]}: {active_class_counts.get(c, 0)}"
               for c in sorted(CLASS_NAMES)] + \
              [f"  FPS: {fps:.1f}",
               f"  Frame: {frame_idx}"]
    line_h  = 22
    panel_h = len(lines) * line_h + 14

    # Semi-transparent dark background
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (10 + panel_w, 10 + panel_h),
                  (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    # Panel border
    cv2.rectangle(frame, (10, 10), (10 + panel_w, 10 + panel_h),
                  (180, 180, 180), 1)

    # Text
    for i, line in enumerate(lines):
        y = 10 + 14 + i * line_h
        is_header = (i == 0)
        color     = (255, 255, 180) if is_header else (220, 220, 220)
        scale     = 0.52 if is_header else 0.48
        cv2.putText(frame, line, (14, y),
                    FONT, scale, color, 1, cv2.LINE_AA)

        # Color dot next to each class line
        if 1 <= i <= len(CLASS_NAMES):
            class_id = i - 1
            dot_x    = 10 + panel_w - 18
            dot_y    = y - 5
            cv2.circle(frame, (dot_x, dot_y), 6,
                       CLASS_COLORS[class_id], -1)


# ── Main ──────────────────────────────────────────────────────────────────────

def main(source, output):
    print(f"\n{'='*60}")
    print("  Military Object Tracking Visualizer")
    print(f"{'='*60}")
    print(f"  Model   : {MODEL_PATH}")
    print(f"  Tracker : {TRACKER_CFG}")
    print(f"  Source  : {source}")
    print(f"  Output  : {output}")
    print(f"{'='*60}\n")

    # Load model
    model = YOLO(str(MODEL_PATH))
    print("Model loaded.\n")

    # Open source video to get properties
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {source}")

    src_w   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    total   = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    print(f"Source: {src_w}x{src_h} @ {src_fps:.2f}fps | {total} frames\n")

    # Video writer
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output, fourcc, src_fps, (src_w, src_h))
    if not writer.isOpened():
        raise RuntimeError(f"Cannot open video writer: {output}")

    # Track state
    # trails[track_id] = deque of (cx, cy) center points
    trails   = defaultdict(lambda: deque(maxlen=TRAIL_LEN))
    # lifetime[track_id] = frame count this ID has been seen
    lifetime = defaultdict(int)

    frame_idx  = 0
    fps_smooth = 0.0
    t_start    = time.time()

    # Run tracking — stream=True processes frame by frame
    results = model.track(
        source      = source,
        tracker = str(TRACKER_CFG),
        conf        = CONF,
        iou         = IOU,
        imgsz       = IMGSZ,
        device      = 0,
        stream      = True,
        persist     = True,   # keeps track state across frames
        verbose     = False,
    )

    print("Processing frames...\n")

    for result in results:
        frame_idx += 1
        frame = result.orig_img.copy()

        # FPS (exponential moving average)
        elapsed    = time.time() - t_start
        raw_fps    = frame_idx / elapsed if elapsed > 0 else 0
        fps_smooth = 0.9 * fps_smooth + 0.1 * raw_fps if frame_idx > 1 else raw_fps

        active_class_counts = defaultdict(int)

        # Process detections
        if result.boxes is not None and len(result.boxes) > 0:
            boxes = result.boxes

            # Extract fields — guard against missing track IDs
            if boxes.id is not None:
                track_ids  = boxes.id.int().cpu().tolist()
                class_ids  = boxes.cls.int().cpu().tolist()
                xyxy       = boxes.xyxy.int().cpu().tolist()

                for tid, cid, (x1, y1, x2, y2) in zip(track_ids, class_ids, xyxy):
                    if cid not in CLASS_NAMES:
                        continue

                    color = CLASS_COLORS[cid]

                    # Update trail with box center
                    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                    trails[tid].append((cx, cy))

                    # Update lifetime
                    lifetime[tid] += 1

                    # Update active class count
                    active_class_counts[cid] += 1

                    # Draw trail first (behind box)
                    draw_trail(frame, trails[tid], color)

                    # Draw box + label
                    draw_box_label(frame, x1, y1, x2, y2,
                                   tid, cid, lifetime[tid], color)

        # Summary overlay (drawn last, on top)
        draw_summary_overlay(frame, active_class_counts, fps_smooth, frame_idx)

        # Write frame
        writer.write(frame)

        # Progress every 300 frames
        if frame_idx % 300 == 0 or frame_idx == total:
            pct = frame_idx / total * 100 if total > 0 else 0
            print(f"  [{frame_idx:>5}/{total}] {pct:.1f}% | FPS: {fps_smooth:.1f}")

    writer.release()

    elapsed_total = time.time() - t_start
    print(f"\n{'='*60}")
    print(f"  Done! {frame_idx} frames in {elapsed_total:.1f}s "
          f"({frame_idx/elapsed_total:.1f} FPS avg)")
    print(f"  Output saved to: {output}")
    print(f"{'='*60}\n")


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Military tracking visualizer")
    parser.add_argument(
        "--source", required=True,
        help="Path to input video"
    )
    parser.add_argument(
        "--output",
        default=str(RESULTS_DIR / "viz_output.mp4"),
        help="Path to save annotated output video"
    )
    args = parser.parse_args()
    main(args.source, args.output)
