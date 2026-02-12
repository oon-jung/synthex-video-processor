"""Scene Detection and JPEG Frame Extraction

Detects scene changes using hybrid frame-diff + histogram comparison.
Extracts all frames as JPEG files for SAM2 Video Predictor consumption.
"""

import logging
import os
from typing import Dict, List

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def extract_frames_to_jpeg(
    video_path: str,
    output_dir: str,
    job_id: str,
    progress_dict: dict,
) -> dict:
    """Extract all video frames as JPEG files.

    SAM2 Video Predictor requires a directory of JPEG files with filenames
    that parse as integers: 00000.jpg, 00001.jpg, etc.

    Returns:
        Dict with fps, width, height, total_frames.
    """
    os.makedirs(output_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    progress_dict[job_id] = {
        "current": 0,
        "total": total,
        "status": "extracting_frames",
    }

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        out_path = os.path.join(output_dir, f"{frame_idx:05d}.jpg")
        cv2.imwrite(out_path, frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        frame_idx += 1
        if frame_idx % 50 == 0:
            progress_dict[job_id]["current"] = frame_idx
            logger.info("Extracted %d/%d frames", frame_idx, total)

    cap.release()
    progress_dict[job_id]["current"] = frame_idx

    logger.info(
        "Extracted %d JPEG frames (%.1f fps, %dx%d) from %s",
        frame_idx, fps, width, height, video_path,
    )

    return {
        "fps": fps,
        "width": width,
        "height": height,
        "total_frames": frame_idx,
    }


def detect_scenes(
    video_path: str,
    threshold: float = 35.0,
    min_scene_length: int = 15,
) -> List[Dict]:
    """Detect scene changes using hybrid frame-diff + histogram comparison.

    Args:
        video_path: Path to the video file.
        threshold: Combined score threshold for scene change detection.
        min_scene_length: Minimum frames between scene changes.

    Returns:
        List of scene dicts with keys: start, end, representative.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total == 0:
        cap.release()
        return []

    ret, prev_frame = cap.read()
    if not ret:
        cap.release()
        return []

    prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
    prev_hist = cv2.calcHist([prev_frame], [0, 1, 2], None, [8, 8, 8], [0, 256] * 3)
    cv2.normalize(prev_hist, prev_hist)

    scene_cuts = [0]  # First frame is always a scene start
    frame_idx = 1

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Frame difference score
        diff = cv2.absdiff(prev_gray, gray)
        diff_score = np.mean(diff)

        # Histogram comparison score
        hist = cv2.calcHist([frame], [0, 1, 2], None, [8, 8, 8], [0, 256] * 3)
        cv2.normalize(hist, hist)
        hist_score = (1.0 - cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CORREL)) * 100

        # Combined score
        combined = diff_score * 0.6 + hist_score * 0.4

        if combined > threshold:
            # Enforce minimum scene length
            if frame_idx - scene_cuts[-1] >= min_scene_length:
                scene_cuts.append(frame_idx)

        prev_gray = gray
        prev_hist = hist
        frame_idx += 1

    cap.release()

    # Build scene list with representative frames (middle of each scene)
    scenes = []
    for i, start in enumerate(scene_cuts):
        end = scene_cuts[i + 1] - 1 if i + 1 < len(scene_cuts) else total - 1
        representative = (start + end) // 2
        scenes.append({
            "index": i,
            "start": start,
            "end": end,
            "representative": representative,
        })

    logger.info("Detected %d scenes in %d frames", len(scenes), total)
    return scenes
