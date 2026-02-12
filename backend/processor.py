"""SAM2 Video Processing Logic

Extracts frames from a video, runs SAM2 segmentation with box prompts,
and saves per-frame grayscale masks as PNG files.

Uses OpenCV HOG person detector for bounding boxes, then SAM2 for precise masks.
"""

import os
import sys
import logging
import cv2
import numpy as np
import torch
from PIL import Image

logger = logging.getLogger(__name__)

# Add sam2_repo to Python path
SAM2_REPO = os.path.join(os.path.dirname(__file__), "..", "sam2_repo")
if SAM2_REPO not in sys.path:
    sys.path.insert(0, SAM2_REPO)

# Global progress tracking: {job_id: {"current": int, "total": int, "status": str}}
job_progress = {}  # type: dict

# Cache model globally so it's loaded only once
_model_cache = {"predictor": None}

# HOG person detector (built into OpenCV, no extra downloads)
_hog = cv2.HOGDescriptor()
_hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())


def get_device() -> str:
    """Select the best available device."""
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def extract_frames(video_path: str) -> tuple[list[np.ndarray], float]:
    """Extract all frames from a video file.

    Returns:
        Tuple of (list of BGR frames, fps).
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)

    cap.release()
    logger.info("Extracted %d frames at %.1f fps from %s", len(frames), fps, video_path)
    return frames, fps


def detect_person_boxes(frame_bgr: np.ndarray) -> list[np.ndarray]:
    """Detect person bounding boxes using OpenCV HOG detector.

    Returns:
        List of [x1, y1, x2, y2] arrays in pixel coords.
    """
    h, w = frame_bgr.shape[:2]

    # Resize for faster detection if frame is large
    scale = 1.0
    if max(h, w) > 800:
        scale = 800.0 / max(h, w)
        small = cv2.resize(frame_bgr, None, fx=scale, fy=scale)
    else:
        small = frame_bgr

    rects, weights = _hog.detectMultiScale(
        small, winStride=(8, 8), padding=(4, 4), scale=1.05
    )

    boxes = []
    for (x, y, bw, bh) in rects:
        # Scale back to original resolution
        x1 = int(x / scale)
        y1 = int(y / scale)
        x2 = int((x + bw) / scale)
        y2 = int((y + bh) / scale)
        # Clamp to frame bounds
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(w, x2)
        y2 = min(h, y2)
        boxes.append(np.array([x1, y1, x2, y2]))

    return boxes


def load_sam2_predictor(device: str):
    """Load SAM2 image predictor with caching."""
    if _model_cache["predictor"] is not None:
        logger.info("Using cached SAM2 predictor")
        return _model_cache["predictor"]

    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    # Use the locally cached checkpoint
    ckpt_path = os.path.expanduser(
        "~/.cache/huggingface/hub/models--facebook--sam2-hiera-large/"
        "snapshots/e6a8e8809b8f1bfa2238b6d080f3d05cc76bd251/sam2_hiera_large.pt"
    )
    config_file = "configs/sam2/sam2_hiera_l.yaml"

    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(
            f"SAM2 checkpoint not found at {ckpt_path}. "
            "Run: huggingface-cli download facebook/sam2-hiera-large"
        )

    logger.info("Loading SAM2 model on device=%s", device)
    model = build_sam2(config_file=config_file, ckpt_path=ckpt_path, device=device)
    predictor = SAM2ImagePredictor(model)

    _model_cache["predictor"] = predictor
    logger.info("SAM2 model loaded successfully")
    return predictor


def segment_frame(predictor, frame_bgr: np.ndarray, prev_mask: np.ndarray = None) -> np.ndarray:
    """Segment person(s) in a single frame using SAM2.

    Strategy: Use center point prompts + corner background points.
    For subjects typically centered in frame (music videos, portraits).
    If a previous mask is available, also use its centroid as a prompt.

    Returns:
        Grayscale mask (0 or 255), same size as input frame.
    """
    h, w = frame_bgr.shape[:2]
    rgb_frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

    # Set image for SAM2
    predictor.set_image(rgb_frame)

    # Build point prompts: foreground center + background corners
    fg_points = []
    fg_labels = []

    # Center point (most likely subject location)
    fg_points.append([w // 2, h // 2])
    fg_labels.append(1)

    # Additional foreground points in center region
    fg_points.append([w // 2, h // 3])       # upper center
    fg_points.append([w // 2, 2 * h // 3])   # lower center

    # If we have a previous mask, use its centroid as additional prompt
    if prev_mask is not None and prev_mask.max() > 0:
        ys, xs = np.where(prev_mask > 127)
        if len(xs) > 0:
            cx, cy = int(xs.mean()), int(ys.mean())
            fg_points.append([cx, cy])
            fg_labels.append(1)

    # Background points at corners
    margin = 20
    bg_points = [
        [margin, margin],                # top-left
        [w - margin, margin],            # top-right
        [margin, h - margin],            # bottom-left
        [w - margin, h - margin],        # bottom-right
    ]

    point_coords = np.array(fg_points + bg_points, dtype=np.float32)
    point_labels = np.array(
        fg_labels + [1] * (len(fg_points) - len(fg_labels))  # remaining fg
        + [0] * len(bg_points),                                # bg labels
        dtype=np.int32,
    )

    masks, scores, _ = predictor.predict(
        point_coords=point_coords,
        point_labels=point_labels,
        multimask_output=True,
    )

    # Pick the mask with highest score
    best_idx = np.argmax(scores)
    best_mask = masks[best_idx]

    if best_mask.shape != (h, w):
        best_mask = cv2.resize(best_mask.astype(np.float32), (w, h)) > 0.5

    mask_uint8 = best_mask.astype(np.uint8) * 255
    return mask_uint8


def process_video(video_path: str, text_prompt: str, job_id: str, output_dir: str) -> dict:
    """Run SAM2 segmentation on every frame of a video.

    Args:
        video_path: Path to the input video file.
        text_prompt: Text prompt (used for logging; SAM2 uses box prompts).
        job_id: Unique job identifier for progress tracking.
        output_dir: Directory to save mask PNGs.

    Returns:
        Dict with job metadata (total_frames, fps, mask_dir).
    """
    os.makedirs(output_dir, exist_ok=True)
    device = get_device()
    logger.info("Using device: %s", device)

    # Update progress
    job_progress[job_id] = {"current": 0, "total": 0, "status": "extracting_frames"}

    # Step 1: Extract frames
    frames, fps = extract_frames(video_path)
    total = len(frames)
    if total == 0:
        job_progress[job_id] = {"current": 0, "total": 0, "status": "error", "error": "No frames extracted"}
        raise RuntimeError("No frames extracted from video")

    job_progress[job_id] = {"current": 0, "total": total, "status": "loading_model"}

    # Step 2: Load SAM2 model
    try:
        predictor = load_sam2_predictor(device)
    except Exception as e:
        logger.error("Failed to load SAM2 model: %s", e)
        job_progress[job_id] = {
            "current": 0, "total": total, "status": "error",
            "error": f"Model load failed: {e}"
        }
        raise

    job_progress[job_id]["status"] = "processing"
    logger.info("Processing %d frames with prompt='%s'", total, text_prompt)

    # Step 3: Process each frame with temporal consistency
    prev_mask = None
    for i, frame in enumerate(frames):
        try:
            mask_uint8 = segment_frame(predictor, frame, prev_mask=prev_mask)
            prev_mask = mask_uint8  # pass to next frame for consistency

            # Save mask as PNG
            mask_path = os.path.join(output_dir, f"mask_{i:06d}.png")
            cv2.imwrite(mask_path, mask_uint8)

        except Exception as e:
            logger.error("Error processing frame %d: %s", i, e)
            # Save empty mask on error
            h, w = frame.shape[:2]
            empty_mask = np.zeros((h, w), dtype=np.uint8)
            mask_path = os.path.join(output_dir, f"mask_{i:06d}.png")
            cv2.imwrite(mask_path, empty_mask)

        job_progress[job_id]["current"] = i + 1

        if (i + 1) % 10 == 0 or i == 0:
            logger.info("Processed %d/%d frames", i + 1, total)

    # Save metadata
    meta = {
        "total_frames": total,
        "fps": fps,
        "width": frames[0].shape[1] if frames else 0,
        "height": frames[0].shape[0] if frames else 0,
    }

    job_progress[job_id] = {"current": total, "total": total, "status": "completed"}
    logger.info("Job %s completed: %d frames processed", job_id, total)

    return meta
