"""SAM2 Video Predictor Wrapper

Manages SAM2 Video Predictor sessions for interactive point-based
segmentation with temporal propagation across video frames.
"""

import logging
import os
import sys
from typing import Dict, Optional

import cv2
import numpy as np
import torch

logger = logging.getLogger(__name__)

# Add sam2_repo to Python path
SAM2_REPO = os.path.join(os.path.dirname(__file__), "..", "sam2_repo")
if SAM2_REPO not in sys.path:
    sys.path.insert(0, SAM2_REPO)

# Cached video predictor model
_vp_cache = {"predictor": None}

# Active sessions: {job_id: {"predictor": ..., "inference_state": ..., "points": [...]}}
_sessions: Dict[str, dict] = {}


def get_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def load_video_predictor(device: str):
    """Load SAM2 Video Predictor with caching."""
    if _vp_cache["predictor"] is not None:
        logger.info("Using cached SAM2 Video Predictor")
        return _vp_cache["predictor"]

    from sam2.build_sam import build_sam2_video_predictor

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

    logger.info("Loading SAM2 Video Predictor on device=%s", device)
    predictor = build_sam2_video_predictor(
        config_file=config_file,
        ckpt_path=ckpt_path,
        device=device,
    )

    _vp_cache["predictor"] = predictor
    logger.info("SAM2 Video Predictor loaded successfully")
    return predictor


def init_video_session(job_id: str, frames_dir: str) -> dict:
    """Initialize a SAM2 video predictor session.

    Args:
        job_id: Unique job identifier.
        frames_dir: Directory containing JPEG frames (00000.jpg, 00001.jpg, ...).

    Returns:
        Session info dict.
    """
    device = get_device()
    predictor = load_video_predictor(device)

    logger.info("Initializing video session for job %s (frames: %s)", job_id, frames_dir)
    inference_state = predictor.init_state(
        video_path=frames_dir,
        offload_video_to_cpu=True,
        offload_state_to_cpu=True,
    )

    _sessions[job_id] = {
        "predictor": predictor,
        "inference_state": inference_state,
        "points": [],  # Track added points for undo
        "strokes": [],  # Track strokes (each stroke = list of points)
        "frames_dir": frames_dir,
    }

    num_frames = inference_state["num_frames"]
    video_h = inference_state["video_height"]
    video_w = inference_state["video_width"]

    logger.info(
        "Session initialized: %d frames, %dx%d",
        num_frames, video_w, video_h,
    )
    return {
        "num_frames": num_frames,
        "video_width": video_w,
        "video_height": video_h,
    }


def add_point(
    job_id: str,
    frame_idx: int,
    x: float,
    y: float,
    label: int = 1,
    clear_old: bool = False,
) -> np.ndarray:
    """Add a point prompt and return instant mask preview.

    Args:
        job_id: Job identifier.
        frame_idx: Frame index to add the point to.
        x: X coordinate in original video resolution.
        y: Y coordinate in original video resolution.
        label: 1 for foreground (include), 0 for background (exclude).
        clear_old: Whether to clear previous points on this frame.

    Returns:
        Mask as uint8 numpy array (0=bg, 255=fg).
    """
    session = _sessions.get(job_id)
    if session is None:
        raise RuntimeError(f"No active session for job {job_id}")

    predictor = session["predictor"]
    inference_state = session["inference_state"]

    points = np.array([[x, y]], dtype=np.float32)
    labels = np.array([label], dtype=np.int32)

    _, obj_ids, video_res_masks = predictor.add_new_points_or_box(
        inference_state=inference_state,
        frame_idx=frame_idx,
        obj_id=1,  # Single object tracking
        points=points,
        labels=labels,
        clear_old_points=clear_old,
        normalize_coords=True,
    )

    session["points"].append({
        "frame_idx": frame_idx,
        "x": x,
        "y": y,
        "label": label,
    })

    # Convert logits to binary mask
    mask_logits = video_res_masks[0, 0]  # First object, first channel
    mask_bool = (mask_logits > 0.0).cpu().numpy()
    mask_uint8 = mask_bool.astype(np.uint8) * 255

    logger.info(
        "Added point (%d, %d) label=%d on frame %d for job %s",
        int(x), int(y), label, frame_idx, job_id,
    )
    return mask_uint8


def add_points_batch(
    job_id: str,
    frame_idx: int,
    points_list: list,
    labels_list: list,
    clear_old: bool = False,
) -> np.ndarray:
    """Add multiple points as a batch (brush stroke) and return mask preview.

    Args:
        job_id: Job identifier.
        frame_idx: Frame index.
        points_list: List of [x, y] coordinate pairs.
        labels_list: List of labels (1=fg, 0=bg).
        clear_old: Whether to clear previous points.

    Returns:
        Mask as uint8 numpy array (0=bg, 255=fg).
    """
    session = _sessions.get(job_id)
    if session is None:
        raise RuntimeError(f"No active session for job {job_id}")

    predictor = session["predictor"]
    inference_state = session["inference_state"]

    points = np.array(points_list, dtype=np.float32)
    labels = np.array(labels_list, dtype=np.int32)

    _, obj_ids, video_res_masks = predictor.add_new_points_or_box(
        inference_state=inference_state,
        frame_idx=frame_idx,
        obj_id=1,
        points=points,
        labels=labels,
        clear_old_points=clear_old,
        normalize_coords=True,
    )

    # Record as a stroke
    stroke = {
        "frame_idx": frame_idx,
        "points": points_list,
        "labels": labels_list,
    }
    session["strokes"].append(stroke)

    # Also add to flat points list for backward compat
    for pt, lbl in zip(points_list, labels_list):
        session["points"].append({
            "frame_idx": frame_idx,
            "x": pt[0],
            "y": pt[1],
            "label": lbl,
        })

    mask_logits = video_res_masks[0, 0]
    mask_bool = (mask_logits > 0.0).cpu().numpy()
    mask_uint8 = mask_bool.astype(np.uint8) * 255

    logger.info(
        "Added batch of %d points on frame %d for job %s",
        len(points_list), frame_idx, job_id,
    )
    return mask_uint8


def undo_last_stroke(job_id: str) -> dict:
    """Remove the last stroke and re-apply remaining strokes.

    Returns:
        Info about the removed stroke, or empty dict if no strokes.
    """
    session = _sessions.get(job_id)
    if session is None:
        raise RuntimeError(f"No active session for job {job_id}")

    if not session["strokes"]:
        return {}

    removed = session["strokes"].pop()

    # Reset and re-add remaining strokes
    predictor = session["predictor"]
    inference_state = session["inference_state"]
    predictor.reset_state(inference_state)

    # Rebuild flat points list
    session["points"] = []

    for stroke in session["strokes"]:
        pts = np.array(stroke["points"], dtype=np.float32)
        lbls = np.array(stroke["labels"], dtype=np.int32)
        predictor.add_new_points_or_box(
            inference_state=inference_state,
            frame_idx=stroke["frame_idx"],
            obj_id=1,
            points=pts,
            labels=lbls,
            clear_old_points=False,
            normalize_coords=True,
        )
        for pt, lbl in zip(stroke["points"], stroke["labels"]):
            session["points"].append({
                "frame_idx": stroke["frame_idx"],
                "x": pt[0],
                "y": pt[1],
                "label": lbl,
            })

    logger.info("Undid last stroke (%d points) for job %s", len(removed["points"]), job_id)
    return {"removed_points": len(removed["points"])}


def undo_last_point(job_id: str) -> dict:
    """Remove the last added point.

    Returns:
        Info about the removed point, or empty dict if no points.
    """
    session = _sessions.get(job_id)
    if session is None:
        raise RuntimeError(f"No active session for job {job_id}")

    if not session["points"]:
        return {}

    removed = session["points"].pop()

    # Reset and re-add remaining points
    predictor = session["predictor"]
    inference_state = session["inference_state"]
    predictor.reset_state(inference_state)

    for pt in session["points"]:
        predictor.add_new_points_or_box(
            inference_state=inference_state,
            frame_idx=pt["frame_idx"],
            obj_id=1,
            points=np.array([[pt["x"], pt["y"]]], dtype=np.float32),
            labels=np.array([pt["label"]], dtype=np.int32),
            clear_old_points=False,
            normalize_coords=True,
        )

    return removed


def clear_all_points(job_id: str):
    """Clear all points and reset session state."""
    session = _sessions.get(job_id)
    if session is None:
        raise RuntimeError(f"No active session for job {job_id}")

    predictor = session["predictor"]
    inference_state = session["inference_state"]
    predictor.reset_state(inference_state)
    session["points"] = []
    session["strokes"] = []
    logger.info("Cleared all points for job %s", job_id)


def propagate_masks(
    job_id: str,
    output_dir: str,
    progress_dict: dict,
    start_frame: int = 0,
    end_frame: int = -1,
) -> int:
    """Propagate masks within a frame range (scene-scoped).

    Args:
        job_id: Job identifier.
        output_dir: Directory to save mask PNGs.
        progress_dict: Shared progress tracking dict.
        start_frame: First frame of the range (inclusive).
        end_frame: Last frame of the range (inclusive). -1 = last frame.

    Returns:
        Total number of frames processed within the range.
    """
    session = _sessions.get(job_id)
    if session is None:
        raise RuntimeError(f"No active session for job {job_id}")

    predictor = session["predictor"]
    inference_state = session["inference_state"]
    num_frames = inference_state["num_frames"]

    if end_frame < 0:
        end_frame = num_frames - 1

    # Clamp to valid range
    start_frame = max(0, start_frame)
    end_frame = min(end_frame, num_frames - 1)
    range_size = end_frame - start_frame + 1

    os.makedirs(output_dir, exist_ok=True)

    progress_dict[job_id] = {
        "current": 0,
        "total": range_size,
        "status": "propagating",
    }

    logger.info(
        "Starting mask propagation for job %s (frames %d-%d, %d total)",
        job_id, start_frame, end_frame, range_size,
    )

    saved_frames = set()

    def save_frame(frame_idx, video_res_masks):
        """Save a frame's mask if within range."""
        if frame_idx < start_frame or frame_idx > end_frame:
            return False
        if frame_idx in saved_frames:
            return False

        mask_logits = video_res_masks[0, 0]
        mask_bool = (mask_logits > 0.0).cpu().numpy()
        mask_uint8 = mask_bool.astype(np.uint8) * 255

        mask_path = os.path.join(output_dir, f"mask_{frame_idx:06d}.png")
        cv2.imwrite(mask_path, mask_uint8)
        saved_frames.add(frame_idx)
        progress_dict[job_id]["current"] = len(saved_frames)

        if len(saved_frames) % 20 == 0:
            logger.info("Propagated %d/%d frames", len(saved_frames), range_size)
        return True

    # Forward pass (propagate full video, but only save frames in range)
    # Note: start_frame_idx param causes MPS dtype assertion on Apple Silicon,
    # so we propagate from default start and filter by range.
    logger.info("Forward propagation pass...")
    for frame_idx, obj_ids, video_res_masks in predictor.propagate_in_video(
        inference_state,
    ):
        save_frame(frame_idx, video_res_masks)
        # Early exit if we've covered the range
        if len(saved_frames) >= range_size:
            break

    # Backward pass (from conditioning frames to start)
    if len(saved_frames) < range_size:
        logger.info("Backward propagation pass...")
        for frame_idx, obj_ids, video_res_masks in predictor.propagate_in_video(
            inference_state, reverse=True,
        ):
            save_frame(frame_idx, video_res_masks)
            if len(saved_frames) >= range_size:
                break

    progress_dict[job_id] = {
        "current": range_size,
        "total": range_size,
        "status": "completed",
    }

    logger.info("Propagation completed: %d frames for job %s", len(saved_frames), job_id)
    return len(saved_frames)


def cleanup_session(job_id: str):
    """Clean up session memory."""
    session = _sessions.pop(job_id, None)
    if session is not None:
        logger.info("Cleaned up session for job %s", job_id)


def get_session_info(job_id: str) -> Optional[dict]:
    """Get info about an active session."""
    session = _sessions.get(job_id)
    if session is None:
        return None
    return {
        "num_frames": session["inference_state"]["num_frames"],
        "video_width": session["inference_state"]["video_width"],
        "video_height": session["inference_state"]["video_height"],
        "num_points": len(session["points"]),
        "num_strokes": len(session["strokes"]),
        "points": session["points"],
    }
