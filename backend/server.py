"""Vortex Video Processor - FastAPI Backend

Handles video upload, SAM2 segmentation processing, and mask serving.
Supports both legacy per-frame processing and interactive scene-based workflow.
"""

import logging
import os
import uuid
import zipfile
from io import BytesIO
from pathlib import Path

from fastapi import BackgroundTasks, FastAPI, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import BaseModel

from processor import job_progress, process_video
from scene_detector import detect_scenes, extract_frames_to_jpeg
from video_predictor import (
    add_point,
    add_points_batch,
    cleanup_session,
    clear_all_points,
    get_session_info,
    init_video_session,
    propagate_masks,
    undo_last_point,
    undo_last_stroke,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI(title="Vortex SAM2 Backend", version="2.0.0")

# CORS: allow frontend access from any origin (dev mode)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = Path(__file__).parent
UPLOAD_DIR = BASE_DIR / "uploads"
OUTPUT_DIR = BASE_DIR / "outputs"
FRAMES_DIR = BASE_DIR / "frames"
UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)
FRAMES_DIR.mkdir(exist_ok=True)

# In-memory job metadata store
job_meta = {}  # type: dict


@app.get("/")
async def root():
    return {"service": "Vortex SAM2 Backend", "version": "2.0.0", "status": "running"}


# ===== ORIGINAL ENDPOINTS (unchanged) =====


@app.post("/api/upload")
async def upload_video(file: UploadFile):
    """Upload a video file and return a job_id."""
    if not file.content_type or not file.content_type.startswith("video/"):
        raise HTTPException(status_code=400, detail="Only video files are accepted")

    job_id = uuid.uuid4().hex[:12]
    job_dir = UPLOAD_DIR / job_id
    job_dir.mkdir(exist_ok=True)

    ext = Path(file.filename or "video.mp4").suffix or ".mp4"
    video_path = job_dir / f"input{ext}"

    with open(video_path, "wb") as f:
        content = await file.read()
        f.write(content)

    file_size_mb = len(content) / (1024 * 1024)
    logger.info("Uploaded %s (%.1f MB) as job %s", file.filename, file_size_mb, job_id)

    job_meta[job_id] = {
        "video_path": str(video_path),
        "filename": file.filename,
        "size_mb": round(file_size_mb, 2),
    }

    return {"job_id": job_id, "filename": file.filename, "size_mb": round(file_size_mb, 2)}


@app.post("/api/process/{job_id}")
async def start_processing(job_id: str, background_tasks: BackgroundTasks):
    """Start SAM2 processing for a previously uploaded video (legacy per-frame mode)."""
    if job_id not in job_meta:
        raise HTTPException(status_code=404, detail="Job not found. Upload a video first.")

    video_path = job_meta[job_id]["video_path"]
    if not os.path.exists(video_path):
        raise HTTPException(status_code=404, detail="Video file not found on disk")

    output_dir = str(OUTPUT_DIR / job_id)
    text_prompt = "person"

    # Initialize progress
    job_progress[job_id] = {"current": 0, "total": 0, "status": "queued"}

    def run_processing():
        try:
            meta = process_video(video_path, text_prompt, job_id, output_dir)
            job_meta[job_id].update(meta)
        except Exception as e:
            logger.error("Processing failed for job %s: %s", job_id, e)
            job_progress[job_id] = {
                "current": 0,
                "total": job_progress.get(job_id, {}).get("total", 0),
                "status": "error",
                "error": str(e),
            }

    background_tasks.add_task(run_processing)
    return {"job_id": job_id, "status": "processing_started"}


@app.get("/api/status/{job_id}")
async def get_status(job_id: str):
    """Get processing progress for a job."""
    if job_id not in job_progress and job_id not in job_meta:
        raise HTTPException(status_code=404, detail="Job not found")

    progress = job_progress.get(job_id, {"current": 0, "total": 0, "status": "unknown"})
    meta = job_meta.get(job_id, {})

    return {
        "job_id": job_id,
        "status": progress.get("status", "unknown"),
        "current_frame": progress.get("current", 0),
        "total_frames": progress.get("total", 0),
        "progress_pct": round(progress["current"] / progress["total"] * 100, 1) if progress.get("total", 0) > 0 else 0,
        "fps": meta.get("fps"),
        "width": meta.get("width"),
        "height": meta.get("height"),
        "error": progress.get("error"),
    }


@app.get("/api/masks/{job_id}/{frame}")
async def get_mask(job_id: str, frame: int):
    """Get a specific frame's mask as a PNG image."""
    mask_path = OUTPUT_DIR / job_id / f"mask_{frame:06d}.png"
    if not mask_path.exists():
        raise HTTPException(status_code=404, detail=f"Mask not found for frame {frame}")
    return FileResponse(str(mask_path), media_type="image/png")


@app.get("/api/masks/{job_id}/all")
async def get_all_masks(job_id: str):
    """Download all masks as a ZIP file."""
    mask_dir = OUTPUT_DIR / job_id
    if not mask_dir.exists():
        raise HTTPException(status_code=404, detail="No masks found for this job")

    mask_files = sorted(mask_dir.glob("mask_*.png"))
    if not mask_files:
        raise HTTPException(status_code=404, detail="No mask files found")

    buf = BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for mf in mask_files:
            zf.write(mf, mf.name)
    buf.seek(0)

    return StreamingResponse(
        buf,
        media_type="application/zip",
        headers={"Content-Disposition": f"attachment; filename=masks_{job_id}.zip"},
    )


@app.get("/api/meta/{job_id}")
async def get_meta(job_id: str):
    """Get video metadata for a job (fps, dimensions, total frames)."""
    if job_id not in job_meta:
        raise HTTPException(status_code=404, detail="Job not found")

    meta = job_meta[job_id]
    progress = job_progress.get(job_id, {})

    return {
        "job_id": job_id,
        "filename": meta.get("filename"),
        "fps": meta.get("fps"),
        "width": meta.get("width"),
        "height": meta.get("height"),
        "total_frames": meta.get("total_frames") or progress.get("total", 0),
    }


# ===== NEW INTERACTIVE SCENE-BASED ENDPOINTS =====


@app.post("/api/analyze/{job_id}")
async def analyze_video(job_id: str, background_tasks: BackgroundTasks):
    """Extract JPEG frames, detect scenes, and initialize SAM2 Video Predictor session."""
    if job_id not in job_meta:
        raise HTTPException(status_code=404, detail="Job not found. Upload a video first.")

    video_path = job_meta[job_id]["video_path"]
    if not os.path.exists(video_path):
        raise HTTPException(status_code=404, detail="Video file not found on disk")

    frames_dir = str(FRAMES_DIR / job_id)
    job_progress[job_id] = {"current": 0, "total": 0, "status": "analyzing"}

    def run_analysis():
        try:
            # Step 1: Extract JPEG frames
            logger.info("Analyzing job %s: extracting frames", job_id)
            meta = extract_frames_to_jpeg(video_path, frames_dir, job_id, job_progress)
            job_meta[job_id].update(meta)

            # Step 2: Detect scenes
            job_progress[job_id]["status"] = "detecting_scenes"
            scenes = detect_scenes(video_path)
            job_meta[job_id]["scenes"] = scenes

            # Step 3: Initialize SAM2 Video Predictor session
            job_progress[job_id]["status"] = "initializing_sam2"
            session_info = init_video_session(job_id, frames_dir)
            job_meta[job_id].update(session_info)

            job_progress[job_id] = {
                "current": meta["total_frames"],
                "total": meta["total_frames"],
                "status": "analyzed",
            }
            logger.info("Analysis complete for job %s: %d scenes", job_id, len(scenes))

        except Exception as e:
            logger.error("Analysis failed for job %s: %s", job_id, e, exc_info=True)
            job_progress[job_id] = {
                "current": 0,
                "total": job_progress.get(job_id, {}).get("total", 0),
                "status": "error",
                "error": str(e),
            }

    background_tasks.add_task(run_analysis)
    return {"job_id": job_id, "status": "analysis_started"}


@app.get("/api/scenes/{job_id}")
async def get_scenes(job_id: str):
    """Get detected scene list for a job."""
    if job_id not in job_meta:
        raise HTTPException(status_code=404, detail="Job not found")

    scenes = job_meta[job_id].get("scenes")
    if scenes is None:
        raise HTTPException(status_code=400, detail="Scenes not yet detected. Run /api/analyze first.")

    return {
        "job_id": job_id,
        "total_scenes": len(scenes),
        "scenes": scenes,
        "fps": job_meta[job_id].get("fps"),
        "total_frames": job_meta[job_id].get("total_frames"),
    }


@app.get("/api/frame/{job_id}/{frame_idx}")
async def get_frame(job_id: str, frame_idx: int):
    """Serve an individual JPEG frame."""
    frame_path = FRAMES_DIR / job_id / f"{frame_idx:05d}.jpg"
    if not frame_path.exists():
        raise HTTPException(status_code=404, detail=f"Frame {frame_idx} not found")
    return FileResponse(str(frame_path), media_type="image/jpeg")


class AddPointRequest(BaseModel):
    frame_idx: int
    x: float
    y: float
    label: int = 1
    clear_old: bool = False


@app.post("/api/add-point/{job_id}")
async def add_point_endpoint(job_id: str, req: AddPointRequest):
    """Add a click point to a frame and return instant mask preview as PNG."""
    if job_id not in job_meta:
        raise HTTPException(status_code=404, detail="Job not found")

    session_info = get_session_info(job_id)
    if session_info is None:
        raise HTTPException(status_code=400, detail="No active session. Run /api/analyze first.")

    try:
        import cv2
        mask_uint8 = add_point(
            job_id=job_id,
            frame_idx=req.frame_idx,
            x=req.x,
            y=req.y,
            label=req.label,
            clear_old=req.clear_old,
        )

        # Encode mask as PNG and return
        _, png_data = cv2.imencode(".png", mask_uint8)
        return Response(
            content=png_data.tobytes(),
            media_type="image/png",
        )

    except Exception as e:
        logger.error("add_point failed for job %s: %s", job_id, e, exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


class AddPointsBatchRequest(BaseModel):
    frame_idx: int
    points: list  # [[x,y], [x,y], ...]
    labels: list  # [1, 1, 1, ...]
    clear_old: bool = False


@app.post("/api/add-points/{job_id}")
async def add_points_batch_endpoint(job_id: str, req: AddPointsBatchRequest):
    """Add multiple points (brush stroke) to a frame and return mask preview as PNG."""
    if job_id not in job_meta:
        raise HTTPException(status_code=404, detail="Job not found")

    session_info = get_session_info(job_id)
    if session_info is None:
        raise HTTPException(status_code=400, detail="No active session. Run /api/analyze first.")

    if not req.points or len(req.points) != len(req.labels):
        raise HTTPException(status_code=400, detail="points and labels must be non-empty and same length")

    try:
        import cv2
        mask_uint8 = add_points_batch(
            job_id=job_id,
            frame_idx=req.frame_idx,
            points_list=req.points,
            labels_list=req.labels,
            clear_old=req.clear_old,
        )

        _, png_data = cv2.imencode(".png", mask_uint8)
        return Response(
            content=png_data.tobytes(),
            media_type="image/png",
        )

    except Exception as e:
        logger.error("add_points_batch failed for job %s: %s", job_id, e, exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


class PropagateRequest(BaseModel):
    start_frame: int = 0
    end_frame: int = -1  # -1 = last frame


@app.post("/api/propagate/{job_id}")
async def propagate_endpoint(job_id: str, background_tasks: BackgroundTasks, req: PropagateRequest = PropagateRequest()):
    """Start mask propagation within a frame range using SAM2 Video Predictor."""
    if job_id not in job_meta:
        raise HTTPException(status_code=404, detail="Job not found")

    session_info = get_session_info(job_id)
    if session_info is None:
        raise HTTPException(status_code=400, detail="No active session. Run /api/analyze first.")

    if session_info["num_points"] == 0:
        raise HTTPException(status_code=400, detail="No points added. Add at least one point first.")

    output_dir = str(OUTPUT_DIR / job_id)
    start_frame = req.start_frame
    end_frame = req.end_frame
    job_progress[job_id] = {"current": 0, "total": 0, "status": "propagation_queued"}

    def run_propagation():
        try:
            frame_count = propagate_masks(
                job_id, output_dir, job_progress,
                start_frame=start_frame, end_frame=end_frame,
            )
            # Don't overwrite total_frames from analyze — it's the full video
            logger.info("Propagation done for job %s: %d frames (range %d-%d)",
                        job_id, frame_count, start_frame, end_frame)
        except Exception as e:
            logger.error("Propagation failed for job %s: %s", job_id, e, exc_info=True)
            job_progress[job_id] = {
                "current": 0,
                "total": job_progress.get(job_id, {}).get("total", 0),
                "status": "error",
                "error": str(e),
            }

    background_tasks.add_task(run_propagation)
    return {"job_id": job_id, "status": "propagation_started", "start_frame": start_frame, "end_frame": end_frame}


@app.post("/api/undo-stroke/{job_id}")
async def undo_stroke_endpoint(job_id: str):
    """Undo the last brush stroke."""
    session_info = get_session_info(job_id)
    if session_info is None:
        raise HTTPException(status_code=400, detail="No active session.")

    result = undo_last_stroke(job_id)
    info = get_session_info(job_id)

    # If strokes remain, regenerate mask preview from last stroke's frame
    mask_png = None
    if info["num_strokes"] > 0:
        try:
            import cv2
            # Re-add a dummy point to get current mask state — actually,
            # after undo_last_stroke re-applies all remaining strokes,
            # the predictor already has the correct state. We need to
            # get the current mask by running a forward pass on the frame.
            # For simplicity, return JSON only and let frontend clear mask.
            pass
        except Exception:
            pass

    return {
        "removed": result,
        "remaining_points": info["num_points"],
        "remaining_strokes": info["num_strokes"],
    }


@app.post("/api/undo-point/{job_id}")
async def undo_point_endpoint(job_id: str):
    """Undo the last added point (legacy, kept for backward compat)."""
    session_info = get_session_info(job_id)
    if session_info is None:
        raise HTTPException(status_code=400, detail="No active session.")

    removed = undo_last_point(job_id)
    return {"removed": removed, "remaining_points": get_session_info(job_id)["num_points"]}


@app.post("/api/clear-points/{job_id}")
async def clear_points_endpoint(job_id: str):
    """Clear all points and reset session."""
    session_info = get_session_info(job_id)
    if session_info is None:
        raise HTTPException(status_code=400, detail="No active session.")

    clear_all_points(job_id)
    return {"status": "cleared"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=True)
