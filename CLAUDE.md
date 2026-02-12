# Vortex Video Processor

## Project Overview
Video segmentation and effects processor. Uses SAM2 (Segment Anything Model 2) for high-quality person segmentation, with a Python FastAPI backend and HTML/JS frontend.

## Architecture
```
Frontend (vortex-video-processor_9.html)
  ↕ HTTP API
Backend (backend/server.py + scene_detector.py + video_predictor.py + processor.py)
  ↕
SAM2 Video Predictor (sam2_repo/, MPS-accelerated on Apple Silicon)
```

### Interactive SAM2 Video Predictor Workflow
```
1. Upload → Frame Extraction (JPEG) + Scene Detection
2. Scene thumbnails displayed → User clicks person on representative frame
3. SAM2 add_new_points_or_box → Instant mask preview
4. Confirm → SAM2 propagate_in_video → Full video mask propagation
5. Existing generative art effects applied on playback
```

## Key Files
- `backend/server.py` — FastAPI server (upload, analyze, scenes, frame, add-point, propagate, mask serving)
- `backend/scene_detector.py` — Scene change detection + JPEG frame extraction
- `backend/video_predictor.py` — SAM2 Video Predictor wrapper (session management, point prompts, propagation)
- `backend/processor.py` — Legacy SAM2 Image Predictor (per-frame, auto center-point)
- `vortex-video-processor_9.html` — Frontend: scene selection UI + interactive point clicking + generative art
- `sam2_repo/` — Patched SAM2 repo (CUDA → MPS/CPU auto-detection)
- `SAM3_CPU/` — Patched SAM3 fork (not actively used; SAM3 requires gated HuggingFace auth)
- `setup.sh` — Environment setup script

## API Endpoints

### Original (Legacy)
- `POST /api/upload` — Upload video, returns job_id
- `POST /api/process/{job_id}` — Start SAM2 Image Predictor segmentation (background task)
- `GET /api/status/{job_id}` — Poll processing progress
- `GET /api/masks/{job_id}/{frame}` — Get single frame mask PNG
- `GET /api/masks/{job_id}/all` — Download all masks as ZIP
- `GET /api/meta/{job_id}` — Video metadata (fps, dimensions, frame count)

### Interactive Scene-Based (New)
- `POST /api/analyze/{job_id}` — Extract JPEG frames + detect scenes + init SAM2 Video Predictor session
- `GET /api/scenes/{job_id}` — Get scene list (representative frames, start/end)
- `GET /api/frame/{job_id}/{frame_idx}` — Serve individual JPEG frame
- `POST /api/add-point/{job_id}` — Add click point → return instant mask preview PNG
- `POST /api/propagate/{job_id}` — Propagate masks to all frames via SAM2 Video Predictor

## Current Implementation Goals

### Goal: Interactive Scene-Based SAM2 Mask Selection
Replace auto center-point segmentation with user-driven interactive workflow using SAM2 Video Predictor's temporal propagation.

### Implementation Agents
- **scene_detector** — Hybrid frame-diff + histogram scene detection, JPEG extraction (`{frame:05d}.jpg`)
- **video_predictor** — SAM2 Video Predictor lifecycle: `build_sam2_video_predictor()` → `init_state()` → `add_new_points_or_box()` → `propagate_in_video()`
- **server (API layer)** — 5 new FastAPI endpoints coordinating scene_detector + video_predictor
- **frontend (UI)** — Scene thumbnail grid, canvas point clicking, mask overlay preview, propagation polling

### Critical Technical Details
- JPEG filenames: `00000.jpg` format (SAM2 `misc.py:260` → `int(os.path.splitext(p)[0])`)
- Coordinates: canvas click → original video resolution (normalize_coords=True in SAM2)
- Memory: `offload_video_to_cpu=True`, `offload_state_to_cpu=True` for Apple Silicon
- Mask output: `mask_{frame:06d}.png` (0=bg, 255=fg) — same as legacy format

## Running
```bash
# Start backend
cd backend && python3 -m uvicorn server:app --host 0.0.0.0 --port 8000

# Open frontend
open vortex-video-processor_9.html
```

## Tech Stack
- **Backend**: Python 3, FastAPI, PyTorch (MPS), OpenCV
- **Model**: SAM2 (facebook/sam2-hiera-large), checkpoint in ~/.cache/huggingface/
- **Frontend**: Vanilla HTML/CSS/JS, MediaPipe Tasks Vision, Canvas API
- **Segmentation Strategy**: Center point prompts + corner background points → SAM2 → per-frame PNG masks

## SAM2 Patches (macOS Compatibility)
The following files were patched to replace CUDA hardcodes with MPS/CPU auto-detection:
- `sam2_repo/sam2/build_sam.py` — `_get_default_device()` helper, default device=None
- `sam2_repo/sam2/modeling/sam/transformer.py` — freqs_cis device
- `sam2_repo/sam2/utils/misc.py` — `_default_compute_device()` helper, compute_device=None defaults

## SAM3_CPU Patches (for reference, not actively used)
- `SAM3_CPU/sam3/model/edt.py` — Triton → OpenCV cv2.distanceTransform
- `SAM3_CPU/sam3/model/position_encoding.py` — CUDA fallback
- `SAM3_CPU/sam3/model/decoder.py` — CUDA fallback
- `SAM3_CPU/sam3/model/vl_combiner.py` — CUDA fallback
- `SAM3_CPU/sam3/model/sam3_image_processor.py` — CUDA fallback

## Performance
- SAM2 on MPS (Apple Silicon): ~0.3-0.5s per frame after warmup
- 342-frame (11s) video: ~2 minutes total processing

## Conventions
- Masks are 8-bit grayscale PNG (0=background, 255=foreground)
- Mask filenames: `mask_{frame:06d}.png`
- Job outputs stored in `backend/outputs/{job_id}/`
- Uploaded videos stored in `backend/uploads/{job_id}/`
