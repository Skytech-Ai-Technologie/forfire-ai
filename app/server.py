"""ForFire AI real-time inference service (exact fine-tuned model).

    python -m uvicorn app.server:app --host 127.0.0.1 --port 8000

Loads the local 4-bit base model and the full vision+language LoRA adapter once,
then serves the same single-image inference used in the evaluation on:
  - webcam frames (POST /predict, base64 JPEG from the browser)
  - uploaded images (POST /predict, multipart file)
  - D-Fire test samples (GET /sample/{name})

The dashboard is served at GET / from app/dashboard.html. Everything runs
offline on the local GPU; no call leaves the machine.
"""
from __future__ import annotations

import base64
import io
import json
import shutil
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import yaml  # noqa: E402
from fastapi import FastAPI, File, HTTPException, Request, UploadFile  # noqa: E402
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response, StreamingResponse  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402
from pydantic import BaseModel  # noqa: E402

from forfire.data.conversations import PROMPT  # noqa: E402
from forfire.inference.postprocess import parse_answer  # noqa: E402

CONFIG = ROOT / "configs" / "train_qwen3vl_2b.yaml"
ADAPTER = ROOT / "outputs" / "adapters" / "full_e1_visionlora"
DASHBOARD = Path(__file__).resolve().parent / "dashboard.html"
METRICS = ROOT / "outputs" / "metrics" / "full_e1_visionlora_test.json"
SAMPLES = ROOT / "dfire" / "images" / "test"

app = FastAPI(title="ForFire AI", version="1.0")

_LOCK = threading.Lock()
_STATE = {
    "status": "idle",
    "model": None,
    "processor": None,
    "load_seconds": None,
    "error": None,
    "requests": 0,
    "latencies": deque(maxlen=100),
    "history": deque(maxlen=25),
}


class ImagePayload(BaseModel):
    image: str  # base64-encoded image, optionally with a data: URL prefix


class YouTubeFrame(BaseModel):
    url: str
    time: float = 0.0


_YTDLP = Path(r"C:\Users\LENOVO\AppData\Local\Programs\Python\Python311\Scripts\yt-dlp.exe")
if not _YTDLP.is_file():
    _YTDLP = Path(shutil.which("yt-dlp") or "")
_YT_CACHE: dict[str, dict] = {}
_YT_LOCK = threading.Lock()


def _resolve_youtube(url: str) -> dict:
    """Resolve a YouTube watch URL to a direct H.264 video URL via yt-dlp."""
    url = url.strip()
    if not ("youtube.com/watch" in url or "youtu.be/" in url or "youtube.com/shorts/" in url):
        raise HTTPException(400, "Please paste a valid YouTube video URL.")
    if not _YTDLP.is_file():
        raise HTTPException(503, "yt-dlp is not installed.")
    with _YT_LOCK:
        cached = _YT_CACHE.get(url)
        if cached and time.time() - cached["resolved_at"] < 1800:
            return cached
        cmd = [
            str(_YTDLP), "--no-playlist", "--no-warnings", "--simulate",
            "-f", "bestvideo[vcodec^=avc1][height<=720]/bestvideo[height<=720]/bestvideo",
            "-j", url,
        ]
        try:
            out = subprocess.check_output(cmd, text=True, timeout=120, stderr=subprocess.PIPE)
        except subprocess.CalledProcessError as exc:
            raise HTTPException(400, f"Cannot read this YouTube video: {exc.stderr.strip()[-300:]}") from exc
        except subprocess.TimeoutExpired as exc:
            raise HTTPException(504, "YouTube resolution timed out.") from exc
        meta = json.loads(out.strip())
        info = {
            "title": meta.get("title", ""),
            "duration": float(meta.get("duration") or 0),
            "format_id": meta.get("format_id", ""),
            "width": int(meta.get("width") or 0),
            "height": int(meta.get("height") or 0),
            "stream_url": meta.get("url", ""),
            "thumbnail": meta.get("thumbnail", ""),
            "resolved_at": time.time(),
        }
        _YT_CACHE[url] = info
        return info


def _load() -> None:
    if _STATE["model"] is not None:
        return
    with _LOCK:
        if _STATE["model"] is not None:
            return
        _STATE["status"] = "loading"
        try:
            from forfire.inference.predictor import load_predictor

            config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
            started = time.time()
            model, processor = load_predictor(config["model"], ADAPTER)
            _STATE["model"] = model
            _STATE["processor"] = processor
            _STATE["load_seconds"] = round(time.time() - started, 1)
            _STATE["status"] = "ready"
        except Exception as exc:  # noqa: BLE001
            _STATE["status"] = "error"
            _STATE["error"] = f"{type(exc).__name__}: {exc}"
            raise


def _draw_boxes(image: Image.Image, parsed: dict) -> Image.Image:
    image = image.convert("RGB")
    draw = ImageDraw.Draw(image)
    answer = parsed.get("answer")
    if isinstance(answer, dict):
        for obj in answer.get("objects", []) if isinstance(answer.get("objects"), list) else []:
            box = obj.get("bbox_xywh_normalized") if isinstance(obj, dict) else None
            if not (isinstance(box, list) and len(box) == 4 and all(isinstance(v, (int, float)) for v in box)):
                continue
            x, y, w, h = box
            rect = [(x - w / 2) * image.width, (y - h / 2) * image.height,
                    (x + w / 2) * image.width, (y + h / 2) * image.height]
            color = (255, 90, 0) if obj.get("class") == "fire" else (120, 150, 220)
            draw.rectangle(rect, outline=color, width=max(2, image.width // 300))
            label = str(obj.get("class", "")).upper()
            draw.rectangle([rect[0], max(0, rect[1] - 16), rect[0] + len(label) * 8 + 8, rect[1]],
                           fill=color)
            draw.text((rect[0] + 4, max(0, rect[1] - 14)), label, fill=(255, 255, 255))
    return image


def _annotated_data_url(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def _infer(image: Image.Image, source: str) -> dict:
    _load()
    import torch

    from forfire.models.prompting import encode_prompt

    # One GPU, one request at a time. The image is passed as a PIL object so no
    # temporary file is needed.
    with _LOCK:
        started = time.time()
        processor = _STATE["processor"]
        record = {
            "image": source,
            "split": "live",
            "messages": [{"role": "user", "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": PROMPT},
            ]}],
        }
        inputs = encode_prompt(processor, record, ROOT).to(_STATE["model"].device)
        with torch.no_grad():
            output = _STATE["model"].generate(**inputs, max_new_tokens=512, do_sample=False)
        prompt_length = int(inputs["input_ids"].shape[1])
        text = processor.decode(output[0][prompt_length:], skip_special_tokens=True)
        result = {"output_text": text, "seconds": round(time.time() - started, 3),
                  "new_tokens": int(output.shape[1] - prompt_length)}
        result.update(parse_answer(text))
    parsed = result
    annotated = _draw_boxes(image, parsed)
    answer = parsed.get("answer") if isinstance(parsed.get("answer"), dict) else {}
    response = {
        "source": source,
        "scene_label": answer.get("scene_label", "invalid") if parsed.get("schema_valid") else "invalid",
        "fire_detected": bool(answer.get("fire_detected", False)),
        "smoke_detected": bool(answer.get("smoke_detected", False)),
        "objects": answer.get("objects", []) if parsed.get("schema_valid") else [],
        "schema_valid": bool(parsed.get("schema_valid")),
        "errors": parsed.get("errors", []),
        "output_text": parsed.get("output_text", ""),
        "seconds": result["seconds"],
        "new_tokens": result["new_tokens"],
        "annotated_image": _annotated_data_url(annotated),
        "timestamp": time.strftime("%H:%M:%S"),
    }
    _STATE["requests"] += 1
    _STATE["latencies"].append(response["seconds"])
    _STATE["history"].appendleft({k: v for k, v in response.items() if k != "annotated_image"})
    return response


@app.get("/", response_class=HTMLResponse)
def index():
    return FileResponse(DASHBOARD)


@app.get("/health")
def health():
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    return {
        "status": _STATE["status"],
        "error": _STATE["error"],
        "model": config["model"]["name"],
        "adapter": str(ADAPTER.relative_to(ROOT)).replace("\\", "/"),
        "load_seconds": _STATE["load_seconds"],
        "requests": _STATE["requests"],
        "avg_latency": round(sum(_STATE["latencies"]) / len(_STATE["latencies"]), 2)
        if _STATE["latencies"] else None,
    }


@app.get("/metrics/summary")
def metrics_summary():
    if not METRICS.is_file():
        return {}
    data = json.loads(METRICS.read_text(encoding="utf-8"))["all"]
    scene = data["scene_classification"]
    structured = data["structured_output"]
    efficiency = data["efficiency"]
    return {
        "test_n": scene["n"],
        "accuracy": round(scene["accuracy"], 4),
        "macro_f1": round(scene["macro_f1"], 4),
        "schema_valid_rate": round(structured["schema_valid_rate"], 4),
        "fire_only_recall": round(scene["per_class"]["fire_only"]["recall"], 4),
        "median_latency": efficiency["latency_seconds"]["median"],
        "gpu": efficiency["environment"]["gpu"]["name"],
        "adapter_size_mb": efficiency["adapter_size_mb"],
        "per_class": {k: {"precision": round(v["precision"], 3), "recall": round(v["recall"], 3),
                          "f1": round(v["f1"], 3), "support": v["support"]}
                      for k, v in scene["per_class"].items()},
    }


@app.get("/history")
def history():
    return list(_STATE["history"])


@app.get("/sample/{name}")
def sample(name: str):
    if "/" in name or "\\" in name or ".." in name:
        raise HTTPException(400, "invalid sample name")
    path = SAMPLES / name
    if not path.is_file():
        raise HTTPException(404, "sample not found")
    return FileResponse(path)


@app.get("/youtube/info")
def youtube_info(url: str):
    info = _resolve_youtube(url)
    return {k: v for k, v in info.items() if k != "resolved_at"}


@app.get("/youtube/stream")
def youtube_stream(url: str, request: Request):
    """Proxy the direct video stream through localhost (same-origin playback)."""
    import requests

    info = _resolve_youtube(url)
    headers = {}
    range_header = request.headers.get("range")
    if range_header:
        headers["Range"] = range_header
    try:
        upstream = requests.get(info["stream_url"], headers=headers, stream=True, timeout=30)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(502, f"Cannot reach video stream: {exc}") from exc
    out_headers = {"Accept-Ranges": "bytes"}
    for key in ("Content-Range", "Content-Length", "Content-Type"):
        if key in upstream.headers:
            out_headers[key] = upstream.headers[key]
    return StreamingResponse(
        upstream.iter_content(chunk_size=128 * 1024),
        status_code=upstream.status_code,
        media_type=out_headers.get("Content-Type", "video/mp4"),
        headers=out_headers,
    )


def _youtube_frame_image(url: str, time: float):
    """Seek to a timestamp and return (PIL image, resolved title, clamped time)."""
    import av

    info = _resolve_youtube(url)
    target = max(0.0, min(time, info["duration"] or time))
    try:
        with av.open(info["stream_url"]) as container:
            seek_to = max(0.0, target - 3.0)
            container.seek(int(seek_to / av.time_base), backward=True)
            chosen = None
            for frame in container.decode(video=0):
                pts = float(frame.pts * frame.time_base) if frame.pts is not None else 0.0
                if pts >= target - 0.25:
                    chosen = frame
                    break
                chosen = frame
            if chosen is None:
                raise HTTPException(400, "Could not decode a frame at this timestamp.")
            image = chosen.to_image().convert("RGB")
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(502, f"Could not decode YouTube stream: {exc}") from exc
    return image, info["title"], target


@app.get("/youtube/frame-image")
def youtube_frame_image(url: str, time: float = 0.0):
    """Return a raw JPEG frame at a timestamp (for timeline scrubbing)."""
    image, _, _ = _youtube_frame_image(url, time)
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=85)
    return Response(content=buffer.getvalue(), media_type="image/jpeg")


@app.post("/youtube/frame")
def youtube_frame(payload: YouTubeFrame):
    """Extract one frame at a timestamp from a YouTube video and analyse it."""
    image, title, target = _youtube_frame_image(payload.url, payload.time)
    result = _infer(image, f"youtube:{title}@{target:.1f}s")
    result["time"] = round(target, 1)
    result["video_title"] = title
    return result


@app.post("/predict")
async def predict_upload(file: UploadFile = File(...)):
    data = await file.read()
    try:
        image = Image.open(io.BytesIO(data))
        image.load()
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(400, f"cannot read image: {exc}") from exc
    return _infer(image, file.filename or "upload")


@app.post("/predict-base64")
def predict_base64(payload: ImagePayload):
    raw = payload.image
    if "," in raw and raw.startswith("data:"):
        raw = raw.split(",", 1)[1]
    try:
        image = Image.open(io.BytesIO(base64.b64decode(raw)))
        image.load()
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(400, f"cannot decode image: {exc}") from exc
    return _infer(image, "camera")


@app.exception_handler(RuntimeError)
async def runtime_handler(_, exc: RuntimeError):
    return JSONResponse(status_code=503, content={"detail": str(exc)})
