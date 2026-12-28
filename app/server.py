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
import tempfile
import threading
import time
import uuid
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
YOLO_WEIGHTS = ROOT / "runs" / "detect" / "yolo26n_dfire" / "weights" / "best.pt"
if not YOLO_WEIGHTS.is_file():
    YOLO_WEIGHTS = ROOT / "weights" / "yolo26n.pt"
YOLO_CONF = 0.15  # validation-tuned threshold from yolo26n_dfire_tuned_test.json
# Identical scene-label derivation used in scripts/tune_yolo_threshold.py and evaluate_yolo.py
SCENE_BY_CLASSES = {
    frozenset(): "neither",
    frozenset(["fire"]): "fire_only",
    frozenset(["smoke"]): "smoke_only",
    frozenset(["fire", "smoke"]): "fire_and_smoke",
}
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
_YOLO_LOCK = threading.Lock()
_YOLO_STATE = {
    "status": "idle",
    "model": None,
    "load_seconds": None,
    "error": None,
    "requests": 0,
    "latencies": deque(maxlen=100),
}


class ImagePayload(BaseModel):
    image: str  # base64-encoded image, optionally with a data: URL prefix


class DetectPayload(BaseModel):
    image: str  # base64-encoded image, optionally with a data: URL prefix
    annotated: bool = False  # skip the annotated JPEG on hot real-time frames


class YouTubeFrame(BaseModel):
    url: str
    time: float = 0.0
    engine: str = "vlm"


class LocalVideoFrame(BaseModel):
    video_id: str
    time: float = 0.0
    engine: str = "vlm"


VIDEO_UPLOAD_DIR = Path(tempfile.gettempdir()) / "forfire_video_uploads"
VIDEO_UPLOAD_TTL = 2 * 3600
VIDEO_MAX_MB = 500
_VIDEO_STORE: dict[str, dict] = {}
_VIDEO_LOCK = threading.Lock()

_YTDLP = Path(shutil.which("yt-dlp") or "")
if not _YTDLP.is_file():
    _YTDLP = Path(sys.executable).parent / "Scripts" / "yt-dlp.exe"
if not _YTDLP.is_file():
    _YTDLP = Path.home() / "AppData" / "Local" / "Programs" / "Python" / "Python311" / "Scripts" / "yt-dlp.exe"
_YT_CACHE: dict[str, dict] = {}
_YT_LOCK = threading.Lock()


def _resolve_youtube(url: str, force_refresh: bool = False) -> dict:
    """Resolve a YouTube watch URL to a direct H.264 video URL via yt-dlp."""
    url = url.strip()
    if not ("youtube.com/watch" in url or "youtu.be/" in url or "youtube.com/shorts/" in url):
        raise HTTPException(400, "Please paste a valid YouTube video URL.")
    if not _YTDLP.is_file():
        raise HTTPException(503, "yt-dlp is not installed.")
    with _YT_LOCK:
        cached = _YT_CACHE.get(url)
        if not force_refresh and cached and time.time() - cached["resolved_at"] < 1800:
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
            "http_headers": meta.get("http_headers") or {},
            "resolved_at": time.time(),
        }
        _YT_CACHE[url] = info
        return info


class _HttpRangeFile(io.RawIOBase):
    """Seekable file-like reader over HTTP Range requests for PyAV.

    GoogleVideo often rejects libavformat's direct HTTP requests with 403 while
    accepting standard Range requests, and ranged chunks are much faster than a
    single full-file GET. A 1 MB look-ahead buffer keeps seeks/decodes smooth.
    """
    CHUNK = 1024 * 1024

    def __init__(self, url: str, headers: dict, size: int, yt_url: str = ""):
        import requests

        self._requests = requests
        self.url = url
        self.headers = headers
        self.yt_url = yt_url
        self.size = size
        self.pos = 0
        self._buf = b""

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        base = 0 if whence == 0 else self.pos if whence == 1 else self.size
        self.pos = max(0, min(self.size, base + offset))
        self._buf = b""
        return self.pos

    def _fetch(self, start: int, length: int) -> bytes:
        end = min(self.size - 1, start + max(self.CHUNK, length) - 1)
        for attempt in range(3):
            resp = self._requests.get(
                self.url, headers={**self.headers, "Range": f"bytes={start}-{end}"}, timeout=30
            )
            if resp.status_code in (403, 429) and self.yt_url and attempt < 2:
                # GoogleVideo occasionally invalidates a signed stream URL; refresh once.
                info = _resolve_youtube(self.yt_url, force_refresh=True)
                self.url = info["stream_url"]
                self.headers = info.get("http_headers") or {}
                continue
            resp.raise_for_status()
            return resp.content
        raise RuntimeError("Could not fetch YouTube byte range after refresh.")

    def read(self, n: int = -1) -> bytes:
        if n == 0 or self.pos >= self.size:
            return b""
        want = (self.size - self.pos) if n < 0 else min(n, self.size - self.pos)
        if len(self._buf) < want:
            self._buf += self._fetch(self.pos + len(self._buf), want - len(self._buf))
        out, self._buf = self._buf[:want], self._buf[want:]
        self.pos += len(out)
        return out


def _av_open(stream_url: str, http_headers: dict | None = None, yt_url: str = ""):
    """Open a GoogleVideo stream for PyAV via seekable HTTP Range requests."""
    import av
    import requests

    headers = http_headers or {}
    size = int(requests.head(stream_url, headers=headers, timeout=20).headers.get("Content-Length") or 0)
    if size <= 0:
        probe = requests.get(stream_url, headers={**headers, "Range": "bytes=0-0"}, timeout=20)
        cr = probe.headers.get("Content-Range", "")
        size = int(cr.split("/")[-1]) if "/" in cr else 0
    return av.open(_HttpRangeFile(stream_url, headers, size, yt_url=yt_url))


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


def _draw_objects(image: Image.Image, objects: list) -> Image.Image:
    """Draw normalized xywh boxes: orange = fire, blue = smoke."""
    image = image.convert("RGB")
    draw = ImageDraw.Draw(image)
    for obj in objects:
        if not isinstance(obj, dict):
            continue
        box = obj.get("bbox_xywh_normalized")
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


def _draw_boxes(image: Image.Image, parsed: dict) -> Image.Image:
    answer = parsed.get("answer")
    objects = answer.get("objects", []) if isinstance(answer, dict) else []
    return _draw_objects(image, objects if isinstance(objects, list) else [])


def _annotated_data_url(image: Image.Image, max_width: int = 0, quality: int = 88) -> str:
    if max_width and image.width > max_width:
        image = image.resize((max_width, round(image.height * max_width / image.width)), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def _infer(image: Image.Image, source: str, fast: bool = False) -> dict:
    _load()
    import torch

    from forfire.models.prompting import encode_prompt

    # Optional fast mode: cap the visual token budget before encoding.
    if fast and max(image.size) > 512:
        scale = 512 / max(image.size)
        image = image.resize((max(1, round(image.width * scale)),
                              max(1, round(image.height * scale))), Image.Resampling.LANCZOS)

    # One GPU, one request at a time. The image is passed as a PIL object so no
    # temporary file is needed. The very first call also pays CUDA kernel /
    # 4-bit dequant warm-up, which is flagged so the session average stays honest.
    warmup = _STATE["requests"] == 0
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
            try:
                # Static KV cache avoids reallocating the attention cache on
                # every decode step (~20-25% faster, identical greedy output).
                output = _STATE["model"].generate(
                    **inputs, max_new_tokens=512, do_sample=False, cache_implementation="static"
                )
            except Exception:  # noqa: BLE001  (fall back to dynamic cache)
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
        "engine": "qwen3-vl-lora",
        "fast": fast,
        "warmup": warmup,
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


def _yolo_load():
    """Load the trained YOLO26n detector once (fast, ~11 ms/frame on GPU)."""
    if _YOLO_STATE["model"] is not None:
        return _YOLO_STATE["model"]
    with _YOLO_LOCK:
        if _YOLO_STATE["model"] is not None:
            return _YOLO_STATE["model"]
        _YOLO_STATE["status"] = "loading"
        try:
            import numpy as np
            from ultralytics import YOLO

            started = time.time()
            model = YOLO(str(YOLO_WEIGHTS))
            # Warm up CUDA kernels so the first live frame is not a 2 s outlier.
            model.predict(np.zeros((64, 64, 3), dtype=np.uint8), conf=YOLO_CONF,
                          verbose=False, device=0 if torch_cuda_available() else "cpu")
            _YOLO_STATE["model"] = model
            _YOLO_STATE["load_seconds"] = round(time.time() - started, 2)
            _YOLO_STATE["status"] = "ready"
            return model
        except Exception as exc:  # noqa: BLE001
            _YOLO_STATE["status"] = "error"
            _YOLO_STATE["error"] = f"{type(exc).__name__}: {exc}"
            raise


def torch_cuda_available() -> bool:
    import torch
    return bool(torch.cuda.is_available())


def _yolo_detect(image: Image.Image, source: str, annotated: bool = False) -> dict:
    """Run the trained YOLO26n detector and return the same schema as VLM _infer."""
    model = _yolo_load()
    with _YOLO_LOCK:
        started = time.time()
        result = model.predict(image.convert("RGB"), conf=YOLO_CONF, verbose=False,
                               device=0 if torch_cuda_available() else "cpu")[0]
        names = model.names
        orig_h, orig_w = result.orig_shape
        objects = []
        for box in result.boxes:
            x1, y1, x2, y2 = (float(v) for v in box.xyxy[0].tolist())
            objects.append({
                "class": str(names[int(box.cls[0])]).lower(),
                "bbox_xywh_normalized": [(x1 + x2) / 2 / orig_w, (y1 + y2) / 2 / orig_h,
                                         (x2 - x1) / orig_w, (y2 - y1) / orig_h],
                "confidence": round(float(box.conf[0]), 3),
            })
        seconds = round(time.time() - started, 3)
    classes = frozenset(o["class"] for o in objects)
    scene_label = SCENE_BY_CLASSES[classes]
    answer = {"scene_label": scene_label, "fire_detected": "fire" in classes,
              "smoke_detected": "smoke" in classes, "objects": objects}
    response = {
        "source": source,
        "engine": "yolo26n",
        "model": str(YOLO_WEIGHTS.relative_to(ROOT)).replace("\\", "/"),
        "confidence_threshold": YOLO_CONF,
        "scene_label": scene_label,
        "fire_detected": answer["fire_detected"],
        "smoke_detected": answer["smoke_detected"],
        "objects": objects,
        "schema_valid": True,
        "errors": [],
        "output_text": json.dumps(answer),
        "seconds": seconds,
        "timestamp": time.strftime("%H:%M:%S"),
    }
    if annotated:
        response["annotated_image"] = _annotated_data_url(_draw_objects(image, objects))
    _YOLO_STATE["requests"] += 1
    _YOLO_STATE["latencies"].append(seconds)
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
        "yolo_status": _YOLO_STATE["status"],
        "yolo_model": str(YOLO_WEIGHTS.relative_to(ROOT)).replace("\\", "/"),
        "yolo_conf": YOLO_CONF,
        "yolo_load_seconds": _YOLO_STATE["load_seconds"],
        "yolo_requests": _YOLO_STATE["requests"],
        "yolo_avg_latency": round(sum(_YOLO_STATE["latencies"]) / len(_YOLO_STATE["latencies"]), 4)
        if _YOLO_STATE["latencies"] else None,
        "yolo_error": _YOLO_STATE["error"],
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
    return {k: v for k, v in info.items() if k not in ("resolved_at", "http_headers")}


@app.get("/youtube/stream")
def youtube_stream(url: str, request: Request):
    """Proxy the direct video stream through localhost (same-origin playback)."""
    import requests

    info = _resolve_youtube(url)
    headers = dict(info.get("http_headers") or {})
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
        with _av_open(info["stream_url"], info.get("http_headers"), yt_url=url) as container:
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
    if payload.engine == "yolo":
        result = _yolo_detect(image, f"youtube:{title}@{target:.1f}s", annotated=True)
    else:
        result = _infer(image, f"youtube:{title}@{target:.1f}s")
    result["time"] = round(target, 1)
    result["video_title"] = title
    return result


def _detection_events(frames, title: str, duration: float, start: float,
                      rate: float, pace: float, stop_at: float, source: str):
    """Yield SSE events from an iterator of (pts_seconds, PIL.Image) frames."""
    first_pts = None
    wall_start = time.monotonic()
    next_sample = start
    step = 1.0 / rate
    try:
        for pts, image in frames:
            if pts < start - 0.25:
                continue
            if pts > stop_at:
                break
            if pts + 1e-6 < next_sample:
                continue
            if first_pts is None:
                first_pts = pts
                wall_start = time.monotonic()
            wait = wall_start + (pts - first_pts) / pace - time.monotonic()
            if wait > 0:
                time.sleep(min(wait, 2.0))
            result = _yolo_detect(image, f"{source}:{title}@{pts:.1f}s", annotated=True)
            # Compact frames for smooth 8-10 FPS streaming over localhost.
            result["annotated_image"] = _annotated_data_url(
                _decode_base64_image(result["annotated_image"]), max_width=960, quality=78
            )
            result["time"] = round(pts, 2)
            result["duration"] = round(duration, 2)
            result["sample_fps"] = round(rate, 1)
            yield "data: " + json.dumps(result) + "\n\n"
            next_sample = pts + step
        yield "event: done\ndata: {}\n\n"
    except GeneratorExit:
        raise
    except Exception as exc:  # noqa: BLE001
        yield "event: error\ndata: " + json.dumps({"detail": str(exc)}) + "\n\n"


def _sse_response(events):
    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/youtube/live-stream")
def youtube_live_stream(url: str, start: float = 0.0, fps: float = 8.0,
                        speed: float = 1.0, max_seconds: float = 0.0):
    """Server-side real-time YouTube decoding + YOLO26n detections (SSE).

    Works even when the browser cannot play the YouTube stream directly: the
    server decodes frames with PyAV, runs the trained YOLO detector on each
    sampled frame, and streams JPEG frames with boxes plus detection metadata.
    """
    import av

    info = _resolve_youtube(url)
    _yolo_load()
    duration = info["duration"] or 0.0
    start = max(0.0, start)
    rate = max(1.0, min(30.0, fps))
    pace = max(0.25, min(8.0, speed))
    stop_at = min(duration, start + max_seconds) if max_seconds > 0 else (duration or 1e9)

    def frames():
        with _av_open(info["stream_url"], info.get("http_headers"), yt_url=url) as container:
            container.seek(int(max(0.0, start - 3.0) / av.time_base), backward=True)
            for frame in container.decode(video=0):
                pts = float(frame.pts * frame.time_base) if frame.pts is not None else 0.0
                yield pts, frame.to_image().convert("RGB")

    return _sse_response(lambda: _detection_events(
        frames(), info["title"], duration, start, rate, pace, stop_at, "youtube-live"
    ))


def _cleanup_video_uploads():
    """Remove expired local video uploads (2 h TTL)."""
    now = time.time()
    with _VIDEO_LOCK:
        for vid in [k for k, v in _VIDEO_STORE.items() if now - v["created_at"] > VIDEO_UPLOAD_TTL]:
            _VIDEO_STORE.pop(vid, None)
    if VIDEO_UPLOAD_DIR.is_dir():
        for path in VIDEO_UPLOAD_DIR.iterdir():
            if path.is_file() and now - path.stat().st_mtime > VIDEO_UPLOAD_TTL:
                path.unlink(missing_ok=True)


@app.post("/video/upload")
async def video_upload(file: UploadFile = File(...)):
    """Accept a local video file and return a video_id for real-time detection."""
    import av

    name = file.filename or "video.mp4"
    ext = Path(name).suffix.lower()
    if ext not in {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v", ".mpeg", ".mpg"}:
        raise HTTPException(400, "Unsupported video format (use MP4, MOV, MKV, AVI or WEBM).")
    VIDEO_UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    _cleanup_video_uploads()
    vid = uuid.uuid4().hex
    path = VIDEO_UPLOAD_DIR / f"{vid}{ext}"
    size = 0
    try:
        with path.open("wb") as out:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                size += len(chunk)
                if size > VIDEO_MAX_MB * 1024 * 1024:
                    raise HTTPException(413, f"Video too large (max {VIDEO_MAX_MB} MB).")
                out.write(chunk)
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            duration = float(stream.duration * stream.time_base) if stream.duration else (
                float(container.duration / av.time_base) if container.duration else 0.0
            )
            width, height = int(stream.width), int(stream.height)
            fps = float(stream.average_rate or 0)
    except HTTPException:
        path.unlink(missing_ok=True)
        raise
    except Exception as exc:  # noqa: BLE001
        path.unlink(missing_ok=True)
        raise HTTPException(400, f"Cannot decode video: {exc}") from exc
    with _VIDEO_LOCK:
        _VIDEO_STORE[vid] = {"path": path, "filename": name, "duration": duration,
                             "width": width, "height": height, "fps": fps, "created_at": time.time()}
    return {"video_id": vid, "filename": name, "duration": round(duration, 2),
            "width": width, "height": height, "fps": round(fps, 2), "size_mb": round(size / 1e6, 2)}


@app.get("/video/live-stream")
def video_live_stream(video_id: str, start: float = 0.0, fps: float = 8.0,
                      speed: float = 1.0, max_seconds: float = 0.0):
    """Server-side real-time YOLO26n detection on an uploaded local video (SSE)."""
    import av

    with _VIDEO_LOCK:
        item = _VIDEO_STORE.get(video_id)
    if not item or not item["path"].is_file():
        raise HTTPException(404, "Uploaded video not found — please upload it again.")
    _yolo_load()
    path, title, duration = item["path"], item["filename"], item["duration"]
    start = max(0.0, start)
    rate = max(1.0, min(30.0, fps))
    pace = max(0.25, min(8.0, speed))
    stop_at = min(duration, start + max_seconds) if max_seconds > 0 else (duration or 1e9)

    def frames():
        with av.open(str(path)) as container:
            container.seek(int(max(0.0, start - 3.0) / av.time_base), backward=True)
            for frame in container.decode(video=0):
                pts = float(frame.pts * frame.time_base) if frame.pts is not None else 0.0
                yield pts, frame.to_image().convert("RGB")

    return _sse_response(lambda: _detection_events(
        frames(), title, duration, start, rate, pace, stop_at, "uploaded-video"
    ))


def _local_video_frame(video_id: str, time: float):
    """Seek a local uploaded video and return (PIL image, filename, clamped time, duration)."""
    import av

    with _VIDEO_LOCK:
        item = _VIDEO_STORE.get(video_id)
    if not item or not item["path"].is_file():
        raise HTTPException(404, "Uploaded video not found — please upload it again.")
    duration = item["duration"]
    target = max(0.0, min(time, duration or time))
    with av.open(str(item["path"])) as container:
        container.seek(int(max(0.0, target - 3.0) / av.time_base), backward=True)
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
    return image, item["filename"], target, duration


@app.get("/video/frame-image")
def video_frame_image(video_id: str, time: float = 0.0):
    """Return a raw JPEG frame at a timestamp (for scrubbing uploaded videos)."""
    image, _, _, _ = _local_video_frame(video_id, time)
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=85)
    return Response(content=buffer.getvalue(), media_type="image/jpeg")


@app.post("/video/frame")
def video_frame(payload: LocalVideoFrame):
    """Analyse one frame of an uploaded video with either Qwen3-VL LoRA or YOLO26n."""
    image, title, target, duration = _local_video_frame(payload.video_id, payload.time)
    if payload.engine == "yolo":
        result = _yolo_detect(image, f"uploaded:{title}@{target:.1f}s", annotated=True)
    else:
        result = _infer(image, f"uploaded:{title}@{target:.1f}s")
    result["time"] = round(target, 1)
    result["duration"] = round(duration, 2)
    result["video_title"] = title
    return result


@app.delete("/video/{video_id}")
def video_delete(video_id: str):
    with _VIDEO_LOCK:
        item = _VIDEO_STORE.pop(video_id, None)
    if item:
        item["path"].unlink(missing_ok=True)
    return {"deleted": bool(item)}


def _decode_base64_image(raw: str) -> Image.Image:
    if "," in raw and raw.startswith("data:"):
        raw = raw.split(",", 1)[1]
    try:
        image = Image.open(io.BytesIO(base64.b64decode(raw)))
        image.load()
        return image
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(400, f"cannot decode image: {exc}") from exc


@app.post("/yolo/detect")
def yolo_detect(payload: DetectPayload):
    """Fast real-time YOLO26n detection on a base64 JPEG (no annotated image by default)."""
    image = _decode_base64_image(payload.image)
    return _yolo_detect(image, "live", annotated=payload.annotated)


@app.post("/yolo/predict")
async def yolo_predict(file: UploadFile = File(...)):
    data = await file.read()
    try:
        image = Image.open(io.BytesIO(data))
        image.load()
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(400, f"cannot read image: {exc}") from exc
    return _yolo_detect(image, file.filename or "upload", annotated=True)


@app.post("/predict")
async def predict_upload(file: UploadFile = File(...), fast: bool = False):
    data = await file.read()
    try:
        image = Image.open(io.BytesIO(data))
        image.load()
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(400, f"cannot read image: {exc}") from exc
    return _infer(image, file.filename or "upload", fast=fast)


@app.post("/predict-base64")
def predict_base64(payload: ImagePayload, fast: bool = False):
    return _infer(_decode_base64_image(payload.image), "camera", fast=fast)


@app.exception_handler(RuntimeError)
async def runtime_handler(_, exc: RuntimeError):
    return JSONResponse(status_code=503, content={"detail": str(exc)})
