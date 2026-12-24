"""Single-worker, bounded screenshot import API."""

from __future__ import annotations

import asyncio
import io
import logging
import secrets
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
from PIL import Image

from .preprocess import load_image
from .scan import collect, scan
from .serving import Snapshot, load_release

MAX_BODY = 64 * 1024**2
MAX_FILES = 40
MAX_ACTIVE = 3
TTL = 600
log = logging.getLogger(__name__)


def scan_one(snapshot: Snapshot, data: bytes):
    try:
        with Image.open(io.BytesIO(data), formats=["PNG", "JPEG", "WEBP"]) as img:
            if img.width * img.height > 10_000_000 or getattr(img, "is_animated", False):
                return None
            rgb = load_image(img)
    except (OSError, ValueError, Image.DecompressionBombError):
        return None
    return scan(snapshot.matcher, [rgb])


async def process(snapshot, job, images):
    sightings, screenshots = [], []
    job.update(status="running", gallery=snapshot.version)
    for index, data in enumerate(images):
        result = await asyncio.to_thread(scan_one, snapshot, data)
        if result is None:
            screenshots.append({"index": index, "detected": 0, "rejected": "invalid_image"})
        else:
            for sighting in result.sightings:
                sighting.shot = index
            sightings.extend(result.sightings)
            screenshots.append({"index": index, "detected": result.detected[0], "rejected": result.rejected.get(0)})
        job["processed"] += 1
    job.update(status="done", result={**collect(sightings), "screenshots": screenshots})


async def worker(app):
    while True:
        job, images = await app.state.queue.get()
        try:
            await process(app.state.snapshot, job, images)
        except Exception:
            log.exception("Scan failed")
            job.update(status="failed", error="scan_failed")
        finally:
            images.clear()
            app.state.queue.task_done()
            asyncio.get_running_loop().call_later(TTL, app.state.jobs.pop, job["id"], None)
            del job, images


async def refresh(app):
    while True:
        await asyncio.sleep(3600)
        try:
            snapshot = await asyncio.to_thread(load_release, app.state.snapshot.version)
            if snapshot:
                app.state.snapshot = snapshot
        except Exception:
            log.exception("Gallery refresh failed, keeping previous snapshot")


@asynccontextmanager
async def lifespan(app):
    app.state.snapshot = await asyncio.to_thread(load_release)
    app.state.jobs = {}
    app.state.queue = asyncio.Queue(maxsize=MAX_ACTIVE)
    app.state.uploads = 0
    tasks = [asyncio.create_task(worker(app)), asyncio.create_task(refresh(app))]
    try:
        yield
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


app = FastAPI(title="Sekai Card ID", lifespan=lifespan)


@app.get("/healthz")
async def health():
    return {"gallery": app.state.snapshot.version}


@app.middleware("http")
async def limit_uploads(request: Request, call_next):
    if request.method != "POST":
        return await call_next(request)
    size = request.headers.get("content-length", "")
    if not size.isdecimal() or len(size) > 16:
        return JSONResponse({"detail": "Content-Length required"}, status_code=411)
    if int(size) > MAX_BODY:
        return JSONResponse({"detail": "Upload too large"}, status_code=413)
    active = sum(j["status"] in ("queued", "running") for j in app.state.jobs.values())
    if active + app.state.uploads >= MAX_ACTIVE or len(app.state.jobs) >= 100:
        return JSONResponse({"detail": "Queue full"}, status_code=429, headers={"Retry-After": "5"})
    app.state.uploads += 1
    try:
        return await call_next(request)
    finally:
        app.state.uploads -= 1


@app.post("/scan", status_code=202)
async def submit(files: list[UploadFile]):
    if len(files) > MAX_FILES:
        raise HTTPException(413, "Too many screenshots")
    images = [await file.read() for file in files]
    key = secrets.token_urlsafe(24)
    job = {"id": key, "status": "queued", "processed": 0, "total": len(files)}
    app.state.queue.put_nowait((job, images))
    app.state.jobs[key] = job
    return {"id": key, "url": f"/scan/{key}"}


@app.get("/scan/{key}")
async def status(key: str):
    job = app.state.jobs.get(key)
    if job is None:
        raise HTTPException(404, "Job not found")
    return JSONResponse(job, headers={"Cache-Control": "no-store"})
