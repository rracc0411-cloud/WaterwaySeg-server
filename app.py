"""FastAPI service for WaterwaySeg asynchronous inference (contract v1).

The main process never initialises CUDA; inference runs in single-GPU
subprocesses managed by :mod:`server.scheduler`.
"""

import errno
import hmac
import math
import os
import re
import shutil
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

try:
    from .registry import (
        LOGS_DIR,
        ROOT_DIR,
        SERVER_DIR,
        TASKS_DIR,
        TMP_DIR,
        TERMINAL_STATES,
        atomic_write_json,
        load_models,
        make_status,
        models_by_id,
        public_model,
        public_status,
        read_json,
        utc_now_iso,
    )
    from .scheduler import GpuQueryError, TaskScheduler
except ImportError:  # pragma: no cover - direct script execution
    from registry import (
        LOGS_DIR,
        ROOT_DIR,
        SERVER_DIR,
        TASKS_DIR,
        TMP_DIR,
        TERMINAL_STATES,
        atomic_write_json,
        load_models,
        make_status,
        models_by_id,
        public_model,
        public_status,
        read_json,
        utc_now_iso,
    )
    from scheduler import GpuQueryError, TaskScheduler

SERVICE_VERSION = "1.0"
TASK_ID_PATTERN = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9_.-]{0,179}")
HEX_PATTERN = re.compile(r"[0-9a-fA-F]+")
MIN_FREE_DISK_BYTES = 2 * 1024 * 1024 * 1024
UPLOAD_CHUNK_BYTES = 1024 * 1024
MAX_META_BYTES = 1024 * 1024


def _free_disk_bytes():
    return shutil.disk_usage(str(TASKS_DIR)).free


def _is_enospc(exc):
    return getattr(exc, "errno", None) == errno.ENOSPC or (
        "no space left on device" in str(exc).lower()
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_entries = load_models()
    for entry in model_entries:
        for field in (
            "model_id",
            "display_name",
            "version",
            "scene_type",
            "fusion_strategy",
            "class_version",
        ):
            if not str(entry.get(field, "")).strip():
                raise RuntimeError("invalid models.json field: {0}".format(field))
    app.state.models = {entry["model_id"]: entry for entry in model_entries}
    scheduler = TaskScheduler(
        tasks_dir=TASKS_DIR,
        logs_dir=LOGS_DIR,
        tmp_dir=TMP_DIR,
        server_dir=SERVER_DIR,
        root_dir=ROOT_DIR,
    )
    app.state.scheduler = scheduler
    scheduler.start()
    try:
        yield
    finally:
        scheduler.shutdown()


app = FastAPI(title="WaterwaySeg Inference Service", version=SERVICE_VERSION, lifespan=lifespan)


@app.middleware("http")
async def bearer_auth_middleware(request: Request, call_next):
    expected = os.environ.get("WATERWAYSEG_API_TOKEN", "")
    path = request.url.path
    if expected and (path == "/api/v1" or path.startswith("/api/v1/")):
        header = request.headers.get("authorization", "")
        provided = ""
        parts = header.split(" ", 1)
        if len(parts) == 2 and parts[0].lower() == "bearer":
            provided = parts[1].strip()
        authorized = bool(provided) and hmac.compare_digest(
            provided.encode("utf-8"), expected.encode("utf-8")
        )
        if not authorized:
            return JSONResponse(
                status_code=401,
                content={"detail": "unauthorized"},
                headers={"WWW-Authenticate": "Bearer"},
            )
    return await call_next(request)


def _get_scheduler(request: Request):
    return request.app.state.scheduler


def _models_map(request: Request):
    return {entry["model_id"]: entry for entry in load_models()}


def _task_dir(task_id):
    return os.path.join(str(TASKS_DIR), task_id)


def _read_task_status(task_id):
    if not TASK_ID_PATTERN.fullmatch(task_id):
        return None
    try:
        return read_json(os.path.join(_task_dir(task_id), "status.json"))
    except (OSError, ValueError):
        return None


def _validate_meta(meta, models_map):
    if not isinstance(meta, dict):
        return "request_meta 必须为 JSON 对象"
    model_id = meta.get("model_id")
    if not isinstance(model_id, str) or model_id not in models_map:
        return "model_id 不存在或未注册"
    entry = models_map[model_id]
    if not entry.get("ready"):
        return "模型尚未就绪"
    if meta.get("model_version") != entry["version"]:
        return "model_version 与注册模型不匹配"
    if meta.get("scene_type") != entry["scene_type"]:
        return "scene_type 与注册模型不匹配"
    identity = meta.get("input_identity")
    if not isinstance(identity, dict):
        return "input_identity 缺失或类型错误"
    for key_name in ("batch_id", "file_id"):
        value = identity.get(key_name)
        if not isinstance(value, str) or not value.strip():
            return "input_identity.{0} 非法".format(key_name)
    source_sha = identity.get("source_sha256")
    if (
        not isinstance(source_sha, str)
        or len(source_sha) < 8
        or HEX_PATTERN.fullmatch(source_sha) is None
    ):
        return "input_identity.source_sha256 非法"
    axis_transform = identity.get("axis_transform")
    if (
        not isinstance(axis_transform, dict)
        or set(axis_transform.keys()) != {"swap_xy", "invert_z"}
        or not all(isinstance(value, bool) for value in axis_transform.values())
    ):
        return "input_identity.axis_transform 必须为严格布尔字典"
    order_sha = identity.get("order_sha256")
    if (
        not isinstance(order_sha, str)
        or len(order_sha) < 8
        or HEX_PATTERN.fullmatch(order_sha) is None
    ):
        return "input_identity.order_sha256 非法"
    valid_count = identity.get("valid_count")
    if isinstance(valid_count, bool) or not isinstance(valid_count, int) or valid_count < 1:
        return "input_identity.valid_count 非法"
    origin = meta.get("origin_xyz")
    if not isinstance(origin, list) or len(origin) != 3:
        return "origin_xyz 必须为 3 个有限数"
    for value in origin:
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
        ):
            return "origin_xyz 必须为 3 个有限数"
    has_rgb = meta.get("has_rgb")
    if not isinstance(has_rgb, bool):
        return "has_rgb 必须为布尔值"
    expected_rgb = entry["scene_type"] == "above_water_9cls"
    if has_rgb != expected_rgb:
        return "has_rgb 与场景类型不匹配"
    expected_size = valid_count * (15 if has_rgb else 12)
    return {
        "entry": entry,
        "identity": identity,
        "valid_count": valid_count,
        "has_rgb": has_rgb,
        "expected_size": expected_size,
    }


def _generate_task_id():
    timestamp = time.strftime("%Y%m%d%H%M%S", time.gmtime())
    while True:
        task_id = "task-{0}-{1}".format(timestamp, uuid.uuid4().hex[:12])
        if not os.path.exists(_task_dir(task_id)):
            return task_id


@app.get("/api/v1/health")
def health(request: Request):
    scheduler = _get_scheduler(request)
    try:
        gpus = scheduler.query_gpus()
    except GpuQueryError:
        return JSONResponse(
            status_code=503,
            content={"status": "error", "detail": "GPU 驱动异常，无法查询显卡状态"},
        )
    best = scheduler.most_free_gpu(gpus)
    return {
        "status": "ok",
        "service_version": SERVICE_VERSION,
        "gpu_name": best["name"] if best else None,
        "gpu_memory_total_mb": best["memory_total_mb"] if best else None,
        "gpu_memory_free_mb": best["memory_free_mb"] if best else None,
        "queue_size": scheduler.queue_size(),
        "active_task_id": scheduler.active_task_id(),
    }


@app.get("/api/v1/models")
def list_models():
    return [public_model(entry) for entry in load_models()]


async def _read_meta_part(meta_part):
    if isinstance(meta_part, str):
        return meta_part
    if hasattr(meta_part, "read"):
        raw = await meta_part.read(MAX_META_BYTES + 1)
        if len(raw) > MAX_META_BYTES:
            raise HTTPException(status_code=422, detail="request_meta 过大")
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError:
            raise HTTPException(status_code=422, detail="request_meta 不是 UTF-8 文本")
    raise HTTPException(status_code=422, detail="缺少 request_meta 字段")


@app.post("/api/v1/tasks", status_code=202)
async def create_task(request: Request):
    scheduler = _get_scheduler(request)
    models_map = _models_map(request)
    if _free_disk_bytes() < MIN_FREE_DISK_BYTES:
        raise HTTPException(status_code=507, detail="服务器磁盘空间不足，无法接收任务")

    try:
        form = await request.form()
    except Exception:
        raise HTTPException(status_code=422, detail="multipart/form-data 解析失败")

    task_id = None
    task_dir = None
    preserve_task_dir = False
    try:
        if "request_meta" not in form or "points" not in form:
            raise HTTPException(
                status_code=422, detail="缺少 request_meta 或 points 表单字段"
            )
        meta_text = await _read_meta_part(form.get("request_meta"))
        try:
            import json as _json

            meta = _json.loads(meta_text)
        except ValueError:
            raise HTTPException(status_code=422, detail="request_meta 不是合法 JSON")
        validated = _validate_meta(meta, models_map)
        if isinstance(validated, str):
            raise HTTPException(status_code=422, detail=validated)

        points_part = form.get("points")
        if not hasattr(points_part, "read"):
            raise HTTPException(status_code=422, detail="points 必须为文件字段")

        if _free_disk_bytes() < MIN_FREE_DISK_BYTES:
            raise HTTPException(status_code=507, detail="服务器磁盘空间不足，无法接收任务")

        task_id = _generate_task_id()
        task_dir = _task_dir(task_id)
        os.makedirs(task_dir, exist_ok=False)
        points_path = os.path.join(task_dir, "points.bin")
        expected_size = validated["expected_size"]
        total = 0
        with open(points_path, "wb") as handle:
            while True:
                chunk = await points_part.read(UPLOAD_CHUNK_BYTES)
                if not chunk:
                    break
                total += len(chunk)
                if total > expected_size:
                    raise HTTPException(
                        status_code=422,
                        detail="points 字节数与 valid_count 不一致",
                    )
                handle.write(chunk)
            handle.flush()
            os.fsync(handle.fileno())
        if total != expected_size:
            raise HTTPException(
                status_code=422,
                detail="points 字节数与 valid_count 不一致",
            )

        atomic_write_json(os.path.join(task_dir, "request_meta.json"), meta)
        status = make_status(
            task_id,
            "queued",
            progress=None,
            message="已入队，等待 GPU",
            started_at=None,
            finished_at=None,
            error=None,
            result_ready=False,
        )
        atomic_write_json(os.path.join(task_dir, "status.json"), status)
        position = scheduler.enqueue(task_id)
        return JSONResponse(
            status_code=202,
            content={
                "remote_task_id": task_id,
                "state": "queued",
                "queue_position": position,
            },
        )
    except HTTPException:
        if task_dir is not None and not preserve_task_dir:
            shutil.rmtree(task_dir, ignore_errors=True)
        raise
    except OSError as exc:
        if _is_enospc(exc):
            if task_id is not None and task_dir is not None and os.path.isdir(task_dir):
                try:
                    failed_status = make_status(
                        task_id,
                        "failed",
                        progress=None,
                        message="任务接收失败",
                        started_at=None,
                        finished_at=utc_now_iso(),
                        error="服务器磁盘空间不足",
                        result_ready=False,
                    )
                    atomic_write_json(
                        os.path.join(task_dir, "status.json"), failed_status
                    )
                    preserve_task_dir = True
                except Exception:
                    preserve_task_dir = False
            if task_dir is not None and not preserve_task_dir:
                shutil.rmtree(task_dir, ignore_errors=True)
            raise HTTPException(status_code=507, detail="服务器磁盘空间不足")
        if task_dir is not None:
            shutil.rmtree(task_dir, ignore_errors=True)
        raise HTTPException(status_code=500, detail="任务接收失败")
    except Exception:
        if task_dir is not None and not preserve_task_dir:
            shutil.rmtree(task_dir, ignore_errors=True)
        raise HTTPException(status_code=500, detail="任务接收失败")
    finally:
        try:
            await form.close()
        except Exception:
            pass


@app.get("/api/v1/tasks/{remote_task_id}")
def get_task(remote_task_id: str, request: Request):
    status = _read_task_status(remote_task_id)
    if status is None:
        raise HTTPException(status_code=404, detail="task not found")
    return public_status(status)


@app.get("/api/v1/tasks/{remote_task_id}/result")
def get_result(remote_task_id: str, request: Request):
    status = _read_task_status(remote_task_id)
    if status is None:
        raise HTTPException(status_code=404, detail="task not found")
    projected = public_status(status)
    if not projected["result_ready"]:
        raise HTTPException(status_code=409, detail="result not ready")
    zip_path = os.path.join(_task_dir(remote_task_id), "result.zip")
    if not os.path.isfile(zip_path):
        raise HTTPException(status_code=409, detail="result not ready")

    def iter_zip():
        with open(zip_path, "rb") as handle:
            while True:
                block = handle.read(UPLOAD_CHUNK_BYTES)
                if not block:
                    break
                yield block

    return StreamingResponse(
        iter_zip(),
        media_type="application/zip",
        headers={
            "Content-Disposition": 'attachment; filename="{0}_result.zip"'.format(
                remote_task_id
            )
        },
    )


@app.post("/api/v1/tasks/{remote_task_id}/cancel")
def cancel_task(remote_task_id: str, request: Request):
    status = _read_task_status(remote_task_id)
    if status is None:
        raise HTTPException(status_code=404, detail="task not found")
    scheduler = _get_scheduler(request)
    final_status = scheduler.cancel(remote_task_id)
    if final_status is None:
        raise HTTPException(status_code=404, detail="task not found")
    return public_status(final_status)
