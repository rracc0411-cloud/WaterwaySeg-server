"""Shared paths, model registry helpers and atomic JSON state utilities."""

import errno
import json
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path

SERVER_DIR = Path(__file__).resolve().parent
ROOT_DIR = SERVER_DIR.parent
CDSEGNET_DIR = ROOT_DIR / "CDSegNet"
RUNTIME_DIR = ROOT_DIR / "server_runtime"
TASKS_DIR = RUNTIME_DIR / "tasks"
TMP_DIR = RUNTIME_DIR / "tmp"
LOGS_DIR = RUNTIME_DIR / "logs"
MODELS_PATH = SERVER_DIR / "models.json"

REQUIRED_MODEL_FIELDS = (
    "model_id",
    "display_name",
    "version",
    "scene_type",
    "fusion_strategy",
    "class_version",
)

VALID_STATES = (
    "queued",
    "preprocessing",
    "inferring",
    "fusing",
    "completed",
    "failed",
    "cancelled",
)
TERMINAL_STATES = frozenset({"completed", "failed", "cancelled"})


def utc_now_iso():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


ERROR_TEXT_LIMIT = 200


def sanitize_error_text(text, limit=ERROR_TEXT_LIMIT):
    """Collapse an error message into a short single-line summary.

    Tokens are redacted, stack traces / newlines are flattened and the result
    never exceeds ``limit`` characters.
    """
    value = "" if text is None else str(text)
    token = os.environ.get("WATERWAYSEG_API_TOKEN", "")
    if token:
        value = value.replace(token, "***")
    value = re.sub(r"(?i)bearer\s+[A-Za-z0-9._~+/=-]+", "Bearer ***", value)
    value = value.replace("\r", " ").replace("\n", " ").replace("\t", " ")
    value = re.sub(r"\s+", " ", value).strip()
    if not value:
        value = "未知错误"
    if len(value) > limit:
        value = value[: max(1, limit - 1)] + "…"
    return value


def classify_exception(exc):
    """Map an exception to a concise Chinese failure summary (<= 200 chars)."""
    name = type(exc).__name__
    raw = str(exc) if str(exc) else name
    low = raw.lower()
    if isinstance(exc, MemoryError) or "out of memory" in low or "outofmemory" in name.lower():
        return sanitize_error_text("GPU 显存不足（OOM），推理失败")
    if isinstance(exc, OSError) and (
        getattr(exc, "errno", None) == errno.ENOSPC
        or "no space left on device" in low
    ):
        return sanitize_error_text("服务器磁盘空间不足，无法写入任务文件")
    if (
        isinstance(exc, FileNotFoundError)
        or "no such file" in low
        or "weight or config missing" in low
        or "model weight" in low
    ):
        return sanitize_error_text("模型权重或配置文件缺失，无法加载模型")
    if "model not registered" in low:
        return sanitize_error_text("模型未注册，无法启动推理")
    if "model_id mismatch" in low:
        return sanitize_error_text("任务模型标识与注册表不一致")
    if "cuda" in low:
        return sanitize_error_text("GPU 计算错误（CUDA 异常）：" + raw)
    return sanitize_error_text("推理运行异常：" + raw)


def classify_failure_text(text, return_code=None):
    """Classify a worker log tail / exit code into a Chinese failure summary."""
    low = (text or "").lower()
    if "out of memory" in low or "outofmemory" in low:
        return sanitize_error_text("GPU 显存不足（OOM），推理失败")
    if "no space left on device" in low or "enospc" in low:
        return sanitize_error_text("服务器磁盘空间不足，无法写入任务文件")
    if "cuda" in low and any(
        marker in low for marker in ("error", "illegal", "assert", "device-side")
    ):
        return sanitize_error_text("GPU 计算错误（CUDA 异常），推理失败")
    if "no such file" in low and any(
        marker in low for marker in (".pth", ".py", "config", "weight")
    ):
        return sanitize_error_text("模型权重或配置文件缺失，无法加载模型")
    if return_code is not None:
        if return_code in (-9, 137):
            return sanitize_error_text(
                "推理子进程被系统强制终止（疑似显存不足或资源超限，退出码 {0}）".format(
                    return_code
                )
            )
        return sanitize_error_text("推理子进程异常退出（退出码 {0}）".format(return_code))
    return sanitize_error_text("推理运行异常")


def atomic_write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def read_json(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def make_status(
    task_id,
    state,
    progress=None,
    message="",
    started_at=None,
    finished_at=None,
    error=None,
    result_ready=False,
):
    if state not in VALID_STATES:
        raise ValueError("invalid state: {0}".format(state))
    return {
        "remote_task_id": task_id,
        "state": state,
        "progress": progress,
        "message": message,
        "started_at": started_at,
        "finished_at": finished_at,
        "error": error,
        "result_ready": bool(result_ready),
    }


def public_status(status):
    """Project an internal status dict onto the public contract fields."""
    task_id = status.get("remote_task_id")
    state = status.get("state")
    if state not in VALID_STATES:
        state = "failed"
    progress = status.get("progress")
    if progress is not None:
        try:
            progress = float(progress)
        except (TypeError, ValueError):
            progress = None
        if progress is not None and (progress < 0.0 or progress > 1.0):
            progress = None
    result_ready = bool(status.get("result_ready")) and state == "completed"
    if result_ready:
        zip_path = TASKS_DIR / str(task_id) / "result.zip"
        result_ready = zip_path.is_file()
    return {
        "remote_task_id": task_id,
        "state": state,
        "progress": progress,
        "message": status.get("message") or "",
        "started_at": status.get("started_at"),
        "finished_at": status.get("finished_at"),
        "error": status.get("error"),
        "result_ready": result_ready,
    }


def load_models():
    raw = read_json(MODELS_PATH)
    entries = raw.get("models", raw) if isinstance(raw, dict) else raw
    models = []
    for entry in entries:
        item = dict(entry)
        for field in REQUIRED_MODEL_FIELDS:
            value = item.get(field)
            if not isinstance(value, str) or not value.strip():
                raise ValueError("model registry missing field: {0}".format(field))
        weight_path = CDSEGNET_DIR / item["weight_file"]
        config_path = CDSEGNET_DIR / item["config_file"]
        item["weight_path"] = str(weight_path)
        item["config_path"] = str(config_path)
        item["ready"] = bool(weight_path.is_file() and config_path.is_file())
        models.append(item)
    return models


def models_by_id():
    return {entry["model_id"]: entry for entry in load_models()}


def public_model(entry):
    return {
        "model_id": entry["model_id"],
        "display_name": entry["display_name"],
        "version": entry["version"],
        "scene_type": entry["scene_type"],
        "fusion_strategy": entry["fusion_strategy"],
        "class_version": entry["class_version"],
        "ready": bool(entry.get("ready")),
    }
