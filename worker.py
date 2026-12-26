#!/usr/bin/env python
"""Single-task, single-GPU inference worker subprocess."""

import argparse
import os
import sys
import threading
import time
import traceback
import zipfile
from pathlib import Path

sys.dont_write_bytecode = True
SERVER_DIR = Path(__file__).resolve().parent
ROOT_DIR = SERVER_DIR.parent
for _path in (str(ROOT_DIR), str(SERVER_DIR), str(ROOT_DIR / "CDSegNet")):
    if _path not in sys.path:
        sys.path.insert(0, _path)
os.environ.setdefault("TMPDIR", str(ROOT_DIR / "server_runtime" / "tmp"))

from registry import (  # noqa: E402
    atomic_write_json,
    classify_exception,
    make_status,
    models_by_id,
    read_json,
    sanitize_error_text,
    utc_now_iso,
)


class StatusReporter(object):
    def __init__(self, task_id, task_dir, started_at):
        self.task_id = task_id
        self.path = os.path.join(task_dir, "status.json")
        self.started_at = started_at
        self._lock = threading.Lock()
        self._last_state = None
        self._last_write = 0.0
        self._last_progress = None

    def _write(self, state, progress, message, finished_at=None, error=None, result_ready=False):
        if progress is not None:
            progress = max(0.0, min(1.0, float(progress)))
            if self._last_progress is not None and progress < self._last_progress:
                progress = self._last_progress
            progress = round(progress, 4)
            self._last_progress = progress
        if error is not None:
            error = sanitize_error_text(error)
        status = make_status(
            self.task_id,
            state,
            progress=progress,
            message=message,
            started_at=self.started_at,
            finished_at=finished_at,
            error=error,
            result_ready=bool(result_ready),
        )
        atomic_write_json(self.path, status)

    def report(self, state, progress, message):
        with self._lock:
            now = time.monotonic()
            if state != self._last_state or now - self._last_write >= 0.5:
                self._last_state = state
                self._last_write = now
                self._write(state, progress, message)

    def finish(self, state, progress, message, finished_at=None, error=None, result_ready=False):
        with self._lock:
            self._last_state = state
            self._last_write = time.monotonic()
            self._write(
                state,
                progress,
                message,
                finished_at=finished_at or utc_now_iso(),
                error=error,
                result_ready=result_ready,
            )


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-id", required=True)
    parser.add_argument("--task-dir", required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--gpu-id", type=int, required=True)
    parser.add_argument("--gpu-name", default="")
    return parser.parse_args()


def main():
    args = parse_args()
    try:
        existing = read_json(os.path.join(args.task_dir, "status.json"))
        started_at = existing.get("started_at") or utc_now_iso()
    except (OSError, ValueError):
        started_at = utc_now_iso()
    reporter = StatusReporter(args.task_id, args.task_dir, started_at)
    try:
        request_meta = read_json(os.path.join(args.task_dir, "request_meta.json"))
        entry = models_by_id().get(args.model_id)
        if entry is None:
            raise RuntimeError("model not registered")
        if not entry.get("ready"):
            raise RuntimeError("model weight or config missing")
        if request_meta.get("model_id") != entry["model_id"]:
            raise RuntimeError("model_id mismatch")
        meta_for_run = dict(request_meta)
        meta_for_run["remote_task_id"] = args.task_id

        from pipelines import run_inference

        result_meta, label_path = run_inference(
            args.task_dir,
            meta_for_run,
            entry,
            args.gpu_id,
            args.gpu_name,
            reporter.report,
        )
        reporter.report("fusing", 0.99, "写出结果包")
        meta_path = os.path.join(args.task_dir, "result_meta.json")
        atomic_write_json(meta_path, result_meta)
        zip_tmp = os.path.join(args.task_dir, "result.zip.tmp")
        zip_final = os.path.join(args.task_dir, "result.zip")
        with zipfile.ZipFile(zip_tmp, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.write(label_path, arcname="labels.npy")
            archive.write(meta_path, arcname="result_meta.json")
        os.replace(zip_tmp, zip_final)
        reporter.finish("completed", 1.0, "推理完成", result_ready=True)
        return 0
    except Exception as exc:
        traceback.print_exc()
        error_text = classify_exception(exc)
        try:
            reporter.finish(
                "failed",
                None,
                "推理失败",
                error=error_text,
                result_ready=False,
            )
        except Exception:
            traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
