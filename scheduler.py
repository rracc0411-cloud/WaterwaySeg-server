"""Multi-GPU concurrent task scheduler with nvidia-smi watchdog.

The FastAPI main process never initialises CUDA.  This module spawns
isolated worker subprocesses with ``CUDA_VISIBLE_DEVICES`` pinned to the
selected physical GPU so GPU memory is fully released when each worker
exits.  Up to ``WATERWAYSEG_MAX_CONCURRENT`` physical GPUs may be occupied
at the same time; each physical GPU index is exclusively owned by at most
one active worker.
"""

import os
import subprocess
import sys
import threading
import time
import traceback
from collections import deque

try:
    from .registry import (
        LOGS_DIR,
        ROOT_DIR,
        SERVER_DIR,
        TASKS_DIR,
        TMP_DIR,
        TERMINAL_STATES,
        atomic_write_json,
        classify_failure_text,
        make_status,
        read_json,
        sanitize_error_text,
        utc_now_iso,
    )
except ImportError:  # pragma: no cover - direct script execution
    from registry import (
        LOGS_DIR,
        ROOT_DIR,
        SERVER_DIR,
        TASKS_DIR,
        TMP_DIR,
        TERMINAL_STATES,
        atomic_write_json,
        classify_failure_text,
        make_status,
        read_json,
        sanitize_error_text,
        utc_now_iso,
    )

WAITING_GPU_MESSAGE = "等待可用 GPU（当前无满足空闲显存阈值的显卡）"
GPU_QUERY_FIELDS = "index,name,memory.total,memory.free,utilization.gpu"
GPU_DRIVER_ERROR_DETAIL = "GPU 驱动异常，无法查询显卡状态"
DEFAULT_MAX_CONCURRENT = 2


class GpuQueryError(RuntimeError):
    """Raised when nvidia-smi cannot query GPU state (driver failure)."""


def _parse_allowed_gpus(raw):
    if raw is None or not str(raw).strip():
        return None
    allowed = set()
    for token in str(raw).replace(";", ",").split(","):
        token = token.strip()
        if not token:
            continue
        allowed.add(int(token))
    return allowed or None


def _parse_max_concurrent(raw, allowed_gpus):
    try:
        value = int(str(raw).strip())
    except (TypeError, ValueError):
        value = DEFAULT_MAX_CONCURRENT
    if value < 1:
        value = 1
    if allowed_gpus is not None:
        value = min(value, max(1, len(allowed_gpus)))
    return value


class TaskScheduler:
    def __init__(
        self,
        tasks_dir=TASKS_DIR,
        logs_dir=LOGS_DIR,
        tmp_dir=TMP_DIR,
        server_dir=SERVER_DIR,
        root_dir=ROOT_DIR,
        allowed_gpus=None,
        min_free_gpu_mb=None,
        poll_sec=None,
        nvidia_smi=None,
        python_executable=None,
        max_concurrent=None,
    ):
        self.tasks_dir = str(tasks_dir)
        self.logs_dir = str(logs_dir)
        self.tmp_dir = str(tmp_dir)
        self.server_dir = str(server_dir)
        self.root_dir = str(root_dir)
        self.allowed_gpus = (
            allowed_gpus
            if allowed_gpus is not None
            else _parse_allowed_gpus(os.environ.get("WATERWAYSEG_ALLOWED_GPUS", ""))
        )
        if isinstance(self.allowed_gpus, str):
            self.allowed_gpus = _parse_allowed_gpus(self.allowed_gpus)
        self.min_free_gpu_mb = int(
            min_free_gpu_mb
            if min_free_gpu_mb is not None
            else os.environ.get("WATERWAYSEG_MIN_FREE_GPU_MB", "4096")
        )
        self.poll_sec = float(
            poll_sec
            if poll_sec is not None
            else os.environ.get("WATERWAYSEG_GPU_POLL_SEC", "3.0")
        )
        self.nvidia_smi = (
            nvidia_smi
            if nvidia_smi is not None
            else os.environ.get("WATERWAYSEG_NVIDIA_SMI", "nvidia-smi")
        )
        self.python_executable = python_executable or sys.executable
        raw_max_concurrent = (
            max_concurrent
            if max_concurrent is not None
            else os.environ.get("WATERWAYSEG_MAX_CONCURRENT", str(DEFAULT_MAX_CONCURRENT))
        )
        self.max_concurrent = _parse_max_concurrent(
            raw_max_concurrent, self.allowed_gpus
        )

        self._lock = threading.RLock()
        self._queue = deque()
        # gpu_index -> active worker record
        self.active_workers = {}
        self._stop_event = threading.Event()
        self._thread = None

    # ------------------------------------------------------------------ state
    def _status_path(self, task_id):
        return os.path.join(self.tasks_dir, task_id, "status.json")

    def _read_status(self, task_id):
        try:
            return read_json(self._status_path(task_id))
        except (OSError, ValueError):
            return None

    def _write_status(self, task_id, status):
        atomic_write_json(self._status_path(task_id), status)

    # ------------------------------------------------------------------ gpus
    def query_gpus(self):
        cmd = [
            self.nvidia_smi,
            "--query-gpu=" + GPU_QUERY_FIELDS,
            "--format=csv,noheader,nounits",
        ]
        try:
            result = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                universal_newlines=True,
                timeout=10,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise GpuQueryError(str(exc))
        if result.returncode != 0:
            raise GpuQueryError(
                "nvidia-smi exited with code {0}".format(result.returncode)
            )
        gpus = []
        for line in result.stdout.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                index_token, rest = line.split(",", 1)
                name, total_s, free_s, util_s = rest.rsplit(",", 3)
                gpu = {
                    "index": int(index_token.strip()),
                    "name": name.strip(),
                    "memory_total_mb": int(round(float(total_s.strip()))),
                    "memory_free_mb": int(round(float(free_s.strip()))),
                    "utilization": float(util_s.strip()),
                }
            except (ValueError, IndexError):
                continue
            if self.allowed_gpus is not None and gpu["index"] not in self.allowed_gpus:
                continue
            gpus.append(gpu)
        if not gpus and not result.stdout.strip():
            raise GpuQueryError("nvidia-smi returned no GPU rows")
        return gpus

    def select_gpu(self, gpus, occupied=None):
        occupied = occupied or set()
        candidates = [
            gpu
            for gpu in gpus
            if gpu["index"] not in occupied
            and gpu["memory_free_mb"] >= self.min_free_gpu_mb
        ]
        if not candidates:
            return None
        candidates.sort(
            key=lambda gpu: (
                -gpu["memory_free_mb"],
                gpu["utilization"],
                gpu["index"],
            )
        )
        return candidates[0]

    def most_free_gpu(self, gpus):
        if not gpus:
            return None
        return sorted(
            gpus,
            key=lambda gpu: (
                -gpu["memory_free_mb"],
                gpu["utilization"],
                gpu["index"],
            ),
        )[0]

    # ------------------------------------------------------------- lifecycle
    def start(self):
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._loop, name="waterwayseg-scheduler", daemon=True
            )
            self._thread.start()

    def _terminate_proc(self, proc):
        if proc.poll() is None:
            try:
                proc.terminate()
            except OSError:
                pass
            deadline = time.monotonic() + 5.0
            while proc.poll() is None and time.monotonic() < deadline:
                time.sleep(0.05)
            if proc.poll() is None:
                try:
                    proc.kill()
                except OSError:
                    pass
                try:
                    proc.wait(timeout=5.0)
                except Exception:
                    pass
        else:
            try:
                proc.wait(timeout=1.0)
            except Exception:
                pass

    def shutdown(self):
        self._stop_event.set()
        with self._lock:
            active_snapshot = list(self.active_workers.values())
        for active in active_snapshot:
            self._terminate_proc(active["proc"])
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=5.0)

    # --------------------------------------------------------------- queries
    def queue_size(self):
        with self._lock:
            return len(self._queue)

    def active_task_id(self):
        with self._lock:
            for active in self.active_workers.values():
                status = self._read_status(active["task_id"])
                if status is None or status.get("state") not in TERMINAL_STATES:
                    return active["task_id"]
            return None

    # ------------------------------------------------------------- enqueue
    def enqueue(self, task_id):
        with self._lock:
            self._queue.append(task_id)
            return len(self._queue)

    # ------------------------------------------------------------- dispatch
    def _launch_locked(self, task_id, status, gpu):
        task_dir = os.path.join(self.tasks_dir, task_id)
        try:
            meta = read_json(os.path.join(task_dir, "request_meta.json"))
            model_id = meta["model_id"]
        except (OSError, ValueError, KeyError):
            status.update(
                state="failed",
                progress=None,
                message="任务元数据缺失",
                finished_at=utc_now_iso(),
                error="任务元数据缺失，无法读取 request_meta.json",
                result_ready=False,
            )
            self._write_status(task_id, status)
            return

        status.update(
            state="preprocessing",
            progress=0.01,
            message="已分配 GPU {0}，启动推理子进程".format(gpu["index"]),
            started_at=utc_now_iso(),
            finished_at=None,
            error=None,
            result_ready=False,
        )
        self._write_status(task_id, status)

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu["index"])
        env["TMPDIR"] = self.tmp_dir
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        pythonpath_parts = [
            self.root_dir,
            self.server_dir,
            os.path.join(self.root_dir, "CDSegNet"),
        ]
        existing = env.get("PYTHONPATH", "")
        if existing:
            pythonpath_parts.append(existing)
        env["PYTHONPATH"] = os.pathsep.join(pythonpath_parts)

        cmd = [
            self.python_executable,
            os.path.join(self.server_dir, "worker.py"),
            "--task-id",
            task_id,
            "--task-dir",
            task_dir,
            "--model-id",
            model_id,
            "--gpu-id",
            str(gpu["index"]),
            "--gpu-name",
            gpu["name"],
        ]
        os.makedirs(self.logs_dir, exist_ok=True)
        log_path = os.path.join(self.logs_dir, "worker_{0}.log".format(task_id))
        try:
            log_handle = open(log_path, "ab")
            try:
                proc = subprocess.Popen(
                    cmd,
                    cwd=self.root_dir,
                    env=env,
                    stdout=log_handle,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            finally:
                log_handle.close()
        except Exception as exc:
            status.update(
                state="failed",
                progress=None,
                message="推理子进程启动失败",
                finished_at=utc_now_iso(),
                error=sanitize_error_text(
                    "推理子进程启动失败：{0}".format(exc)
                ),
                result_ready=False,
            )
            self._write_status(task_id, status)
            return

        self.active_workers[int(gpu["index"])] = {
            "task_id": task_id,
            "proc": proc,
            "gpu": gpu,
            "cancel_requested": False,
            "log_path": log_path,
        }

    @staticmethod
    def _read_log_tail(path, max_bytes=32768):
        if not path:
            return ""
        try:
            with open(path, "rb") as handle:
                handle.seek(0, os.SEEK_END)
                size = handle.tell()
                handle.seek(max(0, size - max_bytes))
                data = handle.read()
            return data.decode("utf-8", "replace")
        except OSError:
            return ""

    def _finish_active(self, gpu_index, active):
        task_id = active["task_id"]
        proc = active["proc"]
        return_code = proc.poll()
        log_text = self._read_log_tail(active.get("log_path"))
        with self._lock:
            if self.active_workers.get(gpu_index) is active:
                del self.active_workers[gpu_index]
            status = self._read_status(task_id) or make_status(task_id, "failed")
            cancel_requested = active["cancel_requested"]
            if cancel_requested:
                if status.get("state") != "cancelled":
                    status.update(
                        state="cancelled",
                        message="已取消",
                        finished_at=utc_now_iso(),
                        error=None,
                        result_ready=False,
                    )
                    self._write_status(task_id, status)
                return
            if status.get("state") == "completed":
                zip_path = os.path.join(self.tasks_dir, task_id, "result.zip")
                if os.path.isfile(zip_path):
                    changed = False
                    if not status.get("result_ready"):
                        status["result_ready"] = True
                        changed = True
                    if not status.get("finished_at"):
                        status["finished_at"] = utc_now_iso()
                        changed = True
                    if changed:
                        self._write_status(task_id, status)
                else:
                    status.update(
                        state="failed",
                        message="结果文件缺失",
                        finished_at=status.get("finished_at") or utc_now_iso(),
                        error="结果文件缺失，未能生成 result.zip",
                        result_ready=False,
                    )
                    self._write_status(task_id, status)
                return
            if status.get("state") != "failed":
                error_text = classify_failure_text(log_text, return_code)
                status.update(
                    state="failed",
                    progress=None,
                    message="推理失败",
                    finished_at=utc_now_iso(),
                    error=error_text,
                    result_ready=False,
                )
                self._write_status(task_id, status)
            else:
                existing_error = status.get("error")
                if existing_error:
                    error_text = sanitize_error_text(existing_error)
                else:
                    error_text = classify_failure_text(log_text, return_code)
                status["error"] = error_text
                if not status.get("message"):
                    status["message"] = "推理失败"
                if not status.get("finished_at"):
                    status["finished_at"] = utc_now_iso()
                status["result_ready"] = False
                self._write_status(task_id, status)

    def _reap_finished(self):
        with self._lock:
            snapshot = list(self.active_workers.items())
        for gpu_index, active in snapshot:
            if active["proc"].poll() is not None:
                self._finish_active(gpu_index, active)

    def _tick(self):
        self._reap_finished()
        with self._lock:
            if len(self.active_workers) >= self.max_concurrent:
                return
            while self._queue:
                candidate = self._queue[0]
                status = self._read_status(candidate)
                if status is None or status.get("state") != "queued":
                    self._queue.popleft()
                    continue
                break
            if not self._queue:
                return

        try:
            gpus = self.query_gpus()
        except GpuQueryError:
            gpus = []

        while True:
            with self._lock:
                if len(self.active_workers) >= self.max_concurrent:
                    return
                while self._queue:
                    candidate = self._queue[0]
                    status = self._read_status(candidate)
                    if status is None or status.get("state") != "queued":
                        self._queue.popleft()
                        continue
                    break
                if not self._queue:
                    return
                task_id = self._queue[0]
                status = self._read_status(task_id)
                if status is None or status.get("state") != "queued":
                    self._queue.popleft()
                    continue
                occupied = set(self.active_workers.keys())
                selected = self.select_gpu(gpus, occupied)
                if selected is None:
                    if (
                        status.get("message") != WAITING_GPU_MESSAGE
                        or status.get("progress") is not None
                        or status.get("result_ready")
                    ):
                        status.update(
                            state="queued",
                            progress=None,
                            message=WAITING_GPU_MESSAGE,
                            finished_at=None,
                            error=None,
                            result_ready=False,
                        )
                        self._write_status(task_id, status)
                    return
                self._queue.popleft()
                self._launch_locked(task_id, status, selected)

    def _loop(self):
        while not self._stop_event.is_set():
            try:
                self._tick()
            except Exception:
                traceback.print_exc()
            with self._lock:
                has_active = bool(self.active_workers)
            interval = 0.2 if has_active else max(0.05, self.poll_sec)
            self._stop_event.wait(interval)

    # ---------------------------------------------------------------- cancel
    def cancel(self, task_id):
        target_gpu = None
        active = None
        with self._lock:
            if task_id in self._queue:
                self._queue.remove(task_id)
                status = self._read_status(task_id) or make_status(task_id, "queued")
                if status.get("state") not in TERMINAL_STATES:
                    status.update(
                        state="cancelled",
                        message="已取消",
                        finished_at=utc_now_iso(),
                        error=None,
                        result_ready=False,
                    )
                    self._write_status(task_id, status)
                return status
            for gpu_index, record in self.active_workers.items():
                if record["task_id"] == task_id:
                    target_gpu = gpu_index
                    active = record
                    record["cancel_requested"] = True
                    break
        if active is None:
            return self._read_status(task_id)

        self._terminate_proc(active["proc"])

        with self._lock:
            status = self._read_status(task_id) or make_status(task_id, "cancelled")
            status.update(
                state="cancelled",
                message="已取消",
                finished_at=utc_now_iso(),
                error=None,
                result_ready=False,
            )
            self._write_status(task_id, status)
            if target_gpu is not None and self.active_workers.get(target_gpu) is active:
                del self.active_workers[target_gpu]
        return status
