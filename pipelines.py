"""Streaming inference cores for the two frozen CDSegNet models.

Contract highlights implemented here:
- Public coordinates are already normalized by the client (no axis_transform).
- ``coord64 = coords.astype(float64) + origin_xyz``.
- Underwater 5-class: PCA sliding windows (200/100/min 100), global probability
  accumulation with equal-weight averaging over occurrences, uncovered -> 255.
- Above-water 9-class: general 25 m grid anchored at the normalized global
  min_xy, per-tile streaming inference, sparse tiles (<100 effective voxels)
  stay 255, tensors are released after each tile.
"""

import copy
import os
import queue
import sys
import threading
import time
from collections import OrderedDict

import numpy as np

DUMMY_COLOR = 127
WINDOW_SIZE = 200.0
WINDOW_STRIDE = 100.0
MIN_WINDOW_POINTS = 100
TILE_SIZE = 25.0
EFFECTIVE_GRID_SIZE = 0.1
MIN_EFFECTIVE_VOXELS = 100
SCAN_CHUNK_ROWS = 2_000_000
DEFAULT_MAX_VOXEL_PASSES = 16
PREFETCH_QUEUE_SIZE = 2


def read_max_voxel_passes():
    raw = os.environ.get(
        "WATERWAYSEG_MAX_VOXEL_PASSES", str(DEFAULT_MAX_VOXEL_PASSES)
    )
    try:
        value = int(str(raw).strip())
    except (TypeError, ValueError):
        value = DEFAULT_MAX_VOXEL_PASSES
    return max(0, value)


def plan_voxel_inheritance(count, offsets, idx_sort, effective_passes, sample_rng):
    """Plan deterministic capped-pass sampling + same-voxel inheritance.

    Returns ``None`` when no voxel has more points than ``effective_passes``.
    Otherwise oversized voxels (count > effective_passes) get a uniformly
    sampled, order-free subset of ``effective_passes`` points; all remaining
    points of those voxels are returned so fusion can inherit the voxel mean.
    """
    max_count = int(count.max()) if count.size else 0
    if effective_passes <= 0 or max_count <= effective_passes:
        return None
    over_mask = count > effective_passes
    over_voxels = np.flatnonzero(over_mask)
    num_over = int(over_voxels.size)
    if num_over == 0:
        return None
    over_rank = np.full(count.size, -1, dtype=np.int64)
    over_rank[over_voxels] = np.arange(num_over, dtype=np.int64)
    chosen_pos = np.empty((num_over, effective_passes), dtype=np.int64)
    for rank, voxel in enumerate(over_voxels):
        start = int(offsets[voxel])
        c = int(count[voxel])
        local = sample_rng.choice(c, size=effective_passes, replace=False)
        chosen_pos[rank] = start + local
    chosen_orig = np.ascontiguousarray(idx_sort[chosen_pos])
    voxel_of_pos = np.repeat(
        np.arange(count.size, dtype=np.int32), count.astype(np.int64)
    )
    is_chosen_pos = np.zeros(idx_sort.size, dtype=bool)
    is_chosen_pos[chosen_pos.ravel()] = True
    unsampled_pos = np.flatnonzero(over_mask[voxel_of_pos] & ~is_chosen_pos)
    unsampled_orig = np.ascontiguousarray(idx_sort[unsampled_pos])
    unsampled_voxel_rank = np.ascontiguousarray(
        over_rank[voxel_of_pos[unsampled_pos]]
    )
    return {
        "over_mask": over_mask,
        "over_rank": over_rank,
        "chosen_orig": chosen_orig,
        "unsampled_orig": unsampled_orig,
        "unsampled_voxel_rank": unsampled_voxel_rank,
        "num_over": num_over,
    }


def select_voxel_pass_indices(count, offsets, idx_sort, inheritance, pass_index):
    """Select one point per non-empty 0.1 m voxel for one capped voting pass.

    Small voxels (``count <= effective_passes``) cycle ``pts[p % count]`` so
    every pass keeps the complete 3D scene context; stacked voxels
    (``count > effective_passes``) use their fixed-seed sample ``sampled[p]``.
    """
    if count.size == 0:
        return np.empty(0, dtype=np.int64)
    if inheritance is None:
        return idx_sort[offsets + (pass_index % count)]
    selected = np.empty(count.size, dtype=np.int64)
    is_over = inheritance["over_mask"]
    if np.any(~is_over):
        small = np.flatnonzero(~is_over)
        selected[small] = idx_sort[offsets[small] + (pass_index % count[small])]
    if np.any(is_over):
        over_v = np.flatnonzero(is_over)
        ranks = inheritance["over_rank"][over_v]
        selected[over_v] = inheritance["chosen_orig"][ranks, pass_index]
    return selected


class Timer(object):
    def __init__(self):
        self.preprocess = 0.0
        self.inference = 0.0
        self.fusion = 0.0


class _PrefetchDone(object):
    pass


class _PrefetchError(object):
    def __init__(self, exc):
        self.exc = exc


class _PrefetchStream(object):
    """Single background CPU prefetch thread with a bounded queue."""

    def __init__(self, source, maxsize=PREFETCH_QUEUE_SIZE):
        self._source = source
        self._queue = queue.Queue(maxsize=max(1, int(maxsize)))
        self._stop = threading.Event()
        self._closed = False
        self._thread = threading.Thread(
            target=self._run, name="waterwayseg-prefetch", daemon=True
        )
        self._thread.start()

    def _put(self, item):
        while not self._stop.is_set():
            try:
                self._queue.put(item, timeout=0.1)
                return True
            except queue.Full:
                continue
        return False

    def _run(self):
        try:
            for item in self._source:
                if self._stop.is_set():
                    return
                if not self._put(item):
                    return
            self._put(_PrefetchDone())
        except BaseException as exc:  # noqa: BLE001 - propagate to consumer
            if self._stop.is_set():
                return
            self._put(_PrefetchError(exc))

    def __iter__(self):
        return self

    def __next__(self):
        while True:
            try:
                item = self._queue.get(timeout=0.5)
                break
            except queue.Empty:
                if not self._thread.is_alive() and self._queue.empty():
                    raise StopIteration
                continue
        if isinstance(item, _PrefetchDone):
            self.close()
            raise StopIteration
        if isinstance(item, _PrefetchError):
            self.close()
            raise item.exc
        return item

    def close(self):
        if self._closed:
            return
        self._closed = True
        self._stop.set()
        try:
            while True:
                self._queue.get_nowait()
        except queue.Empty:
            pass
        thread = self._thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=5.0)


class PointsStore(object):
    """Read-only memmap view over the contract ``points.bin`` layout."""

    def __init__(self, task_dir, identity, origin_xyz, has_rgb):
        self.valid_count = int(identity["valid_count"])
        self.has_rgb = bool(has_rgb)
        self.origin = np.asarray(origin_xyz, dtype=np.float64)
        path = os.path.join(task_dir, "points.bin")
        self.coords = np.memmap(
            path, dtype="<f4", mode="r", shape=(self.valid_count, 3), offset=0
        )
        if self.has_rgb:
            offset = self.valid_count * 12
            self.rgb = np.memmap(
                path,
                dtype=np.uint8,
                mode="r",
                shape=(self.valid_count, 3),
                offset=offset,
            )
        else:
            self.rgb = None


def centered_grid_coord(coord, grid_size=EFFECTIVE_GRID_SIZE):
    """Reproduce preprocess_uav11cls.centered_grid_coord exactly."""
    centered = coord.copy()
    x_min, y_min, z_min = centered.min(axis=0)
    x_max, y_max, _ = centered.max(axis=0)
    centered -= [(x_min + x_max) / 2, (y_min + y_max) / 2, z_min]
    grid_coord = np.floor(centered / np.array(grid_size)).astype(np.int64)
    grid_coord -= grid_coord.min(axis=0)
    return grid_coord


def fnv_hash_vec(grid_coord):
    """Reproduce GridSample(hash_type='fnv') / preprocess_uav11cls.fnv_hash_vec."""
    values = grid_coord.astype(np.uint64, copy=True)
    hashed = np.full(
        values.shape[0], np.uint64(14695981039346656037), dtype=np.uint64
    )
    for index in range(values.shape[1]):
        hashed *= np.uint64(1099511628211)
        hashed = np.bitwise_xor(hashed, values[:, index])
    return hashed


def effective_voxel_count(coord):
    return int(np.unique(fnv_hash_vec(centered_grid_coord(coord))).size)


def compute_principal_axis_xy(coord64):
    """PCA window axis with the sign rule of preprocess_underwater_5cls.py:93-103."""
    xy = coord64[:, :2]
    mean_xy = xy.mean(axis=0, dtype=np.float64)
    centered = xy - mean_xy
    covariance = centered.T @ centered / max(len(centered) - 1, 1)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    axis = eigenvectors[:, int(np.argmax(eigenvalues))]
    if axis[0] < 0 or (axis[0] == 0 and axis[1] < 0):
        axis = -axis
    return mean_xy, axis


class InferenceEngine(object):
    def __init__(
        self,
        cfg,
        model,
        timer,
        max_voxel_passes=DEFAULT_MAX_VOXEL_PASSES,
        sample_rng=None,
    ):
        from pointcept.datasets.transform import Compose, TRANSFORMS

        self.cfg = cfg
        self.model = model
        self.timer = timer
        self.max_voxel_passes = int(max_voxel_passes)
        self.legacy_passes = self.max_voxel_passes <= 0
        self.sample_rng = (
            sample_rng if sample_rng is not None else np.random.RandomState(0)
        )
        test_cfg = cfg.data.test
        self.initial_transform = Compose(copy.deepcopy(test_cfg.transform))
        tc = test_cfg.test_cfg
        self.voxelize = (
            TRANSFORMS.build(copy.deepcopy(tc.voxelize)) if "voxelize" in tc else None
        )
        self.crop = (
            TRANSFORMS.build(copy.deepcopy(tc.crop))
            if "crop" in tc and tc.crop is not None
            else None
        )
        self.post_transform = Compose(copy.deepcopy(tc.post_transform))
        self.aug_pipelines = [
            Compose(copy.deepcopy(aug)) for aug in tc.aug_transform
        ]
        self.noise_level = getattr(cfg, "noise_level", None)
        self.num_classes = int(cfg.data.num_classes)

    def prepare_unit(self, local_coord, color):
        data = {
            "coord": np.ascontiguousarray(local_coord, dtype=np.float32),
            "color": np.ascontiguousarray(color, dtype=np.uint8),
        }
        data = self.initial_transform(data)
        states = []
        for aug in self.aug_pipelines:
            aug_data = aug(copy.deepcopy(data))
            states.append(self._prepare_voxel_state(aug_data))
        return states

    def _prepare_voxel_state(self, data_dict):
        voxelize = self.voxelize
        if voxelize is None:
            return {
                "data": data_dict,
                "voxelize": None,
                "pass_count": 1,
                "max_count": 1,
                "effective_passes": 1,
                "legacy_passes": self.legacy_passes,
                "inheritance": None,
            }
        coord = data_dict["coord"]
        scaled_coord = coord / np.array(voxelize.grid_size)
        grid_coord = np.floor(scaled_coord).astype(int)
        min_coord = grid_coord.min(0)
        grid_coord -= min_coord
        scaled_coord -= min_coord
        min_coord = min_coord * np.array(voxelize.grid_size)
        key = voxelize.hash(grid_coord)
        idx_sort = np.argsort(key)
        key_sort = key[idx_sort]
        _, inverse, count = np.unique(key_sort, return_inverse=True, return_counts=True)
        count = np.asarray(count, dtype=np.int64)
        count_offsets = np.cumsum(np.insert(count, 0, 0)[0:-1])
        max_count = int(count.max()) if count.size else 0
        if self.legacy_passes:
            effective_passes = max_count
        else:
            effective_passes = min(max_count, self.max_voxel_passes)
        inheritance = None
        if not self.legacy_passes:
            inheritance = plan_voxel_inheritance(
                count, count_offsets, idx_sort, effective_passes, self.sample_rng
            )
        if voxelize.return_inverse:
            data_dict["inverse"] = np.zeros_like(inverse)
            data_dict["inverse"][idx_sort] = inverse
        state = {
            "data": data_dict,
            "voxelize": voxelize,
            "idx_sort": idx_sort,
            "count": count,
            "count_offsets": count_offsets,
            "pass_count": max_count,
            "max_count": max_count,
            "effective_passes": effective_passes,
            "legacy_passes": self.legacy_passes,
            "inheritance": inheritance,
            "occupied_voxels": int(count.size),
            "grid_coord": grid_coord,
            "min_coord": min_coord,
        }
        if voxelize.return_displacement:
            displacement = scaled_coord - grid_coord - 0.5
            if voxelize.project_displacement:
                displacement = np.sum(
                    displacement * data_dict["normal"], axis=-1, keepdims=True
                )
            state["displacement"] = displacement
        return state

    def estimate_fragments(self, states):
        point_max = getattr(self.crop, "point_max", None)
        total = 0
        for state in states:
            if state["voxelize"] is None:
                total += 1
                continue
            pass_count = int(state.get("effective_passes", state["pass_count"]))
            if point_max:
                per_pass = max(1, int(np.ceil(state["occupied_voxels"] / float(point_max))))
            else:
                per_pass = 1
            total += pass_count * per_pass
        return max(1, total)

    def _crop_and_post(self, data_part):
        cropped = self.crop(data_part) if self.crop is not None else [data_part]
        return [self.post_transform(part) for part in cropped]

    def _make_pass_data_part(self, state, voxelize, data_dict, idx_part):
        data_part = {"index": idx_part}
        if voxelize.return_grid_coord:
            data_part["grid_coord"] = state["grid_coord"][idx_part]
        if voxelize.return_min_coord:
            data_part["min_coord"] = state["min_coord"].reshape([1, 3])
        if voxelize.return_displacement:
            data_part["displacement"] = state["displacement"][idx_part]
        for key_name in data_dict.keys():
            if key_name in voxelize.keys:
                data_part[key_name] = data_dict[key_name][idx_part]
            else:
                data_part[key_name] = data_dict[key_name]
        return data_part

    def iter_unit_fragments(self, states):
        """Yield ``("pass", seq, n_fragments)`` then ``("fragment", frag)`` events."""
        pass_seq = 0
        for state in states:
            voxelize = state["voxelize"]
            data_dict = state["data"]
            if voxelize is None:
                t0 = time.perf_counter()
                data_part = dict(data_dict)
                data_part["index"] = np.arange(data_dict["coord"].shape[0])
                fragments = self._crop_and_post(data_part)
                self.timer.preprocess += time.perf_counter() - t0
                yield ("pass", pass_seq, len(fragments))
                pass_seq += 1
                for fragment in fragments:
                    yield ("fragment", fragment)
                del fragments
                continue
            count = state["count"]
            offsets = state["count_offsets"]
            idx_sort = state["idx_sort"]
            if state["legacy_passes"]:
                pass_count = state["max_count"]
                for pass_index in range(pass_count):
                    t0 = time.perf_counter()
                    idx_select = offsets + pass_index % count
                    idx_part = idx_sort[idx_select]
                    data_part = self._make_pass_data_part(
                        state, voxelize, data_dict, idx_part
                    )
                    fragments = self._crop_and_post(data_part)
                    self.timer.preprocess += time.perf_counter() - t0
                    del data_part
                    yield ("pass", pass_seq, len(fragments))
                    pass_seq += 1
                    for fragment in fragments:
                        yield ("fragment", fragment)
                    del fragments
                continue
            effective_passes = int(state["effective_passes"])
            inheritance = state.get("inheritance")
            occupied_voxels = int(count.size)
            for pass_index in range(effective_passes):
                t0 = time.perf_counter()
                if occupied_voxels == 0:
                    self.timer.preprocess += time.perf_counter() - t0
                    yield ("pass", pass_seq, 0)
                    pass_seq += 1
                    continue
                idx_part = select_voxel_pass_indices(
                    count, offsets, idx_sort, inheritance, pass_index
                )
                data_part = self._make_pass_data_part(
                    state, voxelize, data_dict, idx_part
                )
                fragments = self._crop_and_post(data_part)
                self.timer.preprocess += time.perf_counter() - t0
                del data_part
                yield ("pass", pass_seq, len(fragments))
                pass_seq += 1
                for fragment in fragments:
                    yield ("fragment", fragment)
                del fragments


def _forward_fragment(engine, fragment, prob_sum, occurrence, index_map=None):
    import torch
    from pointcept.datasets.utils import collate_fn

    t0 = time.perf_counter()
    input_dict = collate_fn([fragment])
    for key, value in input_dict.items():
        if isinstance(value, torch.Tensor):
            input_dict[key] = value.cuda(non_blocking=True)
    index_part = input_dict["index"].long()
    with torch.no_grad():
        logits = engine.model.inference(
            input_dict, eval=False, noise_level=engine.noise_level
        )["seg_logits"]
        probs = torch.nn.functional.softmax(logits.float(), dim=-1)
        target = index_part if index_map is None else index_map[index_part]
        prob_sum.index_add_(0, target, probs)
        occurrence.index_add_(
            0, target, torch.ones_like(target, dtype=torch.int32)
        )
    del input_dict, index_part, logits, probs, fragment
    engine.timer.inference += time.perf_counter() - t0


def _apply_voxel_inheritance(engine, states, prob_sum, occurrence):
    """Propagate equal-weight voxel-mean probabilities to unsampled points."""
    import torch

    device = prob_sum.device
    for state in states:
        inheritance = state.get("inheritance")
        if not inheritance:
            continue
        num_over = int(inheritance.get("num_over", 0))
        if num_over <= 0:
            continue
        chosen = torch.from_numpy(
            np.ascontiguousarray(inheritance["chosen_orig"], dtype=np.int64)
        ).to(device=device)
        chosen_probs = prob_sum[chosen]
        chosen_occ = occurrence[chosen].clamp(min=1).unsqueeze(-1).float()
        voxel_mean = (chosen_probs / chosen_occ).mean(dim=1)
        unsampled_orig = inheritance["unsampled_orig"]
        if unsampled_orig.size == 0:
            continue
        unsampled = torch.from_numpy(
            np.ascontiguousarray(unsampled_orig, dtype=np.int64)
        ).to(device=device)
        ranks = torch.from_numpy(
            np.ascontiguousarray(inheritance["unsampled_voxel_rank"], dtype=np.int64)
        ).to(device=device)
        prob_sum.index_add_(0, unsampled, voxel_mean[ranks])
        occurrence.index_add_(
            0, unsampled, torch.ones_like(unsampled, dtype=torch.int32)
        )


def _consume_unit_events(engine, states, on_fragment, progress_cb, base, span):
    """Consume prefetched pass/fragment events with exact pass-based progress."""
    total_passes = sum(
        max(1, int(state.get("effective_passes", 1))) for state in states
    )
    if total_passes <= 0:
        total_passes = 1
    stream = _PrefetchStream(
        engine.iter_unit_fragments(states), maxsize=PREFETCH_QUEUE_SIZE
    )
    current_pass = 0
    pass_total_frags = 1
    pass_seen = 0
    try:
        for event in stream:
            if event[0] == "pass":
                _, pass_seq, n_frags = event
                current_pass = int(pass_seq)
                pass_total_frags = max(1, int(n_frags))
                pass_seen = 0
                if span > 0.0:
                    frac = min(1.0, current_pass / float(total_passes))
                    progress_cb(
                        "inferring", min(0.94, base + span * frac), "推理中"
                    )
                continue
            fragment = event[1]
            on_fragment(fragment)
            pass_seen += 1
            if span > 0.0:
                frac = min(
                    1.0,
                    (current_pass + min(1.0, pass_seen / float(pass_total_frags)))
                    / float(total_passes),
                )
                progress_cb(
                    "inferring", min(0.94, base + span * frac), "推理中"
                )
            del fragment
    finally:
        stream.close()


def _run_underwater_5cls(store, engine, timer, progress_cb):
    import torch

    n_valid = store.valid_count
    origin = store.origin
    t_plan = time.perf_counter()
    coord64 = store.coords.astype(np.float64) + origin
    mean_xy, axis = compute_principal_axis_xy(coord64)
    projection = (
        (coord64[:, 0] - mean_xy[0]) * axis[0]
        + (coord64[:, 1] - mean_xy[1]) * axis[1]
    )
    low = float(projection.min())
    high = float(projection.max())
    span = high - low
    if span <= WINDOW_SIZE:
        bounds = [(low, low + WINDOW_SIZE)]
    else:
        window_count = int(np.ceil((span - WINDOW_SIZE) / WINDOW_STRIDE)) + 1
        bounds = [
            (low + index * WINDOW_STRIDE, low + index * WINDOW_STRIDE + WINDOW_SIZE)
            for index in range(window_count)
        ]
    windows = []
    for start, end in bounds:
        indices = np.flatnonzero((projection >= start) & (projection < end)).astype(
            np.int64
        )
        if indices.size >= MIN_WINDOW_POINTS:
            windows.append(indices)
    if not windows:
        windows = [np.arange(n_valid, dtype=np.int64)]
    del projection
    timer.preprocess += time.perf_counter() - t_plan
    progress_cb("preprocessing", 0.08, "预处理完成")
    progress_cb("inferring", 0.08, "推理中")

    device = torch.device("cuda")
    prob_sum = torch.zeros(
        (n_valid, engine.num_classes), dtype=torch.float32, device=device
    )
    occurrence = torch.zeros(n_valid, dtype=torch.int32, device=device)
    total_windows = len(windows)
    unit_span = 0.86 / float(max(total_windows, 1))
    for window_index, win_idx in enumerate(windows):
        t0 = time.perf_counter()
        win_coords = coord64[win_idx]
        local = (win_coords - win_coords.min(0)).astype(np.float32)
        color = np.full((win_idx.size, 3), DUMMY_COLOR, dtype=np.uint8)
        states = engine.prepare_unit(local, color)
        index_map = torch.from_numpy(win_idx).to(device=device, dtype=torch.long)
        timer.preprocess += time.perf_counter() - t0
        del win_coords, local, color
        base = 0.08 + unit_span * window_index
        span = unit_span
        if engine.legacy_passes:
            def on_fragment(fragment, _index_map=index_map):
                _forward_fragment(
                    engine, fragment, prob_sum, occurrence, _index_map
                )

            _consume_unit_events(
                engine, states, on_fragment, progress_cb, base, span
            )
        else:
            unit_prob_sum = torch.zeros(
                (win_idx.size, engine.num_classes),
                dtype=torch.float32,
                device=device,
            )
            unit_occ = torch.zeros(win_idx.size, dtype=torch.int32, device=device)

            def on_fragment(fragment):
                _forward_fragment(engine, fragment, unit_prob_sum, unit_occ)

            _consume_unit_events(
                engine, states, on_fragment, progress_cb, base, span
            )
            t_fus_unit = time.perf_counter()
            _apply_voxel_inheritance(engine, states, unit_prob_sum, unit_occ)
            prob_sum.index_add_(0, index_map, unit_prob_sum)
            occurrence.index_add_(0, index_map, unit_occ)
            timer.fusion += time.perf_counter() - t_fus_unit
            del unit_prob_sum, unit_occ
        del states, index_map
        progress_cb("inferring", min(0.94, base + span), "推理中")

    t_fus = time.perf_counter()
    occ_cpu = occurrence.cpu().numpy()
    denominator = occurrence.clamp(min=1).float().unsqueeze(1)
    averaged = prob_sum / denominator
    labels = averaged.argmax(dim=1).to(torch.uint8).cpu().numpy()
    labels[occ_cpu == 0] = 255
    del prob_sum, occurrence, denominator, averaged
    torch.cuda.empty_cache()
    timer.fusion += time.perf_counter() - t_fus
    return labels, total_windows


def _run_above_water_9cls(store, engine, timer, progress_cb):
    import torch

    n_valid = store.valid_count
    coords = store.coords
    origin = store.origin
    origin_xy = np.asarray(origin[:2], dtype=np.float64)

    t_plan = time.perf_counter()
    min_x = np.inf
    min_y = np.inf
    for start in range(0, n_valid, SCAN_CHUNK_ROWS):
        end = min(start + SCAN_CHUNK_ROWS, n_valid)
        block = np.asarray(coords[start:end, :2], dtype=np.float64) + origin_xy
        block_min = block.min(axis=0)
        if block_min[0] < min_x:
            min_x = float(block_min[0])
        if block_min[1] < min_y:
            min_y = float(block_min[1])

    keys = np.empty(n_valid, dtype=np.int64)
    for start in range(0, n_valid, SCAN_CHUNK_ROWS):
        end = min(start + SCAN_CHUNK_ROWS, n_valid)
        block = np.asarray(coords[start:end, :2], dtype=np.float64) + origin_xy
        gx = np.floor((block[:, 0] - min_x) / TILE_SIZE).astype(np.int64)
        gy = np.floor((block[:, 1] - min_y) / TILE_SIZE).astype(np.int64)
        keys[start:end] = (gx << 32) | (gy & 0xFFFFFFFF)

    order = np.argsort(keys)
    sorted_keys = keys[order]
    del keys
    is_new = np.empty(n_valid, dtype=bool)
    is_new[0] = True
    is_new[1:] = sorted_keys[1:] != sorted_keys[:-1]
    starts = np.flatnonzero(is_new).astype(np.int64)
    ends = np.append(starts[1:], n_valid).astype(np.int64)
    group_keys = sorted_keys[starts]
    tile_sizes = ends - starts
    del sorted_keys, is_new
    timer.preprocess += time.perf_counter() - t_plan
    progress_cb("preprocessing", 0.08, "预处理完成")
    progress_cb("inferring", 0.08, "推理中")

    labels = np.full(n_valid, 255, dtype=np.uint8)
    group_count = int(group_keys.size)
    max_tile_gi = int(np.argmax(tile_sizes))
    unit_count = 0
    device = torch.device("cuda")

    def decode_tile(gi):
        key = int(group_keys[gi])
        gx = int(key >> 32)
        gy = int(key & 0xFFFFFFFF)
        return gx, gy

    def infer_tile(gi, progress_base, progress_span):
        gx, gy = decode_tile(gi)
        idx_g = order[int(starts[gi]) : int(ends[gi])]
        n_tile = int(idx_g.size)
        t0 = time.perf_counter()
        tile_coord = np.asarray(coords[idx_g], dtype=np.float64) + origin
        z_min = float(tile_coord[:, 2].min())
        tile_origin = np.array(
            [min_x + gx * TILE_SIZE, min_y + gy * TILE_SIZE, z_min],
            dtype=np.float64,
        )
        local = (tile_coord - tile_origin).astype(np.float32)
        tile_rgb = np.asarray(store.rgb[idx_g], dtype=np.uint8)
        effective = effective_voxel_count(local)
        if effective < MIN_EFFECTIVE_VOXELS:
            timer.preprocess += time.perf_counter() - t0
            del tile_coord, local, tile_rgb, idx_g
            return 0
        states = engine.prepare_unit(local, tile_rgb)
        prob_sum = torch.zeros(
            (n_tile, engine.num_classes), dtype=torch.float32, device=device
        )
        occurrence = torch.zeros(n_tile, dtype=torch.int32, device=device)
        timer.preprocess += time.perf_counter() - t0
        del tile_coord, local, tile_rgb

        def on_fragment(fragment):
            _forward_fragment(engine, fragment, prob_sum, occurrence)

        _consume_unit_events(
            engine, states, on_fragment, progress_cb, progress_base, progress_span
        )
        if not engine.legacy_passes:
            t_inh = time.perf_counter()
            _apply_voxel_inheritance(engine, states, prob_sum, occurrence)
            timer.fusion += time.perf_counter() - t_inh
        del states

        t_fus = time.perf_counter()
        occ_cpu = occurrence.cpu().numpy()
        denominator = occurrence.clamp(min=1).float().unsqueeze(1)
        averaged = prob_sum / denominator
        tile_labels = averaged.argmax(dim=1).to(torch.uint8).cpu().numpy()
        tile_labels[occ_cpu == 0] = 255
        labels[idx_g] = tile_labels
        del prob_sum, occurrence, denominator, averaged, idx_g, tile_labels
        torch.cuda.empty_cache()
        timer.fusion += time.perf_counter() - t_fus
        return 1

    for gi in range(group_count):
        base = 0.08 + 0.86 * (gi / float(max(group_count, 1)))
        span = 0.86 / float(max(group_count, 1))
        unit_count += infer_tile(gi, base, span)
        progress_cb("inferring", min(0.94, base + span), "推理中")

    if unit_count == 0:
        unit_count += infer_tile(max_tile_gi, 0.08, 0.0)
    if unit_count == 0:
        raise RuntimeError("no tile produced predictions")
    return labels, unit_count


def run_inference(task_dir, request_meta, model_entry, gpu_id, gpu_name, progress_cb):
    import torch
    from pointcept.utils.config import Config
    from pointcept.models import build_model
    from pointcept.utils.env import set_seed

    timer = Timer()
    progress_cb("preprocessing", 0.01, "加载模型与预处理")
    identity = request_meta["input_identity"]
    seed = int(identity["order_sha256"][:8], 16)
    max_voxel_passes = read_max_voxel_passes()

    t0 = time.perf_counter()
    cfg = Config.fromfile(model_entry["config_path"])
    cfg.merge_from_dict(
        dict(
            weight=model_entry["weight_path"],
            resume=False,
            num_gpus=1,
            num_worker=0,
            noise_level=None,
            inference_mode="SSI",
            step=1,
        )
    )
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    model = build_model(cfg.model)
    model = model.cuda()
    checkpoint = torch.load(
        model_entry["weight_path"], map_location="cpu", weights_only=False
    )
    state_dict = OrderedDict()
    for key, value in checkpoint["state_dict"].items():
        if key.startswith("module."):
            key = key[7:]
        state_dict[key] = value
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    del checkpoint, state_dict
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    timer.preprocess += time.perf_counter() - t0

    set_seed(seed)
    progress_cb("preprocessing", 0.05, "模型加载完成，准备推理")
    store = PointsStore(
        task_dir,
        identity,
        request_meta["origin_xyz"],
        request_meta["has_rgb"],
    )
    engine = InferenceEngine(
        cfg,
        model,
        timer,
        max_voxel_passes=max_voxel_passes,
        sample_rng=np.random.RandomState(seed),
    )

    scene_type = model_entry["scene_type"]
    if scene_type == "underwater_5cls":
        labels, unit_count = _run_underwater_5cls(store, engine, timer, progress_cb)
    elif scene_type == "above_water_9cls":
        labels, unit_count = _run_above_water_9cls(store, engine, timer, progress_cb)
    else:
        raise RuntimeError("unsupported scene_type: {0}".format(scene_type))

    progress_cb("fusing", 0.95, "融合与写出结果")
    t_fus = time.perf_counter()
    labels = np.ascontiguousarray(labels, dtype=np.uint8)
    if labels.shape != (store.valid_count,):
        raise RuntimeError("label shape mismatch")
    allowed = np.arange(engine.num_classes + 1, dtype=np.int64)
    allowed[-1] = 255
    if labels.size and not np.isin(labels, allowed.astype(np.uint8)).all():
        raise RuntimeError("label value out of range")
    bincount = np.bincount(labels.astype(np.int64), minlength=256)
    n_valid = int(labels.size)
    n_uncovered = int(bincount[255])
    n_predicted = n_valid - n_uncovered
    class_counts = [
        int(bincount[class_id]) for class_id in range(engine.num_classes)
    ]
    if sum(class_counts) != n_predicted:
        raise RuntimeError("class count conservation failed")
    if int(unit_count) < 1:
        raise RuntimeError("unit_count must be >= 1")

    label_path = os.path.join(task_dir, "labels.npy")
    np.save(label_path, labels, allow_pickle=False)
    timer.fusion += time.perf_counter() - t_fus
    progress_cb("fusing", 0.99, "结果写出完成")

    peak_memory_mb = float(torch.cuda.max_memory_allocated() / (1024.0 ** 2))
    if not gpu_name:
        gpu_name = torch.cuda.get_device_name(0)
    preprocess_sec = float(timer.preprocess)
    inference_sec = float(timer.inference)
    fusion_sec = float(timer.fusion)
    result_meta = {
        "schema_version": "1.0",
        "remote_task_id": request_meta.get("remote_task_id")
        or os.path.basename(os.path.normpath(task_dir)),
        "simulated": False,
        "model_id": model_entry["model_id"],
        "model_name": model_entry["display_name"],
        "model_version": model_entry["version"],
        "scene_type": model_entry["scene_type"],
        "input_identity": identity,
        "fusion_strategy": model_entry["fusion_strategy"],
        "metric_scope": "full_strip_fused",
        "unit_count": int(unit_count),
        "counts": {
            "n_valid_in": n_valid,
            "n_predicted": n_predicted,
            "n_uncovered": n_uncovered,
            "class_counts": class_counts,
        },
        "timings_sec": {
            "preprocess": preprocess_sec,
            "inference": inference_sec,
            "fusion": fusion_sec,
            "total": preprocess_sec + inference_sec + fusion_sec,
        },
        "gpu_peak_memory_mb": peak_memory_mb,
        "gpu_id": int(gpu_id),
        "gpu_name": str(gpu_name),
    }
    return result_meta, label_path
