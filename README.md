# WaterwaySeg 局域网异步推理服务（T012）

RTX 3090 单机异步推理服务，封装 `CDSegNet` 两个冻结最优模型（只读引用，不修改仓库，不调用 `default_config_parser`）。主进程不初始化 CUDA，调度线程通过 `nvidia-smi` 看门狗择优挑选空闲显卡，在 `WATERWAYSEG_MAX_CONCURRENT` 限额内按物理卡号互斥启动单卡 `worker.py` 子进程，退出即释放显存。

本仓库只包含 Server 服务层代码。`CDSegNet` 源码、模型权重与模型配置由部署环境另行准备（见下文“部署”）。

## 目录

- `models.json`：模型注册表（`model_id / display_name / version / scene_type / fusion_strategy / class_version` 及权重/配置相对路径）。
- `app.py`：FastAPI `/api/v1` 端点、可选 Bearer Token 鉴权、磁盘 507 护栏、流式上传。
- `scheduler.py`：多卡并发队列 + GPU 看门狗调度（按物理卡号互斥占用）+ 取消/回收子进程。
- `worker.py`：单任务单卡推理子进程，原子更新 `status.json`，原子写出 `result.zip`，结构化中文错误上报。
- `pipelines.py`：水下 5 类 `equal_weight_prob` 与水上 9 类 `grid_25m_tile` 流式推理核心；受限体素投票轮次 + 同 0.1 m 体素概率继承 + CPU 异步预取。
- `registry.py`：共享路径、模型注册加载、原子 JSON 读写、故障中文摘要与脱敏。
- `start_server.sh`：启动脚本。
- `requirements-server.txt`：Server 在 CDSegNet 环境之外额外需要的 Python 依赖。

运行数据统一位于部署根目录下的 `server_runtime/`（`tasks/`、`tmp/`、`logs/`），`TMPDIR` 指向 `server_runtime/tmp`，启动时自动创建。

## 部署

### 1. 目录布局（路径约定，必须遵守）

`server` 目录必须与 `CDSegNet` 目录同级，代码通过自身所在位置定位 `CDSegNet`：

```
<部署根>/
├── CDSegNet/        # CDSegNet 源码及 exp/ 下的权重与模型配置
├── server/          # 本仓库（将本仓库 clone 成名为 server 的目录）
└── server_runtime/  # 运行时自动生成，无需手工创建
```

在 `<部署根>/` 下执行：

```bash
git clone <本仓库 GitHub 地址> server
```

注意：

- `CDSegNet/` 不能放在其他层级，也不要用软链接随意改名；`registry.py` 按 `<部署根>/CDSegNet` 固定解析。
- `models.json` 中的 `weight_file` / `config_file` 均为相对 `CDSegNet/` 的路径，默认两个模型需要以下文件（由既有 CDSegNet 部署提供，CDSegNet 仓库 `.gitignore` 忽略了 `exp/`，clone 源码不会自带）：
  - `CDSegNet/exp/down/CDSegNet_PointRoPE_CoordV2_MatchedReference.pth`
  - `CDSegNet/exp/down/CDSegNet_PointRoPE_CoordV2_MatchedReference.py`
  - `CDSegNet/exp/up/CDSegNet_BAMR_v2_CoordV2_v3.pth`
  - `CDSegNet/exp/up/CDSegNet_BAMR_v2_CoordV2_v3.py`
- 权重或配置缺失时服务仍可启动，但对应模型 `ready=false`，`POST /api/v1/tasks` 会返回 `模型尚未就绪`。可通过 `GET /api/v1/models` 确认。

### 2. Python 环境

CDSegNet 推理环境（torch 2.1.0 + cu118、spconv-cu118、flash-attn、pointops 等）按 `CDSegNet/README.md` 准备。Server 额外只需要 `fastapi`、`uvicorn`、`python-multipart`，见 `requirements-server.txt`。

两种用法任选其一：

- **复用已有 CDSegNet conda 环境**：在该环境中执行

  ```bash
  pip install -r <部署根>/server/requirements-server.txt
  WATERWAYSEG_PYTHON="$(conda run -n <cds_env> which python)" bash <部署根>/server/start_server.sh
  # 或直接指定 python 绝对路径：
  WATERWAYSEG_PYTHON=/path/to/conda/envs/<cds_env>/bin/python bash <部署根>/server/start_server.sh
  ```

- **使用默认专用环境**：创建 conda 环境到 `<部署根>/.envs/waterwayseg_srv`，装好 CDSegNet 依赖后再 `pip install -r requirements-server.txt`，启动时无需设置 `WATERWAYSEG_PYTHON`，脚本默认使用 `${部署根}/.envs/waterwayseg_srv/bin/python`。

启动脚本用哪个 Python 解释器，`worker.py` 推理子进程就沿用同一个解释器（`sys.executable`）。

### 3. 启动与验证

```bash
bash <部署根>/server/start_server.sh
# 可选环境变量：
#   HOST=0.0.0.0 PORT=9000
#   WATERWAYSEG_PYTHON=/path/to/cds_env/bin/python   # 不设则用 <部署根>/.envs/waterwayseg_srv/bin/python
#   WATERWAYSEG_API_TOKEN=<token>        # 为空则局域网免密；非空时 /api/v1/* 需 Authorization: Bearer
#   WATERWAYSEG_ALLOWED_GPUS=0,1,2,3     # 默认全部物理卡
#   WATERWAYSEG_MIN_FREE_GPU_MB=4096
#   WATERWAYSEG_GPU_POLL_SEC=3.0
#   WATERWAYSEG_MAX_CONCURRENT=2         # 单机并发 worker 数（1..允许卡数）
#   WATERWAYSEG_MAX_VOXEL_PASSES=16      # 0 表示原版无上限轮次（消融对照）
```

验证：

```bash
curl -s http://127.0.0.1:9000/api/v1/health
curl -s http://127.0.0.1:9000/api/v1/models   # 两个模型的 ready 均应为 true
```

## 端点（`/api/v1`）

- `GET /health`：主进程零 CUDA；经 `nvidia-smi` 返回允许卡池中空闲显存最多的卡及队列状态；`nvidia-smi` 掉驱动失败返回 `503` + `{"status":"error","detail":"GPU 驱动异常，无法查询显卡状态"}`。
- `GET /models`：直接返回 JSON 数组，每项含 `model_id / display_name / version / scene_type / fusion_strategy / class_version / ready`；每次请求动态检查权重/配置存在性。
- `POST /tasks`：`multipart/form-data`，字段 `request_meta`（JSON）与 `points`（二进制）；流式落盘后入队，立即返回 `202`；上传前可用空间 `< 2 GB` 或写盘 `ENOSPC` 返回 `507`。
- `GET /tasks/{remote_task_id}`：任务状态（`queued|preprocessing|inferring|fusing|completed|failed|cancelled`）；进度按已知 `effective_passes` 逐轮单调推进（`preprocessing 0.01~0.08 → inferring 0.08~0.94 → fusing 0.94~0.99 → completed 1.0`）。
- `GET /tasks/{remote_task_id}/result`：仅 `result_ready=true` 时流式返回 `application/zip`，ZIP 顶层仅 `labels.npy` 与 `result_meta.json`。
- `POST /tasks/{remote_task_id}/cancel`：排队移出队列；运行中只向目标任务子进程发 `SIGTERM`（5 s 超时补 `SIGKILL`），不影响其他卡上的并行任务；终态幂等。

## `request_meta` 关键字段

```json
{
  "model_id": "cdsegnet_underwater_5cls",
  "model_version": "v1.0",
  "scene_type": "underwater_5cls",
  "input_identity": {
    "batch_id": "<non-empty str>",
    "file_id": "<non-empty str>",
    "source_sha256": "<hex str>",
    "parser": "xyz-label:1",
    "axis_transform": {"swap_xy": false, "invert_z": false},
    "order_sha256": "<hex str>",
    "valid_count": 120000
  },
  "origin_xyz": [637504.18, 3317924.61, 21.7],
  "has_rgb": false
}
```

服务端严格从 `request_meta` 顶层读取 `origin_xyz` 与 `has_rgb`，从 `input_identity` 读取 `valid_count / order_sha256 / batch_id / file_id / source_sha256 / axis_transform`；`axis_transform` 必须为仅含严格布尔值的 `{"swap_xy": bool, "invert_z": bool}`。客户端已预先完成 `axis_transform` 坐标规范化；服务端直接 `coord64 = coords + origin_xyz`，不再二次施加 `axis_transform`，并在 `result_meta.json` 中原样完整回显 `input_identity`。

`points.bin`：前 `valid_count * 12` 字节为小端 `float32` 坐标 `(N, 3)`；水上 9 类后续 `valid_count * 3` 字节为 `uint8` RGB `(N, 3)`（水下无 RGB 段，颜色恒为 127）。

## 模型

| model_id | 显示名 | 版本 | 场景 | 融合口径 | 权重/配置（相对 `CDSegNet/`） |
|---|---|---|---|---|---|
| `cdsegnet_underwater_5cls` | `GRC-CDSegNet` | `v1.0` | `underwater_5cls` | `equal_weight_prob` | `exp/down/CDSegNet_PointRoPE_CoordV2_MatchedReference.{pth,py}` |
| `cdsegnet_above_water_9cls` | `CDSegNet-BAMR` | `v1.0` | `above_water_9cls` | `grid_25m_tile` | `exp/up/CDSegNet_BAMR_v2_CoordV2_v3.{pth,py}` |

启动时核验权重与配置文件存在则 `ready=true`，缺失则 `ready=false`。

## 结果约定

- `labels.npy`：一维 `uint8 (n_valid,)`；未覆盖/稀疏跳过点为 `255`。
- `result_meta.json`：`schema_version="1.0"`、`simulated=false`、`metric_scope="full_strip_fused"`、`unit_count>=1`、`counts`（`class_counts` 为长度 `num_classes` 的 `list[int]`，与 bincount 及 `n_predicted + n_uncovered == n_valid_in` 守恒）、`timings_sec`（不含排队等卡）、`gpu_peak_memory_mb`、`gpu_id`、`gpu_name`；不含任何置信度类字段。
- 确定性：以 `int(input_identity.order_sha256[:8], 16)` 作为固定随机种子。
