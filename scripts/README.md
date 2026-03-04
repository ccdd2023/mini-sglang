# scripts/ 使用说明

## 文件概览

| 文件 | 用途 |
|------|------|
| `Dockerfile.minisglang` | Docker 镜像构建文件（Python 3.12 + uv + CUDA） |
| `_docker_common.sh` | 共享函数库（Docker flags、venv 初始化、GPU 清理） |
| `run_server.sh` | 启动推理服务器（4 种 config preset） |
| `run_test.sh` | 运行 pytest 单元测试 |
| `run_benchmark.sh` | 自动化 benchmark（4 configs，支持后台运行） |
| `run_dev.sh` | 向后兼容入口（分派到 run_server.sh / run_test.sh） |
| `gpu_cleanup.sh` | GPU 进程 + 容器清理工具 |

## 前置条件

- Docker + NVIDIA Container Runtime（`--runtime=nvidia`）
- GPU 服务器（RTX 2080 Super 或更好）
- Docker 镜像 `minisgl:dev`（通过 `docker build -f scripts/Dockerfile.minisglang -t minisgl:dev .` 构建）
- Python 3.12 + uv（镜像内已包含）

## run_server.sh

启动 minisgl 推理服务器。支持 4 种 config preset，对应 KVFlow 论文的 4 种配置。

### Config presets

| Config | 驱逐策略 | CPU 备份 | 预取 | 关键参数 |
|--------|----------|---------|------|---------|
| `baseline` | LRU | 无 | 无 | `CPU_BACKUP_TOKENS=0` |
| `hicache` | LRU | 有（reactive） | 无 | `CPU_BACKUP_TOKENS=8192, DISABLE_PREFETCH=1` |
| `kvflow-gpu` | Workflow-aware | 无 | 无 | `CPU_BACKUP_TOKENS=0` |
| `kvflow` | Workflow-aware | 有 | 有 | `CPU_BACKUP_TOKENS=8192` |

参数优先级：`CLI 参数 > --config preset > 环境变量 > 默认值`

### 常用示例

```bash
# 使用 config preset 启动
./scripts/run_server.sh --config kvflow --model Qwen/Qwen3-1.7B

# 后台启动（docker -d），用于 benchmark
./scripts/run_server.sh --config baseline --detach --name minisgl-bench

# 手动指定参数
./scripts/run_server.sh --memory-ratio 0.55 --cpu-backup-tokens 4096

# 进入交互式 shell（调试用）
./scripts/run_server.sh --shell

# 清理 venv 重新安装
./scripts/run_server.sh --hard --config kvflow
```

### 所有参数

```
--config CONFIG        Config preset (baseline|hicache|kvflow-gpu|kvflow)
--model MODEL          模型路径 (default: Qwen/Qwen3-0.6B)
--port PORT            服务端口 (default: 1919)
--memory-ratio N       GPU 显存分配比例 (default: 0.75)
--cpu-backup-tokens N  CPU 备份 token 数量 (default: 0)
--disable-prefetch     禁用 CPU→GPU 预取
--detach, -d           后台运行
--name NAME            容器名 (default: minisgl-server)
--shell                进入 bash 而非启动服务器
--hard                 删除 venv + 本地缓存
--nuke                 --hard + 清理 HF 模型缓存
```

## run_test.sh

在 Docker 容器内运行 pytest。

### 常用示例

```bash
# 运行所有测试
./scripts/run_test.sh

# 过滤特定测试
./scripts/run_test.sh --filter "test_kvflow" -v

# 传递 pytest 参数
./scripts/run_test.sh -- --tb=short -x

# 组合使用
./scripts/run_test.sh --filter "test_weight" -- --tb=long
```

### 所有参数

```
--filter PATTERN    pytest -k 过滤 (e.g. "test_kvflow")
--verbose, -v       pytest -v 详细输出
--hard              删除 venv + 本地缓存
--nuke              --hard + 清理 HF 模型缓存
--                  后面的参数直接传给 pytest
```

## run_benchmark.sh

自动化 benchmark：依次运行 4 种配置（baseline → hicache → kvflow-gpu → kvflow），每种配置自动启动 server、等待就绪、运行 bench_kvflow.py、收集结果。

### 子命令

| 子命令 | 说明 |
|--------|------|
| `start`（默认） | 启动 benchmark（默认后台运行） |
| `status` | 查看当前进度 |
| `logs` | 实时查看日志（tail -f） |
| `stop` | 停止运行中的 benchmark |

### 常用示例

```bash
# 启动 benchmark（后台运行）
./scripts/run_benchmark.sh --model Qwen/Qwen3-1.7B

# 查看进度
./scripts/run_benchmark.sh status

# 查看实时日志
./scripts/run_benchmark.sh logs

# 停止
./scripts/run_benchmark.sh stop

# 只跑部分配置
./scripts/run_benchmark.sh start --configs baseline,kvflow

# 前台模式（阻塞，方便调试）
./scripts/run_benchmark.sh start --foreground

# 传递参数给 bench_kvflow.py
./scripts/run_benchmark.sh start -- --num-rounds 5 --warmup-rounds 2
```

### 状态查询

`./scripts/run_benchmark.sh status` 输出示例：

```
KVFlow Benchmark Status
  Model:    Qwen/Qwen3-1.7B
  Started:  2026-03-04T03:00:00
  PID:      12345 (running)
  Progress: benchmark

  baseline     ✓ done    (3.2m) -> kvflow_bench_baseline_10agents_2048pfx_64sfx_64out_1conc.json
  hicache      ● running  step: benchmark
  kvflow-gpu     pending
  kvflow         pending
```

### 状态文件

进度保存在 `benchmark_results/status.json`，包含每个 config 的状态、开始/结束时间、结果文件名等。

### 断点续跑

如果 benchmark 中途失败或手动停止，可以用 `--configs` 只跑剩余的配置：

```bash
# 假设 baseline 和 hicache 已完成，只跑后两个
./scripts/run_benchmark.sh start --configs kvflow-gpu,kvflow
```

注意：非 baseline 配置需要 baseline 结果 JSON 来计算 speedup ratio。如果 baseline 未运行，speedup 列不会显示。

### 所有参数

```
--model MODEL       模型路径 (default: Qwen/Qwen3-1.7B)
--port PORT         服务端口 (default: 1919)
--host HOST         Benchmark 目标地址 (default: 127.0.0.1)
--timeout SECS      健康检查超时 (default: 300)
--configs CONFIGS   要运行的配置，逗号分隔 (default: baseline,hicache,kvflow-gpu,kvflow)
--server-memory-ratio N  覆盖 server GPU 显存比例 (传递给 run_server.sh --memory-ratio)
--foreground        前台模式（阻塞运行）
--                  后面的参数传给 bench_kvflow.py
```

## gpu_cleanup.sh

清理所有 GPU 进程和容器。适用于手动清理残留进程。

```bash
# 本地运行
./scripts/gpu_cleanup.sh

# 远程运行
./scripts/gpu_cleanup.sh --remote
```

## run_dev.sh

向后兼容入口。分派到 `run_server.sh` 或 `run_test.sh`，新用户建议直接使用对应脚本。

```bash
./scripts/run_dev.sh              # → run_server.sh
./scripts/run_dev.sh --test       # → run_test.sh
./scripts/run_dev.sh --shell      # → run_server.sh --shell
```

## 远程测试工作流

从本地开发机到远程 GPU 服务器的典型流程：

```bash
# 1. 本地修改代码后，同步脚本到远程
scp scripts/* wyhworkstation:~/Workspaces/mini-sglang/scripts/

# 2. 运行单元测试
ssh wyhworkstation "cd ~/Workspaces/mini-sglang && scripts/run_test.sh"

# 3. 过滤特定测试
ssh wyhworkstation "cd ~/Workspaces/mini-sglang && scripts/run_test.sh --filter test_kvflow -v"

# 4. 启动 benchmark（后台）
ssh wyhworkstation "cd ~/Workspaces/mini-sglang && scripts/run_benchmark.sh start --model Qwen/Qwen3-1.7B"

# 5. 查看 benchmark 进度
ssh wyhworkstation "cd ~/Workspaces/mini-sglang && scripts/run_benchmark.sh status"

# 6. 查看实时日志
ssh wyhworkstation "cd ~/Workspaces/mini-sglang && scripts/run_benchmark.sh logs"

# 7. 拉取结果
scp wyhworkstation:~/Workspaces/mini-sglang/benchmark_results/*.json ./benchmark_results/
```
