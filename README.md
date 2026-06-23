# X-Board Voice Service

这是声纹登录 Phase 0 的模型服务。它接收一段音频，统一转换为 16 kHz 单声道 PCM，并返回：

- speaker embedding；
- 中文 ASR 文本；
- 录音总时长；
- 基于能量检测的实际说话时长估计；
- 基础信噪比估计；
- 模型和预处理版本。

服务不查询 X-Board 数据库、不判断登录成功，也不保存上传录音。

## 当前进度（2026-06-23）

Phase 0 原型已经完成：

- 已实现 `GET /health/live`、`GET /health/ready` 和 `POST /v1/analyze`；
- 已实现 WebM/WAV 经 ffmpeg 转换为 16 kHz 单声道 PCM；
- 已实现录音总时长、基于能量的实际说话时长和基础信噪比估计；
- 已接入 SpeechBrain ECAPA speaker embedding；
- 已接入 faster-whisper ASR；
- 已提供不加载真实模型的 fake 模式，供 HTTP 和 X-Board 联调；
- 已限制上传大小、音频时长和 ffmpeg 超时；
- 已强制真实模式只读取本地模型，启动过程不会自动下载；
- 自动化测试共 7 项，当前全部通过；
- 已在 Apple Silicon CPU 上完成一次真实模型推理：embedding 为 192 维且归一化长度为 1，英文示例 ASR 正常。

已验证环境：

```text
macOS arm64
Python 3.10.11
ffmpeg 8.1
SpeechBrain 1.1.0
faster-whisper 1.2.1
Torch 2.12.1
torchaudio 2.11.0
```

真实模型初始化期间发现并修复了一个离线加载问题：SpeechBrain 模型的 `hyperparams.yaml` 内仍引用远程仓库，服务现在通过运行时 override 将 `pretrained_path` 强制指向本地 `models/speaker`，不会修改下载的模型文件，也不会再次联网。

### 尚未完成

- 使用真实中文、8 位逐位数字录音验证 ASR；
- 采集同一说话人和不同说话人的样本，统计余弦相似度分布；
- 确定声纹登录阈值、录入样本一致性阈值和最短实际说话时长；
- 将当前能量检测替换或验证为适合真实环境的 VAD；
- 锁定模型仓库 revision、模型文件摘要和 Python 完整依赖版本；
- 测量目标机器的 P50/P95 推理耗时和并发容量；
- 增加独立项目的 CI、部署文件和生产运行方式。

### 项目边界

本仓库是独立的 Voice Service 项目。X-Board 只通过 `XBOARD_VOICE_SERVICE_URL` 指向的 HTTP 服务调用它；两个项目不共享数据库、临时目录或模型文件。

- 本项目负责音频解码、质量指标、speaker embedding、ASR、模型版本和 readiness；
- X-Board 负责成员、动态口令、声纹模板、阈值判断、Session 和登录结果；
- CI 只运行 fake 模式和不需要下载模型的测试；
- 真实模型由开发或部署人员明确执行命令下载，服务启动过程不会自动联网；
- 完成真实中文校准并锁定 `modelVersion` 后，X-Board 再接入稳定接口。

## 轻量开发模式

轻量模式不会安装或下载真实模型，适合验证 HTTP、音频解码和 Go/前端联调：

```bash
cd voice-svc
make install
make test
make dev
```

启动后：

```text
GET  http://127.0.0.1:8000/health/live
GET  http://127.0.0.1:8000/health/ready
POST http://127.0.0.1:8000/v1/analyze
```

`POST /v1/analyze` 使用 `multipart/form-data`，音频字段名为 `audio`。

## 真实模型试验

安装重型模型依赖。此命令只安装 Python 包，不下载模型文件：

```bash
cd voice-svc
make install-models
```

先查看预计下载内容和大小，不下载文件：

```bash
make models-dry-run
```

确认后手动下载两个候选模型：

```bash
make models-download
```

也可以在浏览器中分别下载两个模型仓库的全部文件，并放到：

```text
voice-svc/models/speaker/
voice-svc/models/asr/
```

目录至少应包含：

```text
models/speaker/hyperparams.yaml
models/asr/config.json
models/asr/model.bin
```

模型准备好后启动真实模式：

```bash
make models-check
make run
```

候选模型：

```text
speaker: speechbrain/spkrec-ecapa-voxceleb
ASR:     Systran/faster-whisper-small
device:  cpu
ASR:     int8
```

`voice-svc/models/` 不会提交 Git。服务只读取本地目录，缺少模型时 readiness 返回 503，不会自动联网下载。正式发布前必须锁定模型文件版本和摘要，不能使用响应中的 `phase0-local-unpinned` 作为生产版本。

## 可选配置

所有配置均有本地默认值：

```text
XBOARD_VOICE_HOST
XBOARD_VOICE_PORT
XBOARD_VOICE_FFMPEG
XBOARD_VOICE_MODEL_DIR
XBOARD_VOICE_SPEAKER_MODEL_DIR
XBOARD_VOICE_ASR_MODEL_DIR
XBOARD_VOICE_DEVICE
XBOARD_VOICE_ASR_COMPUTE_TYPE
XBOARD_VOICE_FAKE_MODE
```

Phase 0 默认限制单段音频不超过 4 MiB、解码后不超过 15 秒、ffmpeg 最多运行 15 秒。
