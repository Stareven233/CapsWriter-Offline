# Silero VAD 接入与构建同步笔记

记录日期：2026-12-02

## 结论

当前 `build.spec` 会将 `core` 目录链接到构建输出，因此从含有本轮代码的工作区构建时会包含 VAD 脚本。本轮没有修改打包配置。Silero ONNX 模型文件被 Git 忽略，干净检出后需另行下载或放入 `models/VAD/silero_vad.onnx`。

## 本轮改动

- 新增 `core/server/worker/vad.py`，通过 Sherpa-ONNX 调用 Silero VAD。
- 在 `model_loader.py` 加载 VAD，在 `pipeline.py` 对文件转录检测语音区间并保留原音频时间偏移。实时麦克风路径不变。
- 在 `config_server.py` 增加 VAD 开关、provider、阈值、留白、合并间隔和回退参数。
- 更新文件转录使用说明，并增加语音区间单元测试。

## 构建行为

`build.spec` 将 `core` 列为私有模块，并在 Windows 构建时把工作区的 `core` 目录链接到输出目录。发布包应从包含这些源码的提交构建。

模型目录同样通过目录链接提供，模型本身不随 Git 提交。构建或部署前需确认 `models/VAD/silero_vad.onnx` 已存在，否则服务端会跳过 VAD，按完整音频识别。

## 上游同步

`vad.py` 是独立新增文件，通常较少与上游直接冲突。`model_loader.py`、`pipeline.py` 和 `config_server.py` 是共享文件，上游若改动相同区域，合并时可能需要手动处理。同步后检查 VAD 初始化、文件任务分支、时间偏移、模型路径及配置名称，并重新运行 `tests/testvad_intervals.py`。
