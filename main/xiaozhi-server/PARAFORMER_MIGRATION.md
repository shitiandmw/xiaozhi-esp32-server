# FunASR 模型迁移指南：从 SenseVoiceSmall 到 Paraformer-zh

## 概述

已将 FunASR 的默认模型从 **SenseVoiceSmall** 迁移到 **Paraformer-zh**。

## 变更内容

### 1. 配置文件修改 (`config.yaml`)

```yaml
ASR:
  FunASR:
    type: fun_local
    model_dir: models/paraformer-zh  # 从 models/SenseVoiceSmall 改为 models/paraformer-zh
    output_dir: tmp/
```

### 2. 代码修改

#### `core/providers/asr/fun_local.py`
- 更新 `_ensure_model_downloaded()` 方法，支持自动识别和下载 Paraformer 模型
- 根据 `model_dir` 名称自动判断要下载的模型类型

#### `test_funasr.py`
- 更新测试脚本，使用 Paraformer-zh 模型
- 添加模型选择注释说明

## 模型对比

| 特性 | SenseVoiceSmall | Paraformer-zh |
|------|-----------------|---------------|
| 语言支持 | 多语言（中、英、日、韩等） | 中文专用 |
| 中文识别准确率 | 中等 | 高 ✓ |
| 推理速度 | 快 | 中等 |
| 模型大小 | 较小 | 中等 |
| 方言支持 | 有限 | 较好 |
| 最佳用途 | 多语言场景 | 中文场景 ✓ |

## 使用方式

### 方式一：使用 Paraformer-zh（推荐用于中文场景）

配置文件已默认使用 Paraformer-zh，无需修改。

```bash
# 直接运行服务器
python app.py
```

### 方式二：切换回 SenseVoiceSmall

如需使用 SenseVoiceSmall，修改 `config.yaml`：

```yaml
ASR:
  FunASR:
    type: fun_local
    model_dir: models/SenseVoiceSmall
    output_dir: tmp/
```

### 方式三：使用其他 FunASR 模型

支持的模型类型：
- `models/SenseVoiceSmall` - 多语言模型
- `models/paraformer-zh` - 中文专用模型（推荐）
- `models/paraformer-large` - 大型中文模型（需要更多内存）

## 首次运行

首次运行时，系统会自动从 ModelScope 下载相应的模型文件。

```bash
# 首次运行会自动下载模型（需要网络连接）
python app.py

# 日志输出示例：
# 正在从 ModelScope 下载 Paraformer-zh 模型，请稍候...
# 模型下载完成: models/paraformer-zh
```

## 测试

运行测试脚本验证模型：

```bash
python test_funasr.py
```

## 性能指标

### Paraformer-zh 性能
- **中文识别 WER**：约 3-5%（取决于音频质量）
- **推理延迟**：中等（比 SenseVoiceSmall 略高）
- **内存占用**：约 1-2GB
- **最佳场景**：中文语音识别、会议转录、客服系统

## 故障排除

### 问题 1：模型下载失败

**症状**：`modelscope 未安装，请运行: pip install modelscope`

**解决方案**：
```bash
pip install modelscope
```

### 问题 2：内存不足

**症状**：`可用内存不足2G`

**解决方案**：
- 增加系统内存
- 或切换回 SenseVoiceSmall（内存占用更少）

### 问题 3：识别准确率不理想

**症状**：识别结果有误

**解决方案**：
- 检查音频质量（采样率应为 16kHz）
- 尝试调整 VAD 参数
- 检查是否有背景噪声

## 配置参数说明

```yaml
ASR:
  FunASR:
    type: fun_local                    # 本地模型类型
    model_dir: models/paraformer-zh    # 模型目录
    output_dir: tmp/                   # 输出目录
```

### VAD 参数（在 `fun_local.py` 中）

```python
vad_kwargs={"max_single_segment_time": 30000}  # 最大单段时长（毫秒）
```

## 后续优化方向

1. **支持 GPU 加速**：取消注释 `device="cuda:0"` 以启用 GPU
2. **热词定制**：支持添加行业特定词汇
3. **实时流式识别**：支持流式音频输入
4. **多模型切换**：支持根据场景动态切换模型

## 相关文档

- [FunASR 官方文档](https://github.com/modelscope/FunASR)
- [Paraformer 模型介绍](https://modelscope.cn/models/iic/speech_paraformer-large-vad-punc_asr_nat-zh-cn-16k-common-vocab8404-pytorch/summary)
- [SenseVoice 模型介绍](https://modelscope.cn/models/iic/SenseVoiceSmall/summary)

## 版本历史

- **v2.0** (2025-12-23)：迁移到 Paraformer-zh，支持自动模型下载
- **v1.0** (之前)：使用 SenseVoiceSmall 模型
