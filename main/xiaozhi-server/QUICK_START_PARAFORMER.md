# Paraformer-zh 快速开始指南

## 🚀 快速开始（3 步）

### 1️⃣ 确认配置
检查 `config.yaml` 中的 ASR 配置：
```yaml
ASR:
  FunASR:
    type: fun_local
    model_dir: models/paraformer-zh  # ✓ 已配置
    output_dir: tmp/
```

### 2️⃣ 首次运行（自动下载模型）
```bash
python app.py
```
首次运行会自动从 ModelScope 下载 Paraformer-zh 模型（约 500MB）。

### 3️⃣ 测试识别
```bash
python test_funasr.py
```

## 📊 性能对比

| 指标 | SenseVoiceSmall | Paraformer-zh |
|------|-----------------|---------------|
| 中文准确率 | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ |
| 推理速度 | ⭐⭐⭐⭐ | ⭐⭐⭐ |
| 内存占用 | ⭐⭐⭐⭐ | ⭐⭐⭐ |
| 多语言 | ✓ | ✗ |

## 🔧 常见操作

### 切换回 SenseVoiceSmall
```yaml
# config.yaml
model_dir: models/SenseVoiceSmall
```

### 启用 GPU 加速
编辑 `core/providers/asr/fun_local.py`，取消注释：
```python
# device="cuda:0",  # 启用GPU加速
```

### 调整 VAD 参数
编辑 `core/providers/asr/fun_local.py`：
```python
vad_kwargs={"max_single_segment_time": 30000}  # 调整时长
```

## ⚠️ 常见问题

| 问题 | 解决方案 |
|------|---------|
| `modelscope 未安装` | `pip install modelscope` |
| 内存不足 | 增加系统内存或切换 SenseVoiceSmall |
| 识别不准确 | 检查音频质量（16kHz 采样率） |
| 模型下载慢 | 检查网络连接，可手动下载后放入 `models/` 目录 |

## 📝 文件变更清单

- ✅ `config.yaml` - 更新 ASR 模型配置
- ✅ `core/providers/asr/fun_local.py` - 支持自动下载 Paraformer
- ✅ `test_funasr.py` - 更新测试脚本
- ✅ `PARAFORMER_MIGRATION.md` - 详细迁移指南
- ✅ `QUICK_START_PARAFORMER.md` - 本文件

## 🎯 何时使用 Paraformer-zh

✅ **推荐使用**：
- 中文语音识别
- 会议转录
- 客服系统
- 需要高准确率的场景

❌ **不推荐使用**：
- 多语言混合场景
- 内存极其有限的设备
- 需要极速推理的场景

## 📚 更多信息

详见 `PARAFORMER_MIGRATION.md` 获取完整文档。
