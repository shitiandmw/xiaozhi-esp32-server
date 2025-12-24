#!/usr/bin/env python3
"""测试 FunASR 识别"""

import sys
sys.path.insert(0, '.')

from funasr import AutoModel
from funasr.utils.postprocess_utils import rich_transcription_postprocess

# 加载模型 - 使用本地模型路径
model = AutoModel(
    model="models/SenseVoiceSmall",
    vad_kwargs={"max_single_segment_time": 30000},
    disable_update=True,
    hub="hf",
)

# 测试文件
wav_file = "data/debug_audio/meeting_11ca01c9_1766401545.wav"

print(f"测试文件: {wav_file}")

# 识别 - 使用 zh 参数指定中文
result = model.generate(
    input=wav_file,
    cache={},
    language="zh",
    use_itn=True,
    batch_size_s=60,
)

print(f"原始结果: {result}")
text = rich_transcription_postprocess(result[0]["text"])
print(f"处理后文本: {text}")
print(f"处理后文本: {text}")
