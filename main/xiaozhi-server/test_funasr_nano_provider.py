#!/usr/bin/env python3
"""测试 Fun-ASR-Nano Provider 集成"""

import asyncio
import sys
sys.path.insert(0, '.')

from core.providers.asr.fun_nano_local import ASRProvider


async def test_provider():
    """测试 ASR Provider"""
    print("=" * 60)
    print("测试 Fun-ASR-Nano Provider 集成")
    print("=" * 60)
    
    # 配置
    config = {
        "model_dir": "FunAudioLLM/Fun-ASR-Nano-2512",
        "output_dir": "tmp/",
        "language": "中文",
        "device": "cpu"
    }
    
    print(f"初始化 Provider...")
    provider = ASRProvider(config, delete_audio_file=True)
    
    # 读取测试音频
    wav_file = "data/debug_audio/meeting_11ca01c9_1766401545.wav"
    print(f"测试文件: {wav_file}")
    
    # 读取 WAV 文件并转换为 PCM
    import wave
    with wave.open(wav_file, 'rb') as wf:
        pcm_data = wf.readframes(wf.getnframes())
    
    # 调用识别
    print("开始识别...")
    text, file_path = await provider.speech_to_text(
        [pcm_data], 
        "test_session", 
        audio_format="pcm"
    )
    
    print(f"识别结果: {text}")
    print("=" * 60)
    return text


if __name__ == "__main__":
    asyncio.run(test_provider())
