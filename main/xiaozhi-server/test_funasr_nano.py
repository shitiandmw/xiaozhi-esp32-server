#!/usr/bin/env python3
"""测试 Fun-ASR-Nano-2512 模型

Fun-ASR-Nano 是通义实验室推出的端到端语音识别大模型：
- 训练数据：数千万小时真实语音数据
- 参数量：800M
- 支持语言：中文、英文、日文
- 中文方言：吴语、粤语、闽语、客家话、赣语、湘语、晋语（7种）
- 地区口音：河南、陕西、湖北、四川、重庆、云南、贵州、广东、广西等26个地区
- 特殊功能：歌词识别、说唱语音识别
"""

import sys
import os
sys.path.insert(0, '.')

def test_direct_import():
    """直接导入模型类测试"""
    print("=" * 60)
    print("测试 Fun-ASR-Nano-2512 直接导入模式")
    print("=" * 60)
    
    # 导入本地的 model.py
    from funasr_nano_model import FunASRNano
    
    model_dir = "FunAudioLLM/Fun-ASR-Nano-2512"
    print(f"加载模型: {model_dir}")
    
    m, kwargs = FunASRNano.from_pretrained(model=model_dir, device="cpu")
    m.eval()
    
    wav_file = "data/debug_audio/meeting_11ca01c9_1766401545.wav"
    print(f"测试文件: {wav_file}")
    
    res = m.inference(data_in=[wav_file], **kwargs)
    text = res[0][0]["text"]
    print(f"识别结果: {text}")
    return text


def test_with_funasr():
    """使用 funasr AutoModel 测试"""
    print("\n" + "=" * 60)
    print("测试 Fun-ASR-Nano-2512 使用 funasr AutoModel")
    print("=" * 60)
    
    from funasr import AutoModel
    
    model_dir = "FunAudioLLM/Fun-ASR-Nano-2512"
    print(f"加载模型: {model_dir}")
    
    # 使用本地的 model.py
    model = AutoModel(
        model=model_dir,
        trust_remote_code=True,
        remote_code="./funasr_nano_model.py",
        device="cpu",
    )
    
    wav_file = "data/debug_audio/meeting_11ca01c9_1766401545.wav"
    print(f"测试文件: {wav_file}")
    
    res = model.generate(
        input=[wav_file],
        cache={},
        batch_size=1,
        hotwords=[],
        language="中文",
        itn=True,
    )
    
    text = res[0]["text"]
    print(f"识别结果: {text}")
    return text


def test_with_vad():
    """带 VAD 的测试"""
    print("\n" + "=" * 60)
    print("测试 Fun-ASR-Nano-2512 带 VAD 模式")
    print("=" * 60)
    
    from funasr import AutoModel
    
    model_dir = "FunAudioLLM/Fun-ASR-Nano-2512"
    print(f"加载模型: {model_dir}")
    
    model = AutoModel(
        model=model_dir,
        trust_remote_code=True,
        remote_code="./funasr_nano_model.py",
        vad_model="fsmn-vad",
        vad_kwargs={"max_single_segment_time": 30000},
        device="cpu",
    )
    
    wav_file = "data/debug_audio/meeting_11ca01c9_1766401545.wav"
    print(f"测试文件: {wav_file}")
    
    res = model.generate(
        input=[wav_file],
        cache={},
        batch_size=1,
    )
    
    text = res[0]["text"]
    print(f"识别结果: {text}")
    return text


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="测试 Fun-ASR-Nano-2512 模型")
    parser.add_argument("--mode", choices=["direct", "funasr", "vad", "all"], 
                        default="direct", help="测试模式")
    parser.add_argument("--audio", type=str, default=None, help="音频文件路径")
    
    args = parser.parse_args()
    
    if args.mode == "direct":
        test_direct_import()
    elif args.mode == "funasr":
        test_with_funasr()
    elif args.mode == "vad":
        test_with_vad()
    elif args.mode == "all":
        test_direct_import()
        test_with_funasr()
        test_with_vad()
