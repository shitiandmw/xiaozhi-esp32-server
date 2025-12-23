# 设计文档

## 概述

本设计文档描述实时会议记录 Demo 的技术架构和实现方案。该功能复用现有的 VAD、ASR 和声纹识别模块，新增一个独立的 WebSocket 端点和前端演示页面，实现多人会议场景下的实时语音转写和说话人区分。

## 架构设计

### 整体架构图

```
┌─────────────────────────────────────────────────────────────────┐
│                        浏览器 (Meeting Demo Page)                │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────────────────┐  │
│  │ 麦克风采集   │  │ WebSocket   │  │ 转写结果显示区域         │  │
│  │ MediaRecorder│→│ 客户端      │←│ 说话人1: xxx            │  │
│  └─────────────┘  └─────────────┘  │ 说话人2: xxx            │  │
│                         ↓↑         └─────────────────────────┘  │
└─────────────────────────┼───────────────────────────────────────┘
                          │ WebSocket (音频上传/结果下发)
                          ↓
┌─────────────────────────────────────────────────────────────────┐
│                    会议转写服务端 (MeetingTranscribeHandler)      │
│  ┌─────────────────────────────────────────────────────────────┐│
│  │                    MeetingSession (会话管理)                 ││
│  │  ┌───────────┐  ┌───────────┐  ┌───────────────────────┐   ││
│  │  │ 音频缓冲区 │  │ VAD 状态  │  │ Speaker Manager       │   ││
│  │  │ asr_audio │  │ have_voice│  │ 说话人映射/聚类        │   ││
│  │  └───────────┘  └───────────┘  └───────────────────────┘   ││
│  └─────────────────────────────────────────────────────────────┘│
│                          ↓                                      │
│  ┌─────────────────────────────────────────────────────────────┐│
│  │              语音片段处理 (handle_voice_stop)                ││
│  │  ┌─────────────────────┐  ┌─────────────────────────────┐  ││
│  │  │ ASR Provider        │  │ Voiceprint Provider         │  ││
│  │  │ (讯飞/FunASR/豆包)   │  │ (3D-Speaker API)            │  ││
│  │  └─────────────────────┘  └─────────────────────────────┘  ││
│  │            ↓ asyncio.gather (并行执行)  ↓                   ││
│  │  ┌─────────────────────────────────────────────────────┐   ││
│  │  │ 合并结果 → 构建 TranscriptMessage → WebSocket 推送   │   ││
│  │  └─────────────────────────────────────────────────────┘   ││
│  └─────────────────────────────────────────────────────────────┘│
└─────────────────────────────────────────────────────────────────┘
```

### 组件设计

#### 1. MeetingTranscribeHandler (会议转写处理器)

负责处理 `/meeting/transcribe` WebSocket 端点的连接和消息路由。

```python
class MeetingTranscribeHandler:
    """会议转写 WebSocket 处理器"""
    
    def __init__(self, config: dict, vad, asr, voiceprint_provider):
        self.config = config
        self.vad = vad
        self.asr = asr
        self.voiceprint_provider = voiceprint_provider
    
    async def handle_connection(self, websocket) -> None:
        """处理 WebSocket 连接"""
        pass
    
    async def _process_audio(self, session: MeetingSession, audio: bytes) -> None:
        """处理音频数据"""
        pass
    
    async def _handle_voice_stop(self, session: MeetingSession, audio_data: List[bytes]) -> None:
        """处理语音片段结束，并行执行 ASR 和声纹识别"""
        pass
    
    async def _send_transcript(self, websocket, transcript: TranscriptMessage) -> None:
        """发送转写结果到客户端"""
        pass
```

#### 2. MeetingSession (会话状态)

管理单个会议转写会话的状态。

```python
@dataclass
class MeetingSession:
    """会议转写会话状态"""
    session_id: str
    websocket: Any
    audio_format: str = "opus"
    
    # 音频缓冲
    audio_buffer: List[bytes] = field(default_factory=list)
    
    # VAD 状态
    client_audio_buffer: bytearray = field(default_factory=bytearray)
    client_have_voice: bool = False
    client_voice_stop: bool = False
    client_voice_window: deque = field(default_factory=lambda: deque(maxlen=5))
    last_is_voice: bool = False
    last_activity_time: float = 0.0
    
    # 说话人管理
    speaker_manager: SpeakerManager = field(default_factory=SpeakerManager)
    
    # 上一个说话人（用于判断是否换人）
    last_speaker_id: Optional[str] = None
```

#### 3. SpeakerManager (说话人管理器)

管理说话人 ID 分配和名称映射。

```python
class SpeakerManager:
    """说话人管理器"""
    
    def __init__(self):
        self.registered_speakers: Dict[str, str] = {}  # speaker_id -> name
        self.unknown_speaker_count: int = 0
        self.unknown_speaker_map: Dict[str, str] = {}  # voiceprint_hash -> speaker_name
    
    def get_speaker_name(self, voiceprint_result: Optional[str]) -> Tuple[str, str]:
        """
        获取说话人名称
        
        Args:
            voiceprint_result: 声纹识别结果（已注册返回名称，未注册返回 None 或 "未知说话人"）
        
        Returns:
            Tuple[speaker_id, speaker_name]
        """
        pass
    
    def clear(self) -> None:
        """清除会话状态"""
        pass
```

#### 4. TranscriptMessage (转写消息)

定义推送给前端的消息格式。

```python
@dataclass
class TranscriptMessage:
    """转写消息"""
    type: str = "transcript"
    speaker_id: str = ""
    speaker_name: str = ""
    text: str = ""
    is_final: bool = True
    timestamp: int = 0
    
    def to_dict(self) -> dict:
        return {
            "type": self.type,
            "speaker_id": self.speaker_id,
            "speaker_name": self.speaker_name,
            "text": self.text,
            "is_final": self.is_final,
            "timestamp": self.timestamp
        }
```

## 数据模型

### WebSocket 消息协议

#### 客户端 → 服务端

1. **配置消息**
```json
{
    "type": "config",
    "format": "opus"  // 或 "pcm"
}
```

2. **音频数据**
- 二进制格式，Opus 或 PCM 编码

3. **控制消息**
```json
{
    "type": "stop"  // 停止录音
}
```

#### 服务端 → 客户端

1. **转写结果**
```json
{
    "type": "transcript",
    "speaker_id": "speaker_1",
    "speaker_name": "说话人1",
    "text": "今天我们讨论一下项目进度",
    "is_final": true,
    "timestamp": 1703232000000
}
```

2. **错误消息**
```json
{
    "type": "error",
    "message": "ASR 识别失败"
}
```

3. **状态消息**
```json
{
    "type": "status",
    "status": "connected"  // 或 "processing", "idle"
}
```

## 正确性属性

*正确性属性是在所有有效执行中都应保持为真的特征或行为——本质上是关于系统应该做什么的形式化陈述。属性作为人类可读规范和机器可验证正确性保证之间的桥梁。*

### 属性 1: 会话隔离性

*对于任意*两个并发的会议转写会话，一个会话的音频数据和说话人状态不应影响另一个会话的处理结果。

**验证: 需求 8.4**

### 属性 2: 说话人一致性

*对于任意*会话中的同一说话人，无论说话多少次，说话人管理器应返回相同的 speaker_id 和 speaker_name。

**验证: 需求 4.3**

### 属性 3: 并行处理不增加延迟

*对于任意*语音片段，ASR 和声纹识别并行执行的总耗时应不超过 max(ASR耗时, 声纹识别耗时) + 50ms（允许的调度开销）。

**验证: 需求 3.1**

### 属性 4: 音频缓冲完整性

*对于任意*语音片段的开始，由于保留了最近 10 帧音频缓冲，语音起始部分不应丢失超过 100ms 的音频。

**验证: 需求 2.4**

### 属性 5: 消息格式一致性

*对于任意*推送给客户端的转写消息，必须包含 speaker_id、speaker_name、text、is_final 和 timestamp 五个字段。

**验证: 需求 5.2**

## 错误处理

### ASR 失败处理

当 ASR 识别失败时：
1. 记录错误日志
2. 跳过当前语音片段
3. 不向客户端推送该片段的转写结果
4. 继续处理后续音频

### 声纹识别失败处理

当声纹识别失败时：
1. 记录警告日志
2. 将说话人标记为"未知说话人"
3. 继续正常推送转写结果

### WebSocket 连接异常处理

当连接异常断开时：
1. 记录错误日志
2. 清理会话资源（音频缓冲、说话人状态）
3. 释放 VAD/ASR 相关资源

## 测试策略

### 单元测试

1. **SpeakerManager 测试**
   - 测试已注册说话人返回正确名称
   - 测试未注册说话人分配顺序标识符
   - 测试同一未注册说话人返回相同标识符

2. **TranscriptMessage 测试**
   - 测试消息序列化格式正确
   - 测试所有必需字段存在

3. **MeetingSession 测试**
   - 测试会话状态初始化
   - 测试会话资源清理

### 属性测试

1. **会话隔离性测试**
   - 生成随机的并发会话
   - 验证会话间状态不互相影响

2. **说话人一致性测试**
   - 生成随机的说话人序列
   - 验证同一说话人始终返回相同标识符

3. **消息格式测试**
   - 生成随机的转写内容
   - 验证消息格式始终符合规范

### 集成测试

1. **端到端音频处理测试**
   - 使用预录制的测试音频
   - 验证 VAD → ASR → 声纹识别 → 结果推送完整流程

2. **WebSocket 连接测试**
   - 测试连接建立和断开
   - 测试异常断开后的资源清理
