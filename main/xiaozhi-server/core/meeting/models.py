"""
会议转写数据模型

定义会议转写功能所需的核心数据类型。
"""

import uuid
import time
from dataclasses import dataclass, field
from typing import Any, Optional, List, TYPE_CHECKING
from collections import deque

if TYPE_CHECKING:
    from core.meeting.speaker_manager import SpeakerManager


@dataclass
class TranscriptMessage:
    """
    转写消息数据类
    
    用于表示推送给前端的转写结果消息。
    
    Attributes:
        type: 消息类型，固定为 "transcript"
        speaker_id: 说话人唯一标识符
        speaker_name: 说话人显示名称
        text: 转写文本内容
        is_final: 是否为最终结果（非中间结果）
        timestamp: 消息时间戳（毫秒）
    """
    type: str = "transcript"
    speaker_id: str = ""
    speaker_name: str = ""
    text: str = ""
    is_final: bool = True
    timestamp: int = 0
    
    def to_dict(self) -> dict:
        """
        将消息序列化为字典格式
        
        Returns:
            包含所有字段的字典，可直接用于 JSON 序列化
        """
        return {
            "type": self.type,
            "speaker_id": self.speaker_id,
            "speaker_name": self.speaker_name,
            "text": self.text,
            "is_final": self.is_final,
            "timestamp": self.timestamp
        }


@dataclass
class MeetingSession:
    """
    会议转写会话状态数据类
    
    管理单个会议转写会话的所有状态信息，包括音频缓冲、VAD 状态和说话人管理。
    
    Attributes:
        session_id: 会话唯一标识符
        websocket: WebSocket 连接对象
        audio_format: 音频格式，支持 "opus" 或 "pcm"
        
        # 音频缓冲
        audio_buffer: 当前语音片段的音频数据缓冲
        
        # VAD 状态
        client_audio_buffer: 客户端音频数据缓冲区
        client_have_voice: 当前是否检测到语音活动
        client_voice_stop: 语音是否已停止
        client_voice_window: 语音活动检测滑动窗口（用于判断语音开始）
        last_is_voice: 上一帧是否为语音
        last_activity_time: 最后活动时间戳（毫秒）
        pre_voice_buffer: 语音前缓冲区（保留最近 10 帧，避免丢失语音起始部分）
        
        # 说话人管理
        speaker_manager: 说话人管理器实例
        last_speaker_id: 上一个说话人 ID（用于判断是否换人）
    """
    session_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    websocket: Any = None
    audio_format: str = "opus"
    
    # 音频缓冲
    audio_buffer: List[bytes] = field(default_factory=list)
    
    # VAD 状态
    client_audio_buffer: bytearray = field(default_factory=bytearray)
    client_have_voice: bool = False
    client_voice_stop: bool = False
    client_voice_window: deque = field(default_factory=lambda: deque(maxlen=5))
    last_is_voice: bool = False
    last_activity_time: float = field(default_factory=lambda: time.time() * 1000)
    pre_voice_buffer: deque = field(default_factory=lambda: deque(maxlen=10))
    
    # 说话人管理
    speaker_manager: Optional["SpeakerManager"] = None
    last_speaker_id: Optional[str] = None
    
    def __post_init__(self):
        """初始化后处理，延迟导入 SpeakerManager 避免循环依赖"""
        if self.speaker_manager is None:
            from core.meeting.speaker_manager import SpeakerManager
            # 默认启用本地声纹识别
            self.speaker_manager = SpeakerManager(
                use_local_voiceprint=True,
                voiceprint_config={"similarity_threshold": 0.65}
            )
    
    def clear(self) -> None:
        """
        清理会话资源
        
        在会话结束时调用，释放所有缓冲区和状态。
        """
        self.audio_buffer.clear()
        self.client_audio_buffer.clear()
        self.client_have_voice = False
        self.client_voice_stop = False
        self.client_voice_window.clear()
        self.last_is_voice = False
        self.pre_voice_buffer.clear()
        self.last_speaker_id = None
        
        if self.speaker_manager:
            self.speaker_manager.clear()
    
    def to_dict(self) -> dict:
        """
        将会话状态序列化为字典格式（用于调试）
        
        Returns:
            包含会话状态信息的字典
        """
        return {
            "session_id": self.session_id,
            "audio_format": self.audio_format,
            "audio_buffer_size": len(self.audio_buffer),
            "client_have_voice": self.client_have_voice,
            "client_voice_stop": self.client_voice_stop,
            "last_is_voice": self.last_is_voice,
            "last_activity_time": self.last_activity_time,
            "pre_voice_buffer_size": len(self.pre_voice_buffer),
            "last_speaker_id": self.last_speaker_id
        }
