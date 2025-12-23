"""
说话人管理器

负责说话人 ID 分配和名称映射。
支持已注册说话人（通过声纹识别）和未注册说话人的顺序标识符分配。
支持本地声纹聚类（无需外部服务）。
"""

from typing import Dict, Tuple, Optional
from config.logger import setup_logging

TAG = __name__
logger = setup_logging()


class SpeakerManager:
    """
    说话人管理器
    
    管理说话人 ID 分配和名称映射，支持已注册说话人和未注册说话人的处理。
    
    对于已注册说话人：返回声纹识别的名称
    对于未注册说话人：分配顺序标识符（说话人1、说话人2...）
    
    支持本地声纹聚类模式：
    - 使用本地 3D-Speaker 模型进行声纹提取
    - 基于相似度自动聚类说话人
    
    Attributes:
        registered_speakers: 已注册说话人映射 (speaker_id -> name)
        unknown_speaker_count: 未注册说话人计数器
        unknown_speaker_map: 未注册说话人映射 (voiceprint_hash -> speaker_id)
        speaker_id_to_name: 说话人 ID 到名称的映射
        local_voiceprint: 本地声纹识别提供者
    """
    
    def __init__(self, use_local_voiceprint: bool = True, voiceprint_config: dict = None):
        """
        初始化说话人管理器
        
        Args:
            use_local_voiceprint: 是否使用本地声纹识别
            voiceprint_config: 本地声纹识别配置
        """
        # 已注册说话人映射：speaker_id -> name
        self.registered_speakers: Dict[str, str] = {}
        
        # 未注册说话人计数器
        self.unknown_speaker_count: int = 0
        
        # 未注册说话人映射：用于跟踪同一未注册说话人
        self.unknown_speaker_map: Dict[str, str] = {}
        
        # 说话人 ID 到名称的映射（用于快速查找）
        self.speaker_id_to_name: Dict[str, str] = {}
        
        # 本地声纹识别提供者
        self.local_voiceprint = None
        self.use_local_voiceprint = use_local_voiceprint
        
        if use_local_voiceprint:
            self._initialize_local_voiceprint(voiceprint_config)
    
    def _initialize_local_voiceprint(self, config: dict = None) -> None:
        """初始化本地声纹识别"""
        try:
            from core.meeting.local_voiceprint import LocalVoiceprintProvider
            self.local_voiceprint = LocalVoiceprintProvider(config or {})
            if self.local_voiceprint.enabled:
                logger.bind(tag=TAG).info("本地声纹识别已启用")
            else:
                logger.bind(tag=TAG).warning("本地声纹识别初始化失败，将使用简化模式")
                self.local_voiceprint = None
        except Exception as e:
            logger.bind(tag=TAG).warning(f"本地声纹识别初始化失败: {e}")
            self.local_voiceprint = None
    
    def get_speaker_name(self, voiceprint_result: Optional[str]) -> Tuple[str, str]:
        """
        获取说话人名称
        
        根据声纹识别结果返回说话人 ID 和名称。
        - 如果是已注册说话人，返回注册的名称
        - 如果是未注册说话人，分配顺序标识符
        
        Args:
            voiceprint_result: 声纹识别结果
                - 已注册说话人：返回注册的名称（如 "张三"）
                - 未注册说话人：返回 None 或 "未知说话人"
        
        Returns:
            Tuple[speaker_id, speaker_name]: 说话人 ID 和显示名称
        """
        # 情况 1：已注册说话人（声纹识别返回了具体名称）
        if voiceprint_result and voiceprint_result != "未知说话人":
            speaker_id = f"registered_{voiceprint_result}"
            speaker_name = voiceprint_result
            
            # 缓存映射关系
            if speaker_id not in self.speaker_id_to_name:
                self.speaker_id_to_name[speaker_id] = speaker_name
                self.registered_speakers[speaker_id] = speaker_name
                logger.bind(tag=TAG).debug(f"识别到已注册说话人: {speaker_name}")
            
            return (speaker_id, speaker_name)
        
        # 情况 2：未注册说话人
        # 由于声纹识别无法区分不同的未知说话人，每次都分配新的标识符
        # 注意：这是一个简化实现，实际场景中可能需要更复杂的聚类算法
        self.unknown_speaker_count += 1
        speaker_id = f"unknown_{self.unknown_speaker_count}"
        speaker_name = f"说话人{self.unknown_speaker_count}"
        
        # 缓存映射关系
        self.speaker_id_to_name[speaker_id] = speaker_name
        logger.bind(tag=TAG).debug(f"分配未注册说话人标识符: {speaker_name}")
        
        return (speaker_id, speaker_name)
    
    def get_speaker_by_audio(self, audio_data: bytes) -> Tuple[str, str]:
        """
        根据音频数据识别说话人（使用本地声纹聚类）
        
        Args:
            audio_data: WAV 格式音频数据
            
        Returns:
            Tuple[speaker_id, speaker_name]: 说话人 ID 和显示名称
        """
        if self.local_voiceprint and self.local_voiceprint.enabled:
            # 使用本地声纹识别进行聚类
            speaker_id, speaker_name, similarity = self.local_voiceprint.identify_or_create_speaker(audio_data)
            
            # 缓存映射关系
            if speaker_id not in self.speaker_id_to_name:
                self.speaker_id_to_name[speaker_id] = speaker_name
            
            logger.bind(tag=TAG).debug(
                f"本地声纹识别: {speaker_name}, 相似度={similarity:.3f}"
            )
            
            return (speaker_id, speaker_name)
        else:
            # 回退到简化模式：每次分配新说话人
            return self.get_speaker_name(None)
    
    def get_speaker_by_id(self, speaker_id: str) -> Optional[str]:
        """
        根据说话人 ID 获取名称
        
        Args:
            speaker_id: 说话人 ID
        
        Returns:
            说话人名称，如果不存在返回 None
        """
        return self.speaker_id_to_name.get(speaker_id)
    
    def get_all_speakers(self) -> Dict[str, str]:
        """
        获取所有说话人映射
        
        Returns:
            说话人 ID 到名称的映射字典
        """
        return self.speaker_id_to_name.copy()
    
    def get_speaker_count(self) -> int:
        """
        获取说话人总数
        
        Returns:
            说话人总数（包括已注册和未注册）
        """
        if self.local_voiceprint and self.local_voiceprint.enabled:
            return self.local_voiceprint.get_speaker_count()
        return len(self.speaker_id_to_name)
    
    def clear(self) -> None:
        """
        清除会话状态
        
        在会话结束时调用，重置所有说话人映射和计数器。
        """
        self.registered_speakers.clear()
        self.unknown_speaker_count = 0
        self.unknown_speaker_map.clear()
        self.speaker_id_to_name.clear()
        
        # 清除本地声纹识别状态
        if self.local_voiceprint:
            self.local_voiceprint.clear()
        
        logger.bind(tag=TAG).debug("说话人管理器状态已清除")
