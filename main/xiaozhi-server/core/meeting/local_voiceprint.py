"""
本地声纹识别模块

基于 3D-Speaker (CAM++) 模型实现本地声纹识别和说话人聚类。
无需外部服务，支持动态说话人聚类。
"""

import os
import io
import wave
import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from config.logger import setup_logging

TAG = __name__
logger = setup_logging()


@dataclass
class SpeakerEmbedding:
    """说话人声纹向量"""
    speaker_id: str
    speaker_name: str
    embeddings: List[np.ndarray] = field(default_factory=list)
    
    def get_mean_embedding(self) -> Optional[np.ndarray]:
        """获取平均声纹向量"""
        if not self.embeddings:
            return None
        return np.mean(self.embeddings, axis=0)
    
    def add_embedding(self, embedding: np.ndarray) -> None:
        """添加声纹向量"""
        self.embeddings.append(embedding)


class LocalVoiceprintProvider:
    """
    本地声纹识别提供者
    
    使用 3D-Speaker CAM++ 模型进行声纹提取和说话人聚类。
    支持动态说话人识别，无需预先注册。
    """
    
    def __init__(self, config: dict = None):
        """
        初始化本地声纹识别
        
        Args:
            config: 配置字典，支持以下参数：
                - similarity_threshold: 相似度阈值，默认 0.75
                - model_id: ModelScope 模型 ID
                - model_dir: 本地模型目录
        """
        self.config = config or {}
        self.similarity_threshold = float(self.config.get("similarity_threshold", 0.65))
        self.model_id = self.config.get("model_id", "iic/speech_campplus_sv_zh-cn_16k-common")
        self.model_dir = self.config.get("model_dir", "models/speech_campplus_sv")
        
        self.pipeline = None
        self.model = None
        self.enabled = False
        
        # 说话人声纹库（会话级别）
        self.speaker_embeddings: Dict[str, SpeakerEmbedding] = {}
        self.speaker_count = 0
        
        # 尝试初始化模型
        self._initialize_model()
    
    def _initialize_model(self) -> None:
        """初始化声纹识别模型"""
        try:
            from modelscope.pipelines import pipeline
            from modelscope.utils.constant import Tasks
            
            # 检查本地模型是否存在
            model_path = self.model_dir
            if not os.path.exists(model_path):
                logger.bind(tag=TAG).info(f"本地模型不存在，将从 ModelScope 下载: {self.model_id}")
                model_path = self.model_id
            
            # 使用 speaker_verification pipeline，但我们只用它来提取 embedding
            self.pipeline = pipeline(
                task=Tasks.speaker_verification,
                model=model_path,
                model_revision='v1.0.0'
            )
            # 获取内部模型用于直接提取 embedding
            self.model = self.pipeline.model
            
            self.enabled = True
            logger.bind(tag=TAG).info(
                f"本地声纹识别模型初始化成功: {self.model_id}, "
                f"相似度阈值={self.similarity_threshold}"
            )
            
        except ImportError as e:
            logger.bind(tag=TAG).warning(f"modelscope 未安装或导入失败: {e}")
            self.enabled = False
        except Exception as e:
            logger.bind(tag=TAG).warning(f"声纹识别模型初始化失败: {e}")
            self.enabled = False
    
    def extract_embedding(self, audio_data: bytes) -> Optional[np.ndarray]:
        """
        从音频数据中提取声纹向量
        
        Args:
            audio_data: WAV 格式音频数据
            
        Returns:
            声纹向量 (numpy array)，失败返回 None
        """
        if not self.enabled or self.model is None:
            return None
        
        temp_path = None
        try:
            import torch
            import torchaudio
            
            # 将 bytes 保存为临时文件
            import tempfile
            with tempfile.NamedTemporaryFile(suffix='.wav', delete=False, dir='/tmp') as f:
                f.write(audio_data)
                temp_path = f.name
            
            # 加载音频
            waveform, sample_rate = torchaudio.load(temp_path)
            
            # 重采样到 16kHz
            if sample_rate != 16000:
                resampler = torchaudio.transforms.Resample(sample_rate, 16000)
                waveform = resampler(waveform)
            
            # 确保是单声道
            if waveform.shape[0] > 1:
                waveform = waveform.mean(dim=0, keepdim=True)
            
            # 使用模型提取 embedding
            self.model.eval()
            with torch.no_grad():
                embedding = self.model(waveform)
                if isinstance(embedding, torch.Tensor):
                    return embedding.cpu().numpy().flatten()
            
            return None
                    
        except Exception as e:
            logger.bind(tag=TAG).error(f"提取声纹向量失败: {e}")
            return None
        finally:
            # 清理临时文件
            if temp_path and os.path.exists(temp_path):
                try:
                    os.remove(temp_path)
                except:
                    pass
    
    @staticmethod
    def cosine_similarity(emb1: np.ndarray, emb2: np.ndarray) -> float:
        """
        计算两个向量的余弦相似度
        
        Args:
            emb1: 向量1
            emb2: 向量2
            
        Returns:
            相似度分数 (0-1)
        """
        if emb1 is None or emb2 is None:
            return 0.0
        
        # 归一化
        emb1_norm = emb1 / (np.linalg.norm(emb1) + 1e-8)
        emb2_norm = emb2 / (np.linalg.norm(emb2) + 1e-8)
        
        # 计算余弦相似度
        similarity = np.dot(emb1_norm, emb2_norm)
        
        return float(similarity)
    
    def identify_or_create_speaker(
        self, 
        audio_data: bytes
    ) -> Tuple[str, str, float]:
        """
        识别说话人或创建新说话人
        
        基于声纹相似度进行聚类：
        - 如果与已有说话人相似度超过阈值，归为该说话人
        - 否则创建新说话人
        
        Args:
            audio_data: WAV 格式音频数据
            
        Returns:
            Tuple[speaker_id, speaker_name, similarity_score]
        """
        if not self.enabled:
            # 模型未启用，返回默认说话人
            return self._create_new_speaker(None)
        
        # 提取当前音频的声纹向量
        current_embedding = self.extract_embedding(audio_data)
        
        if current_embedding is None:
            logger.bind(tag=TAG).warning("无法提取声纹向量，分配新说话人")
            return self._create_new_speaker(None)
        
        # 与已有说话人比较
        best_match_id = None
        best_similarity = 0.0
        
        for speaker_id, speaker_emb in self.speaker_embeddings.items():
            mean_emb = speaker_emb.get_mean_embedding()
            if mean_emb is not None:
                similarity = self.cosine_similarity(current_embedding, mean_emb)
                if similarity > best_similarity:
                    best_similarity = similarity
                    best_match_id = speaker_id
        
        # 判断是否匹配已有说话人
        if best_match_id and best_similarity >= self.similarity_threshold:
            # 匹配成功，更新该说话人的声纹库
            self.speaker_embeddings[best_match_id].add_embedding(current_embedding)
            speaker_name = self.speaker_embeddings[best_match_id].speaker_name
            
            logger.bind(tag=TAG).debug(
                f"匹配到已有说话人: {speaker_name}, 相似度={best_similarity:.3f}"
            )
            
            return (best_match_id, speaker_name, best_similarity)
        else:
            # 创建新说话人
            return self._create_new_speaker(current_embedding)
    
    def _create_new_speaker(
        self, 
        embedding: Optional[np.ndarray]
    ) -> Tuple[str, str, float]:
        """
        创建新说话人
        
        Args:
            embedding: 声纹向量（可选）
            
        Returns:
            Tuple[speaker_id, speaker_name, similarity_score]
        """
        self.speaker_count += 1
        speaker_id = f"speaker_{self.speaker_count}"
        speaker_name = f"说话人{self.speaker_count}"
        
        # 创建说话人记录
        speaker_emb = SpeakerEmbedding(
            speaker_id=speaker_id,
            speaker_name=speaker_name
        )
        
        if embedding is not None:
            speaker_emb.add_embedding(embedding)
        
        self.speaker_embeddings[speaker_id] = speaker_emb
        
        logger.bind(tag=TAG).debug(f"创建新说话人: {speaker_name}")
        
        return (speaker_id, speaker_name, 1.0)
    
    async def identify_speaker(
        self, 
        audio_data: bytes, 
        session_id: str
    ) -> Optional[str]:
        """
        异步识别说话人（兼容现有接口）
        
        Args:
            audio_data: WAV 格式音频数据
            session_id: 会话 ID
            
        Returns:
            说话人名称
        """
        speaker_id, speaker_name, similarity = self.identify_or_create_speaker(audio_data)
        return speaker_name
    
    def get_speaker_count(self) -> int:
        """获取当前说话人数量"""
        return len(self.speaker_embeddings)
    
    def get_all_speakers(self) -> Dict[str, str]:
        """获取所有说话人映射"""
        return {
            speaker_id: emb.speaker_name 
            for speaker_id, emb in self.speaker_embeddings.items()
        }
    
    def clear(self) -> None:
        """清除会话状态"""
        self.speaker_embeddings.clear()
        self.speaker_count = 0
        logger.bind(tag=TAG).debug("本地声纹识别状态已清除")
