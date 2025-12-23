"""
会议转写 WebSocket 处理器

负责处理 /meeting/transcribe WebSocket 端点的连接和消息路由。
实现实时语音转写和说话人区分功能。
"""

import json
import time
import asyncio
import numpy as np
import torch
import opuslib_next
from typing import List, Optional, Any
from aiohttp import web, WSMsgType

from config.logger import setup_logging
from core.meeting.models import TranscriptMessage, MeetingSession

TAG = __name__
logger = setup_logging()

# 全局本地声纹识别提供者（预加载，避免每个会话重复初始化）
_local_voiceprint_provider = None
_local_voiceprint_initialized = False


def _get_local_voiceprint_provider():
    """获取全局本地声纹识别提供者（懒加载单例）"""
    global _local_voiceprint_provider, _local_voiceprint_initialized
    
    if not _local_voiceprint_initialized:
        _local_voiceprint_initialized = True
        try:
            from core.meeting.local_voiceprint import LocalVoiceprintProvider
            _local_voiceprint_provider = LocalVoiceprintProvider({
                "similarity_threshold": 0.70
            })
            if _local_voiceprint_provider.enabled:
                logger.bind(tag=TAG).info("本地声纹识别模型已预加载")
            else:
                logger.bind(tag=TAG).warning("本地声纹识别模型加载失败，将使用简化模式")
                _local_voiceprint_provider = None
        except Exception as e:
            logger.bind(tag=TAG).warning(f"本地声纹识别初始化失败: {e}")
            _local_voiceprint_provider = None
    
    return _local_voiceprint_provider


class MeetingTranscribeHandler:
    """
    会议转写 WebSocket 处理器
    
    处理 /meeting/transcribe 端点的 WebSocket 连接，
    实现实时语音转写和说话人区分。
    
    Attributes:
        config: 服务配置
        vad: VAD 提供者实例
        asr: ASR 提供者实例
        voiceprint_provider: 声纹识别提供者实例
    """
    
    def __init__(self, config: dict, vad: Any, asr: Any, voiceprint_provider: Any = None):
        """
        初始化会议转写处理器
        
        Args:
            config: 服务配置字典
            vad: VAD 提供者实例（用于语音活动检测）
            asr: ASR 提供者实例（用于语音识别）
            voiceprint_provider: 声纹识别提供者实例（可选，用于说话人识别）
        """
        self.config = config
        self.vad = vad
        self.asr = asr
        self.voiceprint_provider = voiceprint_provider
        
        # VAD 配置参数
        vad_config = config.get("VAD", {}).get("SileroVAD", {})
        threshold = vad_config.get("threshold", "0.5")
        threshold_low = vad_config.get("threshold_low", "0.2")
        min_silence_duration_ms = vad_config.get("min_silence_duration_ms", "1000")
        
        self.vad_threshold = float(threshold) if threshold else 0.5
        self.vad_threshold_low = float(threshold_low) if threshold_low else 0.2
        self.silence_threshold_ms = int(min_silence_duration_ms) if min_silence_duration_ms else 1000
        self.frame_window_threshold = 3
        
        # 预加载本地声纹识别模型
        self.local_voiceprint = _get_local_voiceprint_provider()
        
        logger.bind(tag=TAG).info(
            f"会议转写处理器初始化完成: VAD阈值={self.vad_threshold}, "
            f"静默阈值={self.silence_threshold_ms}ms"
        )

    async def handle_connection(self, request: web.Request) -> web.WebSocketResponse:
        """
        处理 WebSocket 连接
        
        Args:
            request: aiohttp 请求对象
            
        Returns:
            WebSocket 响应对象
        """
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        
        # 创建会话
        session = MeetingSession(websocket=ws)
        logger.bind(tag=TAG).info(f"新会议转写会话建立: {session.session_id}")
        
        # 创建 Opus 解码器
        decoder = None
        try:
            decoder = opuslib_next.Decoder(16000, 1)
        except Exception as e:
            logger.bind(tag=TAG).error(f"创建 Opus 解码器失败: {e}")
        
        # 发送连接成功状态
        await self._send_status(ws, "connected", session.session_id)
        
        try:
            async for msg in ws:
                logger.bind(tag=TAG).info(f"收到消息: type={msg.type}")
                if msg.type == WSMsgType.TEXT:
                    # 处理 JSON 消息（配置、控制命令）
                    logger.bind(tag=TAG).info(f"文本消息内容: {msg.data[:200] if msg.data else 'empty'}")
                    await self._handle_text_message(session, msg.data)
                    
                elif msg.type == WSMsgType.BINARY:
                    # 处理音频数据
                    await self._process_audio(session, msg.data, decoder)
                    
                elif msg.type == WSMsgType.ERROR:
                    logger.bind(tag=TAG).error(
                        f"WebSocket 错误: {ws.exception()}"
                    )
                    break
                    
                elif msg.type == WSMsgType.CLOSE:
                    logger.bind(tag=TAG).info(f"收到关闭消息: {msg.data}")
                    break
                    
        except Exception as e:
            logger.bind(tag=TAG).error(f"处理 WebSocket 消息时出错: {e}")
            import traceback
            logger.bind(tag=TAG).debug(f"错误详情: {traceback.format_exc()}")
            
        finally:
            # 清理会话资源
            self._cleanup_session(session)
            if decoder is not None:
                try:
                    del decoder
                except Exception:
                    pass
            logger.bind(tag=TAG).info(f"会议转写会话结束: {session.session_id}")
        
        return ws
    
    async def _handle_text_message(self, session: MeetingSession, data: str) -> None:
        """
        处理文本消息（JSON 格式）
        
        Args:
            session: 会话对象
            data: JSON 字符串
        """
        try:
            message = json.loads(data)
            msg_type = message.get("type", "")
            
            if msg_type == "config":
                await self._handle_config_message(session, message)
            elif msg_type == "stop":
                # 处理停止命令，如果有未处理的音频则先处理
                if session.audio_buffer:
                    await self._handle_voice_stop(session, session.audio_buffer.copy())
                    session.audio_buffer.clear()
                logger.bind(tag=TAG).info(f"收到停止命令: {session.session_id}")
            else:
                logger.bind(tag=TAG).warning(f"未知消息类型: {msg_type}")
                
        except json.JSONDecodeError as e:
            logger.bind(tag=TAG).error(f"JSON 解析失败: {e}")
    
    async def _handle_config_message(self, session: MeetingSession, message: dict) -> None:
        """
        处理配置消息
        
        Args:
            session: 会话对象
            message: 配置消息字典
        """
        audio_format = message.get("format", "opus")
        if audio_format in ["opus", "pcm"]:
            session.audio_format = audio_format
            logger.bind(tag=TAG).info(
                f"会话 {session.session_id} 配置音频格式: {audio_format}"
            )
        else:
            logger.bind(tag=TAG).warning(f"不支持的音频格式: {audio_format}")

    async def _process_audio(
        self, 
        session: MeetingSession, 
        audio: bytes, 
        decoder: Optional[opuslib_next.Decoder]
    ) -> None:
        """
        处理音频数据
        
        使用 VAD 检测语音活动，在语音停止时触发 ASR 和声纹识别。
        
        Args:
            session: 会话对象
            audio: 音频数据（Opus 或 PCM 格式）
            decoder: Opus 解码器实例
        """
        try:
            # 保存原始音频到缓冲区
            session.audio_buffer.append(audio)
            
            # 保留最近 10 帧到预缓冲区（避免丢失语音起始部分）
            session.pre_voice_buffer.append(audio)
            
            # 解码音频用于 VAD 检测
            if session.audio_format == "opus" and decoder is not None:
                try:
                    pcm_frame = decoder.decode(audio, 960)
                    session.client_audio_buffer.extend(pcm_frame)
                except opuslib_next.OpusError as e:
                    logger.bind(tag=TAG).debug(f"Opus 解码错误: {e}")
                    return
            elif session.audio_format == "pcm":
                session.client_audio_buffer.extend(audio)
            else:
                return
            
            # 处理缓冲区中的完整帧（每次处理 512 采样点）
            client_have_voice = False
            while len(session.client_audio_buffer) >= 512 * 2:
                # 提取前 512 个采样点（1024 字节）
                chunk = session.client_audio_buffer[:512 * 2]
                session.client_audio_buffer = session.client_audio_buffer[512 * 2:]
                
                # 转换为模型需要的张量格式
                audio_int16 = np.frombuffer(chunk, dtype=np.int16)
                audio_float32 = audio_int16.astype(np.float32) / 32768.0
                audio_tensor = torch.from_numpy(audio_float32)
                
                # 检测语音活动
                with torch.no_grad():
                    speech_prob = self.vad.model(audio_tensor, 16000).item()
                
                # 双阈值判断
                if speech_prob >= self.vad_threshold:
                    is_voice = True
                elif speech_prob <= self.vad_threshold_low:
                    is_voice = False
                else:
                    is_voice = session.last_is_voice
                
                session.last_is_voice = is_voice
                
                # 更新滑动窗口
                session.client_voice_window.append(is_voice)
                client_have_voice = (
                    session.client_voice_window.count(True) >= self.frame_window_threshold
                )
                
                # 检测语音停止
                if session.client_have_voice and not client_have_voice:
                    stop_duration = time.time() * 1000 - session.last_activity_time
                    if stop_duration >= self.silence_threshold_ms:
                        session.client_voice_stop = True
                
                if client_have_voice:
                    session.client_have_voice = True
                    session.last_activity_time = time.time() * 1000
            
            # 如果没有检测到语音，只保留最近的音频
            if not client_have_voice and not session.client_have_voice:
                session.audio_buffer = list(session.pre_voice_buffer)
                return
            
            # 语音停止时触发处理
            if session.client_voice_stop:
                audio_to_process = session.audio_buffer.copy()
                session.audio_buffer.clear()
                self._reset_vad_states(session)
                
                if len(audio_to_process) > 15:
                    await self._handle_voice_stop(session, audio_to_process)
                    
        except Exception as e:
            logger.bind(tag=TAG).error(f"处理音频数据时出错: {e}")
            import traceback
            logger.bind(tag=TAG).debug(f"错误详情: {traceback.format_exc()}")
    
    def _reset_vad_states(self, session: MeetingSession) -> None:
        """
        重置 VAD 状态
        
        Args:
            session: 会话对象
        """
        session.client_have_voice = False
        session.client_voice_stop = False
        session.client_voice_window.clear()
        session.last_is_voice = False

    async def _handle_voice_stop(
        self, 
        session: MeetingSession, 
        audio_data: List[bytes]
    ) -> None:
        """
        处理语音片段结束，并行执行 ASR 和声纹识别
        
        Args:
            session: 会话对象
            audio_data: 音频数据列表
        """
        try:
            total_start_time = time.monotonic()
            
            logger.bind(tag=TAG).info(
                f"开始处理语音片段: 音频包数量={len(audio_data)}, "
                f"格式={session.audio_format}"
            )
            
            # 解码音频数据
            if session.audio_format == "opus":
                pcm_data = self._decode_opus(audio_data)
            else:
                pcm_data = audio_data
            
            combined_pcm_data = b"".join(pcm_data)
            
            # 计算音频时长（16kHz, 16bit, mono = 32000 bytes/sec）
            duration_sec = len(combined_pcm_data) / 32000
            
            logger.bind(tag=TAG).info(
                f"合并后 PCM 数据大小: {len(combined_pcm_data)} 字节, "
                f"约 {duration_sec:.2f} 秒"
            )
            
            if len(combined_pcm_data) == 0:
                logger.bind(tag=TAG).warning("音频数据为空，跳过处理")
                return
            
            # 准备 WAV 数据用于声纹识别
            wav_data = self._pcm_to_wav(combined_pcm_data) if combined_pcm_data else None
            
            # 定义 ASR 任务
            asr_task = self.asr.speech_to_text(
                audio_data, 
                session.session_id, 
                session.audio_format
            )
            
            # 并行执行 ASR 和声纹识别（外部服务）
            if self.voiceprint_provider and wav_data:
                voiceprint_task = self.voiceprint_provider.identify_speaker(
                    wav_data, 
                    session.session_id
                )
                # 使用 asyncio.gather 并行执行
                asr_result, voiceprint_result = await asyncio.gather(
                    asr_task, 
                    voiceprint_task, 
                    return_exceptions=True
                )
            else:
                asr_result = await asr_task
                voiceprint_result = None
            
            # 处理 ASR 结果
            if isinstance(asr_result, Exception):
                logger.bind(tag=TAG).error(f"ASR 识别失败: {asr_result}")
                await self._send_error(session.websocket, "ASR 识别失败")
                return
            
            raw_text, _ = asr_result if asr_result else ("", None)
            
            if not raw_text or not raw_text.strip():
                logger.bind(tag=TAG).debug("ASR 返回空文本，跳过")
                return
            
            # 处理声纹识别结果
            if isinstance(voiceprint_result, Exception):
                logger.bind(tag=TAG).warning(f"声纹识别失败: {voiceprint_result}")
                voiceprint_result = None
            
            # 获取说话人信息
            # 优先使用外部声纹识别结果，否则使用本地声纹聚类
            if voiceprint_result:
                # 使用外部声纹识别结果
                speaker_id, speaker_name = session.speaker_manager.get_speaker_name(
                    voiceprint_result
                )
            elif wav_data and self.local_voiceprint and self.local_voiceprint.enabled:
                # 使用预加载的本地声纹聚类
                speaker_id, speaker_name, similarity = self.local_voiceprint.identify_or_create_speaker(wav_data)
                logger.bind(tag=TAG).debug(f"本地声纹识别: {speaker_name}, 相似度={similarity:.3f}")
            else:
                # 回退到简化模式
                speaker_id, speaker_name = session.speaker_manager.get_speaker_name(None)
            
            # 构建转写消息
            transcript = TranscriptMessage(
                speaker_id=speaker_id,
                speaker_name=speaker_name,
                text=raw_text.strip(),
                is_final=True,
                timestamp=int(time.time() * 1000)
            )
            
            # 发送转写结果
            await self._send_transcript(session.websocket, transcript)
            
            # 更新上一个说话人
            session.last_speaker_id = speaker_id
            
            # 性能监控
            total_time = time.monotonic() - total_start_time
            logger.bind(tag=TAG).info(
                f"语音片段处理完成: 说话人={speaker_name}, "
                f"文本长度={len(raw_text)}, 耗时={total_time:.3f}s"
            )
            
        except Exception as e:
            logger.bind(tag=TAG).error(f"处理语音片段时出错: {e}")
            import traceback
            logger.bind(tag=TAG).debug(f"错误详情: {traceback.format_exc()}")
            await self._send_error(session.websocket, "处理语音片段时出错")
    
    @staticmethod
    def _decode_opus(opus_data: List[bytes]) -> List[bytes]:
        """
        将 Opus 音频数据解码为 PCM 数据
        
        Args:
            opus_data: Opus 编码的音频数据列表
            
        Returns:
            PCM 音频数据列表
        """
        decoder = None
        try:
            decoder = opuslib_next.Decoder(16000, 1)
            pcm_data = []
            buffer_size = 960
            
            for i, opus_packet in enumerate(opus_data):
                try:
                    if not opus_packet or len(opus_packet) == 0:
                        continue
                    
                    pcm_frame = decoder.decode(opus_packet, buffer_size)
                    if pcm_frame and len(pcm_frame) > 0:
                        pcm_data.append(pcm_frame)
                        
                except opuslib_next.OpusError as e:
                    logger.bind(tag=TAG).warning(f"Opus 解码错误，跳过数据包 {i}: {e}")
                except Exception as e:
                    logger.bind(tag=TAG).error(f"音频处理错误，数据包 {i}: {e}")
            
            return pcm_data
            
        except Exception as e:
            logger.bind(tag=TAG).error(f"音频解码过程发生错误: {e}")
            return []
        finally:
            if decoder is not None:
                try:
                    del decoder
                except Exception:
                    pass
    
    @staticmethod
    def _pcm_to_wav(pcm_data: bytes) -> bytes:
        """
        将 PCM 数据转换为 WAV 格式
        
        Args:
            pcm_data: PCM 音频数据
            
        Returns:
            WAV 格式音频数据
        """
        import io
        import wave
        
        if len(pcm_data) == 0:
            logger.bind(tag=TAG).warning("PCM 数据为空，无法转换 WAV")
            return b""
        
        # 确保数据长度是偶数（16 位音频）
        if len(pcm_data) % 2 != 0:
            pcm_data = pcm_data[:-1]
        
        wav_buffer = io.BytesIO()
        try:
            with wave.open(wav_buffer, 'wb') as wav_file:
                wav_file.setnchannels(1)       # 单声道
                wav_file.setsampwidth(2)       # 16 位
                wav_file.setframerate(16000)   # 16kHz 采样率
                wav_file.writeframes(pcm_data)
            
            wav_buffer.seek(0)
            return wav_buffer.read()
        except Exception as e:
            logger.bind(tag=TAG).error(f"WAV 转换失败: {e}")
            return b""

    async def _send_transcript(
        self, 
        websocket: web.WebSocketResponse, 
        transcript: TranscriptMessage
    ) -> None:
        """
        发送转写结果到客户端
        
        Args:
            websocket: WebSocket 连接
            transcript: 转写消息对象
        """
        try:
            await websocket.send_json(transcript.to_dict())
            logger.bind(tag=TAG).debug(
                f"发送转写结果: {transcript.speaker_name}: {transcript.text[:50]}..."
            )
        except Exception as e:
            logger.bind(tag=TAG).error(f"发送转写结果失败: {e}")
    
    async def _send_error(
        self, 
        websocket: web.WebSocketResponse, 
        message: str
    ) -> None:
        """
        发送错误消息到客户端
        
        Args:
            websocket: WebSocket 连接
            message: 错误消息
        """
        try:
            await websocket.send_json({
                "type": "error",
                "message": message
            })
        except Exception as e:
            logger.bind(tag=TAG).error(f"发送错误消息失败: {e}")
    
    async def _send_status(
        self, 
        websocket: web.WebSocketResponse, 
        status: str,
        session_id: str = ""
    ) -> None:
        """
        发送状态消息到客户端
        
        Args:
            websocket: WebSocket 连接
            status: 状态字符串
            session_id: 会话 ID
        """
        try:
            await websocket.send_json({
                "type": "status",
                "status": status,
                "session_id": session_id
            })
        except Exception as e:
            logger.bind(tag=TAG).error(f"发送状态消息失败: {e}")
    
    def _cleanup_session(self, session: MeetingSession) -> None:
        """
        清理会话资源
        
        Args:
            session: 会话对象
        """
        try:
            session.clear()
            logger.bind(tag=TAG).debug(f"会话资源已清理: {session.session_id}")
        except Exception as e:
            logger.bind(tag=TAG).error(f"清理会话资源失败: {e}")
