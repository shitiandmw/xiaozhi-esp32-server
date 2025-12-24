"""
Fun-ASR-Nano-2512 本地语音识别提供者

Fun-ASR-Nano 是通义实验室推出的端到端语音识别大模型：
- 训练数据：数千万小时真实语音数据
- 参数量：800M
- 支持语言：中文、英文、日文等31种语言
- 中文方言：吴语、粤语、闽语、客家话、赣语、湘语、晋语（7种）
- 地区口音：河南、陕西、湖北、四川、重庆、云南、贵州、广东、广西等26个地区
- 特殊功能：歌词识别、说唱语音识别

使用队列机制处理 ASR 请求，避免阻塞音频接收。
"""

import os
import io
import sys
import time
import shutil
import asyncio
import uuid
from dataclasses import dataclass
from typing import Optional, Tuple, List, Dict

from config.logger import setup_logging
from core.providers.asr.base import ASRProviderBase
from core.providers.asr.dto.dto import InterfaceType

TAG = __name__
logger = setup_logging()

MAX_RETRIES = 2
RETRY_DELAY = 1


@dataclass
class ASRRequest:
    """ASR 请求"""
    request_id: str
    pcm_data: bytes
    session_id: str
    future: asyncio.Future
    file_path: Optional[str] = None


class CaptureOutput:
    """捕获标准输出"""
    def __enter__(self):
        self._output = io.StringIO()
        self._original_stdout = sys.stdout
        sys.stdout = self._output

    def __exit__(self, exc_type, exc_value, traceback):
        sys.stdout = self._original_stdout
        self.output = self._output.getvalue()
        self._output.close()
        if self.output:
            logger.bind(tag=TAG).info(self.output.strip())


class ASRProvider(ASRProviderBase):
    """Fun-ASR-Nano-2512 本地语音识别提供者（队列模式）"""
    
    def __init__(self, config: dict, delete_audio_file: bool):
        super().__init__()
        
        self.interface_type = InterfaceType.LOCAL
        self.model_dir = config.get("model_dir", "FunAudioLLM/Fun-ASR-Nano-2512")
        self.output_dir = config.get("output_dir", "tmp/")
        self.delete_audio_file = delete_audio_file
        self.language = config.get("language", "中文")
        self.device = config.get("device", "cpu")
        
        # 请求队列
        self._queue: asyncio.Queue[ASRRequest] = asyncio.Queue()
        self._worker_task: Optional[asyncio.Task] = None
        self._running = False
        
        # 确保输出目录存在
        os.makedirs(self.output_dir, exist_ok=True)
        
        # 加载模型
        self._load_model()
        
        # 启动后台 worker
        self._start_worker()
    
    def _load_model(self):
        """加载 Fun-ASR-Nano 模型"""
        logger.bind(tag=TAG).info(f"正在加载 Fun-ASR-Nano 模型: {self.model_dir}")
        
        try:
            # 导入本地的模型定义
            from core.providers.asr.funasr_nano_model import FunASRNano
            
            with CaptureOutput():
                self.model, self.model_kwargs = FunASRNano.from_pretrained(
                    model=self.model_dir,
                    device=self.device
                )
                self.model.eval()
            
            logger.bind(tag=TAG).info("Fun-ASR-Nano 模型加载完成")
            
        except Exception as e:
            logger.bind(tag=TAG).error(f"Fun-ASR-Nano 模型加载失败: {e}")
            raise RuntimeError(f"Fun-ASR-Nano 模型加载失败: {e}")

    def _start_worker(self):
        """启动后台 worker 处理队列"""
        if self._worker_task is None or self._worker_task.done():
            self._running = True
            # 获取当前事件循环，如果没有则创建
            try:
                loop = asyncio.get_running_loop()
                self._worker_task = loop.create_task(self._process_queue())
            except RuntimeError:
                # 没有运行中的事件循环，延迟启动
                logger.bind(tag=TAG).info("延迟启动 ASR worker（等待事件循环）")

    async def _ensure_worker_started(self):
        """确保 worker 已启动"""
        if self._worker_task is None or self._worker_task.done():
            self._running = True
            self._worker_task = asyncio.create_task(self._process_queue())
            logger.bind(tag=TAG).info("ASR 队列 worker 已启动")

    async def _process_queue(self):
        """后台处理队列中的 ASR 请求"""
        logger.bind(tag=TAG).info("ASR 队列 worker 开始运行")
        
        while self._running:
            try:
                # 等待队列中的请求，超时 1 秒检查一次 running 状态
                try:
                    request = await asyncio.wait_for(self._queue.get(), timeout=1.0)
                except asyncio.TimeoutError:
                    continue
                
                # 处理请求
                try:
                    start_time = time.time()
                    result = await self._do_recognize(request.pcm_data, request.session_id)
                    logger.bind(tag=TAG).debug(
                        f"队列处理完成: request_id={request.request_id}, "
                        f"耗时={time.time() - start_time:.3f}s"
                    )
                    
                    # 设置结果
                    if not request.future.done():
                        request.future.set_result((result, request.file_path))
                        
                except Exception as e:
                    logger.bind(tag=TAG).error(f"ASR 处理失败: {e}")
                    if not request.future.done():
                        request.future.set_result(("", request.file_path))
                        
                finally:
                    self._queue.task_done()
                    
            except asyncio.CancelledError:
                logger.bind(tag=TAG).info("ASR worker 被取消")
                break
            except Exception as e:
                logger.bind(tag=TAG).error(f"ASR worker 异常: {e}")
                
        logger.bind(tag=TAG).info("ASR 队列 worker 已停止")

    async def speech_to_text(
        self, opus_data: List[bytes], session_id: str, audio_format="opus"
    ) -> Tuple[Optional[str], Optional[str]]:
        """语音转文本（队列模式，非阻塞）"""
        
        # 确保 worker 已启动
        await self._ensure_worker_started()
        
        file_path = None
        
        try:
            # 解码音频
            if audio_format == "pcm":
                pcm_data = opus_data
            else:
                pcm_data = self.decode_opus(opus_data)

            combined_pcm_data = b"".join(pcm_data)

            # 检查磁盘空间并保存文件
            if not self.delete_audio_file:
                free_space = shutil.disk_usage(self.output_dir).free
                if free_space < len(combined_pcm_data) * 2:
                    raise OSError("磁盘空间不足")
                file_path = self.save_audio_to_file(pcm_data, session_id)

            # 创建请求并加入队列
            request_id = str(uuid.uuid4())[:8]
            loop = asyncio.get_running_loop()
            future = loop.create_future()
            
            request = ASRRequest(
                request_id=request_id,
                pcm_data=combined_pcm_data,
                session_id=session_id,
                future=future,
                file_path=file_path
            )
            
            # 加入队列
            await self._queue.put(request)
            queue_size = self._queue.qsize()
            logger.bind(tag=TAG).debug(
                f"ASR 请求已加入队列: request_id={request_id}, 队列大小={queue_size}"
            )
            
            # 等待结果
            result = await future
            return result

        except Exception as e:
            logger.bind(tag=TAG).error(f"语音识别失败: {e}", exc_info=True)
            return "", file_path

    async def _do_recognize(self, pcm_data: bytes, session_id: str) -> str:
        """执行实际的语音识别"""
        retry_count = 0
        
        while retry_count < MAX_RETRIES:
            try:
                # 保存临时 WAV 文件
                temp_wav_path = os.path.join(self.output_dir, f"temp_{session_id}_{uuid.uuid4().hex[:6]}.wav")
                self._save_pcm_to_wav(pcm_data, temp_wav_path)

                # 语音识别
                start_time = time.time()
                result = await asyncio.to_thread(
                    self._recognize,
                    temp_wav_path
                )
                
                logger.bind(tag=TAG).debug(
                    f"语音识别耗时: {time.time() - start_time:.3f}s | 结果: {result}"
                )

                # 清理临时文件
                if os.path.exists(temp_wav_path):
                    os.remove(temp_wav_path)

                return result

            except OSError as e:
                retry_count += 1
                if retry_count >= MAX_RETRIES:
                    logger.bind(tag=TAG).error(
                        f"语音识别失败（已重试{retry_count}次）: {e}"
                    )
                    return ""
                logger.bind(tag=TAG).warning(
                    f"语音识别失败，正在重试（{retry_count}/{MAX_RETRIES}）: {e}"
                )
                await asyncio.sleep(RETRY_DELAY)

            except Exception as e:
                logger.bind(tag=TAG).error(f"语音识别失败: {e}", exc_info=True)
                return ""
        
        return ""

    def _recognize(self, wav_path: str) -> str:
        """执行语音识别"""
        result = self.model.inference(
            data_in=[wav_path],
            language=self.language,
            itn=True,
            **self.model_kwargs
        )
        
        if result and len(result) > 0 and len(result[0]) > 0:
            return result[0][0].get("text", "")
        return ""

    def _save_pcm_to_wav(self, pcm_data: bytes, wav_path: str):
        """将 PCM 数据保存为 WAV 文件"""
        import wave
        
        with wave.open(wav_path, 'wb') as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(16000)
            wav_file.writeframes(pcm_data)


    def stop(self):
        """停止 worker"""
        self._running = False
        if self._worker_task and not self._worker_task.done():
            self._worker_task.cancel()
