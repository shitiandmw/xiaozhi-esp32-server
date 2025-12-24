import os
import io
import sys
import time
import shutil
import psutil
import asyncio

from config.logger import setup_logging
from typing import Optional, Tuple, List
from funasr import AutoModel
from funasr.utils.postprocess_utils import rich_transcription_postprocess
from core.providers.asr.base import ASRProviderBase
from core.providers.asr.dto.dto import InterfaceType

TAG = __name__
logger = setup_logging()

MAX_RETRIES = 2
RETRY_DELAY = 1  # 重试延迟（秒）


# 捕获标准输出
class CaptureOutput:
    def __enter__(self):
        self._output = io.StringIO()
        self._original_stdout = sys.stdout
        sys.stdout = self._output

    def __exit__(self, exc_type, exc_value, traceback):
        sys.stdout = self._original_stdout
        self.output = self._output.getvalue()
        self._output.close()

        # 将捕获到的内容通过 logger 输出
        if self.output:
            logger.bind(tag=TAG).info(self.output.strip())


class ASRProvider(ASRProviderBase):
    def __init__(self, config: dict, delete_audio_file: bool):
        super().__init__()
        
        # 内存检测，要求大于2G
        min_mem_bytes = 2 * 1024 * 1024 * 1024
        total_mem = psutil.virtual_memory().total
        if total_mem < min_mem_bytes:
            logger.bind(tag=TAG).error(f"可用内存不足2G，当前仅有 {total_mem / (1024*1024):.2f} MB，可能无法启动FunASR")
        
        self.interface_type = InterfaceType.LOCAL
        self.model_dir = config.get("model_dir")
        self.output_dir = config.get("output_dir")  # 修正配置键名
        self.delete_audio_file = delete_audio_file
        
        # ASR 调用锁，确保同一时间只有一个 ASR 任务在运行
        self._lock = asyncio.Lock()

        # 确保输出目录存在
        os.makedirs(self.output_dir, exist_ok=True)
        
        # 检查模型文件是否完整，如果不完整则自动下载
        self._ensure_model_downloaded()
        
        with CaptureOutput():
            self.model = AutoModel(
                model=self.model_dir,
                vad_kwargs={"max_single_segment_time": 30000},
                disable_update=True,
                hub="hf",
                # device="cuda:0",  # 启用GPU加速
            )
    
    def _ensure_model_downloaded(self):
        """确保模型文件已下载，如果缺失则自动下载"""
        model_file = os.path.join(self.model_dir, "model.pt")
        
        # 检查模型权重文件是否存在
        if not os.path.exists(model_file):
            logger.bind(tag=TAG).warning(f"模型文件不存在: {model_file}，开始自动下载...")
            
            try:
                from modelscope import snapshot_download
                
                # 确保模型目录存在
                os.makedirs(self.model_dir, exist_ok=True)
                
                # 根据模型目录名称判断要下载的模型
                model_name = os.path.basename(self.model_dir)
                
                if "paraformer" in model_name.lower():
                    model_id = 'iic/speech_paraformer-large-vad-punc_asr_nat-zh-cn-16k-common-vocab8404-pytorch'
                    logger.bind(tag=TAG).info("正在从 ModelScope 下载 Paraformer-zh 模型，请稍候...")
                else:
                    # 默认下载 SenseVoiceSmall
                    model_id = 'iic/SenseVoiceSmall'
                    logger.bind(tag=TAG).info("正在从 ModelScope 下载 SenseVoiceSmall 模型，请稍候...")
                
                # 从 ModelScope 下载模型
                snapshot_download(
                    model_id,
                    local_dir=self.model_dir
                )
                logger.bind(tag=TAG).info(f"模型下载完成: {self.model_dir}")
                
            except ImportError:
                logger.bind(tag=TAG).error("modelscope 未安装，请运行: pip install modelscope")
                raise RuntimeError("modelscope 未安装，无法自动下载模型")
            except Exception as e:
                logger.bind(tag=TAG).error(f"模型下载失败: {e}")
                raise RuntimeError(f"模型下载失败: {e}")

    async def speech_to_text(
        self, opus_data: List[bytes], session_id: str, audio_format="opus"
    ) -> Tuple[Optional[str], Optional[str]]:
        """语音转文本主处理逻辑"""
        file_path = None
        retry_count = 0

        # 使用锁确保同一时间只有一个 ASR 任务在运行
        async with self._lock:
            while retry_count < MAX_RETRIES:
                try:
                    # 合并所有opus数据包
                    if audio_format == "pcm":
                        pcm_data = opus_data
                    else:
                        pcm_data = self.decode_opus(opus_data)

                    combined_pcm_data = b"".join(pcm_data)

                    # 检查磁盘空间
                    if not self.delete_audio_file:
                        free_space = shutil.disk_usage(self.output_dir).free
                        if free_space < len(combined_pcm_data) * 2:  # 预留2倍空间
                            raise OSError("磁盘空间不足")

                    # 判断是否保存为WAV文件
                    if self.delete_audio_file:
                        pass
                    else:
                        file_path = self.save_audio_to_file(pcm_data, session_id)

                    # 语音识别 - 使用线程池避免阻塞事件循环
                    start_time = time.time()
                    result = await asyncio.to_thread(
                        self.model.generate,
                        input=combined_pcm_data,
                        cache={},
                        language="zh",
                        use_itn=True,
                        batch_size_s=60,
                    )
                    text = await asyncio.to_thread(rich_transcription_postprocess, result[0]["text"])
                    logger.bind(tag=TAG).debug(
                        f"语音识别耗时: {time.time() - start_time:.3f}s | 结果: {text}"
                    )

                    return text, file_path

                except OSError as e:
                    retry_count += 1
                    if retry_count >= MAX_RETRIES:
                        logger.bind(tag=TAG).error(
                            f"语音识别失败（已重试{retry_count}次）: {e}", exc_info=True
                        )
                        return "", file_path
                    logger.bind(tag=TAG).warning(
                        f"语音识别失败，正在重试（{retry_count}/{MAX_RETRIES}）: {e}"
                    )
                    await asyncio.sleep(RETRY_DELAY)

                except Exception as e:
                    logger.bind(tag=TAG).error(f"语音识别失败: {e}", exc_info=True)
                    return "", file_path

                finally:
                    # 文件清理逻辑
                    if self.delete_audio_file and file_path and os.path.exists(file_path):
                        try:
                            os.remove(file_path)
                            logger.bind(tag=TAG).debug(f"已删除临时音频文件: {file_path}")
                        except Exception as e:
                            logger.bind(tag=TAG).error(
                                f"文件删除失败: {file_path} | 错误: {e}"
                            )
