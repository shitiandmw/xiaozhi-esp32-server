import asyncio
import os
from aiohttp import web
from config.logger import setup_logging
from core.api.ota_handler import OTAHandler
from core.api.vision_handler import VisionHandler
from core.meeting import MeetingTranscribeHandler

TAG = __name__


class SimpleHttpServer:
    def __init__(self, config: dict, vad=None, asr=None, voiceprint_provider=None):
        self.config = config
        self.logger = setup_logging()
        self.ota_handler = OTAHandler(config)
        self.vision_handler = VisionHandler(config)
        
        # 会议转写处理器（可选，需要 VAD 和 ASR）
        self.meeting_handler = None
        if vad is not None and asr is not None:
            self.meeting_handler = MeetingTranscribeHandler(
                config, vad, asr, voiceprint_provider
            )
            self.logger.bind(tag=TAG).info("会议转写处理器已初始化")

    def _get_websocket_url(self, local_ip: str, port: int) -> str:
        """获取websocket地址

        Args:
            local_ip: 本地IP地址
            port: 端口号

        Returns:
            str: websocket地址
        """
        server_config = self.config["server"]
        websocket_config = server_config.get("websocket")

        if websocket_config and "你" not in websocket_config:
            return websocket_config
        else:
            return f"ws://{local_ip}:{port}/xiaozhi/v1/"

    async def start(self):
        try:
            server_config = self.config["server"]
            read_config_from_api = self.config.get("read_config_from_api", False)
            host = server_config.get("ip", "0.0.0.0")
            port = int(server_config.get("http_port", 8003))

            if port:
                app = web.Application()

                if not read_config_from_api:
                    # 如果没有开启智控台，只是单模块运行，就需要再添加简单OTA接口，用于下发websocket接口
                    app.add_routes(
                        [
                            web.get("/xiaozhi/ota/", self.ota_handler.handle_get),
                            web.post("/xiaozhi/ota/", self.ota_handler.handle_post),
                            web.options(
                                "/xiaozhi/ota/", self.ota_handler.handle_options
                            ),
                            # 下载接口，仅提供 data/bin/*.bin 下载
                            web.get(
                                "/xiaozhi/ota/download/{filename}",
                                self.ota_handler.handle_download,
                            ),
                            web.options(
                                "/xiaozhi/ota/download/{filename}",
                                self.ota_handler.handle_options,
                            ),
                        ]
                    )
                # 添加路由
                app.add_routes(
                    [
                        web.get("/mcp/vision/explain", self.vision_handler.handle_get),
                        web.post(
                            "/mcp/vision/explain", self.vision_handler.handle_post
                        ),
                        web.options(
                            "/mcp/vision/explain", self.vision_handler.handle_options
                        ),
                    ]
                )
                
                # 添加会议转写 WebSocket 端点
                if self.meeting_handler is not None:
                    app.add_routes(
                        [
                            web.get(
                                "/meeting/transcribe", 
                                self.meeting_handler.handle_connection
                            ),
                        ]
                    )
                    self.logger.bind(tag=TAG).info(
                        f"会议转写端点已启用: ws://{host}:{port}/meeting/transcribe"
                    )
                
                # 添加测试页面静态文件服务
                test_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'test')
                if os.path.exists(test_dir):
                    app.router.add_static('/test/', test_dir, show_index=True)
                    self.logger.bind(tag=TAG).info(
                        f"测试页面已启用: http://{host}:{port}/test/meeting_demo.html"
                    )

                # 运行服务
                runner = web.AppRunner(app)
                await runner.setup()
                site = web.TCPSite(runner, host, port)
                await site.start()

                # 保持服务运行
                while True:
                    await asyncio.sleep(3600)  # 每隔 1 小时检查一次
        except Exception as e:
            self.logger.bind(tag=TAG).error(f"HTTP服务器启动失败: {e}")
            import traceback

            self.logger.bind(tag=TAG).error(f"错误堆栈: {traceback.format_exc()}")
            raise
