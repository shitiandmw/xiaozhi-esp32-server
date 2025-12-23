# Meeting transcription module
"""
实时会议记录模块

提供多人会议场景下的实时语音转写和说话人区分功能。
"""

from core.meeting.models import TranscriptMessage, MeetingSession
from core.meeting.speaker_manager import SpeakerManager
from core.meeting.transcribe_handler import MeetingTranscribeHandler

__all__ = [
    "TranscriptMessage", 
    "MeetingSession", 
    "SpeakerManager",
    "MeetingTranscribeHandler"
]
