"""
Unified ASR, TTS, and LLM Provider Integration Layer.
Loads optional keys from .env / environment variables and uses Python stdlib urllib
so zero extra packages are required. Gracefully returns None when keys are absent,
allowing standalone emulation fallback.
"""

import os
import json
import uuid
import urllib.request
import urllib.error
from typing import Dict, Any, List, Optional, Tuple


def load_dotenv_file(env_path: Optional[str] = None) -> None:
    """Loads key=value pairs from .env into os.environ without overwriting existing vars."""
    if env_path is None:
        env_path = os.path.join(os.path.dirname(__file__), ".env")
    if not os.path.exists(env_path):
        return
    try:
        with open(env_path, "r", encoding="utf-8") as f:
            for raw_line in f:
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, val = line.split("=", 1)
                key = key.strip()
                val = val.strip().strip('"').strip("'")
                if key and val and not val.startswith("your_") and key not in os.environ:
                    os.environ[key] = val
    except OSError:
        pass


load_dotenv_file()


def _is_configured(env_key: str) -> bool:
    val = os.environ.get(env_key, "").strip()
    return bool(val) and not val.startswith("your_")


def get_provider_capabilities() -> Dict[str, Any]:
    """Reports which live ASR, LLM, and TTS providers are configured."""
    asr_provider = None
    if _is_configured("DEEPGRAM_API_KEY"):
        asr_provider = "deepgram_nova_2"
    elif _is_configured("OPENAI_API_KEY"):
        asr_provider = "openai_whisper"

    llm_provider = None
    if _is_configured("GEMINI_API_KEY"):
        llm_provider = "gemini"
    elif _is_configured("OPENAI_API_KEY"):
        llm_provider = "openai"

    tts_provider = None
    if _is_configured("ELEVENLABS_API_KEY"):
        tts_provider = "elevenlabs"
    elif _is_configured("OPENAI_API_KEY"):
        tts_provider = "openai_tts"

    return {
        "asr": asr_provider or "browser_web_speech_api",
        "asr_backend_configured": asr_provider is not None,
        "llm": llm_provider or "deterministic_template_fallback",
        "llm_configured": llm_provider is not None,
        "tts": tts_provider or "browser_speech_synthesis",
        "tts_backend_configured": tts_provider is not None,
    }


def _http_post_json(url: str, payload: Dict[str, Any], headers: Dict[str, str], timeout: int = 15) -> Dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


# =============================================================================
# [LLM GENERATION] Knowledge-Grounded Response Generation (Gemini / OpenAI)
# =============================================================================
def generate_llm_response(
    system_prompt: str,
    user_message: str,
    history: Optional[List[Dict[str, str]]] = None,
    kb_context: Optional[Dict[str, Any]] = None,
) -> Tuple[Optional[str], Optional[str]]:
    """
    Generates a knowledge-grounded response using Gemini or OpenAI if configured.
    Returns (response_text, provider_name) or (None, None) if unavailable.
    """
    load_dotenv_file()

    context_block = ""
    if kb_context:
        context_block = (
            f"\n\nVERIFIED KNOWLEDGE BASE RECORD:\n"
            f"- ID: {kb_context.get('record_id')}\n"
            f"- Title: {kb_context.get('title')}\n"
            f"- Content: {kb_context.get('content')}\n"
            f"Use ONLY the facts above when answering policy questions. Keep your reply concise (2-3 sentences) for voice delivery."
        )

    full_system = f"{system_prompt}{context_block}"

    # 1. [LLM GENERATION - GEMINI] Primary Google Gemini REST API call
    if _is_configured("GEMINI_API_KEY"):
        api_key = os.environ["GEMINI_API_KEY"]
        model = os.environ.get("GEMINI_MODEL", "gemini-2.0-flash")
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"

        contents = []
        for turn in (history or [])[-6:]:
            role = "user" if turn.get("speaker") == "CUSTOMER" else "model"
            contents.append({"role": role, "parts": [{"text": turn.get("text", "")}]})
        if not contents or contents[-1]["parts"][0]["text"] != user_message:
            contents.append({"role": "user", "parts": [{"text": user_message}]})

        payload = {
            "system_instruction": {"parts": [{"text": full_system}]},
            "contents": contents,
            "generationConfig": {"temperature": 0.2, "maxOutputTokens": 220},
        }
        try:
            res = _http_post_json(url, payload, {"Content-Type": "application/json"})
            text = res["candidates"][0]["content"]["parts"][0]["text"].strip()
            if text:
                return text, f"gemini:{model}"
        except Exception:
            pass

    # 2. [LLM GENERATION - OPENAI] Fallback OpenAI Chat Completions API call
    if _is_configured("OPENAI_API_KEY"):
        api_key = os.environ["OPENAI_API_KEY"]
        model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
        messages = [{"role": "system", "content": full_system}]
        for turn in (history or [])[-6:]:
            role = "user" if turn.get("speaker") == "CUSTOMER" else "assistant"
            messages.append({"role": role, "content": turn.get("text", "")})
        if len(messages) == 1 or messages[-1]["content"] != user_message:
            messages.append({"role": "user", "content": user_message})

        payload = {"model": model, "messages": messages, "temperature": 0.2, "max_tokens": 220}
        try:
            res = _http_post_json(
                "https://api.openai.com/v1/chat/completions",
                payload,
                {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
            )
            text = res["choices"][0]["message"]["content"].strip()
            if text:
                return text, f"openai:{model}"
        except Exception:
            pass

    return None, None


# =============================================================================
# [ASR - AUTOMATIC SPEECH RECOGNITION] Spoken Audio -> Text (Deepgram / Whisper)
# =============================================================================
def transcribe_audio(
    audio_bytes: bytes,
    mime_type: str = "audio/webm",
    language: str = "en",
) -> Tuple[Optional[str], Optional[str]]:
    """
    Transcribes raw audio bytes using Deepgram Nova-2 or OpenAI Whisper.
    Returns (transcript_text, provider_name) or (None, None) if unavailable.
    """
    load_dotenv_file()
    if not audio_bytes:
        return None, None

    # 1. [ASR - DEEPGRAM NOVA-2] Streaming/prerecorded speech-to-text endpoint
    if _is_configured("DEEPGRAM_API_KEY"):
        api_key = os.environ["DEEPGRAM_API_KEY"]
        url = f"https://api.deepgram.com/v1/listen?model=nova-2&smart_format=true&language={language}"
        req = urllib.request.Request(
            url,
            data=audio_bytes,
            headers={
                "Authorization": f"Token {api_key}",
                "Content-Type": mime_type,
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                transcript = (
                    data.get("results", {})
                    .get("channels", [{}])[0]
                    .get("alternatives", [{}])[0]
                    .get("transcript", "")
                    .strip()
                )
                if transcript:
                    return transcript, "deepgram_nova_2"
        except Exception:
            pass

    # 2. [ASR - OPENAI WHISPER] Multipart audio upload to Whisper-1 endpoint
    if _is_configured("OPENAI_API_KEY"):
        api_key = os.environ["OPENAI_API_KEY"]
        boundary = f"----VoiceNexusBoundary{uuid.uuid4().hex}"
        ext = "webm" if "webm" in mime_type else ("wav" if "wav" in mime_type else "ogg")
        body_parts = [
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="model"\r\n\r\n'
            f"whisper-1\r\n".encode("utf-8"),
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="file"; filename="audio.{ext}"\r\n'
            f"Content-Type: {mime_type}\r\n\r\n".encode("utf-8"),
            audio_bytes,
            f"\r\n--{boundary}--\r\n".encode("utf-8"),
        ]
        body = b"".join(body_parts)
        req = urllib.request.Request(
            "https://api.openai.com/v1/audio/transcriptions",
            data=body,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": f"multipart/form-data; boundary={boundary}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=25) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                transcript = data.get("text", "").strip()
                if transcript:
                    return transcript, "openai_whisper"
        except Exception:
            pass

    return None, None


# =============================================================================
# [TTS - TEXT-TO-SPEECH] Text Response -> Spoken Audio MP3 (ElevenLabs / OpenAI)
# =============================================================================
def synthesize_speech(
    text: str,
    voice_id: Optional[str] = None,
) -> Tuple[Optional[bytes], Optional[str], Optional[str]]:
    """
    Synthesizes spoken audio (MP3) using ElevenLabs or OpenAI TTS.
    Returns (audio_bytes, content_type, provider_name) or (None, None, None).
    """
    load_dotenv_file()
    if not text or not text.strip():
        return None, None, None

    # 1. [TTS - ELEVENLABS] Low-latency neural voice synthesis (eleven_turbo_v2_5)
    if _is_configured("ELEVENLABS_API_KEY"):
        api_key = os.environ["ELEVENLABS_API_KEY"]
        vid = voice_id or os.environ.get("ELEVENLABS_VOICE_ID", "21m00Tcm4TlvDq8ikWAM")
        url = f"https://api.elevenlabs.io/v1/text-to-speech/{vid}"
        payload = {
            "text": text,
            "model_id": "eleven_turbo_v2_5",
            "voice_settings": {"stability": 0.5, "similarity_boost": 0.75},
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "xi-api-key": api_key,
                "Content-Type": "application/json",
                "Accept": "audio/mpeg",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                return resp.read(), "audio/mpeg", "elevenlabs"
        except Exception:
            pass

    # 2. [TTS - OPENAI] Neural TTS-1 MP3 synthesis
    if _is_configured("OPENAI_API_KEY"):
        api_key = os.environ["OPENAI_API_KEY"]
        payload = {
            "model": "tts-1",
            "input": text,
            "voice": voice_id or "nova",
            "response_format": "mp3",
        }
        req = urllib.request.Request(
            "https://api.openai.com/v1/audio/speech",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                return resp.read(), "audio/mpeg", "openai_tts"
        except Exception:
            pass

    return None, None, None
