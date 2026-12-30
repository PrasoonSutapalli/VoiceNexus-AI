"""
Unified Multi-Agent & Real-Time Intelligence Server.
Exposes REST and Web UI endpoints for evaluating Questions 1, 2, 3, and 4.
Operates standalone with standard library HTTP server or ASGI FastAPI.
"""

import os
import sys
import json
import base64
import urllib.parse
from http.server import HTTPServer, SimpleHTTPRequestHandler

# Add parent directory to module search path
sys.path.insert(0, os.path.dirname(__file__))

from voice_providers import get_provider_capabilities, transcribe_audio, synthesize_speech

from q1_voice_agent.agent import HealthInsuranceVoiceAgent
from q2_knowledge_base.kb_store import default_kb
from q2_knowledge_base.benchmark_retrieval import run_retrieval_benchmark
from q3_multilingual_bots.philippines_bot import PhilippinesBancassuranceBot
from q3_multilingual_bots.indonesia_bot import IndonesiaMultifinanceBot
from q4_live_nudges.streaming_pipeline import StreamingCallPipeline
from q4_live_nudges.latency_benchmark import run_latency_benchmarks

# In-memory sessions
q1_agents = {}
ph_bot = PhilippinesBancassuranceBot()
id_bot = IndonesiaMultifinanceBot()
q4_pipeline = StreamingCallPipeline()


class AssessmentHTTPRequestHandler(SimpleHTTPRequestHandler):
    """Handles static web UI assets and REST API endpoints."""

    def __init__(self, *args, **kwargs):
        # Point root directory to web_ui folder
        web_ui_dir = os.path.join(os.path.dirname(__file__), "web_ui")
        super().__init__(*args, directory=web_ui_dir, **kwargs)

    def _send_json(self, data, status=200):
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.send_response(200)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        query_params = urllib.parse.parse_qs(parsed.query)

        # API: Provider Capabilities (ASR / LLM / TTS)
        if path == "/api/capabilities":
            self._send_json(get_provider_capabilities())
            return

        # API: Q2 KB Search
        if path == "/api/q2/search":
            q = query_params.get("q", [""])[0]
            results = default_kb.search(q, top_k=3)
            self._send_json(results)
            return

        # API: Q2 Benchmark
        if path == "/api/q2/benchmark":
            bench = run_retrieval_benchmark()
            self._send_json(bench)
            return

        # API: Q4 Benchmark
        if path == "/api/q4/benchmark":
            bench = run_latency_benchmarks()
            self._send_json(bench)
            return

        # Static Assets
        super().do_GET()

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        query_params = urllib.parse.parse_qs(parsed.query)
        content_length = int(self.headers.get("Content-Length", 0))
        body_bytes = self.rfile.read(content_length)
        content_type = self.headers.get("Content-Type", "application/json")

        # API: ASR Audio Transcription (Deepgram Nova-2 / OpenAI Whisper)
        if path == "/api/asr/transcribe":
            language = query_params.get("language", ["en"])[0]
            if "application/json" in content_type:
                payload = json.loads(body_bytes.decode("utf-8")) if body_bytes else {}
                b64 = payload.get("audio_base64", "")
                audio_bytes = base64.b64decode(b64) if b64 else b""
                mime_type = payload.get("mime_type", "audio/webm")
                language = payload.get("language", language)
            else:
                audio_bytes = body_bytes
                mime_type = content_type.split(";")[0].strip() or "audio/webm"

            transcript, provider = transcribe_audio(audio_bytes, mime_type=mime_type, language=language)
            if transcript:
                self._send_json({"transcript": transcript, "provider": provider})
            else:
                self._send_json(
                    {"transcript": "", "provider": None, "fallback": "browser_web_speech_api"},
                    status=200,
                )
            return

        # API: TTS Speech Synthesis (ElevenLabs / OpenAI TTS)
        if path == "/api/tts/synthesize":
            payload = json.loads(body_bytes.decode("utf-8")) if body_bytes else {}
            text = payload.get("text", "")
            voice_id = payload.get("voice_id")
            audio_bytes, mime_type, provider = synthesize_speech(text, voice_id=voice_id)
            if audio_bytes:
                self.send_response(200)
                self.send_header("Content-Type", mime_type or "audio/mpeg")
                self.send_header("Content-Length", str(len(audio_bytes)))
                self.send_header("X-TTS-Provider", provider or "backend")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                self.wfile.write(audio_bytes)
            else:
                self._send_json({"provider": None, "fallback": "browser_speech_synthesis"}, status=200)
            return

        payload = json.loads(body_bytes.decode("utf-8")) if body_bytes else {}

        # API: Q1 Turn
        if path == "/api/q1/turn":
            call_id = payload.get("call_id", "default_call")
            text = payload.get("text", "")
            if call_id not in q1_agents:
                q1_agents[call_id] = HealthInsuranceVoiceAgent(call_id=call_id)
            agent = q1_agents[call_id]
            resp = agent.process_turn(text)
            self._send_json(resp)
            return

        # API: Q3 Turn
        if path == "/api/q3/turn":
            market = payload.get("market", "ph")
            text = payload.get("text", "")
            if market == "ph":
                resp = ph_bot.process_turn(text)
            else:
                resp = id_bot.process_turn(text)
            self._send_json(resp)
            return

        # API: Q4 Process Chunk (supports text simulation OR live base64 audio bytes for ASR)
        if path == "/api/q4/process_chunk":
            speaker = payload.get("speaker", "CUSTOMER")
            text = payload.get("text", "")
            is_ambient = payload.get("is_ambient", False)
            audio_b64 = payload.get("audio_base64", "")
            audio_bytes = base64.b64decode(audio_b64) if audio_b64 else None
            mime_type = payload.get("mime_type", "audio/webm")
            evt = q4_pipeline.process_chunk(
                chunk_id=len(q4_pipeline.processed_events) + 1,
                timestamp_s=len(q4_pipeline.processed_events) * 2.5,
                speaker=speaker,
                utterance_text=text,
                is_ambient_noise=is_ambient,
                audio_bytes=audio_bytes,
                mime_type=mime_type,
            )
            self._send_json(evt)
            return

        self._send_json({"error": "Endpoint not found"}, status=404)


def start_server(port: int = 8000):
    server_address = ("127.0.0.1", port)
    httpd = HTTPServer(server_address, AssessmentHTTPRequestHandler)
    print(f"================================================================")
    print(f"🚀 Aegis AI Engineering Evaluation Server Active!")
    print(f"📍 Local Portal: http://127.0.0.1:{port}")
    print(f"================================================================")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping server...")
        httpd.server_close()


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    start_server(port)
