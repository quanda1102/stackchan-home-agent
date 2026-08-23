#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "websockets>=14,<16",
# ]
# ///
"""Interactive Xiaozhi/StackChan client for the agentrs backend.

Typed text is synthesized to WAV through Piper, converted to 16 kHz mono raw
Opus frames, and sent through the real device protocol. This intentionally does
not add a transcript-injection shortcut to the backend.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import ctypes
import ctypes.util
import json
import shutil
import struct
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
import urllib.parse
import wave
from array import array
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import websockets
from websockets.asyncio.client import ClientConnection

UPSTREAM_RATE = 16_000
DOWNSTREAM_RATE = 24_000
FRAME_MS = 60
OPUS_APPLICATION_VOIP = 2_048
MAX_OPUS_PACKET_BYTES = 4_000


class ClientError(RuntimeError):
    """A user-facing client or wire-contract failure."""


def find_opus_library() -> str | None:
    discovered = ctypes.util.find_library("opus")
    if discovered:
        return discovered
    candidates = (
        Path("/opt/homebrew/lib/libopus.dylib"),
        Path("/usr/local/lib/libopus.dylib"),
        Path("/usr/lib/libopus.so.0"),
        Path("/usr/local/lib/libopus.so.0"),
    )
    return next((str(path) for path in candidates if path.is_file()), None)


class OpusCodec:
    """Small ctypes wrapper around the system libopus."""

    def __init__(self) -> None:
        library = find_opus_library()
        if not library:
            raise ClientError("libopus was not found; install opus with your system package manager")
        self._opus = ctypes.CDLL(library)
        self._configure_api()
        self._encoder = self._create_encoder()
        self._decoder = self._create_decoder()

    def _configure_api(self) -> None:
        self._opus.opus_encoder_create.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
        ]
        self._opus.opus_encoder_create.restype = ctypes.c_void_p
        self._opus.opus_encoder_destroy.argtypes = [ctypes.c_void_p]
        self._opus.opus_encode.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int16),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_ubyte),
            ctypes.c_int32,
        ]
        self._opus.opus_encode.restype = ctypes.c_int32
        self._opus.opus_decoder_create.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
        ]
        self._opus.opus_decoder_create.restype = ctypes.c_void_p
        self._opus.opus_decoder_destroy.argtypes = [ctypes.c_void_p]
        self._opus.opus_decode.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_ubyte),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int16),
            ctypes.c_int,
            ctypes.c_int,
        ]
        self._opus.opus_decode.restype = ctypes.c_int
        self._opus.opus_strerror.argtypes = [ctypes.c_int]
        self._opus.opus_strerror.restype = ctypes.c_char_p

    def _create_encoder(self) -> int:
        error = ctypes.c_int()
        encoder = self._opus.opus_encoder_create(
            UPSTREAM_RATE, 1, OPUS_APPLICATION_VOIP, ctypes.byref(error)
        )
        if not encoder or error.value != 0:
            raise ClientError(f"create Opus encoder: {self._error(error.value)}")
        return encoder

    def _create_decoder(self) -> int:
        error = ctypes.c_int()
        decoder = self._opus.opus_decoder_create(DOWNSTREAM_RATE, 1, ctypes.byref(error))
        if not decoder or error.value != 0:
            raise ClientError(f"create Opus decoder: {self._error(error.value)}")
        return decoder

    def encode(self, samples: list[int]) -> list[bytes]:
        frame_samples = UPSTREAM_RATE * FRAME_MS // 1_000
        if not samples:
            raise ClientError("input audio contains no samples")
        remainder = len(samples) % frame_samples
        if remainder:
            samples.extend([0] * (frame_samples - remainder))
        packets: list[bytes] = []
        output = (ctypes.c_ubyte * MAX_OPUS_PACKET_BYTES)()
        for offset in range(0, len(samples), frame_samples):
            frame = (ctypes.c_int16 * frame_samples)(*samples[offset : offset + frame_samples])
            size = self._opus.opus_encode(
                self._encoder, frame, frame_samples, output, MAX_OPUS_PACKET_BYTES
            )
            if size < 0:
                raise ClientError(f"encode Opus frame: {self._error(size)}")
            packets.append(bytes(output[:size]))
        return packets

    def decode(self, packet: bytes) -> list[int]:
        maximum_samples = DOWNSTREAM_RATE * FRAME_MS // 1_000 * 4
        encoded = (ctypes.c_ubyte * len(packet)).from_buffer_copy(packet)
        pcm = (ctypes.c_int16 * maximum_samples)()
        count = self._opus.opus_decode(
            self._decoder, encoded, len(packet), pcm, maximum_samples, 0
        )
        if count < 0:
            raise ClientError(f"decode Opus frame: {self._error(count)}")
        return list(pcm[:count])

    def _error(self, code: int) -> str:
        message = self._opus.opus_strerror(code)
        return message.decode("utf-8", errors="replace") if message else str(code)

    def close(self) -> None:
        if getattr(self, "_encoder", None):
            self._opus.opus_encoder_destroy(self._encoder)
            self._encoder = 0
        if getattr(self, "_decoder", None):
            self._opus.opus_decoder_destroy(self._decoder)
            self._decoder = 0


def parse_wav_mono16(data: bytes) -> tuple[list[int], int]:
    """Parse PCM16 mono WAV without accepting silently incompatible audio."""
    with wave.open(_BytesReader(data), "rb") as wav:
        if wav.getnchannels() != 1 or wav.getsampwidth() != 2 or wav.getcomptype() != "NONE":
            raise ClientError("input WAV must be uncompressed mono PCM16")
        rate = wav.getframerate()
        raw = wav.readframes(wav.getnframes())
    samples = array("h")
    samples.frombytes(raw)
    if sys.byteorder != "little":
        samples.byteswap()
    return samples.tolist(), rate


class _BytesReader:
    """Seekable in-memory reader accepted by wave.open."""

    def __init__(self, data: bytes) -> None:
        import io

        self._reader = io.BytesIO(data)

    def read(self, size: int = -1) -> bytes:
        return self._reader.read(size)

    def seek(self, offset: int, whence: int = 0) -> int:
        return self._reader.seek(offset, whence)

    def tell(self) -> int:
        return self._reader.tell()

    def close(self) -> None:
        self._reader.close()


def resample_mono(samples: list[int], source_rate: int, target_rate: int) -> list[int]:
    if source_rate <= 0 or target_rate <= 0:
        raise ClientError("audio sample rate must be positive")
    if source_rate == target_rate or not samples:
        return samples.copy()
    output_length = len(samples) * target_rate // source_rate
    ratio = source_rate / target_rate
    output: list[int] = []
    for index in range(output_length):
        source = index * ratio
        left = int(source)
        fraction = source - left
        first = samples[min(left, len(samples) - 1)]
        second = samples[min(left + 1, len(samples) - 1)]
        output.append(round(first + (second - first) * fraction))
    return output


def http_json(url: str, payload: dict[str, Any], headers: dict[str, str]) -> dict[str, Any]:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return json.load(response)
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as error:
        raise ClientError(f"POST {url}: {error}") from error


def synthesize_input(text: str, piper_url: str, voice: str | None) -> bytes:
    payload: dict[str, Any] = {"input": text}
    if voice:
        payload["voice"] = voice
    request = urllib.request.Request(
        piper_url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return response.read()
    except (urllib.error.URLError, TimeoutError) as error:
        raise ClientError(f"Piper request {piper_url}: {error}") from error


@dataclass
class ClientConfig:
    ota_url: str
    piper_url: str
    websocket_url: str | None
    remote_host: str | None
    piper_voice: str | None
    device_id: str
    client_id: str
    pace_audio: bool
    play_audio: bool
    save_audio_dir: Path | None


@dataclass
class ReplyState:
    active: asyncio.Event = field(default_factory=asyncio.Event)
    done: asyncio.Event = field(default_factory=asyncio.Event)
    output_pcm: list[int] = field(default_factory=list)
    sentence_count: int = 0

    def __post_init__(self) -> None:
        self.done.set()


class FakeStackChan:
    def __init__(self, config: ClientConfig) -> None:
        self.config = config
        self.codec = OpusCodec()
        self.socket: ClientConnection | None = None
        self.session_id = ""
        self.reply = ReplyState()
        self._receiver: asyncio.Task[None] | None = None

    async def connect(self) -> None:
        ota = await asyncio.to_thread(
            http_json,
            self.config.ota_url,
            {"version": 1, "application": {"version": "fake-stackchan-cli/0.1"}},
            {
                "Device-Id": self.config.device_id,
                "Client-Id": self.config.client_id,
                "User-Agent": "agentrs-fake-stackchan/0.1",
            },
        )
        websocket_url = self.config.websocket_url or ota.get("websocket", {}).get("url")
        if not websocket_url:
            raise ClientError("OTA response omitted websocket.url")

        # OTA responses are often generated with a bind/local address such as
        # 127.0.0.1 or 0.0.0.0.  When --host is supplied, advertise/connect to
        # that remote host while preserving the port/path returned by OTA.
        if self.config.remote_host and not self.config.websocket_url:
            parsed_ws = urllib.parse.urlsplit(websocket_url)
            port = parsed_ws.port or (443 if parsed_ws.scheme == "wss" else 80)
            websocket_url = urllib.parse.urlunsplit(
                (
                    parsed_ws.scheme,
                    f"{self.config.remote_host}:{port}",
                    parsed_ws.path,
                    parsed_ws.query,
                    parsed_ws.fragment,
                )
            )
        else:
            websocket_url = websocket_url.replace("ws://0.0.0.0", "ws://127.0.0.1", 1)

        print(f"websocket> {websocket_url}")
        self.socket = await websockets.connect(
            websocket_url,
            additional_headers={
                "Protocol-Version": "1",
                "Device-Id": self.config.device_id,
                "Client-Id": self.config.client_id,
            },
            max_size=4 * 1024 * 1024,
        )
        await self._send_json(
            {
                "type": "hello",
                "version": 1,
                "transport": "websocket",
                "features": {"mcp": True},
                "audio_params": {
                    "format": "opus",
                    "sample_rate": UPSTREAM_RATE,
                    "channels": 1,
                    "frame_duration": FRAME_MS,
                },
            }
        )
        raw = await asyncio.wait_for(self.socket.recv(), timeout=10)
        if not isinstance(raw, str):
            raise ClientError("server hello must be a text frame")
        hello = json.loads(raw)
        if hello.get("type") != "hello" or not hello.get("session_id"):
            raise ClientError(f"invalid server hello: {hello}")
        self.session_id = hello["session_id"]
        params = hello.get("audio_params", {})
        print(
            f"connected: session={self.session_id} "
            f"downstream={params.get('sample_rate')}Hz/{params.get('frame_duration')}ms"
        )
        self._receiver = asyncio.create_task(self._receive_loop(), name="stackchan-receiver")

    async def send_text(self, text: str) -> None:
        wav = await asyncio.to_thread(
            synthesize_input, text, self.config.piper_url, self.config.piper_voice
        )
        await self.send_wav_bytes(wav, source=f"typed text {text!r}")

    async def send_wav(self, path: Path) -> None:
        wav = await asyncio.to_thread(path.read_bytes)
        await self.send_wav_bytes(wav, source=str(path))

    async def send_wav_bytes(self, wav: bytes, source: str) -> None:
        if self.reply.active.is_set():
            print("interrupting the active reply…")
            await self.abort(wait=True)
        samples, sample_rate = parse_wav_mono16(wav)
        samples = resample_mono(samples, sample_rate, UPSTREAM_RATE)
        packets = self.codec.encode(samples)
        self.reply.active.set()
        self.reply.done.clear()
        await self._send_json(
            {
                "type": "listen",
                "session_id": self.session_id,
                "state": "start",
                "mode": "auto",
            }
        )
        print(f"you> {source} ({len(packets)} Opus frames)")
        socket = self._require_socket()
        for packet in packets:
            await socket.send(packet)
            if self.config.pace_audio:
                await asyncio.sleep(FRAME_MS / 1_000)
        await self._send_json(
            {"type": "listen", "session_id": self.session_id, "state": "stop"}
        )

    async def abort(self, wait: bool = False) -> None:
        if not self.reply.active.is_set():
            print("no active turn")
            return
        await self._send_json(
            {
                "type": "abort",
                "session_id": self.session_id,
                "reason": "wake_word_detected",
            }
        )
        print("→ abort")
        if wait:
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(self.reply.done.wait(), timeout=2)

    async def close(self) -> None:
        if self._receiver:
            self._receiver.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._receiver
        if self.socket:
            await self.socket.close()
        self.codec.close()

    async def _receive_loop(self) -> None:
        socket = self._require_socket()
        try:
            async for frame in socket:
                if isinstance(frame, bytes):
                    try:
                        self.reply.output_pcm.extend(self.codec.decode(frame))
                    except ClientError as error:
                        print(f"audio decode warning: {error}", file=sys.stderr)
                    continue
                message = json.loads(frame)
                await self._handle_message(message)
        except websockets.ConnectionClosed as error:
            print(f"connection closed: {error}", file=sys.stderr)
        finally:
            self.reply.active.clear()
            self.reply.done.set()

    async def _handle_message(self, message: dict[str, Any]) -> None:
        kind = message.get("type")
        if kind == "stt":
            print(f"heard> {message.get('text', '')}")
        elif kind == "llm":
            print(f"emotion> {message.get('emotion', 'neutral')}")
        elif kind == "tts":
            state = message.get("state")
            if state == "start":
                self.reply.output_pcm.clear()
                self.reply.sentence_count = 0
            elif state == "sentence_start":
                self.reply.sentence_count += 1
                print(f"agent> {message.get('text', '')}")
            elif state == "stop":
                self.reply.active.clear()
                self.reply.done.set()
                await self._finish_audio()
        elif kind == "alert":
            print(f"alert> {message.get('message', '')}", file=sys.stderr)
        else:
            print(f"event> {json.dumps(message, ensure_ascii=False)}")

    async def _finish_audio(self) -> None:
        if not self.reply.output_pcm:
            return
        path = await asyncio.to_thread(self._write_output_wav)
        if self.config.play_audio:
            await asyncio.to_thread(play_wav, path)
        if self.config.save_audio_dir is None:
            path.unlink(missing_ok=True)
        else:
            print(f"audio> {path}")

    def _write_output_wav(self) -> Path:
        if self.config.save_audio_dir:
            self.config.save_audio_dir.mkdir(parents=True, exist_ok=True)
            handle = tempfile.NamedTemporaryFile(
                prefix="stackchan-", suffix=".wav", dir=self.config.save_audio_dir, delete=False
            )
        else:
            handle = tempfile.NamedTemporaryFile(prefix="stackchan-", suffix=".wav", delete=False)
        path = Path(handle.name)
        handle.close()
        pcm = array("h", self.reply.output_pcm)
        if sys.byteorder != "little":
            pcm.byteswap()
        with wave.open(str(path), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(DOWNSTREAM_RATE)
            wav.writeframes(pcm.tobytes())
        return path

    async def _send_json(self, message: dict[str, Any]) -> None:
        await self._require_socket().send(json.dumps(message, separators=(",", ":")))

    def _require_socket(self) -> ClientConnection:
        if self.socket is None:
            raise ClientError("client is not connected")
        return self.socket


def play_wav(path: Path) -> None:
    player = shutil.which("afplay")
    command = [player, str(path)] if player else None
    if command is None and (player := shutil.which("ffplay")):
        command = [player, "-nodisp", "-autoexit", "-loglevel", "quiet", str(path)]
    if command is None:
        print("audio playback skipped: install ffplay or use macOS afplay", file=sys.stderr)
        return
    subprocess.run(command, check=False)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Interactive fake StackChan using the real OTA/WebSocket/Opus protocol."
    )
    parser.add_argument(
        "--host",
        help="remote agentrs host; rewrites OTA defaults and OTA-advertised WebSocket host",
    )
    parser.add_argument("--ota", help="OTA URL; defaults to http://HOST:8003/xiaozhi/ota/")
    parser.add_argument("--ws", help="explicit WebSocket URL override")
    parser.add_argument("--piper", help="Piper URL; defaults to http://HOST:8101/v1/audio/speech")
    parser.add_argument("--voice", default="vi_VN-vais1000-medium")
    parser.add_argument("--device", default="aa:bb:cc:dd:ee:ff")
    parser.add_argument("--client", default="agentrs-cli-0001")
    parser.add_argument("--no-pace", action="store_true", help="send Opus faster than real time")
    parser.add_argument("--play", action="store_true", help="play each decoded backend reply")
    parser.add_argument("--save-audio-dir", type=Path)
    return parser


def print_help() -> None:
    print(
        "commands: plain text = speak through Piper | /wav PATH | /abort | /help | /quit"
    )


async def interactive(config: ClientConfig) -> None:
    client = FakeStackChan(config)
    await client.connect()
    print_help()
    try:
        while True:
            line = (await asyncio.to_thread(input, "stackchan> ")).strip()
            if not line:
                continue
            if line in {"/quit", "/exit"}:
                return
            if line == "/help":
                print_help()
            elif line == "/abort":
                await client.abort()
            elif line.startswith("/wav "):
                await client.send_wav(Path(line[5:].strip()).expanduser())
            elif line.startswith("/"):
                print("unknown command; use /help", file=sys.stderr)
            else:
                await client.send_text(line)
    finally:
        await client.close()


def main() -> int:
    args = build_parser().parse_args()
    host = args.host or "127.0.0.1"
    ota_url = args.ota or f"http://{host}:8003/xiaozhi/ota/"
    piper_url = args.piper or f"http://{host}:8101/v1/audio/speech"

    config = ClientConfig(
        ota_url=ota_url,
        piper_url=piper_url,
        websocket_url=args.ws,
        remote_host=args.host,
        piper_voice=args.voice or None,
        device_id=args.device,
        client_id=args.client,
        pace_audio=not args.no_pace,
        play_audio=args.play,
        save_audio_dir=args.save_audio_dir,
    )
    try:
        asyncio.run(interactive(config))
    except (ClientError, OSError, ValueError, websockets.WebSocketException) as error:
        print(f"fake-stackchan: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
