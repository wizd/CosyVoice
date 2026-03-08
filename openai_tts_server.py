import argparse
import asyncio
import io
import os
import sys
import wave
from typing import AsyncGenerator

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(ROOT_DIR)
sys.path.append(os.path.join(ROOT_DIR, "third_party", "Matcha-TTS"))

from cosyvoice.cli.cosyvoice import AutoModel  # noqa: E402


class TTSRequest(BaseModel):
    model: str = Field(default="cosyvoice-3")
    input: str = Field(..., min_length=1, max_length=4096)
    voice: str = Field(default="default")
    response_format: str = Field(default="mp3")
    speed: float = Field(default=1.0, ge=0.25, le=4.0)
    stream: bool = Field(default=True)


DEFAULT_PROMPT_TEXT = "You are a helpful assistant.<|endofprompt|>希望你以后能够做的比我还好呦。"
DEFAULT_PROMPT_WAV = os.path.join(ROOT_DIR, "asset", "zero_shot_prompt.wav")

VOICE_PRESETS = {
    "default": {
        "prompt_text": DEFAULT_PROMPT_TEXT,
        "prompt_wav": DEFAULT_PROMPT_WAV,
    },
    "alloy": {
        "prompt_text": DEFAULT_PROMPT_TEXT,
        "prompt_wav": DEFAULT_PROMPT_WAV,
    },
    "echo": {
        "prompt_text": DEFAULT_PROMPT_TEXT,
        "prompt_wav": DEFAULT_PROMPT_WAV,
    },
    "nova": {
        "prompt_text": DEFAULT_PROMPT_TEXT,
        "prompt_wav": DEFAULT_PROMPT_WAV,
    },
    "fable": {
        "prompt_text": DEFAULT_PROMPT_TEXT,
        "prompt_wav": DEFAULT_PROMPT_WAV,
    },
    "onyx": {
        "prompt_text": DEFAULT_PROMPT_TEXT,
        "prompt_wav": DEFAULT_PROMPT_WAV,
    },
    "shimmer": {
        "prompt_text": DEFAULT_PROMPT_TEXT,
        "prompt_wav": DEFAULT_PROMPT_WAV,
    },
}

SUPPORTED_STREAM_FORMATS = {"pcm", "wav"}
SUPPORTED_NONSTREAM_FORMATS = {"pcm", "wav", "mp3"}

app = FastAPI(title="CosyVoice3 OpenAI-Compatible TTS", version="1.0.0")
cosyvoice = None
gpu_semaphore = asyncio.Semaphore(1)


def _register_vllm_model_if_needed() -> None:
    from vllm import ModelRegistry
    from cosyvoice.vllm.cosyvoice2 import CosyVoice2ForCausalLM

    ModelRegistry.register_model("CosyVoice2ForCausalLM", CosyVoice2ForCausalLM)


def _to_int16_bytes(tts_speech) -> bytes:
    arr = tts_speech.detach().cpu().numpy()
    if arr.ndim > 1:
        arr = arr[0]
    pcm = np.clip(arr, -1.0, 1.0)
    return (pcm * 32767.0).astype(np.int16).tobytes()


def _pcm_to_wav_bytes(pcm_bytes: bytes, sample_rate: int) -> bytes:
    with io.BytesIO() as buf:
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(pcm_bytes)
        return buf.getvalue()


async def _stream_pcm_chunks(
    text: str,
    voice_name: str,
    speed: float,
) -> AsyncGenerator[bytes, None]:
    loop = asyncio.get_running_loop()
    q: asyncio.Queue = asyncio.Queue(maxsize=32)
    preset = VOICE_PRESETS[voice_name]

    def _producer():
        try:
            for out in cosyvoice.inference_zero_shot(
                text,
                preset["prompt_text"],
                preset["prompt_wav"],
                zero_shot_spk_id=voice_name,
                stream=True,
                speed=speed,
            ):
                pcm = _to_int16_bytes(out["tts_speech"])
                asyncio.run_coroutine_threadsafe(q.put(pcm), loop)
        finally:
            asyncio.run_coroutine_threadsafe(q.put(None), loop)

    async with gpu_semaphore:
        task = asyncio.create_task(asyncio.to_thread(_producer))
        try:
            while True:
                chunk = await q.get()
                if chunk is None:
                    break
                yield chunk
        finally:
            await task


async def _synthesize_full_pcm(
    text: str,
    voice_name: str,
    speed: float,
) -> bytes:
    preset = VOICE_PRESETS[voice_name]

    def _run():
        full = bytearray()
        for out in cosyvoice.inference_zero_shot(
            text,
            preset["prompt_text"],
            preset["prompt_wav"],
            zero_shot_spk_id=voice_name,
            stream=False,
            speed=speed,
        ):
            full.extend(_to_int16_bytes(out["tts_speech"]))
        return bytes(full)

    async with gpu_semaphore:
        return await asyncio.to_thread(_run)


@app.get("/health")
async def health():
    return JSONResponse(
        {
            "status": "ok",
            "model": "Fun-CosyVoice3-0.5B-2512",
            "sample_rate": int(cosyvoice.sample_rate),
            "voices": sorted(list(VOICE_PRESETS.keys())),
            "stream_supported_formats": sorted(list(SUPPORTED_STREAM_FORMATS)),
        }
    )


@app.get("/v1/models")
async def list_models():
    return JSONResponse(
        {
            "object": "list",
            "data": [
                {
                    "id": "cosyvoice-3",
                    "object": "model",
                    "owned_by": "local",
                }
            ],
        }
    )


@app.post("/v1/audio/speech")
async def create_speech(req: TTSRequest):
    fmt = req.response_format.lower()
    if req.voice not in VOICE_PRESETS:
        raise HTTPException(status_code=400, detail=f"Unsupported voice: {req.voice}")
    if req.stream and fmt not in SUPPORTED_STREAM_FORMATS:
        raise HTTPException(
            status_code=400,
            detail="stream=true 仅支持 response_format=pcm 或 wav",
        )
    if (not req.stream) and fmt not in SUPPORTED_NONSTREAM_FORMATS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported response_format: {fmt}",
        )

    if req.stream:
        media_type = "application/octet-stream" if fmt == "pcm" else "audio/wav"

        async def _gen():
            if fmt == "wav":
                with io.BytesIO() as hdr:
                    with wave.open(hdr, "wb") as wf:
                        wf.setnchannels(1)
                        wf.setsampwidth(2)
                        wf.setframerate(cosyvoice.sample_rate)
                        wf.writeframesraw(b"")
                    raw = bytearray(hdr.getvalue())
                    raw[4:8] = (0xFFFFFFFF).to_bytes(4, "little")
                    raw[40:44] = (0xFFFFFFFF).to_bytes(4, "little")
                yield bytes(raw)
            async for chunk in _stream_pcm_chunks(
                req.input,
                req.voice,
                req.speed,
            ):
                yield chunk

        return StreamingResponse(
            _gen(),
            media_type=media_type,
            headers={
                "X-Sample-Rate": str(cosyvoice.sample_rate),
                "X-Channels": "1",
                "X-Bits-Per-Sample": "16",
            },
        )

    pcm = await _synthesize_full_pcm(req.input, req.voice, req.speed)
    if fmt == "pcm":
        return Response(content=pcm, media_type="application/octet-stream")
    if fmt == "wav":
        wav_bytes = _pcm_to_wav_bytes(pcm, cosyvoice.sample_rate)
        return Response(content=wav_bytes, media_type="audio/wav")

    # For mp3 compatibility mode, return wav bytes with audio/mpeg media type.
    # If strict mp3 is required later, replace this block with a true mp3 encoder.
    wav_bytes = _pcm_to_wav_bytes(pcm, cosyvoice.sample_rate)
    return Response(content=wav_bytes, media_type="audio/mpeg")


def _cache_voice_presets():
    """Pre-compute prompt features for all voice presets via add_zero_shot_spk."""
    import logging as _log

    for name, preset in VOICE_PRESETS.items():
        wav_path = preset["prompt_wav"]
        if not os.path.exists(wav_path):
            _log.warning("skip caching voice %s: wav not found %s", name, wav_path)
            continue
        cosyvoice.add_zero_shot_spk(preset["prompt_text"], wav_path, name)
        _log.info("cached voice preset: %s", name)


def _warmup():
    for _ in cosyvoice.inference_zero_shot(
        "你好",
        DEFAULT_PROMPT_TEXT,
        DEFAULT_PROMPT_WAV,
        zero_shot_spk_id="default",
        stream=True,
        speed=1.0,
    ):
        break


_do_warmup = False


@app.on_event("startup")
async def _async_warmup():
    if not _do_warmup:
        return

    def _run():
        import logging as _log

        _log.info("async warmup started")
        _warmup()
        _log.info("async warmup done")

    asyncio.get_running_loop().run_in_executor(None, _run)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--model_dir",
        type=str,
        default=os.path.join(ROOT_DIR, "pretrained_models", "Fun-CosyVoice3-0.5B"),
    )
    parser.add_argument("--fp16", action="store_true", default=False)
    parser.add_argument("--load_vllm", action="store_true", default=False)
    parser.add_argument("--load_trt", action="store_true", default=False)
    parser.add_argument("--trt_concurrent", type=int, default=4)
    parser.add_argument("--gpu_concurrency", type=int, default=4)
    parser.add_argument("--warmup", action="store_true", default=True)
    parser.add_argument("--no-warmup", dest="warmup", action="store_false")
    args = parser.parse_args()

    global cosyvoice, gpu_semaphore, _do_warmup
    if args.load_vllm:
        _register_vllm_model_if_needed()
    gpu_semaphore = asyncio.Semaphore(max(1, args.gpu_concurrency))
    cosyvoice = AutoModel(
        model_dir=args.model_dir,
        fp16=args.fp16,
        load_vllm=args.load_vllm,
        load_trt=args.load_trt,
        trt_concurrent=max(1, args.trt_concurrent),
    )
    _cache_voice_presets()
    _do_warmup = args.warmup

    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
