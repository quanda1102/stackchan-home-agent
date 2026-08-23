#!/usr/bin/env python3
"""Single-model faster-whisper worker behind the Rust cancellation gateway."""

import argparse
from typing import Annotated

import uvicorn
from fastapi import FastAPI, File, Form, UploadFile
from faster_whisper import WhisperModel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-name", default="medium")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--compute-type", default="int8")
    parser.add_argument("--language", default="auto")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--beam-size", type=int, default=5)
    parser.add_argument("--best-of", type=int, default=5)
    return parser.parse_args()


def create_app(whisper: WhisperModel, args: argparse.Namespace) -> FastAPI:
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    @app.options("/inference", status_code=204)
    async def inference_options() -> None:
        return None

    @app.post("/inference")
    async def inference(
        file: Annotated[UploadFile, File()],
        requested_model: Annotated[str | None, Form(alias="model")] = None,
        response_format: Annotated[str | None, Form(alias="response_format")] = None,
    ) -> dict[str, str]:
        await file.seek(0)
        language = None if args.language == "auto" else args.language
        segments, info = whisper.transcribe(
            file.file,
            language=language,
            beam_size=args.beam_size,
            best_of=args.best_of,
        )
        text = "".join(segment.text for segment in segments).strip()
        return {"text": text, "language": info.language}

    return app


def main() -> None:
    args = parse_args()
    whisper = WhisperModel(
        args.model_name,
        device=args.device,
        compute_type=args.compute_type,
        cpu_threads=args.threads,
    )
    uvicorn.run(create_app(whisper, args), host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
