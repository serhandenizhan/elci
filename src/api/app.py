"""FastAPI uygulaması: canlı landmark akışı için WebSocket hattı.

Sprint 1 kapsamı "boş hat"tır: tarayıcıdan gelen kare başına landmark
yükü src/preprocessing ile doğrulanır ve normalize edilir, ardından
istemciye bir onay (ack) mesajı döner. Henüz model yoktur; ack içindeki
"prediction" alanı model bağlanana kadar null kalır.

Uç noktalar:
    GET  /health          canlılık kontrolü
    WS   /ws/landmarks    kare başına JSON yük (ELCI_PROJECT_CONTEXT.md, bölüm 7)
    GET  /                web/ klasöründeki statik sayfa

Sunucu -> istemci mesajları:
    {"type": "ack", "ts": <istemci ts>, "frame": <sıra no>, "valid": <bool>,
     "groups": {"pose": <bool>, "left_hand": <bool>, "right_hand": <bool>},
     "server_ms": <float>, "prediction": null}
    {"type": "error", "frame": <sıra no>, "detail": "<açıklama>"}

"ts" istemcinin gönderdiği değerin aynısıdır; istemci gidiş-dönüş
gecikmesini kendi saatiyle hesaplar. "valid", normalizasyonun kareyi
kullanılabilir bulup bulmadığıdır (iki omuz da görünür olmalı).
Hatalı bir kare bağlantıyı kapatmaz; yalnızca o kare için error döner.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles

from src.preprocessing.normalize import normalize_landmarks
from src.preprocessing.schema import (
    LEFT_HAND_SLICE,
    POSE_SLICE,
    RIGHT_HAND_SLICE,
    PayloadError,
    payload_to_arrays,
)

# Tek karelik yük birkaç KB'dır; bunun çok üstü hatalı ya da kötü niyetlidir.
MAX_MESSAGE_BYTES = 64 * 1024

WEB_DIR = Path(__file__).resolve().parents[2] / "web"


def process_message(raw: str) -> dict[str, Any]:
    """Tek bir WebSocket metin mesajını işler ve ack içeriğini döner.

    Hatalı girdide PayloadError fırlatır; çağıran bunu error mesajına çevirir.
    """
    if len(raw.encode("utf-8")) > MAX_MESSAGE_BYTES:
        raise PayloadError(f"message larger than {MAX_MESSAGE_BYTES} bytes")
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise PayloadError(f"invalid JSON: {exc.msg}") from exc

    started = time.perf_counter()
    # payload_to_arrays yükü doğrular (sözleşmeye uymazsa PayloadError).
    raw_frame = payload_to_arrays(payload)
    try:
        _, norm_mask = normalize_landmarks(
            raw_frame.landmarks, raw_frame.mask, raw_frame.aspect_ratio
        )
    except ValueError as exc:
        raise PayloadError(str(exc)) from exc
    server_ms = (time.perf_counter() - started) * 1000.0

    # Hangi grupların geldiği ham maskeden okunur; normalizasyon geçersiz
    # karede (omuz yok) çıktı maskesini tamamen sıfırlar.
    return {
        "ts": raw_frame.ts,
        "valid": bool(np.any(norm_mask)),
        "groups": {
            "pose": bool(np.any(raw_frame.mask[POSE_SLICE])),
            "left_hand": bool(np.any(raw_frame.mask[LEFT_HAND_SLICE])),
            "right_hand": bool(np.any(raw_frame.mask[RIGHT_HAND_SLICE])),
        },
        "server_ms": round(server_ms, 3),
        # Model bağlanınca burada işaret ve güven skoru dönecek.
        "prediction": None,
    }


def create_app(web_dir: Path | None = WEB_DIR) -> FastAPI:
    """Uygulamayı kurar. web_dir None ise statik sayfa sunulmaz (testler için)."""
    app = FastAPI(title="Elci API", version="0.1.0")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.websocket("/ws/landmarks")
    async def landmarks_stream(websocket: WebSocket) -> None:
        await websocket.accept()
        frame_no = 0
        try:
            while True:
                message = await websocket.receive()
                if message["type"] == "websocket.disconnect":
                    return
                frame_no += 1
                raw = message.get("text")
                try:
                    if raw is None:
                        raise PayloadError("binary messages are not supported; send JSON text")
                    ack = process_message(raw)
                except PayloadError as exc:
                    await websocket.send_json(
                        {"type": "error", "frame": frame_no, "detail": str(exc)}
                    )
                    continue
                await websocket.send_json({"type": "ack", "frame": frame_no, **ack})
        except WebSocketDisconnect:
            return

    # Statik sayfa en son bağlanır; böylece /health ve /ws yollarını gölgelemez.
    if web_dir is not None and web_dir.is_dir():
        app.mount("/", StaticFiles(directory=web_dir, html=True), name="web")

    return app


app = create_app()
