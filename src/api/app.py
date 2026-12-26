"""FastAPI uygulaması: canlı landmark akışı ve işaret tahmini.

Tarayıcıdan gelen kare başına landmark yükü src/preprocessing ile doğrulanır
ve normalize edilir. Bağlantı başına bir SignSegmenter kareleri tek
işaretlik kliplere böler; biten klip Recognizer'a (model + senaryo filtresi
+ güven eşiği) verilir. ELCI_MODEL_PATH eğitilmiş bir checkpoint gösteriyorsa o
model, değişken yoksa DummyPredictor kullanılır; dosya yüklenemezse sunucu açılmaz.

Uç noktalar:
    GET  /health          canlılık kontrolü
    GET  /scenarios       senaryolar (config/scenarios.json ya da ELCI_SCENARIOS_PATH), eşikler ve modelin sahte olup olmadığı
    WS   /ws/landmarks    kare akışı ve kontrol mesajları
    GET  /                web/ klasöründeki statik sayfa

İstemci -> sunucu:
    Kare yükü (ELCI_PROJECT_CONTEXT.md, bölüm 7). "type" anahtarı yoktur.
    {"type": "set_scenario", "scenario": "<ad>"}   yarım klibi atar, senaryoyu değiştirir

Sunucu -> istemci:
    {"type": "ack", "frame", "ts", "valid", "groups": {pose, left_hand, right_hand},
     "segment": "idle" | "recording", "server_ms"}            her kare için
    {"type": "segment", "state": "start", "ts"}                işaret başladı
    {"type": "segment", "state": "discard", "reason"}          çok kısa, atıldı
    {"type": "prediction", "status": "recognized" | "repeat", "label", "confidence",
     "top_k": [{label, confidence}], "scenario", "model_ms",
     "clip": {"frames", "duration_ms", "ts_start", "ts_end", "end_reason"}, "server_ms"}
        end_reason: "hands_down" | "max_duration" | "max_frames" | "frame_gap" | "flush"
    {"type": "scenario", "scenario", "labels": [...], "threshold"}   set_scenario onayı
    {"type": "error", "frame", "detail"}

"ts" istemcinin gönderdiği değerdir; istemci gidiş-dönüş süresini ack.ts,
"işaret bitti -> sonuç ekranda" süresini prediction.clip.ts_end ile kendi
saatinden hesaplar. Hatalı bir mesaj bağlantıyı kapatmaz.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from src.api.inference import (
    GENERAL_SCENARIO,
    DummyPredictor,
    Recognizer,
    default_recognizer,
    model_path_from_env,
    scenarios_path_from_env,
)
from src.api.segmenter import LIVE_CONFIG, SegmentEvent, SegmenterConfig, SignSegmenter
from src.api.session_recorder import SessionRecorder, record_dir_from_env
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

logger = logging.getLogger(__name__)


def parse_message(raw: str) -> Any:
    """Metin mesajını JSON olarak çözer; boyut ve biçim hatasında PayloadError."""
    if len(raw.encode("utf-8")) > MAX_MESSAGE_BYTES:
        raise PayloadError(f"message larger than {MAX_MESSAGE_BYTES} bytes")
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise PayloadError(f"invalid JSON: {exc.msg}") from exc


def process_frame(payload: Any) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """Kare yükünü doğrular ve normalize eder.

    Dönüş: (ack içeriği, normalize (55, 3) dizi, çıktı maskesi (55,)).
    """
    started = time.perf_counter()
    # payload_to_arrays yükü doğrular (sözleşmeye uymazsa PayloadError).
    raw_frame = payload_to_arrays(payload)
    try:
        norm, norm_mask = normalize_landmarks(
            raw_frame.landmarks, raw_frame.mask, raw_frame.aspect_ratio
        )
    except ValueError as exc:
        raise PayloadError(str(exc)) from exc
    server_ms = (time.perf_counter() - started) * 1000.0

    # Hangi grupların geldiği ham maskeden okunur; normalizasyon geçersiz
    # karede (omuz yok) çıktı maskesini tamamen sıfırlar.
    ack = {
        "ts": raw_frame.ts,
        "valid": bool(np.any(norm_mask)),
        "groups": {
            "pose": bool(np.any(raw_frame.mask[POSE_SLICE])),
            "left_hand": bool(np.any(raw_frame.mask[LEFT_HAND_SLICE])),
            "right_hand": bool(np.any(raw_frame.mask[RIGHT_HAND_SLICE])),
        },
        "server_ms": round(server_ms, 3),
    }
    return ack, norm, norm_mask


def process_message(raw: str) -> dict[str, Any]:
    """Tek bir kare mesajını işler ve ack içeriğini döner (segmentasyon yok)."""
    return process_frame(parse_message(raw))[0]


def create_app(
    web_dir: Path | None = WEB_DIR,
    recognizer: Recognizer | None = None,
    segmenter_config: SegmenterConfig | None = None,
    record_dir: Path | None = None,
) -> FastAPI:
    """Uygulamayı kurar. web_dir None ise statik sayfa sunulmaz (testler için).

    record_dir verilirse her bağlantının normalize kareleri oraya .npz olarak
    yazılır (yalnızca yerel geliştirme; bkz. src/api/session_recorder.py).
    """
    app = FastAPI(title="Elci API", version="0.2.0")
    recognizer = recognizer or default_recognizer()
    segmenter_config = segmenter_config or LIVE_CONFIG
    if record_dir is not None:
        logger.warning("Session recording is ON: normalized landmarks are saved to %s", record_dir)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/scenarios")
    def scenarios() -> dict[str, Any]:
        return {
            "default": GENERAL_SCENARIO,
            # Arayüz "tahminler anlamlı değildir" uyarısını buna göre gösterir.
            "placeholder_model": isinstance(recognizer.predictor, DummyPredictor),
            # Gecikme raporuna yazılır: işaret sonu beklemesi sonuca dahildir.
            "end_gap_ms": segmenter_config.end_gap_ms,
            "scenarios": [
                {
                    "name": sc.name,
                    "num_labels": len(sc.labels),
                    "labels": list(sc.labels),
                    "threshold": sc.threshold,
                }
                for sc in recognizer.scenarios.values()
            ],
        }

    @app.websocket("/ws/landmarks")
    async def landmarks_stream(websocket: WebSocket) -> None:
        await websocket.accept()
        segmenter = SignSegmenter(segmenter_config)
        recorder = SessionRecorder(record_dir) if record_dir is not None else None
        scenario = GENERAL_SCENARIO
        frame_no = 0

        async def send_error(detail: str) -> None:
            await websocket.send_json({"type": "error", "frame": frame_no, "detail": detail})

        async def handle_event(event: SegmentEvent, received_at: float) -> None:
            if event.kind == "start":
                await websocket.send_json({"type": "segment", "state": "start", "ts": event.ts})
                return
            if event.kind == "discard":
                await websocket.send_json(
                    {"type": "segment", "state": "discard", "reason": event.reason}
                )
                return
            clip = event.clip
            assert clip is not None
            try:
                # Model olay döngüsünü bloklamasın diye ayrı iş parçacığında çalışır.
                prediction = await run_in_threadpool(
                    recognizer.predict, clip.landmarks, clip.mask, scenario
                )
            except Exception as exc:  # model hatası bağlantıyı düşürmez
                await send_error(f"prediction failed: {exc}")
                return
            await websocket.send_json(
                {
                    "type": "prediction",
                    **prediction.to_json(),
                    "clip": {
                        "frames": clip.num_frames,
                        "duration_ms": clip.duration_ms,
                        "ts_start": clip.ts_start,
                        "ts_end": clip.ts_end,
                        "end_reason": event.reason,
                    },
                    "server_ms": round((time.perf_counter() - received_at) * 1000.0, 3),
                }
            )

        try:
            while True:
                message = await websocket.receive()
                if message["type"] == "websocket.disconnect":
                    return
                received_at = time.perf_counter()
                frame_no += 1
                raw = message.get("text")
                try:
                    if raw is None:
                        raise PayloadError("binary messages are not supported; send JSON text")
                    payload = parse_message(raw)

                    # Kontrol mesajı: "type" anahtarı taşır (kare yükünde bu anahtar yoktur).
                    if isinstance(payload, dict) and "type" in payload:
                        if payload["type"] != "set_scenario":
                            raise PayloadError(f"unknown message type: {payload['type']!r}")
                        name = payload.get("scenario")
                        if not isinstance(name, str) or name not in recognizer.scenarios:
                            raise PayloadError(
                                f"unknown scenario: {name!r}; use one of {recognizer.scenario_names()}"
                            )
                        # Yarım kalan işaret eski senaryoyla tahmin edilmez.
                        segmenter.reset()
                        scenario = name
                        sc = recognizer.scenarios[name]
                        await websocket.send_json(
                            {
                                "type": "scenario",
                                "scenario": name,
                                "labels": list(sc.labels),
                                "threshold": sc.threshold,
                            }
                        )
                        continue

                    ack, norm, norm_mask = process_frame(payload)
                except PayloadError as exc:
                    await send_error(str(exc))
                    continue

                if recorder is not None:
                    recorder.add(ack["ts"], norm, norm_mask)
                events = segmenter.push(ack["ts"], norm, norm_mask)
                ack["segment"] = "recording" if segmenter.recording else "idle"
                await websocket.send_json({"type": "ack", "frame": frame_no, **ack})
                for event in events:
                    await handle_event(event, received_at)
        except WebSocketDisconnect:
            return
        finally:
            if recorder is not None:
                try:
                    path = await run_in_threadpool(recorder.save)
                except OSError:
                    # Kayıt yalnızca geliştirme aracıdır; hata bağlantının kapanışını bozmaz.
                    logger.exception("Could not save session to %s", recorder.out_dir)
                else:
                    if path is not None:
                        logger.warning("Saved session with %d frames to %s", len(recorder), path)

    # Statik sayfa en son bağlanır; böylece /health ve /ws yollarını gölgelemez.
    if web_dir is not None and web_dir.is_dir():
        app.mount("/", StaticFiles(directory=web_dir, html=True), name="web")

    return app


app = create_app(
    recognizer=default_recognizer(model_path_from_env(), scenarios_path_from_env()),
    record_dir=record_dir_from_env(),
)
