"""MediaPipe Tasks API ile videodan çevrimdışı landmark çıkarımı.

HandLandmarker + PoseLandmarker VIDEO modunda çalışır. Model dosyaları
(.task) parametre olarak verilir; bu modül hiçbir şey indirmez. Çıktı,
src/preprocessing/schema.py içindeki WebSocket yük sözleşmesiyle aynı
biçimdedir; böylece çevrimdışı ve canlı veri aynı hattan geçer.

Kanonik yön: AYNALANMAMIŞ görünüm (left_shoulder.x > right_shoulder.x).
- input_is_mirrored=False (varsayılan): kare olduğu gibi modele verilir.
- input_is_mirrored=True: kare çıkarımdan önce cv2.flip(rgb, 1) ile yatay
  çevrilir; böylece x ekseni kanonik yöne gelir.

El etiketi: MediaPipe HandLandmarker, girdinin aynalanmış (selfie) görüntü
olduğunu varsayarak "Left"/"Right" verir. Kanonik (aynalanmamış) görüntüde
etiketler anatomik olarak ters olur; bu yüzden etiketler her zaman yer
değiştirir ve sonuç işaretçinin anatomik sol/sağ elidir. Tarayıcı tarafı
da ham kareyi verip aynı değişimi uygulamalıdır.

En-boy oranı: her karenin yüküne video yüksekliği / genişliği (H / W)
"aspect_ratio" olarak yazılır; normalizasyon x, y ve z'yi aynı birime getirir.

Komut satırı kullanımı (çıktı yalnızca gitignore altındaki data/ içine):

    python -m src.extraction.mediapipe_extractor \\
        --video data/raw/sample.mp4 \\
        --hand-model /path/hand_landmarker.task \\
        --pose-model /path/pose_landmarker.task \\
        --out data/landmarks/sample.npz
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np

from src.preprocessing.normalize import normalize_sequence
from src.preprocessing.schema import (
    DEFAULT_ASPECT_RATIO,
    MEDIAPIPE_POSE_COUNT,
    NUM_COORDS,
    NUM_HAND,
    NUM_LANDMARKS,
    build_payload,
    payload_to_arrays,
)

DEFAULT_FPS = 30.0

# Tarayıcı (web/js/main.js) ile aynı model türleri:
#   hand_landmarker/float16 ve pose_landmarker_lite/float16.
# Model dosyası bu bilgiyle doğrulanamaz (yalnızca beyan edilir); dosyanın
# kendisi için model_fingerprint() SHA-256 özeti verir.
HAND_VARIANT = "float16"
POSE_VARIANT = "lite"
POSE_PRECISION = "float16"


@dataclass(frozen=True)
class ExtractorConfig:
    """Çıkarıcı ayarları. Model yolları zorunludur."""

    hand_model_path: Path
    pose_model_path: Path
    num_hands: int = 2
    min_detection_confidence: float = 0.5
    min_presence_confidence: float = 0.5
    min_tracking_confidence: float = 0.5
    input_is_mirrored: bool = False
    # Beyan edilen model türleri; .npz meta verisine yazılır.
    hand_variant: str = HAND_VARIANT
    pose_variant: str = POSE_VARIANT
    pose_precision: str = POSE_PRECISION


def model_variant_string(config: ExtractorConfig) -> str:
    """Çıkarımda kullanılan model türlerini tek satırlık metne çevirir."""
    try:
        from importlib.metadata import version

        mp_version = version("mediapipe")
    except Exception:
        mp_version = "unknown"
    return (
        f"mediapipe={mp_version};"
        f"hand_landmarker={config.hand_variant};"
        f"pose_landmarker={config.pose_variant}-{config.pose_precision}"
    )


def _landmarks_to_xyz(landmarks: Sequence[Any]) -> list[list[float]]:
    """MediaPipe NormalizedLandmark listesini [x, y, z] listesine çevirir."""
    return [[float(p.x), float(p.y), float(p.z)] for p in landmarks]


def pose_result_to_points(pose_result: Any) -> list[list[float]] | None:
    """PoseLandmarkerResult içindeki ilk pozu 33 noktalık listeye çevirir."""
    poses = getattr(pose_result, "pose_landmarks", None) or []
    if not poses:
        return None
    points = _landmarks_to_xyz(poses[0])
    if len(points) != MEDIAPIPE_POSE_COUNT:
        return None
    return points


def hand_result_to_points(
    hand_result: Any,
) -> tuple[list[list[float]] | None, list[list[float]] | None]:
    """HandLandmarkerResult'ı anatomik (sol, sağ) el noktalarına ayırır.

    Girdi kanonik (aynalanmamış) görüntü olduğundan MediaPipe etiketleri
    her zaman yer değiştirir. Aynı tarafa birden fazla el düşerse en yüksek
    skorlu olan tutulur. 21 noktası olmayan el atlanır.
    """
    hands = getattr(hand_result, "hand_landmarks", None) or []
    handedness = getattr(hand_result, "handedness", None) or []
    best: dict[str, tuple[float, list[list[float]]]] = {}
    for landmarks, categories in zip(hands, handedness):
        if not categories or len(landmarks) != NUM_HAND:
            continue
        top = max(categories, key=lambda c: c.score)
        label = str(top.category_name).lower()
        if label not in ("left", "right"):
            continue
        label = "right" if label == "left" else "left"
        score = float(top.score)
        if label not in best or score > best[label][0]:
            best[label] = (score, _landmarks_to_xyz(landmarks))
    left = best["left"][1] if "left" in best else None
    right = best["right"][1] if "right" in best else None
    return left, right


def frame_timestamp(index: int, fps: float, prev: int) -> int:
    """Kare indeksinden ms zaman damgası; öncekinden kesin büyük olur."""
    if fps <= 0 or not np.isfinite(fps):
        fps = DEFAULT_FPS
    ts = int(round(index * 1000.0 / fps))
    # VIDEO modu kesin artan zaman damgası ister.
    return ts if ts > prev else prev + 1


def frame_timestamps(num_frames: int, fps: float) -> list[int]:
    """Kare indekslerinden kesin artan ms zaman damgaları üretir."""
    out: list[int] = []
    prev = -1
    for i in range(num_frames):
        prev = frame_timestamp(i, fps, prev)
        out.append(prev)
    return out


class MediaPipeExtractor:
    """HandLandmarker + PoseLandmarker çiftini yöneten bağlam yöneticisi.

    VIDEO modu landmarker'lar zaman damgası ve izleme durumu tutar. Bu
    durumun videolar arasında sızmaması için her extract_video çağrısı
    landmarker'ları temiz başlatır ve işi bitince kapatır. Model dosyaları
    her çağrıda yeniden yüklenir; toplu işte bu maliyet video başına küçüktür.
    """

    def __init__(self, config: ExtractorConfig) -> None:
        for path in (config.hand_model_path, config.pose_model_path):
            if not Path(path).is_file():
                raise FileNotFoundError(f"model file not found: {path}")
        self.config = config
        self._entered = False

    @property
    def model_variant(self) -> str:
        return model_variant_string(self.config)

    def model_fingerprint(self) -> dict[str, str]:
        """Model dosyalarının SHA-256 özetleri (tekrarlanabilirlik için)."""
        out: dict[str, str] = {}
        for name, path in (("hand", self.config.hand_model_path), ("pose", self.config.pose_model_path)):
            digest = hashlib.sha256()
            with open(path, "rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    digest.update(chunk)
            out[name] = digest.hexdigest()
        return out

    def __enter__(self) -> "MediaPipeExtractor":
        self._entered = True
        return self

    def __exit__(self, *exc: Any) -> None:
        self._entered = False

    def _open_tasks(self) -> tuple[Any, Any]:
        """Temiz bir (hand, pose) landmarker çifti açar.

        Pose açılışı başarısız olursa daha önce açılan el landmarker'ı
        kapatılır, kaynak sızmaz.
        """
        # Ağır bağımlılıklar yalnızca çıkarım sırasında yüklenir.
        from mediapipe.tasks.python import BaseOptions, vision

        cfg = self.config
        hand = vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(cfg.hand_model_path)),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=cfg.num_hands,
                min_hand_detection_confidence=cfg.min_detection_confidence,
                min_hand_presence_confidence=cfg.min_presence_confidence,
                min_tracking_confidence=cfg.min_tracking_confidence,
            )
        )
        try:
            pose = vision.PoseLandmarker.create_from_options(
                vision.PoseLandmarkerOptions(
                    base_options=BaseOptions(model_asset_path=str(cfg.pose_model_path)),
                    running_mode=vision.RunningMode.VIDEO,
                    num_poses=1,
                    min_pose_detection_confidence=cfg.min_detection_confidence,
                    min_pose_presence_confidence=cfg.min_presence_confidence,
                    min_tracking_confidence=cfg.min_tracking_confidence,
                )
            )
        except Exception:
            hand.close()
            raise
        return hand, pose

    def _iter_frames(self, video_path: Path) -> Iterator[tuple[int, float, np.ndarray]]:
        """Videodaki kareleri (zaman damgası, H/W oranı, RGB dizi) olarak verir."""
        import cv2

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise OSError(f"cannot open video: {video_path}")
        try:
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            prev = -1
            index = 0
            while True:
                ok, bgr = cap.read()
                if not ok:
                    break
                prev = frame_timestamp(index, fps, prev)
                index += 1
                height, width = bgr.shape[:2]
                yield prev, height / width, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        finally:
            cap.release()

    def extract_video(self, video_path: str | Path) -> list[dict[str, Any]]:
        """Videoyu kare kare işler; sözleşmeye uygun yük listesi döner.

        Her çağrı kendi landmarker çiftini açar ve kapatır; önceki videodan
        durum taşımaz.
        """
        if not self._entered:
            raise RuntimeError("use MediaPipeExtractor inside a 'with' block")
        import cv2
        import mediapipe as mp

        hand, pose = self._open_tasks()
        payloads: list[dict[str, Any]] = []
        try:
            for ts, aspect_ratio, rgb in self._iter_frames(Path(video_path)):
                if self.config.input_is_mirrored:
                    # Aynalı kaynak kanonik (aynalanmamış) yöne getirilir.
                    rgb = cv2.flip(rgb, 1)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
                pose_points = pose_result_to_points(pose.detect_for_video(image, ts))
                left, right = hand_result_to_points(hand.detect_for_video(image, ts))
                payloads.append(build_payload(ts, pose_points, left, right, aspect_ratio))
        finally:
            pose.close()
            hand.close()
        return payloads


def payloads_to_arrays(
    payloads: Sequence[dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Yük listesini dizilere çevirir.

    Dönüş: ts (T,), landmarks (T, 55, 3), mask (T, 55), aspect_ratio (T,).
    """
    t = len(payloads)
    ts = np.zeros(t, dtype=np.int64)
    landmarks = np.zeros((t, NUM_LANDMARKS, NUM_COORDS), dtype=np.float64)
    mask = np.zeros((t, NUM_LANDMARKS), dtype=bool)
    aspect = np.full(t, DEFAULT_ASPECT_RATIO, dtype=np.float64)
    for i, payload in enumerate(payloads):
        frame = payload_to_arrays(payload)
        ts[i] = frame.ts
        landmarks[i] = frame.landmarks
        mask[i] = frame.mask
        aspect[i] = frame.aspect_ratio
    return ts, landmarks, mask, aspect


def save_npz(payloads: Sequence[dict[str, Any]], out_path: str | Path) -> Path:
    """Ham ve normalize dizileri sıkıştırılmış .npz olarak kaydeder (repoya girmez)."""
    ts, raw, mask, aspect = payloads_to_arrays(payloads)
    norm, norm_mask = normalize_sequence(raw, mask, aspect)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        ts=ts,
        raw=raw.astype(np.float32),
        mask=mask,
        aspect_ratio=aspect,
        normalized=norm.astype(np.float32),
        normalized_mask=norm_mask,
    )
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Offline MediaPipe landmark extraction")
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--hand-model", required=True, type=Path)
    parser.add_argument("--pose-model", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path, help=".npz or .json output path")
    parser.add_argument("--mirrored", action="store_true", help="input video is mirrored (selfie); it is flipped before inference")
    args = parser.parse_args(argv)

    config = ExtractorConfig(
        hand_model_path=args.hand_model,
        pose_model_path=args.pose_model,
        input_is_mirrored=args.mirrored,
    )
    with MediaPipeExtractor(config) as extractor:
        payloads = extractor.extract_video(args.video)

    if args.out.suffix == ".json":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payloads), encoding="utf-8")
    else:
        save_npz(payloads, args.out)
    print(f"{len(payloads)} frames -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
