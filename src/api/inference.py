"""İşaret tanıma arayüzü, senaryo filtresi ve güven eşiği.

Model sözleşmesi (Kişi A'nın modeli buna uyar, ÖNERİ):

    class SignPredictor(Protocol):
        labels: Sequence[str]            # C sınıf adı, model çıktısıyla aynı sıra
        def predict_logits(self, landmarks, mask) -> np.ndarray

    - landmarks: (T, 55, 3) float32, src/preprocessing ile NORMALİZE edilmiş.
    - mask: (T, 55) bool, tespit edilmeyen noktalar False (değerleri 0.0).
    - T değişkendir (bir işaretin klibi). Sabit uzunluk gerekiyorsa yeniden
      örnekleme modelin içinde yapılır.
    - Dönüş: (C,) KALİBRE EDİLMİŞ logit, yani sıcaklık ölçeklemesi (temperature
      scaling) zaten uygulanmış. Softmax'ı burası uygular.

Bu modülün sorumluluğu (Kişi B):
    1. Senaryo filtresi: senaryo dışı sınıfların logit'i -inf yapılır, softmax
       yalnızca senaryo sınıfları üzerinde alınır (olasılıklar yeniden dağılır).
    2. Güven eşiği: en yüksek olasılık eşiğin altındaysa sonuç "repeat" olur ve
       arayüz "Tekrar eder misiniz?" der; yanlış çeviri gösterilmez.

Not: Eşik, sıcaklık tam 226 sınıfta kalibre edildiği için senaryo başına
doğrulama setinde ayrıca ayarlanmalıdır.
"""

from __future__ import annotations

import hashlib
import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, Sequence, runtime_checkable

import numpy as np

GENERAL_SCENARIO = "general"
DEFAULT_THRESHOLD = 0.6
DEFAULT_TOP_K = 3
MODEL_PATH_ENV = "ELCI_MODEL_PATH"

logger = logging.getLogger(__name__)


@runtime_checkable
class SignPredictor(Protocol):
    labels: Sequence[str]

    def predict_logits(self, landmarks: np.ndarray, mask: np.ndarray) -> np.ndarray: ...


@dataclass(frozen=True)
class Scenario:
    name: str
    labels: tuple[str, ...]
    threshold: float = DEFAULT_THRESHOLD


@dataclass(frozen=True)
class Prediction:
    status: str  # "recognized" veya "repeat"
    label: str | None
    confidence: float
    top_k: list[tuple[str, float]]
    scenario: str
    model_ms: float

    def to_json(self) -> dict:
        return {
            "status": self.status,
            "label": self.label,
            "confidence": round(self.confidence, 4),
            "top_k": [{"label": l, "confidence": round(p, 4)} for l, p in self.top_k],
            "scenario": self.scenario,
            "model_ms": round(self.model_ms, 3),
        }


class Recognizer:
    """Model + senaryo filtresi + güven eşiği. Uygulama başına bir örnek."""

    def __init__(
        self,
        predictor: SignPredictor,
        scenarios: Sequence[Scenario],
        general_threshold: float = DEFAULT_THRESHOLD,
        top_k: int = DEFAULT_TOP_K,
    ) -> None:
        if not isinstance(predictor, SignPredictor):
            raise TypeError("predictor must define labels and predict_logits()")
        self.predictor = predictor
        self.labels = tuple(predictor.labels)
        if not self.labels:
            raise ValueError("predictor labels must not be empty")
        if len(set(self.labels)) != len(self.labels):
            raise ValueError("predictor labels must be unique")
        if not (np.isfinite(general_threshold) and 0.0 < general_threshold <= 1.0):
            raise ValueError("general_threshold must be in (0, 1]")
        if isinstance(top_k, bool) or top_k < 1:
            raise ValueError("top_k must be >= 1")
        self.top_k = top_k
        index = {label: i for i, label in enumerate(self.labels)}

        self.scenarios: dict[str, Scenario] = {
            GENERAL_SCENARIO: Scenario(GENERAL_SCENARIO, self.labels, general_threshold)
        }
        self._class_ids: dict[str, np.ndarray] = {
            GENERAL_SCENARIO: np.arange(len(self.labels))
        }
        for sc in scenarios:
            if sc.name in self.scenarios:
                raise ValueError(f"duplicate scenario: {sc.name}")
            if not (np.isfinite(sc.threshold) and 0.0 < sc.threshold <= 1.0):
                raise ValueError(f"scenario '{sc.name}': threshold must be in (0, 1]")
            unknown = [l for l in sc.labels if l not in index]
            if unknown:
                # Senaryo listesi modelin sınıflarıyla uyuşmazsa sessizce geçilmez.
                raise ValueError(f"scenario '{sc.name}' has labels unknown to the model: {unknown}")
            if not sc.labels:
                raise ValueError(f"scenario '{sc.name}' is empty")
            self.scenarios[sc.name] = sc
            self._class_ids[sc.name] = np.array(sorted({index[l] for l in sc.labels}))

    def scenario_names(self) -> list[str]:
        return list(self.scenarios)

    def predict(self, landmarks: np.ndarray, mask: np.ndarray, scenario: str) -> Prediction:
        if scenario not in self.scenarios:
            raise KeyError(scenario)
        started = time.perf_counter()
        logits = np.asarray(self.predictor.predict_logits(landmarks, mask), dtype=np.float64)
        model_ms = (time.perf_counter() - started) * 1000.0
        if logits.shape != (len(self.labels),):
            raise ValueError(f"model returned shape {logits.shape}, expected ({len(self.labels)},)")
        if not np.all(np.isfinite(logits)):
            raise ValueError("model returned non-finite logits")

        ids = self._class_ids[scenario]
        sub = logits[ids]
        # Sayısal kararlılık için en büyük logit çıkarılır.
        exp = np.exp(sub - sub.max())
        probs = exp / exp.sum()
        order = np.argsort(-probs, kind="stable")
        top = [(self.labels[ids[i]], float(probs[i])) for i in order[: self.top_k]]
        best_label, best_p = top[0]

        threshold = self.scenarios[scenario].threshold
        recognized = best_p >= threshold
        return Prediction(
            status="recognized" if recognized else "repeat",
            label=best_label if recognized else None,
            confidence=best_p,
            top_k=top,
            scenario=scenario,
            model_ms=model_ms,
        )


# --- Geçici model ve senaryolar ------------------------------------------
# AUTSL etiketleri ve gerçek model gelene kadar uçtan uca hattı denemek için.
# Gerçek senaryo listeleri (30-50 işaret) ortak iştir ve AUTSL etiket
# dosyasından seçilecektir.

PLACEHOLDER_LABELS: tuple[str, ...] = (
    "merhaba", "teşekkürler", "evet", "hayır", "yardım", "lütfen",
    "doktor", "hemşire", "hastane", "ağrı", "baş", "karın", "ateş",
    "kan", "randevu", "acil",
    "eczane", "ilaç", "reçete", "alerji", "su", "gün", "sabah", "akşam",
)

_COMMON = ("merhaba", "teşekkürler", "evet", "hayır", "yardım", "lütfen")

PLACEHOLDER_SCENARIOS: tuple[Scenario, ...] = (
    Scenario(
        "hospital",
        _COMMON + ("doktor", "hemşire", "hastane", "ağrı", "baş", "karın", "ateş",
                   "kan", "randevu", "acil"),
    ),
    Scenario(
        "pharmacy",
        _COMMON + ("eczane", "ilaç", "reçete", "alerji", "ağrı", "baş", "ateş",
                   "su", "gün", "sabah", "akşam"),
    ),
)


class DummyPredictor:
    """Sahte model: klipten türetilen deterministik logit üretir.

    Aynı klip her zaman aynı sonucu verir. Bazı klipler bir sınıfa güçlü,
    bazıları zayıf eğilim gösterir; böylece hem "recognized" hem "repeat"
    yolu canlıda görülebilir. Gerçek bir tahmin değildir.
    """

    def __init__(self, labels: Sequence[str] = PLACEHOLDER_LABELS) -> None:
        self.labels = tuple(labels)

    def predict_logits(self, landmarks: np.ndarray, mask: np.ndarray) -> np.ndarray:
        lm = np.asarray(landmarks, dtype=np.float32)
        mk = np.asarray(mask, dtype=bool)
        if lm.ndim != 3 or lm.shape[1:] != (55, 3) or mk.shape != lm.shape[:2]:
            raise ValueError("expected (T, 55, 3) landmarks and (T, 55) mask")
        digest = hashlib.sha256(np.round(lm, 3).tobytes() + mk.tobytes()).digest()
        rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
        logits = rng.normal(0.0, 1.0, size=len(self.labels))
        # Rastgele bir sınıfa 0-6 arası ek pay: güven yüksek de düşük de çıkabilir.
        logits[rng.integers(len(self.labels))] += rng.uniform(0.0, 6.0)
        return logits


# --- Eğitilmiş model ------------------------------------------------------


class ModelLoadError(RuntimeError):
    """ELCI_MODEL_PATH verilmiş ama model kullanılamıyor."""


def model_path_from_env() -> Path | None:
    value = os.environ.get(MODEL_PATH_ENV, "").strip()
    return Path(value).expanduser() if value else None


def load_trained_predictor(path: Path) -> SignPredictor:
    """trainer.save_checkpoint çıktısını yükler; her sorunda ModelLoadError.

    Hata yutulmaz ve sahte modele dönülmez: kullanıcı gerçek model sanıp
    anlamsız tahmin görmemelidir.
    """
    if not path.is_file():
        raise ModelLoadError(f"{MODEL_PATH_ENV}: model file not found: {path}")
    try:
        # torch isteğe bağlıdır (requirements-ml.txt); yalnızca model istenince yüklenir.
        from src.models.predictor import TorchSignPredictor
    except ImportError as exc:
        raise ModelLoadError(
            f"{MODEL_PATH_ENV} is set but PyTorch could not be imported ({exc}); "
            "run: pip install -r requirements-ml.txt"
        ) from exc
    try:
        return TorchSignPredictor.from_checkpoint(path)
    except Exception as exc:  # bozuk dosyada torch çok farklı hata türleri verir
        raise ModelLoadError(
            f"{MODEL_PATH_ENV}: could not load model from {path}: {type(exc).__name__}: {exc}"
        ) from exc


def default_recognizer(model_path: Path | None = None) -> Recognizer:
    """model_path verilirse eğitilmiş modeli, verilmezse sahte modeli kullanır."""
    if model_path is None:
        logger.warning("%s is not set: using the placeholder model", MODEL_PATH_ENV)
        return Recognizer(DummyPredictor(), PLACEHOLDER_SCENARIOS)
    predictor = load_trained_predictor(model_path)
    try:
        # Yer tutucu senaryo listeleri gerçek modelin sınıflarıyla uyuşmaz; listeler
        # dosyadan okunana kadar (config/scenarios.json) yalnızca "general" sunulur.
        recognizer = Recognizer(predictor, [])
    except ValueError as exc:
        raise ModelLoadError(f"{MODEL_PATH_ENV}: unusable model {model_path}: {exc}") from exc
    logger.warning("Loaded trained model from %s (%d labels)", model_path, len(recognizer.labels))
    return recognizer
