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
import json
import logging
import os
import time
import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Protocol, Sequence, runtime_checkable

import numpy as np

from src.variants import display_label

GENERAL_SCENARIO = "general"
DEFAULT_THRESHOLD = 0.6
DEFAULT_TOP_K = 3
MODEL_PATH_ENV = "ELCI_MODEL_PATH"
SCENARIOS_PATH = Path(__file__).resolve().parents[2] / "config" / "scenarios.json"
SCENARIOS_PATH_ENV = "ELCI_SCENARIOS_PATH"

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
        # Aynı kelimenin varyant sınıfları kullanıcıya tek etikettir.
        members: dict[str, list[int]] = {}
        for i, label in enumerate(self.labels):
            members.setdefault(display_label(label), []).append(i)

        self.scenarios: dict[str, Scenario] = {
            GENERAL_SCENARIO: Scenario(GENERAL_SCENARIO, tuple(members), general_threshold)
        }
        self._groups: dict[str, list[tuple[str, list[int]]]] = {
            GENERAL_SCENARIO: list(members.items())
        }
        for sc in scenarios:
            if sc.name in self.scenarios:
                raise ValueError(f"duplicate scenario: {sc.name}")
            if not (np.isfinite(sc.threshold) and 0.0 < sc.threshold <= 1.0):
                raise ValueError(f"scenario '{sc.name}': threshold must be in (0, 1]")
            unknown = [l for l in sc.labels if l not in members]
            if unknown:
                # Senaryo listesi modelin sınıflarıyla uyuşmazsa sessizce geçilmez.
                raise ValueError(f"scenario '{sc.name}' has labels unknown to the model: {unknown}")
            if not sc.labels:
                raise ValueError(f"scenario '{sc.name}' is empty")
            self.scenarios[sc.name] = sc
            self._groups[sc.name] = sorted(
                ((l, members[l]) for l in set(sc.labels)), key=lambda g: g[1][0]
            )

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

        groups = self._groups[scenario]
        sub = logits[[i for _, ids in groups for i in ids]]
        # Sayısal kararlılık için en büyük logit çıkarılır.
        exp = np.exp(sub - sub.max())
        probs = exp / exp.sum()
        ends = np.cumsum([len(ids) for _, ids in groups])
        probs = np.add.reduceat(probs, np.r_[0, ends[:-1]])
        order = np.argsort(-probs, kind="stable")
        top = [(groups[i][0], float(probs[i])) for i in order[: self.top_k]]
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


# --- Senaryo dosyası -------------------------------------------------------


class ScenarioConfigError(ValueError):
    """config/scenarios.json okunamıyor veya biçimi hatalı."""


def scenarios_path_from_env() -> Path:
    """Repo dışındaki senaryo dosyası; değişken yoksa repodaki yer tutucu dosya.

    Gerçek sınıf listeleri public repoya konmaz, bu değişkenle verilir.
    """
    value = os.environ.get(SCENARIOS_PATH_ENV, "").strip()
    return Path(value).expanduser() if value else SCENARIOS_PATH


def load_scenarios(path: Path = SCENARIOS_PATH) -> tuple[Scenario, ...]:
    """Senaryoları dosyadan okur.

    Biçim: {"hospital": {"threshold": 0.6, "labels": ["doktor", ...]}, ...}
    Etiketler modelin eğitildiği Türkçe görünen adlardır. Yazım hatası sessizce
    geçmesin diye eksik ya da fazla anahtar da hatadır.
    """
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ScenarioConfigError(f"could not read scenarios from {path}: {exc}") from exc
    if not isinstance(data, dict) or not data:
        raise ScenarioConfigError(f"{path}: expected a non-empty object of scenarios")
    return tuple(_parse_scenario(name, entry, path) for name, entry in data.items())


def _parse_scenario(name: str, entry: object, path: Path) -> Scenario:
    where = f"{path}: scenario {name!r}"
    if not name.strip() or name == GENERAL_SCENARIO:
        raise ScenarioConfigError(f"{where}: name is empty or reserved")
    if not isinstance(entry, dict) or set(entry) != {"threshold", "labels"}:
        raise ScenarioConfigError(f"{where}: expected exactly the keys 'threshold' and 'labels'")
    threshold, labels = entry["threshold"], entry["labels"]
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not 0.0 < threshold <= 1.0
    ):
        raise ScenarioConfigError(f"{where}: threshold must be a number in (0, 1]")
    if (
        not isinstance(labels, list)
        or not labels
        or not all(isinstance(l, str) and l.strip() for l in labels)
    ):
        raise ScenarioConfigError(f"{where}: labels must be a non-empty list of strings")
    if len(set(labels)) != len(labels):
        raise ScenarioConfigError(f"{where}: labels must be unique")
    return Scenario(name, tuple(labels), float(threshold))


def _label_key(label: str) -> str:
    """Büyük/küçük harf ayrımını Türkçe kurala göre (I→ı, İ→i) yok sayan anahtar."""
    text = unicodedata.normalize("NFC", label.strip())
    return text.replace("I", "ı").replace("İ", "i").casefold()


def scenarios_for_model(
    scenarios: Sequence[Scenario], model_labels: Sequence[str]
) -> list[Scenario]:
    """Modelin bilmediği etiketleri uyarı yazarak atar, boş kalan senaryoyu çıkarır.

    Küçük deneme modelleri listedeki tüm sınıfları içermez. Recognizer'ın kendi
    kontrolü katı kalır; ona yalnızca modelin tanıdığı etiketler gider.

    Listedeki "hastane", modelin "Hastane" etiketiyle eşleşir; sonuçta her zaman
    modelin yazımı kullanılır. Birebir aynı etiket varsa o tercih edilir.
    """
    model_labels = list(dict.fromkeys(display_label(l) for l in model_labels))
    known = set(model_labels)
    by_key: dict[str, str] = {}
    for label in model_labels:
        by_key.setdefault(_label_key(label), label)
    kept: list[Scenario] = []
    for sc in scenarios:
        matches = [(l, l if l in known else by_key.get(_label_key(l))) for l in sc.labels]
        labels = tuple(dict.fromkeys(m for _, m in matches if m is not None))
        missing = [l for l, m in matches if m is None]
        if missing:
            logger.warning(
                "Scenario '%s': skipping %d of %d labels unknown to the model: %s",
                sc.name, len(missing), len(sc.labels), ", ".join(missing),
            )
        if labels:
            kept.append(replace(sc, labels=labels))
        else:
            logger.warning("Scenario '%s' removed: the model knows none of its labels", sc.name)
    return kept


# --- Geçici model ----------------------------------------------------------


class DummyPredictor:
    """Sahte model: klipten türetilen deterministik logit üretir.

    Aynı klip her zaman aynı sonucu verir. Bazı klipler bir sınıfa güçlü,
    bazıları zayıf eğilim gösterir; böylece hem "recognized" hem "repeat"
    yolu canlıda görülebilir. Gerçek bir tahmin değildir.
    """

    def __init__(self, labels: Sequence[str]) -> None:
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


def default_recognizer(
    model_path: Path | None = None, scenarios_path: Path = SCENARIOS_PATH
) -> Recognizer:
    """model_path verilirse eğitilmiş modeli, verilmezse sahte modeli kullanır."""
    scenarios = load_scenarios(scenarios_path)
    logger.warning("Scenario lists read from %s", scenarios_path)
    if model_path is None:
        logger.warning("%s is not set: using the placeholder model", MODEL_PATH_ENV)
        # Sahte modelin sınıfları dosyadaki etiketlerin birleşimidir (sıra korunur).
        labels = dict.fromkeys(l for sc in scenarios for l in sc.labels)
        return Recognizer(DummyPredictor(tuple(labels)), scenarios)
    predictor = load_trained_predictor(model_path)
    try:
        recognizer = Recognizer(predictor, scenarios_for_model(scenarios, predictor.labels))
    except ValueError as exc:
        raise ModelLoadError(f"{MODEL_PATH_ENV}: unusable model {model_path}: {exc}") from exc
    logger.warning("Loaded trained model from %s (%d labels)", model_path, len(recognizer.labels))
    return recognizer
