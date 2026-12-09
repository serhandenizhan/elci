"""İşaretçi bağımsız (signer-independent) train/val/test bölme.

Bölme örnek düzeyinde değil işaretçi düzeyinde yapılır: bir işaretçinin
bütün örnekleri tek bir sete gider. Böylece test doğruluğu işaretçi
örtüşmesiyle şişmez.

Not: AUTSL'in resmi train/val/test bölmesi zaten işaretçi bağımsızdır.
Karşılaştırılabilirlik için resmi bölme varsa o kullanılmalı; bu modül
resmi bölmesi olmayan veya birleştirilen veri setleri içindir.
"""

from __future__ import annotations

import math
import random
from typing import Hashable, Mapping, Sequence

import numpy as np

SPLIT_NAMES: tuple[str, str, str] = ("train", "val", "test")
DEFAULT_RATIOS: tuple[float, float, float] = (0.7, 0.15, 0.15)
DEFAULT_SEED = 42


def _check_ratios(ratios: Sequence[float]) -> tuple[float, float, float]:
    if len(ratios) != 3:
        raise ValueError("ratios must have three values (train, val, test)")
    r = tuple(float(x) for x in ratios)
    if not all(math.isfinite(x) for x in r):
        raise ValueError("ratios must be finite")
    if any(x < 0 for x in r) or r[0] <= 0:
        raise ValueError("ratios must be non-negative and train ratio must be positive")
    if abs(sum(r) - 1.0) > 1e-9:
        raise ValueError("ratios must sum to 1.0")
    return r  # type: ignore[return-value]


def split_signers(
    signer_ids: Sequence[Hashable],
    ratios: Sequence[float] = DEFAULT_RATIOS,
    seed: int = DEFAULT_SEED,
) -> dict[str, tuple[Hashable, ...]]:
    """Benzersiz işaretçileri sabit seed ile train/val/test setlerine dağıtır.

    Aynı girdi ve seed her zaman aynı sonucu verir (girdi sırasından
    bağımsız). Oranı sıfırdan büyük her set en az bir işaretçi alır.
    """
    r = _check_ratios(ratios)
    # Girdi sırasından bağımsızlık için önce deterministik sıralama.
    unique = sorted(set(signer_ids), key=lambda s: (type(s).__name__, str(s)))
    n = len(unique)

    n_val = int(round(n * r[1]))
    n_test = int(round(n * r[2]))
    if r[1] > 0:
        n_val = max(n_val, 1)
    if r[2] > 0:
        n_test = max(n_test, 1)
    n_train = n - n_val - n_test
    if n_train < 1:
        raise ValueError(f"not enough signers ({n}) for ratios {r}")

    rng = random.Random(seed)
    shuffled = list(unique)
    rng.shuffle(shuffled)

    train = tuple(shuffled[:n_train])
    val = tuple(shuffled[n_train : n_train + n_val])
    test = tuple(shuffled[n_train + n_val :])
    return {"train": train, "val": val, "test": test}


def split_samples_by_signer(
    sample_signer_ids: Sequence[Hashable],
    ratios: Sequence[float] = DEFAULT_RATIOS,
    seed: int = DEFAULT_SEED,
) -> dict[str, np.ndarray]:
    """Her örneğin işaretçisine göre örnek indekslerini setlere böler.

    sample_signer_ids[i], i. örneğin işaretçisidir. Dönüş: set adı ->
    artan sıralı örnek indeksleri (int64).
    """
    signer_splits = split_signers(sample_signer_ids, ratios=ratios, seed=seed)
    signer_to_split = {s: name for name, signers in signer_splits.items() for s in signers}
    buckets: dict[str, list[int]] = {name: [] for name in SPLIT_NAMES}
    for i, signer in enumerate(sample_signer_ids):
        buckets[signer_to_split[signer]].append(i)
    return {name: np.asarray(idx, dtype=np.int64) for name, idx in buckets.items()}


def assert_signer_disjoint(
    splits: Mapping[str, Sequence[int]], sample_signer_ids: Sequence[Hashable]
) -> None:
    """Hiçbir işaretçinin birden fazla sette olmadığını doğrular."""
    seen: dict[Hashable, str] = {}
    for name, indices in splits.items():
        for i in indices:
            signer = sample_signer_ids[int(i)]
            if seen.setdefault(signer, name) != name:
                raise AssertionError(f"signer {signer!r} appears in both '{seen[signer]}' and '{name}'")
