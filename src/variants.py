"""Ayrı tutulan işaret varyantlarının sınıf adı.

Aynı Türkçe kelimenin gerçekten farklı iki işareti modelde iki sınıftır:
``<kelime>_<gruptaki ilk ClassID>``. Kullanıcıya yalnızca kelime gösterilir.
"""

import re

_SUFFIX_RE = re.compile(r"_\d{4}$")


def variant_label(word: str, class_id: str) -> str:
    return f"{word}_{class_id}"


def display_label(label: str) -> str:
    """Varyant ekini atar; ek yoksa etiket aynen döner."""
    return _SUFFIX_RE.sub("", label)
