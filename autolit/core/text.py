"""標題、作者、識別碼的正規化，以及引句核對。"""

from __future__ import annotations

import re
import unicodedata

_GREEK = {
    "α": "alpha", "β": "beta", "γ": "gamma", "δ": "delta", "ε": "epsilon", "ϵ": "epsilon",
    "ζ": "zeta", "η": "eta", "θ": "theta", "κ": "kappa", "λ": "lambda", "μ": "mu", "ν": "nu",
    "ξ": "xi", "π": "pi", "ρ": "rho", "σ": "sigma", "τ": "tau", "φ": "phi", "ϕ": "phi",
    "χ": "chi", "ψ": "psi", "ω": "omega",
}  # fmt: skip
_ARXIV = re.compile(r"(\d{4}\.\d{4,5}|[a-z-]+(?:\.[a-z]{2})?/\d{7})(?:v\d+)?", re.I)


def _fold(text: str) -> str:
    """去除重音與大小寫差異，並把希臘字母改寫成英文名稱。"""
    text = unicodedata.normalize("NFKD", text).casefold()
    text = "".join(c for c in text if not unicodedata.combining(c))
    return "".join(_GREEK.get(c, c) for c in text)


def title_key(title: str) -> str:
    text = re.sub(r"\\(?:text|math)[a-z]*\s*", "", title)
    text = re.sub(r"\\([a-zA-Z]+)", r"\1", text)
    return "".join(c for c in _fold(text) if c.isalnum())


def author_key(name: str) -> str:
    """取姓氏。支援「名 姓」與「姓, 名」兩種寫法。"""
    name = name.strip()
    if not name:
        return ""
    last = name.split(",")[0] if "," in name else re.sub(r"\s+\d{4}$", "", name).split()[-1]
    return "".join(c for c in _fold(last) if c.isalnum())


def normalize_doi(value: str | None) -> str | None:
    if not value:
        return None
    doi = re.sub(r"^(https?://(dx\.)?doi\.org/|doi:)", "", value.strip(), flags=re.I).lower()
    return doi or None


def normalize_arxiv_id(value: str | None) -> str | None:
    """接受編號、網址或 arXiv DOI，回傳不含版本號的編號。"""
    if not value:
        return None
    match = _ARXIV.search(value)
    return match.group(1).lower() if match else None


def _quote_form(text: str) -> str:
    # 先接回 PDF 換行造成的斷字，再忽略標點與空白差異。
    text = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", text)
    return " ".join(re.findall(r"\w+", _fold(text)))


def quote_in_text(quote: str, source: str, *, min_words: int = 4) -> bool:
    """引句是否真的出現在原文中。過短的引句不算依據。"""
    needle = _quote_form(quote)
    if len(needle.split()) < min_words:
        return False
    return f" {needle} " in f" {_quote_form(source)} "
