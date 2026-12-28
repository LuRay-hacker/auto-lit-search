"""把論文標題裡簡單的 LaTeX 寫法轉成一般文字，只用於顯示，不改資料。"""

from __future__ import annotations

import re

_SYMBOLS = {
    "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "epsilon": "ε", "varepsilon": "ε",
    "zeta": "ζ", "eta": "η", "theta": "θ", "kappa": "κ", "lambda": "λ", "mu": "μ", "nu": "ν",
    "xi": "ξ", "pi": "π", "rho": "ρ", "sigma": "σ", "tau": "τ", "phi": "φ", "varphi": "φ",
    "chi": "χ", "psi": "ψ", "omega": "ω", "Gamma": "Γ", "Delta": "Δ", "Theta": "Θ",
    "Lambda": "Λ", "Pi": "Π", "Sigma": "Σ", "Phi": "Φ", "Psi": "Ψ", "Omega": "Ω",
    "infty": "∞", "times": "×", "cdot": "·", "pm": "±", "sim": "∼", "approx": "≈",
    "leq": "≤", "le": "≤", "geq": "≥", "ge": "≥", "neq": "≠", "to": "→", "rightarrow": "→",
    "leftrightarrow": "↔", "star": "⋆", "ast": "*", "ell": "ℓ", "circ": "∘",
}  # fmt: skip
_BLACKBOARD = {"C": "ℂ", "E": "𝔼", "N": "ℕ", "P": "ℙ", "Q": "ℚ", "R": "ℝ", "Z": "ℤ"}
_UP = dict(zip("0123456789+-=()abcdefghijklmnoprstuvwxyz",
               "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ᵃᵇᶜᵈᵉᶠᵍʰⁱʲᵏˡᵐⁿᵒᵖʳˢᵗᵘᵛʷˣʸᶻ", strict=True))  # fmt: skip
_UP |= {"*": "*", "⋆": "⋆"}
_DOWN = dict(zip("0123456789+-=()aehijklmnoprstuvx",
                 "₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎ₐₑₕᵢⱼₖₗₘₙₒₚᵣₛₜᵤᵥₓ", strict=True))  # fmt: skip

_STYLE = re.compile(
    r"\\(?:text(?:bf|it|tt|sc|rm|sf)?|emph|underline|math(?:bf|it|rm|sf|tt|cal))\{([^{}\\$]*)\}"
)
# 開頭與結尾不能是空白，後面不能接數字，才不會把「$5 到 $10」當成數學式。
_MATH = re.compile(r"(?<!\\)\$(?!\s)([^$]+?)(?<!\s)\$(?!\d)")


def _raise(text: str, sign: str, table: dict[str, str]) -> str:
    def change(match: re.Match[str]) -> str:
        inner = match[1] if match[1] is not None else match[2]
        if not inner or any(char not in table for char in inner):
            return match[0]
        return "".join(table[char] for char in inner)

    return re.sub(rf"{re.escape(sign)}(?:\{{([^{{}}]*)\}}|([^\s{{}}\\]))", change, text)


def _math(match: re.Match[str]) -> str:
    text = _STYLE.sub(r"\1", match[1])
    text = re.sub(r"\\mathbb\{(\w)\}", lambda m: _BLACKBOARD.get(m[1], m[0]), text)
    text = re.sub(r"\\([A-Za-z]+)\s*", lambda m: _SYMBOLS.get(m[1], m[0]), text)
    text = _raise(_raise(text, "^", _UP), "_", _DOWN)
    # 只要有一部分轉不了，整段保留原樣，避免顯示成錯的式子。
    return match[0] if re.search(r"[\\{}^_]", text) else text


def plain_title(text: str) -> str:
    if not re.search(r"[$\\^]|``", text):
        return text
    text = _STYLE.sub(r"\1", _MATH.sub(_math, text))
    text = re.sub(r"``(.+?)''", r"“\1”", text)
    # 有些來源去掉了 $，只剩「D^2」。
    return "".join(
        part if part.startswith("$") else _raise(part, "^", _UP)
        for part in re.split(r"(\$[^$]+\$)", text)
    )
