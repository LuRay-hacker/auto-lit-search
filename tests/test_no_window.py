from __future__ import annotations

import ast
from pathlib import Path

import autolit


def test_every_external_program_runs_without_a_window():
    """排程在背景執行，沒有主控台。漏加 creationflags 時，畫面會閃出命令視窗。"""
    missing = []
    for path in Path(autolit.__file__).parent.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "subprocess"
                and node.func.attr in ("run", "Popen", "call", "check_call", "check_output")
                and "creationflags" not in {k.arg for k in node.keywords}
            ):
                missing.append(f"{path.name}:{node.lineno}")
    assert not missing
