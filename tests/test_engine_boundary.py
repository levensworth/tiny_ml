from __future__ import annotations

import ast
from pathlib import Path


ENGINE_ROOT = Path(__file__).resolve().parents[1] / "src" / "tiny_ml" / "engine"
SIM_ROOT = Path(__file__).resolve().parents[1] / "src" / "tiny_ml" / "sim"


def _imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text())
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            names.add(node.module.split(".")[0])
            names.add(node.module)
    return names


def test_engine_modules_do_not_import_gymnasium_or_sim_tasks() -> None:
    for path in ENGINE_ROOT.glob("*.py"):
        imported = _imported_modules(path)
        assert "gymnasium" not in imported
        assert "tiny_ml.sim" not in imported
        assert not any(name.startswith("tiny_ml.sim") for name in imported)


def test_sim_modules_do_not_import_engine_models() -> None:
    for path in SIM_ROOT.rglob("*.py"):
        imported = _imported_modules(path)
        assert "tiny_ml.engine" not in imported
        assert not any(name.startswith("tiny_ml.engine") for name in imported)
