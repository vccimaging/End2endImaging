"""
Tests for module boundaries inside src/ - which subpackages may import which.
"""

import ast
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"

# Top-level modules of src/ that each module may import.
ALLOWED = {
    "deeplens": set(),
    "sensor": set(),
    "isp": {"sensor"},  # The color filter array layout and the AWB controller.
    "vision": set(),
    "trainer": set(),
    "utils": set(),
    "camera": {"deeplens", "sensor", "isp"},
}


def _owner(path):
    """Top-level module of src/ that a file belongs to, e.g. "sensor"."""
    return path.relative_to(SRC).with_suffix("").parts[0]


def _imports(path):
    """Yield (lineno, level, dotted target parts) for every import in a file.

    Relative imports are resolved to absolute parts starting with "src".
    """
    parts = path.relative_to(SRC.parent).with_suffix("").parts
    package = parts[:-1]
    for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield node.lineno, 0, alias.name.split(".")
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0:
                yield node.lineno, 0, node.module.split(".")
                continue
            base = list(package[: len(package) - node.level + 1])
            if node.module:
                yield node.lineno, node.level, base + node.module.split(".")
            else:
                for alias in node.names:
                    yield node.lineno, node.level, base + [alias.name]


def _files():
    """All Python files under src/ except the package entry point, which re-exports."""
    return [p for p in sorted(SRC.rglob("*.py")) if p != SRC / "__init__.py"]


def test_every_module_has_a_rule():
    """New top-level modules of src/ must be added to ALLOWED."""
    assert {_owner(p) for p in _files()} == set(ALLOWED)


def test_no_absolute_self_imports():
    """Imports inside src/ are relative, so the package name appears only in scripts and tests."""
    bad = [
        f"{p.relative_to(SRC.parent)}:{lineno}"
        for p in _files()
        for lineno, level, target in _imports(p)
        if level == 0 and target[0] == "src"
    ]
    assert not bad, f"Use relative imports inside src/: {bad}"


@pytest.mark.parametrize("owner", sorted(ALLOWED))
def test_allowed_imports(owner):
    """Each module imports only the modules its rule allows."""
    bad = []
    for p in _files():
        if _owner(p) != owner:
            continue
        for lineno, _, target in _imports(p):
            if target[0] != "src" or len(target) < 2:
                continue
            dep = target[1]
            if dep != owner and dep not in ALLOWED[owner]:
                bad.append(f"{p.relative_to(SRC.parent)}:{lineno} imports src.{'.'.join(target[1:])}")
    assert not bad, f"{owner} may only import {sorted(ALLOWED[owner]) or 'nothing else in src'}: {bad}"
