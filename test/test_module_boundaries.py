"""
Tests for module boundaries inside src/ - which subpackages may import which,
what importing each one loads, and which sensor members camera.py uses.
"""

import ast
import subprocess
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"

# Sensor members camera.py may use: the interface in the Sensor docstring.
# Everything else on a sensor is internal and can change without touching Camera.
SENSOR_INTERFACE = {"capture", "capture_normalized", "exposure_gain", "raw_format", "res", "size", "to"}

# Top-level modules of src/ that each module may import.
ALLOWED = {
    "deeplens": set(),
    "sensor": set(),
    "isp": {"sensor"},  # The color filter array layout.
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


@pytest.mark.parametrize("owner", sorted(ALLOWED))
def test_import_loads_only_allowed(owner):
    """Importing a module loads only it and the modules it may import.

    Catches imports the static check cannot see, such as eager imports in
    src/__init__.py. Runs in a fresh interpreter, since this test session has
    already imported most of src.
    """
    code = (
        "import importlib, sys\n"
        f"importlib.import_module('src.{owner}')\n"
        "print('LOADED', *sorted({n.split('.')[1] for n in sys.modules if n.startswith('src.')}))\n"
    )
    result = subprocess.run([sys.executable, "-c", code], cwd=SRC.parent, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    loaded = set(result.stdout.strip().splitlines()[-1].split()[1:])
    extra = loaded - {owner} - ALLOWED[owner]
    assert not extra, f"import src.{owner} also loads {sorted(extra)}"


def _sensor_members(path):
    """Yield (lineno, name) for each attribute read from ``self.sensor`` or ``sensor``."""
    for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
        if not isinstance(node, ast.Attribute):
            continue
        value = node.value
        is_local = isinstance(value, ast.Name) and value.id == "sensor"
        is_member = (
            isinstance(value, ast.Attribute)
            and value.attr == "sensor"
            and isinstance(value.value, ast.Name)
            and value.value.id == "self"
        )
        if is_local or is_member:
            yield node.lineno, node.attr


def test_camera_uses_only_sensor_interface():
    """camera.py uses only the sensor interface, so sensor internals can change freely."""
    bad = [
        f"src/camera.py:{lineno} uses sensor.{name}"
        for lineno, name in _sensor_members(SRC / "camera.py")
        if name not in SENSOR_INTERFACE
    ]
    assert not bad, f"camera.py may only use {sorted(SENSOR_INTERFACE)} on the sensor: {bad}"
