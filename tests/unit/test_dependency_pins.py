"""Pins on setuptools and pillow must admit their patched releases.

The app images are scanned with pip-audit before they are pushed. A pin that excludes
the first patched release of a dependency makes every image built on the SDK fail that
scan, with no way out but a new SDK release.
"""

import ast
import re
from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.version import InvalidVersion, Version

ROOT = Path(__file__).resolve().parents[2]

SUPPORTED_PYTHONS = ["3.10", "3.11", "3.12", "3.13", "3.14"]

# GHSA-xmj3-9gf7-h52w: setuptools >= 38.2.2, < 84.1.0
SETUPTOOLS_FIRST_PATCHED = "84.1.0"
HARDENED_DOCKERFILE = ROOT / "base_images" / "py_sdk_hardened" / "Dockerfile"


def _install_requires():
    tree = ast.parse((ROOT / "setup.py").read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "INSTALL_REQUIRES" for t in node.targets
        ):
            return [Requirement(s) for s in ast.literal_eval(node.value)]
    raise AssertionError("INSTALL_REQUIRES not found in setup.py")


def _build_requires():
    text = (ROOT / "pyproject.toml").read_text()
    block = re.search(r"requires\s*=\s*\[(.*?)\]", text, re.S).group(1)
    return [Requirement(s) for s in re.findall(r'"([^"]+)"', block)]


def _specifier(requirements, name, python):
    env = {"python_version": python, "python_full_version": python + ".0"}
    found = [
        r.specifier
        for r in requirements
        if r.name.lower() == name and (r.marker is None or r.marker.evaluate(env))
    ]
    assert len(found) == 1, f"{name} on python {python}: {len(found)} matching pins"
    return found[0]


def _allows(specifier, version):
    return specifier.contains(Version(version), prereleases=False)


@pytest.mark.parametrize("python", SUPPORTED_PYTHONS)
@pytest.mark.parametrize("source", ["setup.py", "pyproject.toml"])
def test_setuptools_pin_admits_patched_and_rejects_vulnerable(source, python):
    requirements = _install_requires() if source == "setup.py" else _build_requires()
    spec = _specifier(requirements, "setuptools", python)
    for vulnerable in ["83.0.0", "84.0.0"]:
        assert not _allows(spec, vulnerable), f"{source} allows setuptools {vulnerable}"
    for patched in [SETUPTOOLS_FIRST_PATCHED, "84.2.1"]:
        assert _allows(spec, patched), f"{source} rejects setuptools {patched}"


@pytest.mark.parametrize("python", SUPPORTED_PYTHONS)
def test_runtime_setuptools_pin_has_no_upper_bound(python):
    # The SDK does not use setuptools at runtime. An upper bound here would block the
    # next setuptools security fix that ships in a new major until another SDK release.
    spec = _specifier(_install_requires(), "setuptools", python)
    for future in ["85.0.0", "90.0.0"]:
        assert _allows(spec, future), f"setup.py rejects setuptools {future}"


@pytest.mark.parametrize("python", SUPPORTED_PYTHONS)
def test_build_setuptools_range_is_within_runtime_range(python):
    runtime = _specifier(_install_requires(), "setuptools", python)
    build = _specifier(_build_requires(), "setuptools", python)
    for version in [SETUPTOOLS_FIRST_PATCHED, "84.2.1"]:
        assert _allows(build, version) and _allows(runtime, version)


@pytest.mark.parametrize("python", ["3.11", "3.12", "3.13", "3.14"])
def test_pillow_pin_admits_future_13_x_fixes(python):
    spec = _specifier(_install_requires(), "pillow", python)
    assert _allows(spec, "13.0.0")
    # A security fix in pillow ships as a new 13.x release; the SDK must not block it.
    for fixed in ["13.0.1", "13.1.0"]:
        assert _allows(spec, fixed), f"pillow {fixed} is rejected on python {python}"
    assert not _allows(spec, "12.3.0")
    assert not _allows(spec, "14.0.0")


def test_pillow_pin_on_python_3_10_stays_below_13():
    # pillow 13 declares Requires-Python >=3.11: admitting it on 3.10 makes
    # "pip install supervisely" fail there with ResolutionImpossible.
    spec = _specifier(_install_requires(), "pillow", "3.10")
    assert not _allows(spec, "13.0.0"), "python 3.10 admits pillow 13.0.0"
    assert _allows(spec, "12.3.0"), "python 3.10 rejects pillow 12.3.0"


def _hardened_image_pin_errors(dockerfile):
    """What the hardened image's pip installs put outside setup.py's pins.

    Every pip install that names setuptools or pillow must pin it with ==, to a
    version setup.py admits: the last one runs with --no-deps, so nothing else
    keeps it inside the pin. Comments and echo text are not installs and are skipped.
    """
    pythons = set(re.findall(r"^FROM python:(\d+\.\d+)", dockerfile, re.M | re.I))
    assert len(pythons) == 1, f"hardened image python versions: {pythons}"
    python = pythons.pop()
    requirements = _install_requires()
    commands = re.findall(r"\bpip3?\s+install\b([^;&|\n]*)", dockerfile.replace("\\\n", " "))
    errors = []
    for name in ["setuptools", "pillow"]:
        spec = _specifier(requirements, name, python)
        pinned = 0
        for command in commands:
            for arg in command.split():
                arg = arg.strip("\"'")
                # pip names are case-insensitive; the version is taken whole so a
                # pre-release or post-release is read as written, not truncated.
                match = re.match(r"([A-Za-z0-9._-]+)(\[[^\]]*\])?(.*)", arg)
                if not match or match.group(1).lower() != name:
                    continue
                rest = match.group(3)
                if not rest.startswith("==") or rest.startswith("==="):
                    errors.append(f"hardened image installs {arg} without an == pin")
                    continue
                pinned += 1
                try:
                    version = Version(rest[2:])
                except InvalidVersion:
                    errors.append(f"hardened image {arg} is not a valid version")
                    continue
                if not spec.contains(version, prereleases=True):
                    errors.append(f"hardened image {arg} is outside {spec}")
        if not pinned:
            errors.append(f"hardened image pins no {name}== version")
    return errors


def test_hardened_image_versions_satisfy_sdk_pins():
    errors = _hardened_image_pin_errors(HARDENED_DOCKERFILE.read_text())
    assert not errors, errors


@pytest.mark.parametrize(
    "replace, expected",
    [
        (("pillow==13.0.0", "Pillow==12.3.0"), "Pillow==12.3.0 is outside"),
        (("setuptools==84.1.0", "setuptools==84.1.0rc1"), "setuptools==84.1.0rc1 is outside"),
        (("setuptools==84.1.0", "SETUPTOOLS==83.0.0"), "SETUPTOOLS==83.0.0 is outside"),
        (("pillow==13.0.0", "pillow==13.0.0.post1"), None),
        (("pillow==13.0.0", "pillow>=13.0.0"), "pillow>=13.0.0 without an == pin"),
        (("setuptools==84.1.0", "setuptools"), "pins no setuptools== version"),
        (("--no-deps pillow==13.0.0", "--no-deps pillow"), "pillow without an == pin"),
        (("--no-deps pillow==13.0.0", "--no-deps pillow[xmp]==12.3.0"), "pillow[xmp]==12.3.0 is outside"),
        (("FROM python", "# pillow==12.3.0 was used before\nFROM python"), None),
    ],
)
def test_hardened_image_check_catches_other_spellings(replace, expected):
    dockerfile = HARDENED_DOCKERFILE.read_text()
    old, new = replace
    assert old in dockerfile
    errors = _hardened_image_pin_errors(dockerfile.replace(old, new))
    if expected is None:
        assert not errors, errors
    else:
        assert any(expected in e for e in errors), errors
