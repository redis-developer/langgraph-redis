"""Checks on what the published wheel installs (issue #268)."""

import sys
from pathlib import Path

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

PYPROJECT = Path(__file__).resolve().parent.parent / "pyproject.toml"


def test_console_scripts_only_point_into_packaged_modules() -> None:
    """Every console script must import a module that ships in the wheel.

    A script that points at a module left out of the wheel (like the
    repository's ``scripts.py``) installs an executable that fails with
    ``ModuleNotFoundError``, and a name like ``test`` or ``format`` shadows a
    system command for every project that depends on the package.
    """
    config = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))
    poetry = config["tool"]["poetry"]
    packaged = {package["include"] for package in poetry["packages"]}
    scripts = {
        **poetry.get("scripts", {}),
        **config.get("project", {}).get("scripts", {}),
    }

    broken = {
        name: target
        for name, target in scripts.items()
        if str(target).split(":")[0].split(".")[0] not in packaged
    }

    assert broken == {}
