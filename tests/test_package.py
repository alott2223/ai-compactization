import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(code, **env):
    environment = {k: v for k, v in os.environ.items() if k != "USE_HUB_KERNELS"} | env
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.strip()


def test_hub_kernels_are_off_unless_asked_for():
    # transformers would download and run GPU code while loading, which also crashes on Windows.
    code = "import os, compactize; print(os.environ['USE_HUB_KERNELS'])"

    assert run(code) == "NO"
    assert run(code, USE_HUB_KERNELS="YES") == "YES"


def test_packaging_and_module_agree_on_the_version():
    # pyproject cannot read it from the package: setuptools finds compactize.py first.
    import compactize

    declared = (ROOT / "pyproject.toml").read_text(encoding="utf-8")

    assert f'\nversion = "{compactize.__version__}"\n' in declared
