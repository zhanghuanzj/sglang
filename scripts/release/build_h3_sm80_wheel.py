# SPDX-License-Identifier: Apache-2.0
"""Build a separately named H3 wheel from HEAD without editing the checkout."""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version", help="PEP 440 version, e.g. 0.5.23+vg.a100.20261217")
    parser.add_argument("--outdir", type=Path, default=Path("dist"))
    parser.add_argument("--no-isolation", action="store_true")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[2]
    with tempfile.TemporaryDirectory(prefix="sglang-h3-") as tmp:
        # Retain the Git file list used by setuptools-scm for CUDA sources.
        subprocess.run(
            ["git", "clone", "-q", "--local", "--no-checkout", str(root), tmp],
            check=True,
        )
        subprocess.run(
            ["git", "checkout", "-q", "HEAD", "--", "python", "README.md", "LICENSE"],
            cwd=tmp,
            check=True,
        )
        src = Path(tmp) / "python"
        for name in ("README.md", "LICENSE"):
            shutil.copyfile(src.parent / name, src / name)
        project = src / "pyproject.toml"
        text = project.read_text(encoding="utf-8")
        if text.count('name = "sglang"') != 1:
            raise ValueError("Unexpected SGLang project metadata")
        # Rename self-referential extras while keeping the module and CLI names.
        text = text.replace('name = "sglang"', 'name = "sglang-vg-a100"')
        text = text.replace('"sglang[', '"sglang-vg-a100[')
        project.write_text(text, encoding="utf-8")

        env = dict(
            os.environ,
            SETUPTOOLS_SCM_PRETEND_VERSION_FOR_SGLANG_VG_A100=args.version,
            SGLANG_BUILD_RUST_EXTS="none",
        )
        cmd = [sys.executable, "-m", "build", "--wheel", "--outdir", str(args.outdir)]
        if args.no_isolation:
            cmd.append("--no-isolation")
        subprocess.run([*cmd, str(src)], env=env, check=True)


if __name__ == "__main__":
    main()
