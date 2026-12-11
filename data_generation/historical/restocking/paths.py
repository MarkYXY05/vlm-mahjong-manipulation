"""Locate assets and generated data independently of the code checkout."""

import os
from pathlib import Path


def data_directory():
    configured = os.environ.get("TTG_PROJECT_DIR")
    if configured:
        return Path(configured).expanduser().resolve()
    for parent in Path(__file__).resolve().parents:
        for candidate in (parent, parent / "Project"):
            if (candidate / "TTG_progress.md").is_file():
                return candidate
    return Path.cwd() / "ttg_data"


DATA = data_directory()
ASSETS = DATA / "assets" / "ttg_panda"
OUTPUT = DATA / "outputs" / "ttg_v1"
