"""Download the exact Panda model and meshes named by the upstream MJCF."""

import json
import os
import time
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from paths import ASSETS as DEST

REPO = "google-deepmind/mujoco_menagerie"
REVISION = "eea4c7431b63da8278b0ff31638e0b0e941cec0e"


def read(url):
    for attempt in range(4):
        try:
            request = urllib.request.Request(
                url, headers={"User-Agent": "cs6758-panda-simulation"}
            )
            with urllib.request.urlopen(request, timeout=45) as response:
                return response.read()
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    info = DEST / "source.json"
    revision = REVISION
    if info.exists() and json.loads(info.read_text())["revision"] != revision:
        raise ValueError(
            "Existing Panda assets have a different revision. Select a fresh TTG_PROJECT_DIR."
        )
    base = f"https://raw.githubusercontent.com/{REPO}/{revision}/franka_emika_panda/"
    info.write_text(json.dumps(dict(source=base, revision=revision), indent=2))

    def fetch(name):
        path = DEST / name
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(path.suffix + ".part")
            tmp.write_bytes(read(base + name))
            os.replace(tmp, path)
        return path

    xml = ET.parse(fetch("panda.xml"))
    files = ["LICENSE", "README.md"] + [
        "assets/" + m.attrib["file"] for m in xml.findall("./asset/mesh")
    ]
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(fetch, files))
    print(f"Ready: {len(files)} companion files, revision {revision}")


if __name__ == "__main__":
    main()
