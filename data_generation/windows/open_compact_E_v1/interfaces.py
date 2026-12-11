"""Camera, sealed point and crop conventions used across the native LIBERO collections."""
import json
import time

import numpy as np
from PIL import Image

from shared_pick import PointUnavailable, current_session_point, display_rgb

PICK = (
    "Find the single loose incoming upright mahjong tile, separated from the pair standing "
    "beside the blue destination. Click the center of its small horizontal TOP face. "
    "Use pixel centers on this full 768 x 768 view, origin top left, x right and y down. "
    'Return only {"visible":true,"u":NUMBER,"v":NUMBER} or {"visible":false} if uncertain.'
    " The incoming tile is in the foreground pickup area."
)


def movie_frame(obs):
    return np.concatenate(
        [obs[name][::-1, ::-1] for name in ("agentview_image", "robot0_eye_in_hand_image")], axis=1
    )


def obtain(obs, output, family, destination):
    """Recover the visual answer only after matching the exact render and question."""
    receipt = output / "sealed_points" / family / "request.json"
    if not receipt.exists():
        return current_session_point(obs, output / "inbox", destination, question=PICK)
    token = json.loads(receipt.read_text())["id"]
    request = output / "inbox" / token
    native = Image.fromarray(display_rgb(obs))
    display = native.resize((768, 768), Image.NEAREST)
    with Image.open(request / "image.png") as original:
        np.testing.assert_array_equal(display, original)
    assert (request / "question.txt").read_text() == PICK
    native.save(destination / "point_native_display.png")
    Image.fromarray(obs["agentview_image"]).save(destination / "point_native_raw.png")
    display.save(destination / "point_input.png")
    info = dict(id=token, prompt=PICK, provider="current Codex multimodal session",
                replayed_native_pixels_exact=True)
    (destination / "point_request.json").write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n")
    response = request / "response.json"
    deadline = time.monotonic() + 1500
    while not response.is_file() and time.monotonic() < deadline:
        time.sleep(.5)
    if not response.is_file():
        raise PointUnavailable("observer_timeout")
    raw = response.read_text()
    (destination / "point_response_raw.json").write_text(raw)
    return json.loads(raw)


def uv(world, pos, rot, fov):
    camera = rot.T @ (world - pos)
    focal = 128 / np.tan(np.deg2rad(fov) / 2)
    if camera[2] >= -.001:
        return np.array([-10000., -10000.]), np.inf
    return 127.5 - focal * camera[:2] / (-camera[2]), focal / (-camera[2])


def crop(rgb, center, span):
    x, y = np.round(center).astype(int)
    half = int(span // 2)
    if x + half < 0 or x - half >= 256 or y + half < 0 or y - half >= 256:
        return np.zeros((3, 64, 64), np.uint8)
    tile = Image.fromarray(rgb).crop((x-half, y-half, x+half, y+half))
    return np.array(tile.resize((64, 64), Image.BILINEAR)).transpose(2, 0, 1)
