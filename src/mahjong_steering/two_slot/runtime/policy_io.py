"""The observation and action interface shared by the released task and the tile tasks."""

import math
from time import monotonic

import numpy as np
from openpi_client import image_tools, msgpack_numpy


REVISION = "215abfb217dbac7d5f1273282331b9b1866c0479"
CHECKPOINT = "gs://openpi-assets/checkpoints/pi05_libero"
RAW_KEYS = ("agentview_image", "robot0_eye_in_hand_image")
MODEL_KEYS = ("observation/image", "observation/wrist_image")
SETTLE_ACTION = np.array([0, 0, 0, 0, 0, 0, -1], dtype=np.float64)


def axis_angle(quat):
    quat = np.asarray(quat).copy()
    quat[3] = np.clip(quat[3], -1.0, 1.0)
    denominator = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(float(denominator), 0.0):
        return np.zeros(3)
    return quat[:3] * 2.0 * math.acos(quat[3]) / denominator


def prepare_observation(obs, instruction):
    data = {}
    for raw_key, model_key in zip(RAW_KEYS, MODEL_KEYS):
        image = np.asarray(obs[raw_key])
        if image.shape != (256, 256, 3) or image.dtype != np.uint8:
            raise ValueError("Expected native 256×256 RGB in " + raw_key)
        rotated = np.ascontiguousarray(image[::-1, ::-1])
        data[model_key] = image_tools.convert_to_uint8(image_tools.resize_with_pad(rotated, 224, 224))
    data["observation/state"] = np.concatenate((
        obs["robot0_eef_pos"], axis_angle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"],
    ))
    if data["observation/state"].shape != (8,) or not np.isfinite(data["observation/state"]).all():
        raise ValueError("Expected eight finite native proprioceptive values")
    data["prompt"] = str(instruction)
    return data


def sample_seed(layout_seed, decision, candidate=0):
    # Matching isolated/gap experiments use the same random draws until their observations diverge.
    combined = np.random.SeedSequence([20261127, layout_seed, decision, candidate])
    return int(combined.generate_state(1, dtype=np.uint64)[0]) % (2**63)


class ActorClient:
    """A bounded connection to the authenticated SSH-forwarded loopback server."""
    def __init__(self, url, adapter=False):
        from websockets.sync.client import connect

        self.ws = connect(url, compression=None, max_size=4_000_000, open_timeout=15, close_timeout=3)
        try:
            self.metadata = msgpack_numpy.unpackb(self.ws.recv(timeout=20))
            fields = {
                "model": "pi05_libero", "checkpoint": CHECKPOINT, "openpi_revision": REVISION,
                "backend": "gpu", "horizon": 10, "noise_dim": 32, "output_dim": 7,
            }
            if adapter:
                fields.update(model="pi05_mahjong_lora", training_steps=3000)
                del fields["checkpoint"]
            if any(self.metadata.get(k) != value for k, value in fields.items()):
                raise ValueError("Unexpected model server metadata: " + repr(self.metadata))
        except Exception:
            self.ws.close()
            raise

    def infer(self, observation, seed):
        request = dict(observation, flow_seed=seed)
        start = monotonic()
        self.ws.send(msgpack_numpy.packb(request))
        response = self.ws.recv(timeout=600)
        if isinstance(response, str):
            raise RuntimeError(response)
        result = msgpack_numpy.unpackb(response)
        elapsed = monotonic() - start
        actions, noise = np.asarray(result["actions"]), np.asarray(result["flow_noise"])
        if result["flow_seed"] != seed or actions.shape != (10, 7) or noise.shape != (10, 32):
            raise ValueError("Actor returned a different seed, horizon or action dimension")
        if not np.isfinite(actions).all() or not np.isfinite(noise).all():
            raise ValueError("Non-finite actor output")
        return actions, noise, elapsed

    def close(self):
        self.ws.close()
