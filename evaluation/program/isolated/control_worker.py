"""Run an operator's sensor-to-command program in a fresh, bounded interpreter."""

import json
import math
import os
from pathlib import Path
import select
import struct
import subprocess
import sys
import time

import numpy as np


class ProgramError(Exception):
    """The program, its inputs, or the returned command violated the public API."""


class InfrastructureError(Exception):
    """The interpreter or its required resource containment could not start."""


_HEADER = struct.Struct("!I")
_FRAME_SHAPE = (256, 256, 3)
_SOURCE_LIMIT = 96 * 1024
_STATE_LIMIT = 96 * 1024
_REPLY_LIMIT = 8192
_STARTUP_SECONDS = 20
_CALL_SECONDS = 5
_FIELDS = frozenset(("target", "delta", "rot", "grip", "intent", "done"))


def _command(value):
    if type(value) is not dict or not set(value) <= _FIELDS:
        raise ProgramError("act must return a dict using the documented command fields")
    if "target" in value and "delta" in value:
        raise ProgramError("choose one translation mode: target or delta")
    for key in ("target", "delta", "rot"):
        if key in value:
            vec = value[key]
            if (type(vec) is not list or len(vec) != 3
                    or not all(type(x) in (int, float) and math.isfinite(x) for x in vec)):
                raise ProgramError(key + " must contain three finite numbers")
    if "grip" in value:
        grip = value["grip"]
        if type(grip) not in (int, float) or not -1 <= grip <= 1:
            raise ProgramError("grip must be a number between -1 and 1")
    if "done" in value and type(value["done"]) is not bool:
        raise ProgramError("done must be a boolean")
    if "intent" in value and (type(value["intent"]) is not str or len(value["intent"]) > 512):
        raise ProgramError("intent must be a string of at most 512 characters")
    return value


def _numpy_json(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError("public state must contain JSON values")


def _sensor_payload(state, fixed, wrist):
    if type(state) is not dict:
        raise ProgramError("state must be a dict")
    try:
        raw = json.dumps(state, default=_numpy_json, allow_nan=False,
                         separators=(",", ":")).encode("utf-8")
    except (ValueError, TypeError, OverflowError, RecursionError) as exc:
        raise ProgramError("state must contain finite JSON data") from exc
    if len(raw) > _STATE_LIMIT:
        raise ProgramError("state is too large")
    for image in (fixed, wrist):
        if not isinstance(image, np.ndarray) or image.shape != _FRAME_SHAPE or image.dtype != np.uint8:
            raise ProgramError("each camera frame must be a uint8 array of shape (256, 256, 3)")
    return _HEADER.pack(len(raw)) + raw + fixed.tobytes(order="C") + wrist.tobytes(order="C")


class Program:
    """A context manager for one program version. A new instance has fresh globals."""

    def __init__(self, source_text):
        if not isinstance(source_text, str):
            raise ProgramError("program source must be text")
        try:
            self._source = source_text.encode("utf-8")
        except UnicodeError as exc:
            raise ProgramError("source must be valid UTF-8 text") from exc
        if not 0 < len(self._source) <= _SOURCE_LIMIT:
            raise ProgramError("program source must be between 1 and 98304 bytes")
        self._proc = None

    def __enter__(self):
        if self._proc is not None:
            raise InfrastructureError("this program interpreter is already running")
        if not sys.platform.startswith("linux"):
            raise InfrastructureError("the control worker requires the Linux runtime")
        try:
            bootstrap = Path(__file__).with_name("_control_child.py").read_text(encoding="utf-8")
            self._proc = subprocess.Popen(
                [sys.executable, "-I", "-S", "-B", "-u", "-c", bootstrap],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                cwd="/", env={}, close_fds=True, start_new_session=True, bufsize=0,
            )
            os.set_blocking(self._proc.stdin.fileno(), False)
            os.set_blocking(self._proc.stdout.fileno(), False)
            reply = self._receive(time.monotonic() + _STARTUP_SECONDS)
            if reply != {"ready": True}:
                raise InfrastructureError("worker setup failed: " + str(reply.get("error", "bad handshake")))
        except Exception as exc:
            self.close()
            if isinstance(exc, InfrastructureError):
                raise
            raise InfrastructureError("isolated interpreter startup failed: " + str(exc)) from exc
        try:
            result = self._request(_HEADER.pack(len(self._source)) + self._source)
            if result is not True:
                raise ProgramError("program initialization failed")
        except BaseException:
            self.close()
            raise
        return self

    @staticmethod
    def _wait(fd, writing, deadline):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("program exceeded the wall-clock limit")
        ready_r, ready_w, _ = select.select([] if writing else [fd], [fd] if writing else [], [], remaining)
        if not (ready_w if writing else ready_r):
            raise TimeoutError("program exceeded the wall-clock limit")

    def _read(self, count, deadline):
        fd = self._proc.stdout.fileno()
        chunks = bytearray()
        while len(chunks) < count:
            self._wait(fd, False, deadline)
            block = os.read(fd, count - len(chunks))
            if not block:
                raise EOFError("interpreter exited before producing a complete reply")
            chunks.extend(block)
        return chunks

    def _receive(self, deadline):
        size, = _HEADER.unpack(self._read(_HEADER.size, deadline))
        if not 0 < size <= _REPLY_LIMIT:
            raise ValueError("invalid interpreter reply length")
        result = json.loads(self._read(size, deadline))
        if type(result) is not dict:
            raise ValueError("invalid interpreter reply")
        return result

    def _request(self, packet):
        if self._proc is None:
            raise InfrastructureError("the program interpreter is closed")
        deadline = time.monotonic() + _CALL_SECONDS
        try:
            fd = self._proc.stdin.fileno()
            rest = memoryview(packet)
            while rest:
                self._wait(fd, True, deadline)
                count = os.write(fd, rest)
                rest = rest[count:]
            reply = self._receive(deadline)
        except (TimeoutError, EOFError, BrokenPipeError, ValueError, UnicodeError, RecursionError) as exc:
            self.close()
            raise ProgramError(str(exc)) from exc
        except OSError as exc:
            self.close()
            raise InfrastructureError("interpreter pipe failed: " + str(exc)) from exc
        if set(reply) == {"error"} and type(reply["error"]) is str:
            raise ProgramError(reply["error"][:1024])
        if set(reply) != {"result"}:
            self.close()
            raise ProgramError("invalid interpreter reply")
        return reply["result"]

    def act(self, state_dict, fixed_rgb, wrist_rgb):
        """Use only the public state and these two RGB observations."""
        raw = self._request(_sensor_payload(state_dict, fixed_rgb, wrist_rgb))
        try:
            return _command(raw)
        except (OverflowError, ValueError) as exc:
            raise ProgramError("command contains an invalid number") from exc

    def close(self):
        proc, self._proc = self._proc, None
        if proc is not None:
            try:
                if proc.poll() is None:
                    proc.kill()
                proc.wait()
            finally:
                proc.stdin.close()
                proc.stdout.close()

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
