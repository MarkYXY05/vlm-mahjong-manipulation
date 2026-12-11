"""Run the released Windows dual-tower critic on the same host as the simulator."""
import argparse
import io
import json
import os
from multiprocessing.connection import Client as Connection, Listener
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
SOCKET = os.environ.get("F_RANK_SOCKET",str(HERE / "dual.sock"))


class Client:
    def __init__(self):
        self.conn = Connection(SOCKET, family="AF_UNIX")
        self.metadata = json.loads(self.conn.recv_bytes())
        self.lambda_m = self.metadata["lambda_m"]
        if self.metadata["checkpoint"] != "siglip2-dinov2-lora.pt" or self.lambda_m != .020:
            raise RuntimeError("Unexpected action ranker")

    def score(self, arrays, stage):
        message = io.BytesIO()
        np.savez(message, **arrays, stage=np.array(stage))
        self.conn.send_bytes(message.getvalue())
        answer = json.loads(self.conn.recv_bytes())
        if "error" in answer:
            raise RuntimeError(answer["error"])
        return answer

    def close(self):
        self.conn.close()


def serve(device,precision):
    import torch
    root = HERE.parents[1]
    os.environ["ORGANIZED_ROOT"] = str(root)
    for field in ("A", "B", "C", "D", "E", "J", "PP", "R", "MACOUT"):
        os.environ[field] = str(Path(os.environ.get("CRITIC_CACHE", root / ".work/encoders")))
    for path in ("pretrained/method", "joint/method", "two_slot/runtime"):
        sys.path.insert(0, str(root / "src/mahjong_steering" / path))
    from data import inputs, tensor_inputs
    from networks import VisualCritic
    from critic_fit import apply_normalizer
    from rank_rpc import score as risk_and_progress
    torch.set_num_threads(4 if device == "cpu" else 1)
    torch.set_float32_matmul_precision("high")
    net = VisualCritic(joint=True, big=True)
    weights = root / "weights/critic/siglip2-dinov2-lora.pt"
    saved = torch.load(weights, map_location="cpu", weights_only=True)
    trainable = {n: p for n, p in net.named_parameters() if p.requires_grad}
    if set(saved["state_dict"]) != set(trainable):
        raise ValueError("Released adapters and head do not match the model")
    with torch.no_grad():
        for name, param in trainable.items():
            param.copy_(saved["state_dict"][name])
    normal = torch.load(root / "weights/critic/original-3m.pt", map_location="cpu", weights_only=True)["normalizer"]
    normal = {k: {name: value.to(device) for name, value in group.items()} for k, group in normal.items()}
    net.to(device).eval().requires_grad_(False)
    metadata = dict(checkpoint=weights.name, epoch=saved["epoch"], parameters=sum(p.numel() for p in net.parameters()),
                    trained_parameters=sum(p.numel() for p in trainable.values()), device=device,
                    device_name=torch.cuda.get_device_name() if device=="cuda" else os.uname().machine,
                    torch=torch.__version__, precision=precision+" autocast", lambda_m=.020,
                    siglip_revision="78e403963a4f6a3640d07803284752326fdf4edf",
                    dinov2_revision="e4c89a4e05589de9b3e188688a303d0f3c04d0f3")
    if (metadata["parameters"],metadata["trained_parameters"],metadata["epoch"]) != (720682166,3867078,9):
        raise ValueError("Wrong dual critic architecture or checkpoint")
    path=Path(SOCKET)
    if path.exists():path.unlink()
    with Listener(SOCKET, family="AF_UNIX") as server:
        path.chmod(0o600)
        print(json.dumps(metadata),flush=True)
        while True:
            connection=server.accept()
            try:
                connection.send_bytes(json.dumps(metadata).encode())
                while True:
                    raw = connection.recv_bytes()
                    started=time.monotonic()
                    with np.load(io.BytesIO(raw),allow_pickle=False) as stream:
                        arr=dict(stream.items())
                    stage=str(arr.pop("stage"))
                    dtype=torch.bfloat16 if precision=="bfloat16" else torch.float16
                    with torch.inference_mode(), torch.autocast(device_type=device, dtype=dtype):
                        x=tensor_inputs(inputs(arr,stage,"F",True),device=device)
                        prediction,logit=net(apply_normalizer(x,normal))
                        progress,risk=risk_and_progress(prediction,logit,arr["predicate_active"])
                    scores=np.asarray(progress)-.020*np.asarray(risk)
                    if not np.isfinite(scores).all() or scores.shape != (4,):
                        raise ValueError("Four finite candidate scores are required")
                    out=dict(chosen=int(np.argmax(scores)),prediction_m=progress,q_any=risk,
                             score_m=scores.tolist(),server_seconds=time.monotonic()-started)
                    connection.send_bytes(json.dumps(out).encode())
            except (EOFError,BrokenPipeError):
                pass
            except Exception as exc:
                import traceback
                traceback.print_exc()
                connection.send_bytes(json.dumps({"error":repr(exc)}).encode())
            finally:
                connection.close()


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--device",choices=("cuda","cpu"),required=True)
    p.add_argument("--precision",choices=("bfloat16","float16"),default="bfloat16")
    args=p.parse_args();serve(args.device,args.precision)
