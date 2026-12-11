"""Rank actual observations on a local Unix socket. No future labels enter the service."""
import io
import json
import os
import threading
from multiprocessing.connection import Client, Listener
from pathlib import Path
import numpy as np

SOCKET=os.environ.get("F_RANK_SOCKET","/tmp/mahjong-f-action-rank.sock")
class RankClient:
    def __init__(self):self.conn=Client(SOCKET,family="AF_UNIX")
    def choose(self,arm,stage,arr):
        inp=io.BytesIO();np.savez(inp,arm=np.array(arm),stage=np.array(stage),**arr)
        self.conn.send_bytes(inp.getvalue());msg=json.loads(self.conn.recv_bytes().decode())
        if "error" in msg:raise RuntimeError(msg["error"])
        return msg["chosen"],msg
    def close(self):self.conn.close()
def load_net(name):
    import torch
    from data import BASES
    from fit import build_model,load_trainable
    files = {'legacy_mixed': 'original-3m.pt', 'small_joint': 'stage-3m.pt',
             'dual_joint': 'siglip2-dinov2-lora.pt'}
    path = Path(os.environ['ORGANIZED_ROOT']) / 'weights/critic' / files[name]
    d=torch.load(path,map_location='cpu',weights_only=True);net=build_model(name,name.endswith('_joint'))
    load_trainable(net,d['state_dict']);return net.cuda().eval()
def norm():
    import torch
    from data import BASES
    n=torch.load(Path(os.environ['ORGANIZED_ROOT'])/'weights/critic/original-3m.pt',map_location='cpu',weights_only=True)['normalizer']
    return {k:{name:v.cuda() for name,v in g.items()} for k,g in n.items()}
def score(p,logit,mask):
    import torch
    m=torch.as_tensor(mask,dtype=torch.bool,device=logit.device)
    risk=(1.-torch.where(m,1.-torch.sigmoid(logit.float()),1.).prod(-1).prod(-1))
    return p[0].float().tolist(),risk[0].tolist()
def serve():
    import torch
    from data import BASES,inputs,tensor_inputs,read
    from critic_fit import apply_normalizer
    torch.set_num_threads(1);torch.set_float32_matmul_precision('high')
    normal=norm();nets={};lock=threading.Lock()
    def handler(c):
        try:
            while True:
                buf=c.recv_bytes()
                with np.load(io.BytesIO(buf),allow_pickle=False) as z:arr={k:z[k] for k in z.files}
                arm=str(arr.pop('arm'));st=str(arr.pop('stage'))
                name={'legacy':'legacy_mixed','small':'small_joint','dual':'dual_joint'}[arm.split('_')[0]]
                joint=name.endswith('_joint');big=name.startswith('dual')
                lamb=0. if arm.endswith('_zero') else (.020 if not joint else read(Path(os.environ['ORGANIZED_ROOT'])/'weights/critic/metadata/calibration.json')['lambda_m'])
                with lock,torch.inference_mode(),torch.autocast('cuda',torch.bfloat16,enabled=big):
                    if name not in nets:nets[name]=load_net(name)
                    x=tensor_inputs(inputs(arr,st,'F',joint));p,logit=nets[name](apply_normalizer(x,normal))
                    active=arr['predicate_active'] if joint else arr['active_mask'][:,None]
                    pred,q=score(p,logit,active)
                values=np.asarray(pred)-lamb*np.asarray(q);k=int(np.argmax(values))
                c.send_bytes(json.dumps(dict(chosen=k,prediction_m=pred,q_any=q,score_m=values.tolist(),lambda_m=lamb)).encode())
        except (EOFError,BrokenPipeError):pass
        except Exception as ex:
            import traceback
            traceback.print_exc()
            try:c.send_bytes(json.dumps(dict(error=repr(ex))).encode())
            except OSError:pass
        finally:c.close()
    path=Path(SOCKET)
    if path.exists():path.unlink()
    with Listener(SOCKET,family="AF_UNIX",backlog=48) as listener:
        path.chmod(0o600);print("rank service ready",flush=True)
        while True:threading.Thread(target=handler,args=(listener.accept(),),daemon=True).start()
if __name__=='__main__':serve()
