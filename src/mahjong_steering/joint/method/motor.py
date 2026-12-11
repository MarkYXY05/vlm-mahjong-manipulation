"""Loopback frozen PI server supporting shared-observation K=4 proposals and ordinary single queries."""
import json,os,time
from pathlib import Path
import numpy as np
from openpi_client import msgpack_numpy

class Client:
    def __init__(self):
        from websockets.sync.client import connect
        self.ws=connect("ws://127.0.0.1:8042",compression=None,max_size=8_000_000,open_timeout=60)
        self.meta=msgpack_numpy.unpackb(self.ws.recv(timeout=600))
    def query(self,obs,seeds):
        self.ws.send(msgpack_numpy.packb(dict(inputs=obs,seeds=list(map(int,seeds)))))
        ans=self.ws.recv(timeout=900)
        if isinstance(ans,str):raise RuntimeError(ans)
        result=msgpack_numpy.unpackb(ans)
        assert result['seeds']==list(map(int,seeds))
        return result['actions'],result['noise']
    def close(self):self.ws.close()

def main():
    import jax,jax.numpy as jp,subprocess
    from types import MethodType
    from openpi.models.model import Observation
    from openpi.policies import policy_config
    from openpi.shared import nnx_utils,download
    from openpi.training import config
    from openpi.serving.websocket_policy_server import WebsocketPolicyServer
    from openpi_actor import MODEL,CHECKPOINT,OPENPI_REVISION
    assert subprocess.check_output(['git','-C',os.environ['O'],'rev-parse','HEAD'],text=True).strip()==OPENPI_REVISION
    cfg=config.get_config(MODEL);pol=policy_config.create_trained_policy(cfg,download.maybe_download(CHECKPOINT,gs={'token':'anon'}))
    def sample_k(self,obs,noises):
        def single(noise):return self.sample_actions(jax.random.key(0),obs,noise=noise[None])[0]
        return jax.vmap(single)(noises)
    draw=nnx_utils.module_jit(MethodType(sample_k,pol._model))
    class Model:
        def infer(self,request):
            seeds=request['seeds'];assert len(seeds) in (1,4)
            noise=np.stack([np.random.Generator(np.random.PCG64(s)).standard_normal((10,32),dtype=np.float32) for s in seeds])
            native=request['inputs']
            if len(seeds)==1:acts=pol.infer(native,noise=noise[0])['actions'][None]
            else:
                x=pol._input_transform(jax.tree.map(lambda v:v,native));inp=jax.tree.map(lambda v:jp.asarray(v)[None],x)
                a=draw(Observation.from_dict(inp),jp.asarray(noise))
                acts=np.stack([pol._output_transform(dict(state=np.asarray(x['state']),actions=np.asarray(v)))['actions'] for v in a])
            return dict(actions=acts,seeds=seeds,noise=noise)
    meta=dict(model=MODEL,checkpoint=CHECKPOINT,revision=OPENPI_REVISION,device=jax.devices()[0].device_kind,sampling="four independent PCG64 noises, vmap over unmodified native sampler")
    from data import dump
    dump(Path(os.environ['J'])/'markerless_f/actor.json',meta)
    WebsocketPolicyServer(policy=Model(),host="127.0.0.1",port=8042,metadata=meta).serve_forever()
if __name__=="__main__":main()
