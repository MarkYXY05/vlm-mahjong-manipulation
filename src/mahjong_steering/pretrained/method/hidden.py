"""Extract the last evaluated denoiser features; use the pinned native policy's transforms and weights."""
import json
import os
import time
from pathlib import Path
from types import MethodType

import einops
import jax
import jax.numpy as jnp
import numpy as np
from openpi.models import model as base, pi0
from openpi.policies import policy_config
from openpi.shared import download, nnx_utils
from openpi.training import config
from openpi_client import image_tools

def sample_with_hidden(self, observation, noise):
    observation = base.preprocess_observation(None, observation, train=False)
    prefix, mask, ar = self.embed_prefix(observation)
    _, kv = self.PaliGemma.llm([prefix, None], mask=pi0.make_attn_mask(mask, ar),
                               positions=jnp.cumsum(mask, axis=1)-1)
    def step(carry):
        x, t, _ = carry
        suf, sm, sa, cond = self.embed_suffix(observation, x, jnp.broadcast_to(t, x.shape[0]))
        attn = jnp.concatenate([einops.repeat(mask,"b p -> b s p",s=suf.shape[1]), pi0.make_attn_mask(sm,sa)],-1)
        pos = jnp.sum(mask,-1)[:,None]+jnp.cumsum(sm,axis=-1)-1
        (_, hidden), _ = self.PaliGemma.llm([None,suf], mask=attn, positions=pos,kv_cache=kv,adarms_cond=[None,cond])
        last = hidden[:,-self.action_horizon:]
        return x + (-.1)*self.action_out_proj(last), t-.1, last[:,:5].astype(jnp.float16)
    x, _, features = jax.lax.while_loop(lambda c:c[1]>=.05,step,
                  (noise,1.,jnp.zeros((noise.shape[0],5,1024),jnp.float16)))
    return x,features

def main():
    out=Path(os.environ["PP"]);cache=Path(os.environ["R"])/"hidden";cache.mkdir(exist_ok=True)
    policy=policy_config.create_trained_policy(config.get_config("pi05_libero"),
            download.maybe_download("gs://openpi-assets/checkpoints/pi05_libero",gs={"token":"anon"}))
    infer=nnx_utils.module_jit(MethodType(sample_with_hidden,policy._model))
    families=[];maximum=0.;stamp=time.monotonic()
    for name in ("B","D","C","A"):
        p=Path(os.environ[name])
        for split in ("train","validation"):
            records=json.loads((p/f"compact/{split}.json").read_text())["records"]
            for r in records:
                rid=r['root_id'];where=p/"families"/(r["geometry_id"] if name=="A" else r["episode_id"])/r["stage"]
                dest=cache/(rid+".npz")
                if not dest.exists():
                    with np.load(where/"observation.npz") as z:
                        views=[image_tools.convert_to_uint8(image_tools.resize_with_pad(np.ascontiguousarray(v),224,224)) for v in z["rgb"][-1]]
                        prompt=str(z["prompt"]) if "prompt" in z else r["policy_prompt"]
                        raw={"observation/image":views[0],"observation/wrist_image":views[1],"observation/state":z["proprio"][-1],"prompt":prompt}
                    with np.load(where/"proposals.npz") as z:noise=z["noise"];actions=z["chunks"];seeds=z["seeds"]
                    transformed=policy._input_transform(jax.tree.map(lambda x:x,raw))
                    inputs=jax.tree.map(lambda a:jnp.asarray(a)[None],transformed);obs=base.Observation.from_dict(inputs)
                    features=[];errors=[]
                    for k in range(4):
                        a,h=infer(obs,jnp.asarray(noise[k:k+1]))
                        restored=policy._output_transform({"actions":np.asarray(a[0]),"state":np.asarray(inputs["state"][0])})["actions"]
                        errors.append(float(np.abs(restored-actions[k]).max()));features.append(np.asarray(h[0]))
                    if max(errors)>.0001:raise ValueError((rid,prompt,errors))
                    temp=dest.with_suffix(".tmp.npz")
                    np.savez_compressed(temp,features=np.stack(features),seeds=seeds,action_max_error=errors);temp.replace(dest)
                with np.load(dest) as f:maximum=max(maximum,float(f["action_max_error"].max()))
                families.append(rid)
                if len(families)%32==1:print(len(families),rid,maximum,round(time.monotonic()-stamp),flush=True)
    (out/"hidden_check.json").write_text(json.dumps(dict(roots=len(families),candidates=len(families)*4,action_max_abs_error=maximum,
        checkpoint="pi05_libero",revision="215abfb217dbac7d5f1273282331b9b1866c0479",hidden_shape=[4,5,1024]),indent=2)+"\n")
if __name__=="__main__":main()
