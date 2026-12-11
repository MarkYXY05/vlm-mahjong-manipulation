"""Action-conditioned models. The official towers share each history/view encoding across all candidates."""
from pathlib import Path
import os
import numpy as np
import torch
from torch import nn
from safetensors import safe_open
from transformers import SiglipVisionConfig,SiglipVisionModel,Dinov2WithRegistersConfig,Dinov2WithRegistersModel
from critic_head import CriticConfig,ObjectActionCritic
from data import BASES,GOAL,ROLE,PRED

class LoRALinear(nn.Module):
    def __init__(self,original):
        super().__init__();self.base=original
        self.down=nn.Linear(original.in_features,8,bias=False)
        self.up=nn.Linear(8,original.out_features,bias=False)
        nn.init.kaiming_uniform_(self.down.weight,a=5**.5);nn.init.zeros_(self.up.weight)
        self.drop=nn.Dropout(.05)
    def forward(self,x):return self.base(x)+2*self.up(self.down(self.drop(x)))

def pretrained(kind):
    folder=Path(os.environ['ORGANIZED_ROOT'])/'weights/critic/backbones'/kind
    cls,cfg=(SiglipVisionModel,SiglipVisionConfig) if kind=='sig' else (Dinov2WithRegistersModel,Dinov2WithRegistersConfig)
    config=cfg.from_pretrained(folder);config._attn_implementation="sdpa"
    with torch.device("meta"):model=cls(config)
    state={}
    with safe_open(str(folder/'model.safetensors'),framework='pt',device='cpu') as weights:
        for k in model.state_dict():
            state[k]=weights.get_tensor(k).to(torch.bfloat16)
    model.load_state_dict(state,strict=True,assign=True)
    model.requires_grad_(False)
    if kind=='sig':
        model.vision_model.head=nn.Identity()
        emb=model.vision_model.embeddings
        emb.position_ids=torch.arange(emb.position_embedding.num_embeddings).view(1,-1)
    return model

class Towers(nn.Module):
    def __init__(self):
        super().__init__();self.sig=pretrained('sig').vision_model;self.dino=pretrained('dino')
        for block in self.sig.encoder.layers[-4:]:
            m=block.self_attn
            m.q_proj=LoRALinear(m.q_proj);m.v_proj=LoRALinear(m.v_proj)
        for block in self.dino.encoder.layer[-4:]:
            m=block.attention.attention
            m.query=LoRALinear(m.query);m.value=LoRALinear(m.value)
        self.register_buffer('dmean',torch.tensor([.485,.456,.406]).reshape(1,3,1,1),persistent=False)
        self.register_buffer('dstd',torch.tensor([.229,.224,.225]).reshape(1,3,1,1),persistent=False)
    @torch.no_grad()
    def prefix(self,images):
        x=images.flatten(0,2)
        a=self.sig.embeddings((2*x-1).to(torch.bfloat16));b=self.dino.embeddings(((x-self.dmean)/self.dstd).to(torch.bfloat16))
        for layer in self.sig.encoder.layers[:-4]:a=layer(a,None)[0]
        for layer in self.dino.encoder.layer[:-4]:b=layer(b)[0]
        return dict(sig=a.to(torch.bfloat16),dino=b.to(torch.bfloat16))
    def tail(self,a,b):
        for layer in self.sig.encoder.layers[-4:]:a=layer(a,None)[0]
        for layer in self.dino.encoder.layer[-4:]:b=layer(b)[0]
        a=self.sig.post_layernorm(a);b=self.dino.layernorm(b)[:,5:]
        assert a.shape[1:]==(256,1152) and b.shape[1:]==(256,1024)
        return torch.cat((a,b),-1).reshape(-1,2,8,2,8,2176).mean((2,4)).reshape(-1,4,2176)

class VisualCritic(ObjectActionCritic):
    def __init__(self,joint,big):
        super().__init__(CriticConfig(goal_dim=GOAL if joint else 8,object_feature_dim=2,role_dim=ROLE if joint else 3))
        self.joint=joint;self.big=big
        if big:
            self.towers=Towers();self.patch=nn.Linear(2176,256);self.region=nn.Parameter(torch.randn(4,256)*.02)
        self.other=nn.Linear(256,len(PRED)-1) if joint else None
    def forward(self,x):
        b,k=x['actions'].shape[:2];o=x['roles'].shape[1];d=256
        if self.big:
            p={k:x[k] for k in ('sig','dino')} if 'sig' in x else self.towers.prefix(x['scene_rgb'])
            s=self.patch(self.towers.tail(p['sig'],p['dino'])).reshape(b,2,2,4,d)
            s=s+self.history_positions[None,:,None,None]+self.view_positions[None,None,:,None]+self.region[None,None,None]
        else:s=self._visual(x['scene_rgb'])+self.history_positions[None,:,None]+self.view_positions[None,None]
        s=s.reshape(b,-1,d)+self.token_types[0]
        obj=self.object_views(self._visual(x['object_rgb']).reshape(b,2,o,2*d))
        obj=self.object_history(obj.permute(0,2,1,3).reshape(b,o,-1))
        obj=obj+self.object_features(x['object_features'].permute(0,2,1,3).reshape(b,o,-1))
        obj=obj+self.roles(x['roles'])+self.active(x['active_mask'].unsqueeze(-1).float())+self.token_types[1]
        prop=self.proprio(x['proprio'])+self.history_positions[None]+self.token_types[2]
        common=torch.cat((self.progress_query.expand(b,-1,-1),s,prop,self.goal(x['goal'])[:,None]+self.token_types[3]),1)
        a=self.actions(x['actions'])+self.action_positions[None,None]+self.token_types[4]
        z=torch.cat([common[:,None].expand(-1,k,-1,-1),a,obj[:,None].expand(-1,k,-1,-1)],2).reshape(b*k,-1,d)
        pad=None
        if not bool(x['object_valid'].all()):
            pad=torch.zeros(b,k,z.shape[1],device=z.device,dtype=torch.bool);pad[:,:,-o:]=~x['object_valid'][:,None];pad=pad.flatten(0,1)
        for block in self.blocks:z=block(z,src_key_padding_mask=pad)
        z=self.norm(z);tokens=z[:,-o:];risk=self.risk_head(tokens)
        if self.other is not None:risk=torch.cat([risk,self.other(tokens)],-1)
        return self.progress_head(z[:,0]).reshape(b,k).float(),risk.reshape(b,k,o,-1).float()

class HiddenCritic(nn.Module):
    def __init__(self):
        super().__init__();self.input=nn.Linear(1031,256);self.seq=nn.Parameter(torch.randn(5,256)*.02)
        self.layers=nn.Sequential(*[nn.TransformerEncoderLayer(256,4,1024,0.,activation='gelu',batch_first=True,norm_first=True) for _ in range(2)])
        self.task=nn.Linear(8+16,256);self.role=nn.Linear(4,256)
        self.progress=nn.Sequential(nn.LayerNorm(256),nn.Linear(256,1))
        self.risk=nn.Sequential(nn.LayerNorm(256),nn.Linear(256,128),nn.GELU(),nn.Linear(128,1))
    def forward(self,x):
        a=torch.cat([x['hidden'],x['actions']],-1);b,k=a.shape[:2]
        z=self.layers(self.input(a).reshape(-1,5,256)+self.seq).mean(1).reshape(b,k,256)
        z=z+self.task(torch.cat([x['goal'],x['proprio'].flatten(1)],-1))[:,None]
        roles=self.role(torch.cat([x['roles'],x['active_mask'][...,None].float()],-1))
        return self.progress(z).squeeze(-1).float(), self.risk(z[:,:,None]+roles[:,None]).float()
