"""Fetch the exact two published encoder revisions used by the released adapters."""
import os
from pathlib import Path
from huggingface_hub import snapshot_download
MODELS={
    'sig':('google/siglip2-so400m-patch14-224','78e403963a4f6a3640d07803284752326fdf4edf'),
    'dino':('facebook/dinov2-with-registers-large','e4c89a4e05589de9b3e188688a303d0f3c04d0f3')}
if __name__=='__main__':
    for name,(repo,rev) in MODELS.items():
        target=Path(os.environ['ORGANIZED_ROOT'])/'weights/critic/backbones'/name
        snapshot_download(repo,revision=rev,local_dir=str(target),allow_patterns=['config.json','preprocessor_config.json','model.safetensors'])
        print(repo,rev,str(target))
