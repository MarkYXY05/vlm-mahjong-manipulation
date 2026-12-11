"""Pre-chunked local dataset for OpenPI's LIBERO repack transform."""
import argparse
from bisect import bisect_right
from functools import lru_cache
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

ORGANIZED = Path(__file__).resolve().parents[2]
HERE = ORGANIZED / 'training_data/motor/direct'
HORIZON = 10


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def frame_file(cache, family):
    return Path(cache) / 'e-train-224-v1' / (family + '.npy')


def prepare_camera_cache(cache, episodes):
    """Decode original, already rotated dual camera frames once for random access."""
    import imageio.v2 as imageio
    from PIL import Image

    for row in episodes:
        path = frame_file(cache, row['family'])
        if path.exists():
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        start, stop = row['stage_start'], row['stage_end_exclusive']
        with NamedTemporaryFile(dir=path.parent, suffix='.npy', delete=False) as f:
            tmp = Path(f.name)
        try:
            array = np.lib.format.open_memmap(tmp, mode='w+', dtype='uint8', shape=(stop-start,2,224,224,3))
            count = 0
            with imageio.get_reader(str(HERE/'teachers'/row['video']), 'ffmpeg') as reader:
                for t, frame in enumerate(reader):
                    if t >= stop:
                        break
                    if t < start:
                        continue
                    if frame.shape != (256,512,3):
                        raise ValueError('Expected horizontal fixed/wrist frames of 256 pixels per side')
                    for view in (0,1):
                        image = Image.fromarray(frame[:,256*view:256*(view+1)])
                        array[t-start,view] = image.resize((224,224), Image.Resampling.BILINEAR)
                    count += 1
            if count != stop-start:
                raise EOFError('Incomplete recorded video: '+row['family'])
            array.flush()
            del array
            os.replace(tmp,path)
        finally:
            tmp.unlink(missing_ok=True)


@lru_cache(maxsize=8)
def teacher_arrays(family, cache):
    path = frame_file(cache, family)
    if not path.is_file():
        raise FileNotFoundError('Prepare the training RGB cache first: '+str(path))
    with np.load(HERE/'teachers'/family/'motor.npz',allow_pickle=False) as data:
        return np.load(path,mmap_mode='r',allow_pickle=False), data['state'], data['actions']


class MotorDataset:
    """Indexable by OpenPI. items contain image, wrist_image, state, prompt and ten actions."""
    def __init__(self, cache=None, source='combined', include_controlled=False, exclude_families=()):
        if source not in ('combined','branches','teachers'):
            raise ValueError('Unknown source')
        self.cache = str(Path(cache).resolve()) if cache else None
        excluded = set(exclude_families)
        self.teachers = [] if source=='branches' else [
            r for r in jsonl(HERE/'teachers/index.jsonl') if r['family'] not in excluded]
        if self.teachers and not self.cache:
            raise ValueError('Set a writable camera cache directory for E teachers.')
        self.ends = np.cumsum([r['steps']-HORIZON+1 for r in self.teachers]).tolist()
        self.n_teacher = self.ends[-1] if self.ends else 0
        self.branches = [] if source=='teachers' else [
            r for r in jsonl(HERE/'branches.jsonl') if r['family_group'] not in excluded and
            (r['kind']=='natural' or include_controlled) and r['stage']!='close']
        with np.load(HERE/'actions10.npz', allow_pickle=False) as f:
            self.commands = f['actions']

    def __len__(self):
        return self.n_teacher + len(self.branches)

    def __getitem__(self,i):
        if not 0 <= i < len(self):
            raise IndexError(i)
        if i < self.n_teacher:
            episode = bisect_right(self.ends,i)
            t = i - (self.ends[episode-1] if episode else 0)
            row = self.teachers[episode]
            views, states, actions = teacher_arrays(row['family'], self.cache)
            images, state, actions = views[t], states[t], actions[t:t+HORIZON]
            prompt = row['prompt']
        else:
            row = self.branches[i-self.n_teacher]
            with np.load(ORGANIZED/row['object'],allow_pickle=False) as f:
                images = f['scene_rgb'][-1].transpose(0,2,3,1)
                state = f['proprio'][-1]
            actions = self.commands[row['sample']]
            prompt = row['order_prompt'] or row['stage_prompt']
        return dict(image=np.ascontiguousarray(images[0]), wrist_image=np.ascontiguousarray(images[1]),
                    state=np.asarray(state,dtype=np.float32), actions=actions, prompt=prompt)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',choices=('combined','teachers','branches'),default='combined')
    p.add_argument('--cache',type=Path)
    p.add_argument('--prepare',action='store_true')
    p.add_argument('--include-controlled',action='store_true')
    args=p.parse_args()
    ds=MotorDataset(args.cache,args.source,args.include_controlled)
    if args.prepare:
        prepare_camera_cache(ds.cache,ds.teachers)
    for i in sorted({0,len(ds)-1}):
        x=ds[i]
        print(i,{k:list(v.shape) if isinstance(v,np.ndarray) else v for k,v in x.items()})
    print('examples',len(ds),'E teacher windows',ds.n_teacher,'branch windows',len(ds.branches))
