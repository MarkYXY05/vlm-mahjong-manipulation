from eligibility import eligible_roots
"""Fill only a registered window with no prior source, without opening branch results."""
import copy,hashlib,json,sys,os
from pathlib import Path
import numpy as np
from scene import coordinates
from point_cache import freeze

def enroll(p):
    f=p/'protocol.json';plan=json.loads(f.read_text());es=plan['families'];orig=[e for e in es if not e.get('retry')]
    add=[]
    for parent in orig:
        rows=[e for e in es if e.get('slot',e['family'])==parent['family']]
        if not all((p/'families'/e['family']/'source.json').is_file() for e in rows):continue
        complete=set()
        for e in rows:
            receipt=json.loads((p/'families'/e['family']/'source.json').read_text());complete.update(eligible_roots(receipt))
        missing=[w for w in parent['windows'] if w not in complete]
        if not missing:continue
        attempt=len(rows);number=int(parent['family_id'][1:]);rng=np.random.default_rng(610000+number*64+attempt)
        # The three background variants of one family use the same retry geometry.
        # A retry changes the incoming reset pose, never any candidate action or outcome.
        e=copy.deepcopy(parent);e.update(slot=parent['family'],family=parent['family']+f'-r{attempt}',retry=attempt,
          seed=parent['seed']+1000000*attempt,incoming_xy=rng.uniform([-.135,-.168],[-.064,-.118]).tolist(),tile_yaw_rad=float(rng.uniform(-.20,.20)),windows=missing,
          long_windows=[w for w in parent['long_windows'] if w in missing])
        assert not (p/'families'/e['family']).exists();add.append(e)
    if add:
        es.extend(add);tmp=f.with_suffix('.next');tmp.write_text(json.dumps(plan,ensure_ascii=False,indent=2)+'\n');os.replace(tmp,f)
        print('enrolled',len(add),flush=True)
        for e in add:freeze(p,e['family'])
if __name__=='__main__':enroll(Path(sys.argv[1]))
