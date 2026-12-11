"""Save the session's explicit per-image answers in the VLM inbox."""
from pathlib import Path
import json
import sys


def submit(folder,answers):
    names=['a_left','a_right','b_left','b_right']
    for key,values in answers.items():
        matches=list((folder/'observer').glob(key+'*'))
        if len(matches)!=1:raise ValueError(key)
        dest=matches[0]/'response.json'
        if dest.exists():raise FileExistsError(dest)
        if 'points' in values:
            pts=[dict(visible=False) if v is None else dict(visible=True,u=v[0],v=v[1]) for v in values['points']]
            answer=dict(selected_pair=values['pair'],incoming=pts[0],anchors=dict(zip(names,pts[1:])),
                        selection_reason=values['evidence'])
        else:
            answer=values
        tmp=dest.with_suffix('.tmp')
        tmp.write_text(json.dumps(answer,indent=2)+'\n');tmp.replace(dest)


if __name__=='__main__':
    submit(Path(sys.argv[1]),json.loads(sys.stdin.read()))
