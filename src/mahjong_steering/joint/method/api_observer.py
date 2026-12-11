"""Optional production observer over the same RGB-only queue. No key is needed for archived replay."""
import argparse,base64,json,os,time,urllib.request
from pathlib import Path
STAGES={'open','pick','transport','insert','close','withdraw','bypass','park','return','inspect','done'}
def validate(answer,request):
    if len(answer['orders'])!=len(request['orders']):raise ValueError('observer/order count')
    def point(v):
        if v is not None and (len(v)!=2 or not all(isinstance(x,(int,float)) and 0<=x<768 for x in v)):raise ValueError('invalid fixed-view pixel')
    for v in [answer.get('incoming'),answer.get('box_top'),*(answer.get('anchors') or {}).values()]:point(v)
    for a in answer['orders']:
        if a.get('stage') not in STAGES or a.get('pair') not in ('a','b',None):raise ValueError('invalid phase or pair')
        point(a.get('contact'));point(a.get('stop'))
        if a['stage'] not in ('done','inspect') and not a.get('prompt','').strip():raise ValueError('missing motor instruction')
    return answer
def payload(folder,model):
    request=json.loads((folder/'request.json').read_text());items=[dict(type='input_text',text=json.dumps(request,ensure_ascii=False))]
    for name in ('fixed.png','wrist.png','previous.png'):
        f=folder/name
        if f.is_file():
            items.append(dict(type='input_text',text=name))
            items.append(dict(type='input_image',image_url='data:image/png;base64,'+base64.b64encode(f.read_bytes()).decode(),detail='high'))
    instructions=Path(__file__).with_name('OBSERVER_PROTOCOL.txt').read_text()+'\nReturn one JSON object with incoming, anchors, box_top and orders. Preserve input order. Use null and inspect for missing evidence.'
    return request,dict(model=model,instructions=instructions,store=False,reasoning=dict(effort='high'),input=[dict(role='user',content=items)],text=dict(format=dict(type='json_object')))
def call(folder,model,key):
    request,body=payload(folder,model)
    req=urllib.request.Request('https://api.openai.com/v1/responses',data=json.dumps(body).encode(),headers={'Authorization':'Bearer '+key,'Content-Type':'application/json'},method='POST')
    with urllib.request.urlopen(req,timeout=300) as response:raw=json.load(response)
    text=''.join(t['text'] for o in raw.get('output',[]) if o.get('type')=='message' for t in o.get('content',[]) if t.get('type')=='output_text')
    ans=validate(json.loads(text),request)
    (folder/'api_receipt.json').write_text(json.dumps(dict(model=raw.get('model'),request_id=raw.get('id'),usage=raw.get('usage')),indent=2))
    tmp=folder/'response.api.part';tmp.write_text(json.dumps(ans,ensure_ascii=False));tmp.replace(folder/'response.json')
def main():
    p=argparse.ArgumentParser();p.add_argument('--check-archive',action='store_true');p.add_argument('--once',action='store_true');a=p.parse_args()
    pub=Path(os.environ['ASTRA_PUBLIC'])
    if a.check_archive:
        n=0
        for g in sorted(pub.glob('*/*/response.json')):
            if g.parent.parent.name not in ('reset','live'):continue
            validate(json.loads(g.read_text()),json.loads((g.parent/'request.json').read_text()));n+=1
        print('validated archived real observer responses',n);return
    model=os.environ['MAHJONG_VLM_MODEL'];key=os.environ['OPENAI_API_KEY']
    while True:
        for f in sorted(pub.glob('*/*/request.json')):
            if f.parent.parent.name in ('live','reset') and not (f.parent/'response.json').exists():call(f.parent,model,key)
        if a.once:return
        time.sleep(.5)
if __name__=='__main__':main()
