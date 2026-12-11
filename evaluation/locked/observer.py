"""Drive an authorized validation order over SSH. The OpenAI key stays on this Mac."""
import argparse
import base64
import hashlib
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from work_orders import instruction as render_instruction
from token_costs import write_order_cost
from placement_score import placement_success

here=Path(__file__).resolve().parent
model='gpt-6.2-astra'
stages={'pick','open','insert','withdraw','return','park','bypass','transport','inspect','done'}
pred={'upright','keep_position','keep_order','keep_seated','return_to_origin'}
ids={'incoming','a_left','a_right','b_left','b_right','box','background_tiles'}
def stamp():return datetime.now(timezone.utc).isoformat()
def write(path,obj):path.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')

def reuse_answer(packet,archive,answer,reference,source,decision):
    started=time.perf_counter()
    archive.mkdir()
    write(archive/'request.json',packet['request'])
    receipt=dict(requested_model=model,model=reference.get('model'),reasoning_effort='high',attempts=[],
                 shared_from=source,shared_decision=decision,reference_api_s=reference['api_elapsed_s'],
                 reference_usage=reference.get('usage'),reference_usd=reference.get('estimate_usd',0.),
                 api_elapsed_s=0.,estimate_usd=0.,usage={},local_reuse_s=time.perf_counter()-started)
    if answer is None:
        receipt['error']=reference['error']
        write(archive/'receipt.json',receipt)
        return dict(error=reference['error'],receipt=receipt)
    write(archive/'receipt.json',receipt)
    return dict(answer=answer,receipt=receipt)

def schema(answer):
    if len(answer['orders'])!=1:raise ValueError('one_order_required')
    c=answer['orders'][0]
    if c['stage'] not in stages or c['pair'] not in ('a','b',None):raise ValueError('stage_or_pair')
    for k in ('prompt','reason'):
        if not isinstance(c[k],str) or not c[k].strip():raise ValueError(k)
    if not isinstance(c.get('protect'),dict) or set(c['protect'])-ids:raise ValueError('protect')
    if any(not isinstance(ps,list) or set(ps)-pred for ps in c['protect'].values()):raise ValueError('predicate')
    if not isinstance(c['permitted'],list) or set(c['permitted'])-ids:raise ValueError('permitted')
    anchors=answer.get('anchors')
    if not isinstance(anchors,dict) or set(anchors)!=ids-{'incoming','box','background_tiles'}:raise ValueError('anchors')
    for q in [*anchors.values(),answer.get('incoming'),answer.get('box_top'),c.get('contact'),c.get('stop')]:
        if q is not None and (not isinstance(q,list) or len(q)!=2 or any(type(x) not in (int,float) or not 0<=x<=767 for x in q)):
            raise ValueError('pixel')
    for k in ('held','seated'):
        if c.get(k) is not None and type(c[k]) is not bool:raise ValueError(k)
    return answer

def call(packet,key,archive,instruction):

    req,images=packet['request'],packet['images']
    if req.get('orders')!=[instruction] or set(images)-{'fixed.png','wrist.png','previous.png'} or not {'fixed.png','wrist.png'}<=images.keys():
        raise ValueError('Unregistered visual request')
    guide=(here/'observer_protocol.txt').read_text()
    items=[dict(type='input_text',text='Return a JSON object for this single work order.\n'+json.dumps(req))]
    for name,im in images.items():
        items+= [dict(type='input_text',text=name),dict(type='input_image',image_url='data:image/png;base64,'+im,detail='high')]
    body=dict(model=model,reasoning={'effort':'high'},store=False,service_tier='default',max_output_tokens=8192,
              instructions=guide,input=[dict(role='user',content=items)],text={'format':{'type':'json_object'}})
    archive.mkdir(parents=True,exist_ok=False)
    write(archive/'request.json',req);(archive/'system.txt').write_text(guide)
    receipt=dict(requested_model=model,reasoning_effort='high',max_output_tokens=8192,started_utc=stamp(),attempts=[])
    original=time.perf_counter()
    for attempt in (1,2):
        started=time.perf_counter()
        try:
            request=urllib.request.Request('https://api.openai.com/v1/responses',data=json.dumps(body).encode(),
                headers={'Authorization':'Bearer '+key,'Content-Type':'application/json'},method='POST')
            with urllib.request.urlopen(request,timeout=170) as stream:
                raw=json.load(stream);rqid=stream.headers.get('x-request-id')
            elapsed=time.perf_counter()-started
            receipt['attempts'].append(dict(attempt=attempt,status='received',http_seconds=elapsed,x_request_id=rqid))
            write(archive/'raw_api.json',raw)
            usage=raw.get('usage') or {};cached=(usage.get('input_tokens_details') or {}).get('cached_tokens',0)
            created=(usage.get('input_tokens_details') or {}).get('cache_write_tokens_details') or {}
            short=created.get('ttl_30m_tokens',0);long=created.get('ttl_12h_tokens',0)
            tokens=usage.get('input_tokens',0);out=usage.get('output_tokens',0)
            receipt.update(model=raw.get('model'),response_id=raw.get('id'),usage=usage,
                           estimate_usd=((tokens-cached-short-long)*8+cached*.4+short*10+long*20+out*40)/1e6,completed_utc=stamp())
            if raw.get('status')!='completed':raise ValueError('status_'+str(raw.get('status')))
            if not(str(raw.get('model')).startswith(model)):raise ValueError('returned_model_differs')
            text=''.join(t['text'] for o in raw.get('output',[]) if o.get('type')=='message' for t in o['content'] if t['type']=='output_text')
            answer=schema(json.loads(text))
            receipt['api_elapsed_s']=time.perf_counter()-original
            write(archive/'receipt.json',receipt)
            return dict(answer=answer,receipt=receipt)
        except urllib.error.HTTPError as exc:
            try:
                details=json.load(exc)['error']
                diagnostic={k:str(details.get(k,''))[:480].replace(key,'[redacted]') for k in ('code','param','message')}
            except (ValueError,KeyError,TypeError):
                diagnostic={}
            receipt['attempts'].append(dict(attempt=attempt,status=exc.code,http_seconds=time.perf_counter()-started,
                                            provider_error=diagnostic))
            error='http_'+str(exc.code)
            if exc.code in (429,500,502,503,504) and attempt==1:
                time.sleep(2);continue
            break
        except (ValueError,TypeError,KeyError,IndexError) as exc:
            error='invalid_response_'+str(exc)[:100];break
        except OSError as exc:
            receipt['attempts'].append(dict(attempt=attempt,status=type(exc).__name__,http_seconds=time.perf_counter()-started))
            error='network_'+type(exc).__name__;break
    receipt.update(completed_utc=stamp(),api_elapsed_s=time.perf_counter()-original,error=error)
    write(archive/'receipt.json',receipt)
    return dict(receipt=receipt,error=error)
