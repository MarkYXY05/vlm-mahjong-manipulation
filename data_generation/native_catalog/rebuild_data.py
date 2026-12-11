from source_lib import *
import copy,hashlib,posixpath,re
import numpy as np
WSETS={'A':'critic_diverse_A_v1','B':'critic_formal_vlm_B_v1','C':'paired_control_C_v1','D':'natural_contact_D_v1','E':'open_compact_E_v1','F':'multistage_joint_critic_v1'}
GSETS=['two_slot_v2','two_slot_first_contact_v1','two_slot_seated_withdraw_v1','two_slot_pair_order_v1','two_slot_right_entry_v1']
merged=j(win,P+WSETS['F']+'/merged_manifest.json')
past={(a['batch'],a['root']):a for a in merged['records']}
family_rows=[]
def enroll(row,source,default=None,number=None):
    fam=row.get('family_id',row.get('family')); seed=row.get('seed',row.get('layout_seed'))
    if not isinstance(fam,str) or seed is None:return
    split=row.get('split',default)
    if split not in ('train','validation','development','test'):return
    family_rows.append(dict(family=fam,seed=int(seed),split=split,source=source))
for k in ['A','B','C','D','E','F']:
 g=WSETS[k]
 if k=='A':
  hold=j(win,P+g+'/split_plan.json')['development_validation_slots']
  for f in ('protocol.json','reserves.json'):
   for a in j(win,P+g+'/'+f)['families']:
    slot=a.get('slot',a['family']);enroll(dict(a,family_id='diverseA-slot-'+slot),k,'validation' if slot in hold else 'train')
 else:
  path=P+g+('/markerless_f/registry.json' if k=='F' else '/protocol.json'); ps=j(win,path)
  for a in ps.get('cases',ps.get('families',[])):enroll(a,k)
for g in GSETS:
 for name in ('registry.json','additional_training.json','register_contact_follow.json','register_right_prefixes.json','additional_sources.json','right_widths.json'):
  path=P+g+'/'+name
  if path not in trees[mac]:continue
  x=j(mac,path)
  for a in x.get('cases',[]):enroll(a,g)
for a in j(mac,P+'multistage_vm_nov29/development_registry.json'):enroll(a,'GCP-numbered')
for a in table(mac,'Project/execution_pi05_route_b/two_slot_v2/handoff_inputs/reservations_train_validation.csv'):enroll(a,'VM-reservation')
parent={}
def find(x):
 if x not in parent:parent[x]=x
 while parent[x]!=x:parent[x]=parent[parent[x]];x=parent[x]
 return x
def link(x,y):
 a,b=sorted((find(x),find(y)));parent[b]=a
for r in family_rows:link(r['family'],'seed-'+str(r['seed']))
for alias,real in merged.get('same_seed_family_link',{}).items():link(alias,real)
rows=[];ids={};bycontent={};source_splits=[];excluded=[]
def put(buf,oid=None):
 # Use the source Git object id so existing Git objects are reused across branches and archives.
 if not oid:oid=hashlib.sha1(b'blob '+str(len(buf)).encode()+b'\0'+buf).hexdigest()
 p='training_data/native_critic/objects/'+oid[:2]+'/'+oid[2:]+'.npz'
 if not (O/p).exists():file(p,buf)
 return p
def canonical(c,p,k,split,records,raw_loader=None,joint_loader=None):
 count=0
 for rec in records['records']:
  rid=rec['root_id'];src=posixpath.normpath(posixpath.join(posixpath.dirname(p),rec['archive']))
  if raw_loader:buf,oid=raw_loader(rec),None
  else:buf,oid=raw(c,src),trees[c][src][0]
  obj=put(buf,oid);fam=rec['family_id'];seeds=list(map(int,rec['candidate_seeds']))
  if len(set(seeds))!=4:raise ValueError(rid)
  # Match exact observations / chosen proposals even if cumulative archives repack the arrays.
  with np.load(io.BytesIO(buf),allow_pickle=False) as z:
   sig=hashlib.blake2b(digest_size=16)
   for name in ('scene_rgb','proprio','actions','goal','roles','active_mask'):
    sig.update(np.ascontiguousarray(z[name]).tobytes())
   assert z['actions'].shape[:2]==(4,5)
   signature=sig.hexdigest()
  key=(rid,tuple(seeds)); use=past.get((k,rid),{});prev=ids.get(key,bycontent.get(signature))
  origin={'commit':c,'manifest':p,'archive':rec['archive']}
  if raw_loader:origin.update(container=p.split('!')[0],member=p.split('!')[1].split('/')[0]+'/'+rec['archive'])
  if prev:
   if prev['split']!=split or prev['payload_signature']!=signature or prev['label_version']!=rec.get('label_version',records['label_version']):raise ValueError(('incompatible overlapping roots',rid,prev['uid']))
   link(fam,prev['family']);prev['aliases'].append(origin);continue
  proto_stage=rec.get('stage','insert')
  row=dict(uid=k+':'+rid,root_id=rid,family=fam,episode=rec.get('episode_id'),geometry=rec.get('geometry_id'),split=split,batch=k,
           stage=use.get('stage',{'compact':'close','hover':'transport'}.get(proto_stage,proto_stage)),original_stage=proto_stage,
           kind='controlled' if k=='Ec' else 'natural',object_ids=rec['object_ids'],candidate_seeds=seeds,object=obj,
           original_use=use.get('role','additional_eligible_training' if split=='train' else 'historically_reserved' if split=='test' else 'inspected_development' if split=='development' else 'prior_validation'),
           label_domain=rec.get('label_domain',records['label_version']),label_version=rec.get('label_version',records['label_version']),
           policy_prompt=rec.get('policy_prompt'),source=origin,aliases=[],payload_signature=signature)
  if k=='Ec':row['parent_root']='En:'+rid.removesuffix('-controlled')+'-natural'
  if joint_loader:
   row['joint_labels']=put(joint_loader(rec));row['source_frontend']=rec.get('source_frontend');row['label_endpoint']=rec.get('progress_kind');row['source_start']=rec.get('source_start')
  rows.append(row);ids[key]=row;bycontent[signature]=row;count+=1
 source_splits.append(dict(batch=k,original_split=records['split'],canonical_split=split,read=len(records['records']),added=count,manifest=p))
for k in ['A','B','C','D','En','Ec','F']:
 g=WSETS[k[0]];sub='markerless_f/compact' if k=='F' else ('compact/natural' if k=='En' else 'compact/controlled' if k=='Ec' else 'compact')
 for sp in ('train','validation','test'):
  path=P+g+'/'+sub+'/'+sp+'.json'
  if path in trees[win]:canonical(win,path,k,sp,j(win,path))
for g in GSETS[::-1]:
 path=P+g+'/data/'
 for f in (['cumulative_native_train.json','native_prior.json'] if g==GSETS[-1] else [])+['train.json','validation.json']:
  if path+f in trees[mac]:canonical(mac,path+f,'G','validation' if f=='validation.json' else 'train',j(mac,path+f))
for sp in ('train','development'):
 fn=P+'gcp_resume_nov29/windows_shard/windows_multistage_'+sp+'_v1.zip'
 z=zipfile.ZipFile(io.BytesIO(raw(mac,fn)));mp=sp+'/manifest.json';m=json.loads(z.read(mp))
 canonical(mac,fn+'!'+mp,'M',sp,m,lambda r:z.read(sp+'/'+r['archive']),lambda r:z.read(sp+'/'+r['joint_archive']))
for a in j(win,P+WSETS['C']+'/protocol.json')['controlled_train_roots']:
 if 'B:'+a['root'] not in merged['c_control_parents']:continue
 orig=next(row for row in rows if row['uid']=='B:'+a['root']);src=P+WSETS['C']+'/controlled/families/'+a['episode']+'/'+a['stage']+'/'
 pr=np.load(io.BytesIO(raw(win,src+'proposals.npz')));results=[j(win,src+f'c{k}/result.json') for k in range(4)]
 with np.load(O/orig['object']) as z:arr={k:z[k] for k in z.files}
 labs=[x['labels']['40'] for x in results];assert all(x['first_candidate_steps']==5 for x in results)
 arr.update(actions=pr['chunks'][:,:5],progress=np.asarray([l['progress_m'] for l in labs],np.float32),useful=np.asarray([l['new_stable'] or l['progress_m']>=.005 for l in labs]),violation=np.asarray([l['fall_per_object'][:3] for l in labs],bool))
 # Controlled actions have four stable proposal indices; the parent natural sampling noise is not their provenance.
 arr.pop('noise_seeds',None);buf=io.BytesIO();np.savez_compressed(buf,**arr)
 r=dict(orig,uid='Cc:'+a['root'],root_id=a['root']+'-controlled',batch='Cc',kind='controlled',parent_root=orig['uid'],original_use='joint_fit_overlay',object=put(buf.getvalue()),candidate_seeds=None,candidate_indices=[0,1,2,3],source={'commit':win,'manifest':P+WSETS['C']+'/protocol.json','archive':src+'proposals.npz','labels':[src+f'c{k}/result.json' for k in range(4)]},aliases=[],payload_signature=None)
 rows.append(r)
for r in rows:r['family_group']=find(r['family'])
for r in family_rows:r['family_group']=find(r['family'])
roles=collections.defaultdict(set)
for r in rows:roles[r['family_group']].add(r['split'])
for g,s in roles.items():
 if 'train' in s and len(s)>1 or 'test' in s and len(s)>1:raise ValueError(('geometry leakage',g,s))
for split in ('train','development','validation','test'):
 rr=sorted((r for r in rows if r['split']==split),key=lambda r:r['uid']);lines('training_data/native_critic/manifests/'+split+'.jsonl',rr)
lines('training_data/native_critic/provenance/family_registry.jsonl',family_rows)
save('training_data/native_critic/provenance/compact_audit.json',{'source_manifest_reads':source_splits,'historical_fit':{k:merged[k] for k in ('natural_train_roots','development_selection_roots','primary_history_holdout')},'observed_families_by_split':{s:len({r['family_group'] for r in rows if r['split']==s}) for s in ('train','validation','development','test')},'counts':dict(collections.Counter(r['split']+'/'+r['kind'] for r in rows))})
for k in ['A','B','D']:
 gr=WSETS[k];pref=P+gr+'/'
 if k=='B':
  for row in jl(win,pref+'short_prefix.jsonl'):
   excluded.append(dict(batch=k,family=row['family'],split=row['split'],episode=row['case'],stage=row['stage'],candidate=row['candidate'],first_steps=row['first_steps'],reason=row['short_reason'],source=uri(win,pref+row['result'])))
  for row in j(win,pref+'technical_index.json'):excluded.append(dict(batch=k,episode=row['case'],stage=row['stage'],reason=row['reason'],source=uri(win,pref+'technical_index.json')))
for row in table(win,P+WSETS['F']+'/short_source_prefixes.csv'):excluded.append(dict(batch='F',kind='short_source_or_comparison_decision',record=row,source=uri(win,P+WSETS['F']+'/short_source_prefixes.csv')))
lines('training_data/native_critic/provenance/short_and_technical.jsonl',excluded)
print('Canonical roots',len(rows),collections.Counter((r['split'],r['kind']) for r in rows),'source reads',len(source_splits),'exceptions',len(excluded))
