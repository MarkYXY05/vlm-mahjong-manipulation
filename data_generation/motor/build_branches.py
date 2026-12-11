"""Join stored critic outcome labels to subsequently executed robot commands, on training families only."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

COLLECTIONS = {'A': 'critic_diverse_A_v1', 'B': 'critic_formal_vlm_B_v1',
               'D': 'natural_contact_D_v1', 'Cc': 'paired_control_C_v1',
               'En': 'open_compact_E_v1', 'Ec': 'open_compact_E_v1'}
MAC_BATCHES = ('two_slot_v2', 'two_slot_first_contact_v1', 'two_slot_seated_withdraw_v1',
               'two_slot_pair_order_v1', 'two_slot_right_entry_v1')


def read_json(path):
    return json.loads(path.read_text())


def candidate_mask(data):
    active = data['active_mask'].astype(bool)
    keep = data['useful'].astype(bool) & data['progress_valid'].astype(bool)
    keep &= ~np.any(data['violation'].astype(bool) & active, axis=1)
    if 'condition_known' in data:
        need = data['predicate_active'].astype(bool)
        known = data['condition_known'].astype(bool)
        keep &= np.all(~need | known, axis=(1, 2))
        keep &= ~np.any(data['condition_events'].astype(bool) & need & known, axis=(1, 2))
    return keep


def windows_folder(row, windows):
    b = row['batch']
    families = windows / COLLECTIONS[b] / 'families'
    if b in ('En', 'Ec'):
        family, stage, mode = row['root_id'].split('-')
        return families / family / stage / mode
    if b == 'Cc':
        return windows / COLLECTIONS[b] / 'controlled/families' / row['episode'] / row['original_stage']
    return families / (row['geometry'] if b == 'A' else row['episode']) / row['original_stage']


def build(organized, windows, mac, f_source, output):
    output.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(s) for s in (organized/'training_data/native_critic/manifests/train.jsonl').read_text().splitlines()]
    mac_index = defaultdict(list)
    for batch in MAC_BATCHES:
        for path in (mac/batch).glob('**/roots/*/root.json'):
            mac_index[path.parent.name].append(path.parent)
    f_orders = {e['case_id']: e for e in read_json(f_source/'registry.json')['cases']}
    e_orders = {e['family']: e for e in read_json(windows/'open_compact_E_v1/protocol.json')['families']}
    summary = defaultdict(Counter)
    windows_out, index = [], []
    for r in rows:
        if r['split'] != 'train' or r['original_use'] not in ('joint_fit', 'joint_fit_overlay'):
            continue
        b, rid = r['batch'], r['root_id']
        stats = summary[b]
        stats['input_roots'] += 1
        with np.load(organized/r['object'], allow_pickle=False) as data:
            ks = np.flatnonzero(candidate_mask(data))
        stats['label_selected_candidates'] += len(ks)
        if not len(ks):
            continue
        stats['label_selected_roots'] += 1
        stage_prompt, order_prompt = r.get('policy_prompt'), None
        if b == 'G':
            paths = mac_index[rid]
            hits = []
            for folder in paths:
                with np.load(folder/'proposals.npz') as q:
                    if np.array_equal(q['seeds'], r['candidate_seeds']):
                        hits.append(folder)
            if not hits:
                raise ValueError('Missing registered Mac source for '+rid)
            folder = hits[0]
            meta = read_json(folder/'root.json')
            assert meta['split'] == 'train'
            order_prompt = meta['language']
            decision = folder.parents[1]/'episodes'/meta.get('episode_id', r['episode'])/meta.get('root_kind', '')/'decision.json'
            if decision.is_file():
                stage_prompt = read_json(decision).get('prompt')
            folder_label = folder.relative_to(mac).as_posix()
        elif b == 'F':
            root_no = int(rid.rsplit('-r', 1)[1])
            folder = f_source/'episodes'/r['episode']/'roots'/str(root_no)
            order = f_orders[r['episode']]
            assert order['split'] == 'train'
            order_prompt = order['language']
            folder_label = 'multistage_joint_critic_v1/markerless_f/'+folder.relative_to(f_source).as_posix()
        else:
            folder = windows_folder(r, windows)
            folder_label = folder.relative_to(windows).as_posix()
            if b == 'A':
                with np.load(folder/'observation.npz',allow_pickle=False) as obs:
                    stage_prompt = str(obs['prompt'].item())
            if b in ('En','Ec'):
                order_prompt = e_orders[r['geometry']]['prompt']
        if not (stage_prompt or order_prompt):
            raise ValueError('Missing language for '+rid)
        kept = 0
        for k in ks.tolist():
            suffix = ('candidate_' if b == 'G' else 'c')+str(k)+'/actions.npz'
            with np.load(folder/suffix, allow_pickle=False) as data:
                commands = data['applied'][:10].astype(np.float32)
            if commands.shape[0] < 10:
                stats['short_excluded'] += 1
                continue
            if commands.shape != (10,7) or not np.isfinite(commands).all():
                raise ValueError('Invalid applied commands for '+r['uid'])
            index.append(dict(sample=len(windows_out), uid=r['uid'], root_id=rid,
                              candidate=k, kind=r['kind'], batch=b, family_group=r['family_group'],
                              parent_root=r.get('parent_root') or r['uid'], episode=r['episode'],
                              object=r['object'], stage=r['stage'], label_domain=r['label_domain'],
                              scope='all_known_active_predicates' if b=='F' else 'recorded_active_object_falls',
                              order_prompt=order_prompt, stage_prompt=stage_prompt,
                              source_actions=folder_label+'/'+suffix))
            windows_out.append(commands)
            kept += 1
        stats['exported_candidates'] += kept
        stats['exported_roots'] += bool(kept)
    np.savez_compressed(output/'actions10.npz', actions=np.stack(windows_out))
    (output/'branches.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in index))
    (output/'inventory.json').write_text(json.dumps(summary,indent=2)+'\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('windows',type=Path,help='Windows source directory containing critic_diverse_A_v1 etc.')
    p.add_argument('mac',type=Path,help='Extracted parent directory of the five GCP two-slot collections.')
    p.add_argument('f_source',type=Path,help='markerless_f directory with both F training archives and registry.')
    p.add_argument('--organized',type=Path,default=Path(__file__).resolve().parents[2])
    p.add_argument('--output', required=True, type=Path)
    args=p.parse_args()
    build(args.organized,args.windows,args.mac,args.f_source,args.output)
