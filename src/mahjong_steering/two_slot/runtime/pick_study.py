"""Paired, original-size tile development trials. Score only pre-execution geometry."""
import argparse
import json
from pathlib import Path

import numpy as np

CONDITIONS = ('A', 'B', 'C-first', 'C-rank')


def stage_instruction(condition, original, physical):
    if condition == 'A':
        return original
    if physical['grasped'] and physical['lifted']:
        return 'Place the held mahjong tile on the marked spot.'
    return 'Pick up the upright mahjong tile.'


def choose(condition, env, monitor, actor, observation, layout_seed, decision, physical, prefix):
    from policy_io import sample_seed
    k = 4 if condition.startswith('C-') else 1
    seeds = [sample_seed(layout_seed, decision, i) for i in range(k)]
    trials = [actor.infer(observation, seed) for seed in seeds]
    chunks = np.stack([trial[0] for trial in trials])
    scores = np.zeros(k)
    extra = {}
    if k == 4 and not physical['grasped']:
        ctrl = env.robots[0].controller
        if not ctrl.use_delta:
            raise ValueError('Expected native OSC delta actions')
        target = np.asarray(env.sim.data.body_xpos[monitor.bodies[0]]).copy()
        pads = [np.mean(env.sim.data.geom_xpos[sorted(ids)], axis=0) for ids in monitor.pad_ids]
        start = np.mean(pads, axis=0)
        # Nominal world-frame OSC displacement proxy, not a simulated outcome.
        a = np.clip(chunks[:, :prefix, :3], ctrl.input_min[:3], ctrl.input_max[:3])
        delta = ctrl.output_min[:3] + (a-ctrl.input_min[:3]) * (
            (ctrl.output_max[:3]-ctrl.output_min[:3])/(ctrl.input_max[:3]-ctrl.input_min[:3]))
        if np.linalg.norm(target[:2]-start[:2]) > .025:
            target[2] += .035
        scores = -np.linalg.norm(start + delta.sum(axis=1) - target, axis=1)
        extra = dict(pad_center=start, aim=target)
    i = int(np.argmax(scores)) if condition == 'C-rank' else 0
    return chunks[i], trials[i][1], seeds[i], dict(candidate=i, candidates=chunks, seeds=seeds,
                   scores=scores, inference_seconds=sum(t[2] for t in trials), **extra)


def main():
    from gate_runner import run
    parser = argparse.ArgumentParser()
    parser.add_argument('--registry', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--url', default='ws://127.0.0.1:8036')
    parser.add_argument('--layout', choices=['pair%02d'%n for n in range(1,9)])
    args = parser.parse_args()
    if any(args.out.glob('*/episodes/*pick125-*')):
        parser.error('This directory contains 1.25x trials. Use a separate output directory for 1x trials.')
    registry = json.loads(args.registry.read_text())
    entries = [e for e in registry['entries'] if e['gate']==2]
    if len({e['layout_id'] for e in entries}) != 8 or len(entries)!=8:
        raise ValueError('Expected eight distinct pilot layouts')
    for e in entries:
        if args.layout and args.layout!=e['layout_id']:
            continue
        for condition in CONDITIONS:
            root = args.out/condition
            root.mkdir(parents=True, exist_ok=True)
            entry = dict(e, tile_scale=1.0, pick_condition=condition)
            base = 'pick100-{}-{}'.format(condition,e['layout_id'])
            existing = sorted((root/'episodes').glob(base+'-*/result.json'))
            if any(json.loads(p.read_text())['status'] in ('FAILED','SUCCESS') for p in existing):
                continue
            if list((root/'episodes').glob('.'+base+'-*.pending')):
                raise RuntimeError('Archive incomplete attempt before retry: '+base)
            episode = run(entry,registry,root,args.url,base+'-{:02d}'.format(len(existing)+1))
            if episode['status']=='ERROR':
                raise SystemExit(2)


if __name__=='__main__':
    main()
