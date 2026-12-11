"""Image-only two-slot annotation and calibrated, markerless goal estimates."""
import copy
import json
from pathlib import Path

import numpy as np

OBJECT_IDS = ('incoming', 'a_left', 'a_right', 'b_left', 'b_right')
ANCHORS = OBJECT_IDS[1:]
PAIRS = {'a': ('a_left', 'a_right'), 'b': ('b_left', 'b_right')}
LOCALIZATION_SCHEMA = 'markerless_two_slot_localization_v1'


def question(instruction):
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError('A visible-task instruction is required')
    return (
        'Observe this unmarked 768 by 768 fixed-camera image of five upright mahjong tiles. '
        'There is one loose incoming tile and two pairs of standing anchor tiles, each surrounding a gap. '
        'Identify all FOUR anchor tiles as two pairs. Name the pair with the smaller displayed '
        'horizontal gap-center coordinate a, and the other pair b. Within each pair, left and right '
        'refer ONLY to displayed horizontal order, not robot coordinates. For each tile, point to '
        'the CENTER of its small horizontal TOP face, where its vertical centerline meets the top. '
        'Pixel origin is top-left; u increases right and v down, each in [0,767]. '
        'Also locate the loose incoming tile top if reliably visible. Do not infer occluded points. '
        'Read the instruction below and select the pair it designates from visible evidence. '
        'If the designation is ambiguous or cannot be determined, use selected_pair:null. '
        'A point can independently abstain with {"visible":false}. Return only one JSON object: '
        '{"incoming":{"visible":true,"u":NUMBER,"v":NUMBER},'
        '"anchors":{"a_left":{"visible":true,"u":NUMBER,"v":NUMBER},'
        '"a_right":{"visible":true,"u":NUMBER,"v":NUMBER},'
        '"b_left":{"visible":true,"u":NUMBER,"v":NUMBER},'
        '"b_right":{"visible":true,"u":NUMBER,"v":NUMBER}},'
        '"selected_pair":"a","selection_reason":"brief visible evidence"}. '
        'selected_pair may instead be "b" or JSON null. '
        '\nInstruction: ' + instruction.strip())


def validate_reply(reply):
    if not isinstance(reply, dict) or set(reply) - {'incoming','anchors','selected_pair','selection_reason'}:
        raise ValueError('Unexpected layout response fields')
    if not isinstance(reply.get('anchors'), dict) or set(reply['anchors']) != set(ANCHORS):
        raise ValueError('Exactly four named anchor points are required')
    if reply.get('selected_pair') not in ('a','b',None) or 'selected_pair' not in reply:
        raise ValueError('selected_pair must be a, b or explicit null')
    points = dict(reply['anchors'], incoming=reply.get('incoming'))
    for name, point in points.items():
        if not isinstance(point, dict) or type(point.get('visible')) is not bool:
            raise ValueError(name + ': explicit visible or abstention is required')
        if point['visible']:
            if set(point) != {'visible','u','v'} or any(type(point.get(k)) not in (int,float) for k in ('u','v')):
                raise ValueError(name + ': expected only visible/u/v')
            uv = np.asarray([point['u'],point['v']],float)
            if not np.isfinite(uv).all() or (uv < 0).any() or (uv > 767).any():
                raise ValueError(name + ': invalid displayed pixel')
        elif set(point) != {'visible'}:
            raise ValueError(name + ': abstention must not contain invented coordinates')
    mids = {}
    for pair, names in PAIRS.items():
        left, right = [points[k] for k in names]
        if left['visible'] and right['visible']:
            if left['u'] >= right['u']:
                raise ValueError('Anchor IDs disagree with displayed left/right order')
            mids[pair] = (left['u'] + right['u']) / 2
    if len(mids) == 2 and mids['a'] >= mids['b']:
        raise ValueError('Pair IDs disagree with displayed horizontal order')
    if not isinstance(reply.get('selection_reason',''),str):
        raise ValueError('selection_reason must be text')
    return copy.deepcopy(reply)


def request_layout(observation, instruction, inbox, evidence, timeout=600):
    """Use the deployed opaque image/question/response queue; no task poses enter it."""
    from shared_pick import current_session_point
    evidence = Path(evidence)
    evidence.mkdir(parents=True, exist_ok=True)
    answer = current_session_point(observation, inbox, evidence, timeout=timeout,
                                   question=question(instruction))
    valid = validate_reply(answer)
    (evidence / 'layout_response.json').write_text(json.dumps(valid,indent=2) + '\n')
    return valid


def project_world(point, camera, display_hw=None):
    """Project an estimated point with camera calibration, reversing native rows/cols."""
    h, w = camera['image_hw']
    xyz = np.asarray(camera['camera_to_world'],float).T @ (np.asarray(point,float)-camera['camera_xyz'])
    if not np.isfinite(xyz).all() or xyz[2] >= -1e-8:
        return None
    focal = .5*h / np.tan(np.deg2rad(camera['vertical_fov_deg'])/2)
    uv = np.array([(w-1)/2, (h-1)/2]) - focal*xyz[:2]/(-xyz[2])
    if display_hw is not None:
        dh, dw = display_hw
        uv = (uv+.5)*np.array([dw/w, dh/h])-.5
    return uv


def localize_layout(reply, calibration, approach_cfg):
    """Intersect each upright TOP ray at +40mm; route to pair midpoint on the table."""
    from shared_pick import pixel_at_top
    answer = validate_reply(reply)
    points = dict(answer['anchors'],incoming=answer['incoming'])
    estimates = {name: (pixel_at_top(point,calibration,.040,approach_cfg).tolist()
                        if point['visible'] else None) for name,point in points.items()}
    pair = answer['selected_pair']
    selected = list(PAIRS[pair]) if pair is not None else []
    ready = bool(selected and all(estimates[name] is not None for name in selected))
    goal = pixel = None
    if ready:
        xy = np.mean([estimates[name][:2] for name in selected],axis=0)
        goal = [float(xy[0]),float(xy[1]),float(calibration['table_xyz'][2])]
        pixel = project_world(goal,calibration,(768,768))
        pixel = None if pixel is None else pixel.tolist()
    return dict(schema=LOCALIZATION_SCHEMA, object_ids=list(OBJECT_IDS), points=points,
                selected_pair=pair, selected_anchor_ids=selected,
                anchor_top_world_estimates={k:estimates[k] for k in ANCHORS},
                incoming_top_world_estimate=estimates['incoming'], goal_world_estimate=goal,
                goal_pixel_display_768=pixel, selection_ready=ready,
                pickup_ready=estimates['incoming'] is not None,
                selection_reason=answer.get('selection_reason',''),
                display_hw=[768,768], tile_height_m=.040,
                goal_plane='table', table_height_world_m=float(calibration['table_xyz'][2]),
                source='current fixed RGB annotation plus camera/table calibration; no object truth')
