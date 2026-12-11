"""Register the geometry eligibility of required pickups before sampling any test actions."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


def row_geometry(footprints, axis):
    """Return actual signed face gaps when two flanks bracket the target in the same row."""
    pts = np.asarray(footprints, dtype=float)
    axis = np.asarray(axis, dtype=float)
    if (pts.ndim != 3 or pts.shape[0] != 3 or pts.shape[1] < 3 or pts.shape[2] != 2
            or not np.isfinite(pts).all() or axis.shape != (2,)
            or not np.isfinite(axis).all() or np.linalg.norm(axis) < 1e-9):
        raise ValueError('Need three finite XY footprints and a row axis')
    axis = axis / np.linalg.norm(axis)
    along = pts @ axis
    depth = pts @ np.array([-axis[1], axis[0]])
    centers = (along.min(1) + along.max(1)) / 2
    left, right = sorted((1, 2), key=lambda i: centers[i])
    gaps = [along[0].min() - along[left].max(), along[right].min() - along[0].max()]
    overlap = [min(depth[0].max(), depth[i].max()) - max(depth[0].min(), depth[i].min()) for i in (left, right)]
    return dict(bracketed=bool(centers[left] < centers[0] < centers[right] and min(overlap) >= 0),
                face_gaps_m=list(map(float, gaps)), depth_overlap_m=list(map(float,overlap)))


def unique_axes(vectors):
    vectors=np.asarray(vectors,dtype=float)
    norms=np.linalg.norm(vectors,axis=1)
    vectors=vectors[norms>1e-10]/norms[norms>1e-10,None]
    vectors*=np.sign(vectors[np.arange(len(vectors)),np.argmax(np.abs(vectors),axis=1)])[:,None]
    return np.unique(vectors.round(12),axis=0)


class NativeHandClearances:
    """Signed separating-axis margins for the Panda collision hulls against both actual tile boxes."""
    def __init__(self,env,monitor):
        from itertools import product
        from scipy.spatial import ConvexHull
        from scenes_f import IDS
        self.sim=env.sim;model=self.sim.model;self.hands={}
        self.tiles={IDS[index]:g for g,index in monitor.geom_to_tile.items()}
        for g in self.tiles.values():
            if model.geom_type[g]!=6:raise ValueError('Survey expects native tile collision boxes')
        for g in monitor.hand_geoms:
            if not (model.geom_contype[g] or model.geom_conaffinity[g]):continue
            if model.geom_type[g]==6:
                verts=np.array(list(product((-1,1),repeat=3)))*model.geom_size[g]
                normals=edges=np.eye(3)
            elif model.geom_type[g]==7:
                mid=model.geom_dataid[g];offset=model.mesh_vertadr[mid]
                vertices=model.mesh_vert[offset:offset+model.mesh_vertnum[mid]].astype(float)
                hull=ConvexHull(vertices);verts=vertices[hull.vertices]
                normals=unique_axes(hull.equations[:,:3])
                facets=vertices[hull.simplices]
                edges=unique_axes((facets-np.roll(facets,1,axis=1)).reshape(-1,3))
            else:raise ValueError('Unexpected physical hand shape')
            self.hands[g]=verts,normals,edges

    def at(self,flanks):
        model=self.sim.model;data=self.sim.data
        margins={r:float('inf') for r in flanks}
        for g,(local,face,edge) in self.hands.items():
            orient=data.geom_xmat[g].reshape(3,3).T
            vertices=local@orient+data.geom_xpos[g];normals=face@orient;edges=edge@orient
            for role in flanks:
                t=self.tiles[role];tile_axes=data.geom_xmat[t].reshape(3,3).T
                axes=np.vstack((normals,tile_axes,np.cross(edges[:,None,:],tile_axes[None,:,:]).reshape(-1,3)))
                norm=np.linalg.norm(axes,axis=1);axes=axes[norm>1.e-9]/norm[norm>1.e-9,None]
                hand=(vertices-data.geom_xpos[t])@axes.T
                radius=np.abs(axes@tile_axes.T)@model.geom_size[t]
                gap=float(np.maximum(hand.min(0)-radius,-radius-hand.max(0)).max())
                margins[role]=min(margins[role],gap)
        return margins


def assess_fixture(pick):
    """Each approach supplies signed separating margins from the physical collision shapes to both flanks over the full pickup sweep."""
    if not pick.get('fixture_id') or not pick.get('target') or not isinstance(pick.get('rows'),list):
        raise ValueError('Missing pickup state, target or surveyed rows')
    measurements = []
    for row in pick['rows']:
        objects = [pick['target'], *row['flanks']]
        if len(set(objects)) != 3 or len(objects) != 3:
            raise ValueError('Target and two distinct flanks are required')
        measurements.append(dict(flanks=row['flanks'], **row_geometry(row['footprints_xy_m'], row['row_axis_xy'])))
    indices = [i for i, r in enumerate(measurements) if r['bracketed']]
    if not indices:
        return dict(status='eligible', reason='pickup_outside_flanked_row', rows=measurements)
    paths = pick.get('allowed_sweeps', [])
    checked = []
    for path in paths:
        if path.get('fixture_id') != pick['fixture_id'] or path.get('target') != pick['target'] or not path.get('source'):
            raise ValueError('Sweep must identify its calibration source, target and exact fixture')
        # Distances are from the union of physical hand/finger collision geoms to each flank.
        # A front/back approach may clear the flanks even if the gaps along the row are tiny.
        phases = path.get('phases', [])
        times = np.asarray(path.get('sample_times_s', []), dtype=float)
        order = [s for k,s in enumerate(phases) if k == 0 or s != phases[k-1]]
        complete = (order == ['entry', 'pinch', 'lift'] and times.shape == (len(phases),)
                    and np.isfinite(times).all() and np.all(np.diff(times) > 0)
                    and np.max(np.diff(times)) <= .00200001)
        if not complete:
            checked.append(dict(source=path['source'], status='incomplete'))
            continue
        by_role = path.get('clearance_m_by_flank', {})
        roles = {role for i in indices for role in measurements[i]['flanks']}
        if any(role not in by_role or len(by_role[role]) != len(phases) for role in roles):
            raise ValueError('Clearances must cover both flanks through entry, pinch and lift')
        minima = {role: min(float(z) for z in by_role[role]) for role in roles}
        if any(not all(math.isfinite(float(v)) for v in by_role[role]) for role in roles):
            raise ValueError('Non-finite signed mesh distance')
        checked.append(dict(source=path['source'], status='clear' if min(minima.values()) > 0 else 'contact',
                            minimum_signed_clearance_m=minima))
    if any(p['status']=='clear' for p in checked):
        reason='registered_contact_free_pickup';status='eligible'
    elif checked and all(p['status']=='contact' for p in checked):
        reason='insufficient_clearance_on_registered_approaches';status='exclude'
    else:
        reason='middle_pick_clearance_unverified';status='hold'
    return dict(status=status, reason=reason, rows=measurements, sweeps=checked)


def assess_opening(fixture):
    """Check a predeclared side-push path, including finger entry and outward travel."""
    gap=float(fixture['initial_gap_m']);insert=float(fixture['required_insert_width_m'])
    if not fixture.get('fixture_id') or not np.isfinite([gap,insert]).all() or insert<=0:
        raise ValueError('Missing opening fixture or valid measured gap/held width')
    if gap>=insert:
        return dict(status='eligible',reason='opening_not_required',gap_m=gap,insert_width_m=insert)
    checks=[]
    for route in fixture.get('allowed_push_routes',[]):
        if not route.get('source') or route.get('fixture_id')!=fixture['fixture_id'] or not route.get('steps'):
            checks.append(dict(status='incomplete'));continue
        room=gap;state='clear';visited=set()
        for step in route['steps']:
            role=step.get('outer_tile')
            if not role or role in visited:
                raise ValueError('Each outward travel allowance may be used only once per outer tile')
            visited.add(role)
            values=[step.get(k) for k in ('entry_width_m','minimum_nontarget_clearance_m',
                                          'outward_clear_travel_m','planned_outward_motion_m')]
            if any(v is None for v in values):state='incomplete';break
            entry,clear,travel,motion=map(float,values)
            if not np.isfinite([entry,clear,travel,motion]).all() or min(entry,travel)<0 or motion<=0:
                raise ValueError('Invalid approach or displacement measurement')
            # Entry width is the projected tool width at the intended contact height.
            # An independently surveyed exposed face can have zero intrusion into the original slot.
            if room<=entry or clear<=0 or travel<motion:state='blocked';break
            room+=motion
        if state=='clear' and room<insert:state='blocked'
        checks.append(dict(source=route['source'],status=state,reachable_gap_m=room))
    states=[r['status'] for r in checks]
    if 'clear' in states:status,reason='eligible','side_push_path_and_travel_available'
    elif states and all(s=='blocked' for s in states):status,reason='exclude','insufficient_entry_or_outward_room'
    else:status,reason='hold','side_push_clearance_unverified'
    return dict(status=status,reason=reason,gap_m=gap,insert_width_m=insert,routes=checks)


def register(cases,check_openings=True):
    admitted=[];excluded=[];seen=set()
    for case in cases:
        name=case['case_id']
        if name in seen:
            raise ValueError('Duplicate candidate ID: '+name)
        seen.add(name)
        evidence=[]
        if not isinstance(case.get('required_pickups'),list):
            evidence.append(dict(status='hold',reason='required_pickups_not_surveyed'))
        else:
            for p in case['required_pickups']:
                try:
                    if not isinstance(p,dict):raise ValueError('Expected a pickup record')
                    evidence.append(dict(fixture_id=p.get('fixture_id'),target=p.get('target'),**assess_fixture(p)))
                except (KeyError,TypeError,ValueError,IndexError) as error:
                    evidence.append(dict(fixture_id=p.get('fixture_id') if isinstance(p,dict) else None,
                                         status='hold',reason='invalid_pickup_survey',detail=str(error)))
        openings=[]
        if check_openings:
            if not isinstance(case.get('required_openings'),list):
                openings.append(dict(status='hold',reason='opening_requirements_not_surveyed'))
            else:
                for fixture in case['required_openings']:
                    try:
                        openings.append(assess_opening(fixture))
                    except (TypeError,KeyError,ValueError) as error:
                        openings.append(dict(status='hold',reason='invalid_opening_survey',detail=str(error)))
        assessments=evidence+openings
        status=('exclude' if any(r['status']=='exclude' for r in assessments) else
                'hold' if any(r['status']=='hold' for r in assessments) else 'eligible')
        # Preserve the registered layout, instruction and family ID for the eventual test runner.
        row={k:v for k,v in case.items() if k not in ('required_pickups','required_openings')}
        row.update(status=status,pickups=evidence,openings=openings)
        (admitted if status=='eligible' else excluded).append(row)
    return dict(eligible=admitted,not_enrolled=excluded)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('survey',type=Path,help='Pre-action fixture geometry and allowed pickup sweeps')
    parser.add_argument('output',type=Path,help='Directory for independently usable manifests')
    args=parser.parse_args()
    cases=json.loads(args.survey.read_text())['cases']
    if any(r['split']!='test' for r in cases):
        raise ValueError('Formal enrollment accepts only candidates already reserved for test')
    result=register(cases);args.output.mkdir(parents=True,exist_ok=True)
    for name,rows in [('test_manifest',result['eligible']),('not_enrolled',result['not_enrolled'])]:
        dest=args.output/(name+'.json');part=dest.with_suffix('.tmp')
        part.write_text(json.dumps(dict(split='test',cases=rows),ensure_ascii=False,indent=2)+'\n');part.replace(dest)


if __name__=='__main__':
    main()
