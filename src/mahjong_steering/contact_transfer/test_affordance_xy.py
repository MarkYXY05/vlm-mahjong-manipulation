"""No MuJoCo/model fitting: geometric contracts plus actual frozen residual calls."""
from pathlib import Path
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
import affordance_xy as a

CTRL=dict(use_delta=True,input_min_xy=[-1,-1],input_max_xy=[1,1],
          output_min_xy_m=[-.05,-.05],output_max_xy_m=[.05,.05])


def cams(t=0.,rotation=None):
    c=dict(camera_xyz=[0,0,1],camera_to_world=np.eye(3).tolist() if rotation is None else rotation,
           vertical_fov_deg=90.,image_hw=[256,256],table_xyz=[0,0,0],time_s=t)
    return {'fixed':c,'wrist':dict(c)}


def answer(u=383.5,du=-40.,edge='b_right'):
    return dict(stage='compact',target_instances=[edge],allowed_move=[edge],
        contact=dict(view='fixed',u=u,v=383.5),direction=dict(du=du,dv=0),
        protected=['incoming','a_left','a_right','b_left','b_right'])


class ContactTests(unittest.TestCase):
    def make(self):
        g=a.ContactGuide();self.assertTrue(g.update_answer(answer(),cams(),0.,0.)['valid']);return g

    def step(self,g,pad=(0,0,.05),width=.07,t=0.,proposal=None,**kwargs):
        p=np.array([0,0,.17,.31,-.24,.08,.8]) if proposal is None else np.asarray(proposal)
        return g.apply(p,pad_world_m=pad,gripper_width_m=width,time_s=t,controller=CTRL,method='geometric',**kwargs)

    def test_display_rotation_projection_and_arrow_sign(self):
        np.testing.assert_allclose(a.project_top(dict(u=383.5,v=383.5),cams()['fixed'],0.),[0,0,.04],atol=1e-12)
        left=a.project_top(dict(u=343.5,v=383.5),cams()['fixed'],0.)
        right=a.project_top(dict(u=423.5,v=383.5),cams()['fixed'],0.)
        self.assertGreater(left[0],0);self.assertLess(right[0],0)
        r=[[0,-1,0],[1,0,0],[0,0,1]]
        rotated=a.project_top(dict(u=343.5,v=383.5),cams(rotation=r)['fixed'],0.)
        np.testing.assert_allclose(rotated[:2],[0,left[0]],atol=1e-12)

    def test_explicit_intrinsics_matches_fov(self):
        c=cams()['fixed'];c=dict(c,intrinsic_matrix=[[128,0,127.5],[0,128,127.5],[0,0,1]])
        p=dict(u=300,v=400)
        np.testing.assert_allclose(a.project_top(p,c,0),a.project_top(p,cams()['fixed'],0),atol=1e-12)

    def test_projection_rejects_hidden_outside_and_upward(self):
        for p in [dict(u=1,v=1,visible=False),dict(u=999,v=10),dict(u=380,v=380,surface='side')]:
            with self.assertRaises(a.ProjectionError):a.project_top(p,cams()['fixed'],0.)
        c=dict(cams()['fixed'],camera_to_world=np.diag([1,-1,-1]).tolist())
        with self.assertRaises(a.ProjectionError):a.project_top(dict(u=383,v=383),c,0.)

    def test_explicit_destination_same_view(self):
        g=a.ContactGuide();v=answer();v['target_point']=dict(view='fixed',u=350,v=383.5)
        self.assertTrue(g.update_answer(v,cams(),0.,0.)['valid'])
        np.testing.assert_allclose(g.destination_world_m,a.project_top(v['target_point'],cams()['fixed'],0.))
        v['target_point']['view']='wrist'
        self.assertFalse(a.ContactGuide().update_answer(v,cams(),0.,0.)['valid'])

    def test_motion_target_and_refresh_preserve_phase(self):
        g=self.make();self.step(g,t=0.);self.step(g,width=.035,t=.05)
        self.assertEqual(g.phase,'translate');old=g.destination_world_m.copy()
        r=g.update_answer(answer(u=375,du=-30),cams(.1),0.,.1)
        self.assertTrue(r['preserved_motion_goal']);self.assertFalse(r['needs_preposition'])
        self.assertEqual(g.phase,'translate');np.testing.assert_array_equal(g.destination_world_m,old)
        _,d=self.step(g,width=.035,t=.1)
        self.assertGreater(d['target_world_m'][0],g.contact_world_m[0])

    def test_measured_opening_releases_without_changing_other_channels(self):
        g=self.make();self.step(g,t=0.);self.step(g,width=.035,t=.05)
        p=np.array([.2,-.4,.7,-.3,.2,.1,-1.])
        self.step(g,width=.045,t=.1,proposal=p)
        out,d=self.step(g,width=.050,t=.15,proposal=p)
        self.assertEqual(g.phase,'released');np.testing.assert_array_equal(out,p);self.assertFalse(d['active'])
        g.update_answer(answer(),cams(.2),0.,.2)
        out,d=self.step(g,width=.07,t=.2,proposal=p)
        np.testing.assert_array_equal(out,p)

    def test_same_edge_short_occlusion_retains_fixed_world_then_expires(self):
        g=self.make();old=g.destination_world_m.copy();v=answer();v['contact']=None
        d=g.update_answer(v,cams(.5),0.,.5)
        self.assertFalse(d['valid']);self.assertTrue(d['using_cached_target'])
        np.testing.assert_array_equal(g.destination_world_m,old)
        _,d=self.step(g,t=.5);self.assertTrue(d['using_cached_target']);self.assertTrue(d['active'])
        _,d=self.step(g,t=2.1);self.assertFalse(d['active'])

    def test_new_edge_never_inherits_hidden_contact(self):
        g=self.make();v=answer(edge='b_left');v['contact']=None
        d=g.update_answer(v,cams(.1),0.,.1);self.assertFalse(d['valid']);self.assertIsNone(g.contact_world_m)

    def test_geometric_cap_is_delta_from_proposed(self):
        g=self.make();p=np.array([1.,1.,.7,-.3,.2,.1,-1.])
        out,d=self.step(g,pad=(.1,.1,.09),proposal=p)
        self.assertLessEqual(np.linalg.norm((out[:2]-p[:2])*.05),.025+1e-12)
        np.testing.assert_array_equal(out[2:],p[2:]);self.assertEqual(d['max_correction_m'],.025)
        self.assertTrue(d['residual']['correction_capped'])

    def test_external_current_target_and_inactive_velocity(self):
        g=a.ContactGuide();p=np.zeros(7)
        g.apply(p,pad_world_m=[0,0,.1],gripper_width_m=.07,time_s=0,controller=CTRL,method='raw',external_active=False)
        _,d=g.apply(p,pad_world_m=[.01,0,.1],gripper_width_m=.07,time_s=.05,controller=CTRL,method='geometric',phase='insert_place',external_target_world_m=[.03,0,.04])
        np.testing.assert_allclose(d['input_8d'][3:5],[.2,0],rtol=1e-6)
        _,d=g.apply(p,pad_world_m=[.011,0,.1],gripper_width_m=.07,time_s=.1,controller=CTRL,method='geometric',phase='insert_regrasp',external_target_world_m=[-.02,0,.04])
        self.assertEqual(d['target_world_m'],[-.02,0,.04])

    def test_withdraw_release_raw_and_snapshot(self):
        g=self.make();state=g.snapshot();p=np.arange(7)*.1
        out,d=self.step(g,proposal=p,phase='withdraw');np.testing.assert_array_equal(out,p)
        g.restore(state);self.assertEqual(g.phase,'align')
        out,d=self.step(g,proposal=p,released=True);np.testing.assert_array_equal(out,p)

    def test_actual_linear_and_mlp_call_original_apply_once_no_geometry(self):
        module=a.residual_api();base=Path(__file__).resolve().parents[2]/'models'
        for name,file in [('linear','grasp-outcome-linear8.npz'),('mlp','grasp-outcome-mlp512.npz')]:
            policy=module.ResidualPolicy.load(base/file);g=a.ContactGuide();p=np.array([.2,-.1,.8,.1,-.2,.4,.9])
            x=module.make_input([.01,.02,.07],[.03,-.01,.04],p,1.)
            expected,_=policy.apply(p,x,CTRL,max_correction_m=.025)
            with patch.object(a,'geometric_projection',side_effect=AssertionError('No geometry on learned arm')), patch.object(policy,'apply',wraps=policy.apply) as original_call:
                out,d=g.apply(p,pad_world_m=[.01,.02,.07],gripper_width_m=.04,time_s=1.,controller=CTRL,method=name,policy=policy,phase='pick',external_target_world_m=[.03,-.01,.04])
            self.assertEqual(original_call.call_count,1)
            np.testing.assert_array_equal(out,expected);np.testing.assert_array_equal(out[2:],p[2:])
            self.assertFalse(d['geometric_projection_used']);self.assertEqual(len(d['input_8d']),8)

    def test_camera_pair_reads_only_current_native_calibration(self):
        poses=np.array([[.1,.2,1.2],[.2,.3,.9]])
        rotations=np.stack([np.eye(3),np.array([[0,-1,0],[1,0,0],[0,0,1]])])
        model=SimpleNamespace(camera_name2id=lambda name: {'agentview':0,'robot0_eye_in_hand':1}[name],cam_fovy=np.array([45.,60.]))
        data=SimpleNamespace(cam_xpos=poses,cam_xmat=rotations.reshape(2,9),time=7.25)
        raw=SimpleNamespace(camera_names=['agentview','robot0_eye_in_hand'],camera_heights=[256,128],camera_widths=[256,320],table_offset=[0,0,.8])
        env=SimpleNamespace(sim=SimpleNamespace(model=model,data=data),env=raw)
        pair=a.camera_pair(env)
        self.assertEqual(pair['fixed']['image_hw'],[256,256]);self.assertEqual(pair['wrist']['image_hw'],[128,320])
        self.assertEqual(pair['fixed']['time_s'],7.25)
        np.testing.assert_array_equal(pair['wrist']['camera_to_world'],rotations[1])
        poses[0,0]=999
        self.assertEqual(pair['fixed']['camera_xyz'][0],.1)

    def test_projection_matches_original_on_archived_native_camera(self):
        base=Path(__file__).resolve().parents[2]
        path=Path(__file__).resolve().parent/'fixtures/development-001-camera.json'
        cal=json.loads(path.read_text())
        module=a._original_module('shared_pick','two_slot/runtime/shared_pick.py')
        compared=0
        for u in (240.,320.,384.,448.,520.):
            for v in (320.,384.,448.,520.):
                point=dict(visible=True,u=u,v=v)
                try: expected=module.pixel_at_top(point,cal,.04,module.ApproachConfig())
                except module.PointUnavailable:
                    with self.assertRaises(a.ProjectionError):a.project_top(point,cal,cal['table_xyz'][2])
                    continue
                np.testing.assert_allclose(a.project_top(point,cal,cal['table_xyz'][2]),expected,atol=1e-14,rtol=0)
                compared+=1
        self.assertGreater(compared,0)

    def test_frozen_pinch_gate_does_not_invent_side_push_contact(self):
        g=self.make();p=np.array([0,0,-.2,0,0,0,-1.])
        self.step(g,pad=(0,0,.051),width=.07,t=0,proposal=p)
        self.step(g,pad=(0,0,.048),width=.07,t=.05,proposal=p)
        self.assertEqual(g.phase,'align')


if __name__=='__main__':unittest.main()
