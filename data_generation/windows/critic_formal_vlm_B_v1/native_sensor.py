import numpy as np
from policy_io import prepare_observation
def sensor(obs,env,prompt):
    inp=prepare_observation(obs,prompt);m=env.sim.model;d=env.sim.data
    ids=[m.camera_name2id(n) for n in ('agentview','robot0_eye_in_hand')]
    return dict(rgb=np.stack([obs[n][::-1,::-1].copy() for n in ('agentview_image','robot0_eye_in_hand_image')]),
                proprio=inp['observation/state'],camera_xyz=d.cam_xpos[ids].copy(),camera_rot=d.cam_xmat[ids].reshape(2,3,3).copy(),fov=m.cam_fovy[ids].copy())
