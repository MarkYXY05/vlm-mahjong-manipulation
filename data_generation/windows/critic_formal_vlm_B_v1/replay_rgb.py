"""Defer unconsumed image rendering during a known open-loop reset prefix only."""
def cached_cameras(env,obs):
    saved={}
    for name in ('agentview_image','robot0_eye_in_hand_image'):
        channel=env.env._observables[name]
        previous=channel._sensor
        saved[name]=previous
        channel._sensor=lambda cache,frame=obs[name]:frame
        channel._sensor.__modality__=previous.__modality__
    return saved

def restore_cameras(env,saved):
    for name,fn in saved.items():env.env._observables[name]._sensor=fn
