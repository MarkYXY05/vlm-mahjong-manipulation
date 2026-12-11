"""Reconstruct a real three-tile policy query, including its history, for paired continuations."""
import json
from pathlib import Path
import numpy as np

from gate_runner import setup
from policy_io import prepare_observation


def read_json(path):
    return json.loads(Path(path).read_text())


def replay_query(episode, decision, on_frame=None, *, frame_index=None):
    """Caller owns the returned environment. Fail closed on an archive or observation mismatch."""
    path = Path(episode)
    receipt = read_json(path / "result.json")
    if receipt["status"] not in ("SUCCESS", "FAILED"):
        raise ValueError("Cannot branch an incomplete trial")
    result = receipt["result"]
    if result.get("condition") not in ("gap_direct", "gap_overhead", "gap_xy_live", "gap_xy_measured", "gap_vlm_withdraw") or result.get("gate") != 3:
        raise ValueError("Expected the three-tile from-reset development actor")
    rec = None if decision is None else read_json(path / "decisions" / ("{:06d}.json".format(decision)))
    with np.load(path / "trajectory.npz", allow_pickle=False) as archive:
        frame = len(archive["sim_seconds"])-1 if rec is None else rec["frame_index"]
        if frame_index is not None:
            if decision is not None or not 0 <= frame_index <= frame:
                raise ValueError("Requested physical frame is outside the recorded episode")
            frame=frame_index
        actions = archive["actions"][:frame+1]
        states = archive["sim_state"][:frame+1]
        phases = archive["phase"][:frame+1]
    np.random.seed(result["seed"])
    env, obs, mon, spec = setup(result)
    start = float(env.sim.data.time)
    try:
        refresh_at = {result["pick_handoff"]["frame_index"]}
        if "insert_handoff" in result:
            refresh_at.add(result["insert_handoff"]["frame_index"])
        for i in range(frame+1):
            action = None if i == 0 else actions[i]
            if i:
                obs, _, _, _ = env.step(action.tolist())
            np.testing.assert_array_equal(env.get_sim_state(), states[i])
            if on_frame is not None:
                on_frame(obs, action, str(phases[i]), float(env.sim.data.time)-start,
                         mon.summary(), env.get_sim_state())
            if i in refresh_at:
                obs = env.env._get_observations(force_update=True)
        if rec is None:
            prompt = None
            with np.load(path / "frames" / ("{:06d}.npz".format(frame))) as original:
                for key in ("agentview_image","robot0_eye_in_hand_image","robot0_eef_pos","robot0_eef_quat","robot0_gripper_qpos"):
                    np.testing.assert_array_equal(original["obs/"+key],obs[key])
        else:
            prompt = rec["policy_obs"]["prompt"]
            inp = prepare_observation(obs, prompt)
            with np.load(path / "decisions" / ("{:06d}.npz".format(decision))) as original:
                for key in ("observation/state", "observation/image", "observation/wrist_image"):
                    np.testing.assert_array_equal(original["policy_obs/" + key], inp[key])
                np.testing.assert_array_equal(original["sim_state"], env.get_sim_state())
        trace = mon.arrays()
        with np.load(path / "physical_trace.npz", allow_pickle=False) as original:
            for key in trace:
                np.testing.assert_array_equal(trace[key], original[key][:len(trace["t"])])
        root = dict(layout_id=result["layout_id"], decision=decision, frame=frame,
                    elapsed_s=float(env.sim.data.time)-start, physics_control_frames=frame+1,
                    matched_physics_samples=len(trace["t"]), exact_two_images_and_state=True,
                    prompt=prompt)
        return env, obs, mon, spec, start, root
    except BaseException:
        env.close()
        raise
