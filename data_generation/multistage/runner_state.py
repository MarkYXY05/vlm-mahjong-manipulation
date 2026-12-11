"""Native in-process branch snapshot plus portable numeric evidence."""
import copy
import random
import numpy as np


def portable(value):
    if isinstance(value, np.ndarray): return portable(value.tolist())
    if isinstance(value, np.generic): return portable(value.item())
    if isinstance(value, dict): return {str(k):portable(v) for k,v in value.items()}
    if isinstance(value, (list,tuple)): return [portable(v) for v in value]
    if isinstance(value,float) and not np.isfinite(value): return None
    if value is None or isinstance(value, (str,int,float,bool)): return value
    if hasattr(value, '__dict__'): return {'type':type(value).__name__, 'fields':portable(vars(value))}
    raise TypeError('Nonportable memory: '+type(value).__name__)


class NativeSnapshot:
    """Same live env only; restore integration, controller, observation, monitor and RNG."""
    def __init__(self, env, monitor, obs, history):
        import mujoco
        self.env=env; self.monitor=monitor; self.raw=env.env
        self.state_type=mujoco.mjtState.mjSTATE_INTEGRATION
        self.integration=np.empty(mujoco.mj_stateSize(env.sim.model._model,self.state_type))
        mujoco.mj_getState(env.sim.model._model,env.sim.data._data,self.integration,self.state_type)
        self.physics=env.sim.get_state().flatten().copy()
        r=self.raw.robots[0]
        self.controller=copy.deepcopy({k:v for k,v in vars(r.controller).items() if k!='sim'})
        self.robot=copy.deepcopy({k:v for k,v in vars(r).items() if k.startswith('recent_') or k=='torques'})
        self.gripper=r.gripper.current_action.copy()
        self.clock=copy.deepcopy({k:getattr(self.raw,k) for k in ('timestep','cur_time','done','_obs_cache') if hasattr(self.raw,k)})
        fields=('_time_since_last_sample','_current_delay','_current_observed_value','_sampled')
        self.observables={n:copy.deepcopy({k:getattr(o,k) for k in fields if hasattr(o,k)}) for n,o in self.raw._observables.items()}
        self.monitor_state=monitor.snapshot()
        self.obs=copy.deepcopy(obs); self.history=copy.deepcopy(history)
        self.numpy=np.random.get_state(); self.python=random.getstate()

    def restore(self):
        import mujoco
        env=self.env
        mujoco.mj_setState(env.sim.model._model,env.sim.data._data,self.integration,self.state_type)
        env.sim.forward()
        # Forward updates derived arrays; restore integration buffers a second time.
        mujoco.mj_setState(env.sim.model._model,env.sim.data._data,self.integration,self.state_type)
        r=self.raw.robots[0]
        for key,value in self.controller.items(): setattr(r.controller,key,copy.deepcopy(value))
        for key,value in self.robot.items(): setattr(r,key,copy.deepcopy(value))
        r.gripper.current_action=self.gripper.copy()
        for key,value in self.clock.items(): setattr(self.raw,key,copy.deepcopy(value))
        for name,fields in self.observables.items():
            for key,value in fields.items(): setattr(self.raw._observables[name],key,copy.deepcopy(value))
        self.monitor.restore(self.monitor_state)
        np.random.set_state(self.numpy); random.setstate(self.python)
        restored=env.sim.get_state().flatten()
        if not np.array_equal(restored,self.physics):
            raise RuntimeError('Native integration restoration changed saved physics')
        return copy.deepcopy(self.obs),copy.deepcopy(self.history)

    def evidence(self):
        state=self.monitor_state['accumulator']
        return portable(dict(controller=self.controller,robot_history=self.robot,
            gripper_action=self.gripper,task_clock=self.clock,observables=self.observables,
            monitor={k:v for k,v in state.items() if k!='records'},
            monitor_records=len(state['records']),numpy_rng=self.numpy,python_rng=self.python,
            restoration='same live environment; full MuJoCo integration plus controller, gripper, observables, task clock, history, monitor, RNG'))
