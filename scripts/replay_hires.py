"""Re-run one stored episode in the simulator and capture a high-resolution render of every control step (for demo
clips). Same demo actions, seed, injector (same rng as generate.py / obstruct.py) and 30 N guard as the stored
episode; checks that the replay matches the stored head-x trace. Returns frames (T, H, W, 3) uint8."""
import json, os, sys
import h5py, numpy as np, gymnasium as gym
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "sim"))
import mani_skill.envs  # noqa: F401
from record import record_episode
import inject
from obstruct import Obstructed  # registers PegInsertionSideObstructed-v1
from mass import with_mass
GEN_TYPES = ["jam", "drop", "slip", "partial"]   # order used by generate.py for the injector rng
DEMOS = "data/demos/PegInsertionSide-v1/motionplanning"

class Grab:
    """Proxy env: every step also renders the human camera."""
    def __init__(self, env): self.env, self.frames = env, []
    @property
    def unwrapped(self): return self.env.unwrapped
    def reset(self, **k):
        r = self.env.reset(**k); return r
    def step(self, a):
        r = self.env.step(a); im = self.env.render(); im = im.cpu().numpy() if hasattr(im, "cpu") else np.asarray(im)
        self.frames.append(im[0][..., :3].astype(np.uint8)); return r

def replay(h5_path, width=1920, height=1080, cam_pose=None):
    with h5py.File(h5_path, "r") as f:
        did, seed, kind = int(f.attrs["demo_id"]), int(f.attrs["seed"]), str(f.attrs["failure_type"]); ms = float(f.attrs.get("mass_scale", 1.0))
        hx_ref = f["head_x"][:]; guard = float(f.attrs.get("guard_n", 30.0))
    meta = json.load(open(os.path.join(DEMOS, "trajectory.json"))); acts = h5py.File(os.path.join(DEMOS, "trajectory.h5"), "r")[f"traj_{did}"]["actions"][:]
    assert any(e["episode_id"] == did and e["episode_seed"] == seed for e in meta["episodes"])
    cfg = dict(width=width, height=height)
    if cam_pose is not None: cfg["pose"] = cam_pose
    env_id = "PegInsertionSideObstructed-v1" if kind == "obstructed" else "PegInsertionSide-v1"
    env = gym.make(env_id, obs_mode="rgb", control_mode="pd_joint_pos", sim_backend="cpu", render_backend="sapien_cpu",
                   render_mode="rgb_array", max_episode_steps=1000, sensor_configs=dict(width=128, height=128), human_render_camera_configs=cfg)
    if kind == "obstructed": inj = Obstructed(np.random.default_rng([did, 5, 5110]))
    else: inj = inject.make(kind, np.random.default_rng([did, GEN_TYPES.index(kind) + 1 if kind in GEN_TYPES else 0, 5110]))
    g = Grab(env); r = record_episode(g, acts, seed, 2, injector=with_mass(inj, ms), guard_n=guard); env.close()
    dev = float(np.abs(r["head_x"] - hx_ref).max()) if len(r["head_x"]) == len(hx_ref) else float("inf")
    return np.stack(g.frames), r, dev
