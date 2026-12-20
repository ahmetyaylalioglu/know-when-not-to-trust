"""Replay official ManiSkill PegInsertionSide-v1 motion-planning demos and record RGB + virtual F/T + proprio.

Data path: the motion planner (mplib) has no Windows wheel and SAPIEN no aarch64 wheel, so the official demos are
replayed instead of planned. The demo's pd_joint_pos actions are replayed open loop from the demo's seed on the CPU
simulator; failure injection (Day 2) perturbs these actions.

Signals per control step (20 Hz; sim 100 Hz):
  ft        (T, 6)  virtual wrist F/T: the wrench transmitted by the fixed joint between the flange (panda_link8)
                    and the hand, i.e. where a real wrist F/T sensor sits (PhysX get_link_incoming_joint_forces,
                    force then torque, in the hand joint frame). The simulator compensates the robot's own gravity,
                    so it reads ~0 N with an empty gripper and the peg's weight (0.19 kg, ~1.9 N) while carrying it,
                    like a tared sensor. The fingers' squeeze forces are internal and cancel.
                    Not used: PhysX contact reports (scene.get_contacts) carry the normal impulse only, without
                    friction, so a peg held by friction showed 0 N.
  peg_box_f (T, 3)  privileged: net contact force between peg and box (pairwise query), for analysis only
  qpos, qvel (T, 9) joint positions and velocities (7 arm + 2 finger joints)
  tau       (T, 9)  joint drive torque, clip(k (q_target - q) + d (qd_target - qd), +-limit), k 1000, d 100, limit 100.
                    The gravity / Coriolis part is compensated separately by the simulator, so tau is the load the
                    drives feel beyond gravity. sapien's get_qf() is 0 here and is not used.
  tau_passive (T, 9) gravity + Coriolis torque (compute_passive_force)
  gripper_width (T,) qpos[7] + qpos[8]
  tcp_pose  (T, 7)  position + quaternion (wxyz)
  phase     (T,)    0 approach, 1 grasp, 2 align/transport, 3 insert (rules below)
  success   (T,)    info["success"] per step
  rgb_base, rgb_hand (T_img, H, W, 3) uint8, every k-th step (k = 2: 10 Hz); img_steps gives their step indices
"""
import argparse, csv, json, os, time
import h5py, numpy as np, gymnasium as gym
import mani_skill.envs  # noqa: F401  (registers the envs)

def hand_index(px):
    return next(i for i, l in enumerate(px.links) if l.name.endswith("panda_hand"))


def drive_torque(px):
    J = px.active_joints
    q, qd = np.asarray(px.qpos), np.asarray(px.qvel)
    tgt = np.array([j.drive_target for j in J]).ravel(); vt = np.array([j.drive_velocity_target for j in J]).ravel()
    k = np.array([j.stiffness for j in J]); d = np.array([j.damping for j in J]); L = np.array([j.force_limit for j in J])
    return np.clip(k * (tgt - q) + d * (vt - qd), -L, L)


def phases(grip_cmd, peg_z, head_x):
    """approach until the gripper is told to close; grasp until the peg is 1 cm up; align until the peg head passes
    8 cm in front of the hole (head x in the hole frame; the planner stops ~10 cm in front, then pushes to ~0;
    success needs x >= -1.5 cm and the head inside the hole radius); then insert."""
    T = len(grip_cmd); ph = np.zeros(T, np.int8)
    close = np.flatnonzero(grip_cmd < 0)
    if len(close) == 0: return ph
    t0 = close[0]; ph[t0:] = 1
    lift = np.flatnonzero((peg_z > peg_z[0] + 0.01) & (np.arange(T) >= t0))
    if len(lift): ph[lift[0]:] = 2
    ins = np.flatnonzero((head_x > -0.08) & (ph == 2))
    if len(ins): ph[ins[0]:] = 3
    return ph


class Injector:
    """Failure injection hooks. after_reset may move the scene; action may change the demo action at step t.
    ctx: dict with the online phase flags closed / lifted / inserting and head_x, x0 (head x when insertion began)."""
    name = "nominal"; magnitude = 0.0; info = {}
    def after_reset(self, u): pass
    def action(self, t, a, ctx): return a


def record_episode(env, actions, seed, img_every=2, injector=None, guard_n=30.0):
    """Replay the demo actions from the demo seed. Guarded insertion (all episodes): once the wrist |F| exceeds
    guard_n newtons, the joint target of that step is held for the rest of the episode, as a force-limited
    insertion on a real robot would stop."""
    inj = injector or Injector()
    u = env.unwrapped
    obs, _ = env.reset(seed=seed)
    inj.after_reset(u)
    if inj.name != "nominal": obs = u.get_obs()            # the images must show the moved scene from step 0
    px = u.agent.robot._objs[0]; ih = hand_index(px)   # after reset: a reset can rebuild the scene and its objects
    keys = ["ft", "peg_box_f", "qpos", "qvel", "tau", "tau_passive", "gripper_width", "tcp_pose", "success",
            "peg_z", "head_x"]
    rec = {k: [] for k in keys}; rgb_b, rgb_h, img_steps, applied = [], [], [], []
    peg_z0 = float(u.peg.pose.p.numpy()[0, 2]); hold = None; guard_step = -1
    ctx = dict(closed=False, lifted=False, inserting=False, head_x=None, x0=None, t_lift=None, t_insert=None)
    for t, a in enumerate(actions):
        a = np.array(a, np.float32)
        if hold is not None: a = hold
        else: a = np.asarray(inj.action(t, a, ctx), np.float32)
        applied.append(a)
        obs, _, _, _, info = env.step(a)
        ft = np.asarray(px.get_link_incoming_joint_forces())[ih]
        rec["ft"].append(ft)
        if hold is None and guard_n and np.linalg.norm(ft[:3]) > guard_n: hold = a.copy(); guard_step = t
        rec["peg_box_f"].append(u.scene.get_pairwise_contact_forces(u.peg, u.box).numpy()[0])
        q = np.asarray(px.qpos); rec["qpos"].append(q); rec["qvel"].append(np.asarray(px.qvel))
        rec["tau"].append(drive_torque(px)); rec["tau_passive"].append(px.compute_passive_force(True, True))
        rec["gripper_width"].append(q[7] + q[8])
        tp = u.agent.tcp.pose; rec["tcp_pose"].append(np.r_[tp.p.numpy()[0], tp.q.numpy()[0]])
        rec["success"].append(bool(info["success"][0]))
        pz = float(u.peg.pose.p.numpy()[0, 2]); hx = float((u.box_hole_pose.inv() * u.peg_head_pose).p.numpy()[0, 0])
        rec["peg_z"].append(pz); rec["head_x"].append(hx)
        # online phase flags for the injectors (same rules as phases())
        if a[-1] < 0: ctx["closed"] = True
        if ctx["closed"] and not ctx["lifted"] and pz > peg_z0 + 0.01: ctx["lifted"] = True; ctx["t_lift"] = t
        if ctx["lifted"] and not ctx["inserting"] and hx > -0.08: ctx["inserting"] = True; ctx["t_insert"] = t; ctx["x0"] = hx
        ctx["head_x"] = hx
        if t % img_every == 0:
            sd = obs["sensor_data"]
            rgb_b.append(sd["base_camera"]["rgb"][0].numpy()); rgb_h.append(sd["hand_camera"]["rgb"][0].numpy()); img_steps.append(t)
    out = {k: np.asarray(v) for k, v in rec.items()}
    out["actions"] = np.asarray(applied, np.float32)
    out["phase"] = phases(out["actions"][:, -1], out["peg_z"], out["head_x"])
    out["rgb_base"] = np.stack(rgb_b).astype(np.uint8); out["rgb_hand"] = np.stack(rgb_h).astype(np.uint8)
    out["img_steps"] = np.asarray(img_steps); out["guard_step"] = np.int64(guard_step)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demos", default="data/demos/PegInsertionSide-v1/motionplanning")
    ap.add_argument("--out", default="data/nominal_day1")
    ap.add_argument("--n", type=int, default=10); ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--img", type=int, default=128); ap.add_argument("--img-every", type=int, default=2)
    ap.add_argument("--guard", type=float, default=30.0, help="guarded insertion threshold, N (0 = off)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    meta = json.load(open(os.path.join(a.demos, "trajectory.json"))); demo = h5py.File(os.path.join(a.demos, "trajectory.h5"), "r")
    cams = dict(width=a.img, height=a.img)
    env = gym.make("PegInsertionSide-v1", obs_mode="rgb", control_mode="pd_joint_pos", sim_backend="cpu",
                   render_backend="sapien_cpu", max_episode_steps=1000, sensor_configs=cams)
    rows = []
    for e in meta["episodes"][a.start:a.start + a.n]:
        t = time.time(); seed = e["episode_seed"]; acts = demo[f"traj_{e['episode_id']}"]["actions"][:]
        r = record_episode(env, acts, seed, a.img_every, guard_n=a.guard)
        name = f"ep_{e['episode_id']:05d}.h5"
        with h5py.File(os.path.join(a.out, name), "w") as f:
            for k, v in r.items():
                f.create_dataset(k, data=v, compression="gzip" if k.startswith("rgb") else None)
            f.attrs.update(dict(seed=seed, demo_id=e["episode_id"], failure_type="nominal", magnitude=0.0,
                                success=bool(r["success"][-1]), control_hz=20, img_every=a.img_every, source="replay:motionplanning"))
        row = dict(file=name, demo_id=e["episode_id"], seed=seed, failure_type="nominal", magnitude=0.0, steps=len(acts),
                   success_final=bool(r["success"][-1]), success_any=bool(r["success"].any()),
                   phase_steps="/".join(str(int((r["phase"] == p).sum())) for p in range(4)),
                   ft_force_max=float(np.linalg.norm(r["ft"][:, :3], axis=1).max()), guard_step=int(r["guard_step"]), sec=round(time.time() - t, 1))
        rows.append(row); print(json.dumps(row), flush=True)
    idx = os.path.join(a.out, "index.csv")
    with open(idx, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("saved", len(rows), "episodes to", a.out)


if __name__ == "__main__":
    main()
