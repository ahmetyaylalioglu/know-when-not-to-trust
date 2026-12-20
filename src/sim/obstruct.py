"""'obstructed' failure (Day 2 decision): a burr / foreign object inside the hole.

PegInsertionSideObstructed-v1 is PegInsertionSide-v1 plus one small kinematic block (the obstruction), built with
the box and parked out of the way. The Obstructed injector moves it into the hole after reset: its entry face sits at
a fraction f (0.3-0.7) of the insertion stroke. In the hole frame the hole runs along x from -L (entrance) to +L, L
= peg half length, and a nominal insertion ends with the peg head near x = 0, so the face is at x = -L (1 - f).
The block fills the hole's cross-section minus 0.5 mm, so the peg enters part of the way and stops against it; the
wrist force rises until the 30 N guard holds the arm. Kept only if the guard fires and the episode fails.

New file on purpose: the main generation (generate.py, record.py, inject.py) was running when this was written.
Usage: python src/sim/obstruct.py --start 0 --n 500 --out data/day2_obstructed
"""
import argparse, csv, json, os, sys, time
import h5py, numpy as np, gymnasium as gym, sapien, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mani_skill.utils.registration import register_env
from mani_skill.utils.structs.pose import Pose
from mani_skill.envs.tasks.tabletop.peg_insertion_side import PegInsertionSideEnv
from mani_skill.utils import sapien_utils
from record import Injector, record_episode
from mass import with_mass

PARK = [0.0, -2.0, -1.0]            # out of the scene until an episode needs it
HALF_T = 0.004                      # half thickness of the obstruction along the hole axis, m


@register_env("PegInsertionSideObstructed-v1", max_episode_steps=100)
class PegInsertionSideObstructedEnv(PegInsertionSideEnv):
    def _load_scene(self, options: dict):
        super()._load_scene(options)
        r = float(self.box_hole_radii[0]) - 0.0005
        b = self.scene.create_actor_builder()
        b.add_box_collision(half_size=[HALF_T, r, r])
        # collision only, no visual: a visual block is seen through the hole from frame 0 (first-frame shortcut,
        # scene-cam AUROC 0.70, notes/day2/frames/obstruction_first_frame_diff.png); a real burr is not visible either
        b.initial_pose = sapien.Pose(PARK)
        self.obstruction = b.build_kinematic("obstruction")


class Obstructed(Injector):
    name = "obstructed"
    def __init__(self, rng):
        self.f = float(rng.uniform(0.3, 0.7)); self.magnitude = self.f; self.info = dict(depth_fraction=self.f)
    def after_reset(self, u):
        L = float(u.peg_half_sizes[0, 0])
        face = -L * (1 - self.f)
        hole = u.box_hole_pose; hp = sapien.Pose(hole.p.numpy()[0], hole.q.numpy()[0])
        p = hp * sapien.Pose([face + HALF_T, 0.0, 0.0])
        u.obstruction.set_pose(Pose.create_from_pq(torch.tensor(p.p[None], dtype=torch.float32), torch.tensor(p.q[None], dtype=torch.float32)))
        self.info.update(peg_half_length_m=L, face_x_cm=face * 100)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demos", default="data/demos/PegInsertionSide-v1/motionplanning")
    ap.add_argument("--out", default="data/day2_obstructed")
    ap.add_argument("--start", type=int, default=0); ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--img", type=int, default=128); ap.add_argument("--img-every", type=int, default=2)
    ap.add_argument("--guard", type=float, default=30.0)
    ap.add_argument("--mass-scale", type=float, default=1.0, help="peg mass factor (src/sim/mass.py); 1 = unchanged")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    meta = json.load(open(os.path.join(a.demos, "trajectory.json"))); demo = h5py.File(os.path.join(a.demos, "trajectory.h5"), "r")
    env = gym.make("PegInsertionSideObstructed-v1", obs_mode="rgb", control_mode="pd_joint_pos", sim_backend="cpu",
                   render_backend="sapien_cpu", max_episode_steps=1000, sensor_configs=dict(width=a.img, height=a.img))
    idx_path, rej_path = os.path.join(a.out, "index.csv"), os.path.join(a.out, "rejected.csv")
    fields = ["file", "demo_id", "seed", "failure_type", "label_fail", "magnitude", "inject_info", "steps", "success_final",
              "final_head_x_cm", "phase_steps", "ft_force_max", "guard_step", "sec"]
    for pth in (idx_path, rej_path):
        if not os.path.exists(pth):
            with open(pth, "w", newline="") as f: csv.DictWriter(f, fieldnames=fields).writeheader()
    done = {r["file"] for r in csv.DictReader(open(idx_path))} | {r["file"] for r in csv.DictReader(open(rej_path))}
    kept = rej = 0; t_all = time.time()
    for e in meta["episodes"][a.start:a.start + a.n]:
        did, seed = e["episode_id"], e["episode_seed"]; name = f"ep_{did:05d}_obstructed.h5"
        if name in done: continue
        t0 = time.time(); acts = demo[f"traj_{did}"]["actions"][:]
        inj = with_mass(Obstructed(np.random.default_rng([did, 5, 5110])), a.mass_scale)
        r = record_episode(env, acts, seed, a.img_every, injector=inj, guard_n=a.guard)
        ok = bool(r["success"][-1]); fmax = float(np.linalg.norm(r["ft"][:, :3], axis=1).max())
        row = dict(file=name, demo_id=did, seed=seed, failure_type="obstructed", label_fail=int(not ok), magnitude=round(inj.magnitude, 3),
                   inject_info=json.dumps(inj.info), steps=len(acts), success_final=ok,
                   final_head_x_cm=round(float(r["head_x"][-1]) * 100, 2),
                   phase_steps="/".join(str(int((r["phase"] == p).sum())) for p in range(4)),
                   ft_force_max=round(fmax, 1), guard_step=int(r["guard_step"]), sec=round(time.time() - t0, 1))
        valid = (not ok) and r["guard_step"] >= 0
        if valid:
            with h5py.File(os.path.join(a.out, name), "w") as f:
                for k, v in r.items(): f.create_dataset(k, data=v, compression="gzip" if k.startswith("rgb") else None)
                f.attrs.update(dict(seed=seed, demo_id=did, failure_type="obstructed", label_fail=1, magnitude=inj.magnitude,
                                    inject_info=json.dumps(inj.info), success=ok, control_hz=20, img_every=a.img_every,
                                    guard_n=a.guard, mass_scale=a.mass_scale, source="replay:motionplanning"))
            kept += 1
        else: rej += 1
        with open(idx_path if valid else rej_path, "a", newline="") as f: csv.DictWriter(f, fieldnames=fields).writerow(row)
        print(("KEEP " if valid else "REJECT ") + json.dumps(row), flush=True)
    print(f"done: kept {kept}, rejected {rej}, {time.time() - t_all:.0f} s", flush=True)


if __name__ == "__main__":
    main()
