"""Mass-induced failures (decision of 20 Dec): nominal replays that FAIL at a raised peg mass are not discarded but
become the failure type "mass_induced" (label from the simulator's success), test split only.
The generator writes only valid episodes to disk and lists the others in rejected.csv, so this script re-replays the
rejected NOMINAL rows of the test split (the replay is deterministic: same demo, seed, injector rng and mass) and
saves them as ep_XXXXX_mass_induced.h5 with their own index.csv in <level dir>/mass_induced/.
Usage: python src/sim/replay_mass_induced.py --level 2"""
import argparse, csv, glob, json, os, sys, time
import h5py, numpy as np, gymnasium as gym
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from record import record_episode
from mass import with_mass
import inject
from data.splits import split_of

ap = argparse.ArgumentParser()
ap.add_argument("--level", required=True); ap.add_argument("--demos", default="data/demos/PegInsertionSide-v1/motionplanning")
ap.add_argument("--img", type=int, default=128); ap.add_argument("--img-every", type=int, default=2); ap.add_argument("--guard", type=float, default=30.0)
a = ap.parse_args(); s = float(a.level)
root = f"data/mass_x{a.level}"; out = f"{root}/mass_induced"; os.makedirs(out, exist_ok=True)
rows = [r for p in glob.glob(f"{root}/main_*/rejected.csv") for r in csv.DictReader(open(p))
        if r["failure_type"] == "nominal" and split_of(int(r["seed"])) == "test"]
seen = set(); rows = [r for r in rows if not (r["seed"] in seen or seen.add(r["seed"]))]       # one per seed (duplicate demos)
print(f"x{a.level}: {len(rows)} failed nominal replays in the test split", flush=True)
demo = h5py.File(os.path.join(a.demos, "trajectory.h5"), "r")
env = gym.make("PegInsertionSide-v1", obs_mode="rgb", control_mode="pd_joint_pos", sim_backend="cpu", render_backend="sapien_cpu",
               max_episode_steps=1000, sensor_configs=dict(width=a.img, height=a.img))
idx = f"{out}/index.csv"; fields = ["file", "demo_id", "seed", "failure_type", "label_fail", "magnitude", "inject_info", "steps",
                                    "success_final", "final_head_x_cm", "phase_steps", "ft_force_max", "guard_step", "sec"]
done = {r["file"] for r in csv.DictReader(open(idx))} if os.path.exists(idx) else set()
if not os.path.exists(idx):
    with open(idx, "w", newline="") as f: csv.DictWriter(f, fieldnames=fields).writeheader()
for r in rows:
    did, seed = int(r["demo_id"]), int(r["seed"]); name = f"ep_{did:05d}_mass_induced.h5"
    if name in done: continue
    t0 = time.time(); acts = demo[f"traj_{did}"]["actions"][:]
    inj = with_mass(inject.make("nominal", np.random.default_rng([did, 0, 5110])), s); inj.info = dict(inj.info)
    rec = record_episode(env, acts, seed, a.img_every, injector=inj, guard_n=a.guard)
    ok = bool(rec["success"][-1])
    row = dict(file=name, demo_id=did, seed=seed, failure_type="mass_induced", label_fail=int(not ok), magnitude=s,
               inject_info=json.dumps(inj.info), steps=len(acts), success_final=ok, final_head_x_cm=round(float(rec["head_x"][-1]) * 100, 2),
               phase_steps="/".join(str(int((rec["phase"] == p).sum())) for p in range(4)),
               ft_force_max=round(float(np.linalg.norm(rec["ft"][:, :3], axis=1).max()), 1), guard_step=int(rec["guard_step"]), sec=round(time.time() - t0, 1))
    if ok:                                       # must reproduce the recorded failure; a success means non-determinism
        print("NOT REPRODUCED " + json.dumps(row), flush=True); continue
    with h5py.File(f"{out}/{name}", "w") as f:
        for k, v in rec.items(): f.create_dataset(k, data=v, compression="gzip" if k.startswith("rgb") else None)
        f.attrs.update(dict(seed=seed, demo_id=did, failure_type="mass_induced", label_fail=1, magnitude=s, inject_info=json.dumps(inj.info),
                            success=ok, control_hz=20, img_every=a.img_every, guard_n=a.guard, mass_scale=s, source="replay:motionplanning"))
    with open(idx, "a", newline="") as f: csv.DictWriter(f, fieldnames=fields).writerow(row)
    print("KEEP " + json.dumps(row), flush=True)
