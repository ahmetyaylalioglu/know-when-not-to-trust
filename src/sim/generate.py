"""Batch generation (BRIEF §4.3): for every demo, one nominal episode and one failure episode; the failure type
cycles jam, drop, slip, partial over the demo ids. Guarded insertion (30 N) in all episodes.
Labels come from the simulator: a nominal episode must end in success and an injected failure must end without
it; episodes that break this are discarded and listed in rejected.csv.
Resumable: episodes whose file exists are skipped. Usage: python src/sim/generate.py --start 0 --n 100"""
import argparse, csv, json, os, sys, time
import h5py, numpy as np, gymnasium as gym
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from record import record_episode
from mass import with_mass
import inject

TYPES = ["jam", "drop", "slip", "partial"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demos", default="data/demos/PegInsertionSide-v1/motionplanning")
    ap.add_argument("--out", default="data/day2")
    ap.add_argument("--start", type=int, default=0); ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--types", default=",".join(TYPES)); ap.add_argument("--no-nominal", action="store_true")
    ap.add_argument("--img", type=int, default=128); ap.add_argument("--img-every", type=int, default=2)
    ap.add_argument("--guard", type=float, default=30.0)
    ap.add_argument("--mass-scale", type=float, default=1.0, help="peg mass factor (src/sim/mass.py); 1 = unchanged")
    a = ap.parse_args(); types = a.types.split(",")
    os.makedirs(a.out, exist_ok=True)
    meta = json.load(open(os.path.join(a.demos, "trajectory.json"))); demo = h5py.File(os.path.join(a.demos, "trajectory.h5"), "r")
    env = gym.make("PegInsertionSide-v1", obs_mode="rgb", control_mode="pd_joint_pos", sim_backend="cpu",
                   render_backend="sapien_cpu", max_episode_steps=1000, sensor_configs=dict(width=a.img, height=a.img))
    idx_path, rej_path = os.path.join(a.out, "index.csv"), os.path.join(a.out, "rejected.csv")
    fields = ["file", "demo_id", "seed", "failure_type", "label_fail", "magnitude", "inject_info", "steps", "success_final",
              "final_head_x_cm", "phase_steps", "ft_force_max", "guard_step", "sec"]
    for pth in (idx_path, rej_path):
        if not os.path.exists(pth):
            with open(pth, "w", newline="") as f: csv.DictWriter(f, fieldnames=fields).writeheader()
    done = {r["file"] for r in csv.DictReader(open(idx_path))} | {r["file"] for r in csv.DictReader(open(rej_path))}
    t_all = time.time(); kept = rej = 0
    for e in meta["episodes"][a.start:a.start + a.n]:
        did, seed = e["episode_id"], e["episode_seed"]; acts = demo[f"traj_{did}"]["actions"][:]
        kinds = ([] if a.no_nominal else ["nominal"]) + [t for t in [TYPES[did % len(TYPES)]] if t in types]
        for kind in kinds:
            name = f"ep_{did:05d}_{kind}.h5"
            if name in done: continue
            t0 = time.time(); rng = np.random.default_rng([did, TYPES.index(kind) + 1 if kind in TYPES else 0, 5110])
            inj = with_mass(inject.make(kind, rng), a.mass_scale)
            r = record_episode(env, acts, seed, a.img_every, injector=inj, guard_n=a.guard)
            ok = bool(r["success"][-1]); fail = not ok
            row = dict(file=name, demo_id=did, seed=seed, failure_type=kind, label_fail=int(fail), magnitude=round(inj.magnitude, 3),
                       inject_info=json.dumps(inj.info), steps=len(acts), success_final=ok,
                       final_head_x_cm=round(float(r["head_x"][-1]) * 100, 2),
                       phase_steps="/".join(str(int((r["phase"] == p).sum())) for p in range(4)),
                       ft_force_max=round(float(np.linalg.norm(r["ft"][:, :3], axis=1).max()), 1),
                       guard_step=int(r["guard_step"]), sec=round(time.time() - t0, 1))
            valid = (kind == "nominal") == ok
            if valid:
                with h5py.File(os.path.join(a.out, name), "w") as f:
                    for k, v in r.items(): f.create_dataset(k, data=v, compression="gzip" if k.startswith("rgb") else None)
                    f.attrs.update(dict(seed=seed, demo_id=did, failure_type=kind, label_fail=int(fail), magnitude=inj.magnitude,
                                        inject_info=json.dumps(inj.info), success=ok, control_hz=20, img_every=a.img_every,
                                        guard_n=a.guard, mass_scale=a.mass_scale, source="replay:motionplanning"))
                kept += 1
            else: rej += 1
            with open(idx_path if valid else rej_path, "a", newline="") as f: csv.DictWriter(f, fieldnames=fields).writerow(row)
            print(("KEEP " if valid else "REJECT ") + json.dumps(row), flush=True)
    print(f"done: kept {kept}, rejected {rej}, {time.time() - t_all:.0f} s", flush=True)


if __name__ == "__main__":
    main()
