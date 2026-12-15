"""Failure injectors (BRIEF §4.3, Day 2 changes). Magnitudes are drawn from the episode rng and stored.

jam      the robot's actions are NOT changed: after reset the box (hole) is moved in the hole's own frame by a
         lateral offset r (3-8 mm, random direction in the hole's y-z plane) and/or turned about the vertical by
         a small yaw (1.5-4 deg, random sign); the unchanged demo then misses the hole. Clearance is 3 mm.
drop     during transport, a random number of steps after the lift, the gripper is opened (action +1) for good.
slip     during transport the grip is weakened for good: the finger target is set g mm inside the peg surface
         (g 0-1 mm; the finger drive is 1000 N/m, so the squeeze is ~0-1 N per finger) and the peg can turn or slide.
partial  the insertion stroke stops early: when the peg head has covered a fraction f (0.3-0.7) of the way from
         where insertion began to the hole (head x = 0), the joint target is held for the rest of the episode.
"""
import math
import numpy as np
import sapien
import torch
from mani_skill.utils.structs.pose import Pose

from record import Injector

G_LO, G_HI = -0.01, 0.04          # gripper pd_joint_pos limits (m per finger); action -1..1 maps onto them
def grip_action(q): return 2.0 * (q - G_LO) / (G_HI - G_LO) - 1.0


class Jam(Injector):
    name = "jam"
    def __init__(self, rng):
        mode = rng.choice(["lateral", "yaw", "both"], p=[0.6, 0.2, 0.2])
        self.r = float(rng.uniform(0.0035, 0.008)) if mode != "yaw" else 0.0
        self.phi = float(rng.uniform(0, 2 * math.pi))
        self.yaw = float(np.deg2rad(rng.uniform(1.5, 4.0)) * rng.choice([-1, 1])) if mode != "lateral" else 0.0
        self.magnitude = self.r * 1000 + abs(np.rad2deg(self.yaw))  # mm + deg, for sorting only
        self.info = dict(mode=str(mode), offset_mm=self.r * 1000, offset_dir_rad=self.phi, yaw_deg=float(np.rad2deg(self.yaw)))
    def after_reset(self, u):
        bp = u.box.pose; box = sapien.Pose(bp.p.numpy()[0], bp.q.numpy()[0])
        off = sapien.Pose(u.box_hole_offsets.p.numpy()[0], u.box_hole_offsets.q.numpy()[0])
        hole = box * off
        hole = hole * sapien.Pose([0.0, self.r * math.cos(self.phi), self.r * math.sin(self.phi)])  # lateral, hole frame
        qz = [math.cos(self.yaw / 2), 0.0, 0.0, math.sin(self.yaw / 2)]
        hole = sapien.Pose(hole.p) * sapien.Pose(q=qz) * sapien.Pose(q=hole.q)                   # yaw about world z
        nb = hole * off.inv()
        u.box.set_pose(Pose.create_from_pq(torch.tensor(nb.p[None], dtype=torch.float32), torch.tensor(nb.q[None], dtype=torch.float32)))


class Drop(Injector):
    name = "drop"
    def __init__(self, rng):
        self.delay = int(rng.integers(3, 40)); self.magnitude = float(self.delay); self.info = dict(delay_steps=self.delay)
    def action(self, t, a, ctx):
        if ctx["lifted"] and t >= ctx["t_lift"] + self.delay: a = a.copy(); a[-1] = 1.0
        return a


class Slip(Injector):
    name = "slip"
    def __init__(self, rng):
        self.delay = int(rng.integers(0, 20)); self.gap = float(rng.uniform(0.0, 0.001)); self.magnitude = self.gap * 1000
    def after_reset(self, u):                   # the peg size is drawn at reset
        self.q = float(u.peg_half_sizes[0, 1]) - self.gap
        self.info = dict(delay_steps=self.delay, gap_mm=self.gap * 1000, finger_target_m=self.q)
    def action(self, t, a, ctx):
        if ctx["lifted"] and t >= ctx["t_lift"] + self.delay: a = a.copy(); a[-1] = grip_action(self.q)
        return a


class Partial(Injector):
    """The joint targets lead the arm by 1-2 steps and the arm coasts ~2.5 cm after a hold, so the stop is predicted:
    hold the previous target once head x + LEAD * (head x speed per step) reaches the stop depth."""
    name = "partial"; LEAD = 2.5
    def __init__(self, rng):
        self.f = float(rng.uniform(0.3, 0.7)); self.magnitude = self.f; self.info = dict(depth_fraction=self.f)
        self.held = None; self.prev = None
    def action(self, t, a, ctx):
        if self.held is not None: return self.held
        hx = ctx["head_x"]
        if ctx["inserting"] and self.prev is not None:
            stop = ctx["x0"] * (1 - self.f)
            if hx + self.LEAD * (hx - self.prev) >= stop: self.held = ctx["last_a"]; return self.held
        self.prev = hx; ctx["last_a"] = a.copy(); return a


def make(kind, rng):
    if kind == "nominal": return Injector()
    if kind == "jam": return Jam(rng)
    if kind == "drop": return Drop(rng)
    if kind == "slip": return Slip(rng)
    if kind == "partial": return Partial(rng)
    raise ValueError(kind)
