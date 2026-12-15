"""Non-privileged episode features (no head_x, no peg/box poses).

push_start: the step where the replayed plan begins its final push, from the commanded joint targets alone.
Call it on the robot's own PLAN (the demo actions), which the controller knows in advance; then the push start is the
same step for a nominal episode and for every failure replayed from that plan (a guard hold or injected stop changes
the applied actions, not the plan). Checked on 311 day2 episodes: in nominal runs the push starts 6-14 steps before
the head_x-based insert phase, with the peg head 9.5-13.5 cm before full depth (the pre-insertion pause).
After the transport the plan makes a few small alignment moves (commanded joint speed up to ~14 mrad/step) and then
one smooth push (bell-shaped speed profile, peak ~20-25 mrad/step). Rule: take the last step after the gripper close
command whose commanded speed exceeds PEAK, i.e. inside the push bell, and walk back while the speed keeps falling,
to the valley that starts the bell. The head_x-based phase markers stay for analysis plots only.

stroke_cm: |TCP position at the end - TCP position at push_start(plan)| (TCP from the robot's own kinematics:
proprio). Day2 medians: nominal 11.7 cm, jam 1.2, partial 7.4, drop 12.4, slip 10.5."""
import numpy as np

PEAK = 0.017        # rad per control step: above every alignment move, below every push peak (checked on data)


def joint_speed(actions):
    a = np.asarray(actions); return np.r_[0.0, np.abs(np.diff(a[:, :7], axis=0)).max(1)]


def push_start(actions):
    a = np.asarray(actions); dq = joint_speed(a)
    close = np.flatnonzero(a[:, -1] < 0)
    if len(close) == 0: return None
    hi = np.flatnonzero((dq > PEAK) & (np.arange(len(a)) > close[0]))
    if len(hi) == 0: return None
    t, lo = hi[-1], close[0] + 1
    while t > lo and dq[t - 1] >= dq[t] - 1e-6: t -= 1      # back up the falling edge to the peak
    while t > lo and dq[t - 1] < dq[t] + 1e-6: t -= 1       # down the rising edge to the valley
    return int(t)


def stroke_cm(tcp_pos, plan_actions):
    s = push_start(plan_actions)
    if s is None: return 0.0
    return float(np.linalg.norm(tcp_pos[-1] - tcp_pos[min(s, len(tcp_pos) - 1)]) * 100)


def stroke_ratio(qpos, plan_actions):
    """Achieved stroke / commanded push length, both from the robot's own kinematics (src/data/kinematics.py):
    commanded = |FK(plan target at its last step) - FK(plan target at push_start)|,
    achieved  = |FK(joint reading at the end) - FK(joint reading at push_start)|.
    Normalises away the peg-length dependence of the raw stroke. A calibration offset on the joint readings corrupts it on purpose."""
    from data.kinematics import tcp_position
    s = push_start(plan_actions)
    if s is None: return 0.0
    plan = np.asarray(plan_actions); q = np.asarray(qpos)
    cmd = np.linalg.norm(tcp_position(plan[-1, :7]) - tcp_position(plan[s, :7]))
    ach = np.linalg.norm(tcp_position(q[-1, :7]) - tcp_position(q[min(s, len(q) - 1), :7]))
    return float(ach / max(cmd, 1e-6))
