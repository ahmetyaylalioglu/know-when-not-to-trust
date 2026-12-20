"""Franka Panda forward kinematics (published modified-DH parameters, Franka docs) to the ManiSkill TCP
(panda_hand_tcp: flange + hand rotated -45 deg about z + 0.1034 m along z). Pure numpy, no pinocchio (no Windows wheel).
Returns the TCP position in the robot base frame; only differences between positions are used, so the base pose
does not matter. Checked against the simulator's recorded TCP: displacements agree to about 1 micrometre."""
import numpy as np

A = [0, 0, 0, 0.0825, -0.0825, 0, 0.088, 0]
D = [0.333, 0, 0.316, 0, 0.384, 0, 0, 0.107]
ALPHA = [0, -np.pi / 2, np.pi / 2, np.pi / 2, -np.pi / 2, np.pi / 2, np.pi / 2, 0]
TCP_Z = 0.1034


def _mdh(a, d, alpha, theta):
    ca, sa, ct, st = np.cos(alpha), np.sin(alpha), np.cos(theta), np.sin(theta)
    return np.array([[ct, -st, 0, a], [st * ca, ct * ca, -sa, -d * sa], [st * sa, ct * sa, ca, d * ca], [0, 0, 0, 1]])


def tcp_position(q7):
    T = np.eye(4)
    for i in range(8):
        T = T @ _mdh(A[i], D[i], ALPHA[i], q7[i] if i < 7 else 0.0)
    return (T @ np.array([0, 0, TCP_Z, 1.0]))[:3]


def tcp_positions(q):
    return np.array([tcp_position(qi[:7]) for qi in np.asarray(q)])
