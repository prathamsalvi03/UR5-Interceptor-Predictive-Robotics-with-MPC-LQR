import pybullet as p
import numpy as np
import casadi as ca

def get_pybullet_fk(robot_id, joint_positions, end_effector_link=6):
    """
    Compute end-effector position using PyBullet's internal FK.
    Args:
        robot_id: PyBullet robot ID
        joint_positions: np.array or casadi.MX of joint angles (6 for UR5)
        end_effector_link: Link index for paddle (default 6)
    Returns:
        pos: np.array(3,) or casadi.MX end-effector position
    """
    is_casadi = isinstance(joint_positions, ca.MX)
    if is_casadi:
        # For CasADi, return symbolic FK (use casadi_fk from mpc.py)
        from mpc import casadi_fk
        return casadi_fk()(joint_positions)
    else:
        # Numerical computation with PyBullet
        joint_positions = np.clip(joint_positions, -2*np.pi, 2*np.pi)
        for j in range(min(len(joint_positions), 6)):
            p.resetJointState(robot_id, j, float(joint_positions[j]))
        state = p.getLinkState(robot_id, end_effector_link, computeForwardKinematics=True)
        pos = np.array(state[0])
        if not np.all(np.isfinite(pos)):
            print(f"[ERROR] Invalid FK output: {pos}")
            return np.zeros(3)
        return pos