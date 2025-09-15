import numpy as np
import pybullet as p

def compute_torque_control(robot_id, joint_indices, q, dq, q_d, dq_d, ddq_d, dof=6, Kp=200.0, Kd=50.0):
    """
    PD + feedforward torque control with enhanced damping for wrist joints.
    """
    q = np.array(q[:dof], dtype=float)
    dq = np.array(dq[:dof], dtype=float)
    q_d = np.array(q_d[:dof], dtype=float)
    dq_d = np.array(dq_d[:dof], dtype=float)
    ddq_d = np.array(ddq_d[:dof], dtype=float)

    if not (len(q) == len(q_d) == len(dq) == len(dq_d) == len(ddq_d) == dof):
        print(f"[ERROR] Input length mismatch: expected {dof}")
        return [0.0] * dof

    pos_err = np.clip(q_d - q, -1.0, 1.0)
    vel_err = np.clip(dq_d - dq, -4.0, 4.0)
    # Reduce Kp for wrist joints (4, 5) to prevent oscillation
    kp_array = np.array([Kp] * dof)
    kp_array[4:6] = 100.0  # Lower Kp for wrist joints
    kd_array = np.array([Kd] * dof)
    kd_array[4:6] = 70.0   # Higher Kd for wrist damping
    torques = kp_array * pos_err + kd_array * vel_err + 0.02 * np.clip(ddq_d, -10.0, 10.0)

    max_torque = 120.0
    torques = np.clip(torques, -max_torque, max_torque)

    if not np.all(np.isfinite(torques)):
        print("[ERROR] Non-finite torques")
        return [0.0] * dof

    print(f"Control: pos_err={np.round(pos_err,3)}, vel_err={np.round(vel_err,3)}, torques={np.round(torques,3)}")
    return torques.tolist()

def compute_torque_control_with_inverse_dynamics(robot_id, joint_indices, q, dq, q_d, dq_d, ddq_d, dof=6, Kp=120.0, Kd=30.0):
    """
    Inverse dynamics with PD correction, strict input validation, and wrist-specific damping.
    """
    q = np.array(q[:dof], dtype=float)
    dq = np.array(dq[:dof], dtype=float)
    q_d = np.array(q_d[:dof], dtype=float)
    dq_d = np.array(dq_d[:dof], dtype=float)
    ddq_d = np.array(ddq_d[:dof], dtype=float)

    if not (np.all(np.isfinite(q)) and np.all(np.isfinite(dq)) and np.all(np.isfinite(ddq_d))):
        print(f"[ERROR] Non-finite inputs: q={q.round(3)}, dq={dq.round(3)}, ddq_d={ddq_d.round(3)}")
        return compute_torque_control(robot_id, joint_indices, q, dq, q_d, dq_d, ddq_d, dof, Kp=200.0, Kd=50.0)

    q = np.clip(q, -2*np.pi, 2*np.pi)
    dq = np.clip(dq, -4.0, 4.0)
    # Tighter velocity limit for wrist joints
    dq[4:6] = np.clip(dq[4:6], -2.0, 2.0)
    pos_err = np.clip(q_d - q, -1.0, 1.0)
    vel_err = np.clip(dq_d - dq, -4.0, 4.0)
    vel_err[4:6] = np.clip(vel_err[4:6], -2.0, 2.0)
    # Reduce Kp, increase Kd for wrist joints
    kp_array = np.array([Kp] * dof)
    kp_array[4:6] = 60.0  # Lower Kp for wrist
    kd_array = np.array([Kd] * dof)
    kd_array[4:6] = 50.0  # Higher Kd for wrist
    ddq_cmd = np.clip(ddq_d + kp_array * pos_err + kd_array * vel_err, -10.0, 10.0)
    ddq_cmd[4:6] = np.clip(ddq_cmd[4:6], -6.0, 6.0)  # Tighter accel limit for wrist

    num_joints = p.getNumJoints(robot_id)
    if len(joint_indices) != dof or max(joint_indices) >= num_joints:
        print(f"[ERROR] Joint index mismatch: joint_indices={joint_indices}, num_joints={num_joints}")
        return compute_torque_control(robot_id, joint_indices, q, dq, q_d, dq_d, ddq_d, dof, Kp=200.0, Kd=50.0)

    q_full = np.zeros(num_joints)
    dq_full = np.zeros(num_joints)
    ddq_full = np.zeros(num_joints)
    for i, idx in enumerate(joint_indices):
        if idx >= num_joints:
            print(f"[ERROR] Invalid joint index {idx}")
            return compute_torque_control(robot_id, joint_indices, q, dq, q_d, dq_d, ddq_d, dof, Kp=200.0, Kd=50.0)
        q_full[idx] = q[i]
        dq_full[idx] = dq[i]
        ddq_full[idx] = ddq_cmd[i]

    try:
        # Reset joint states to ensure valid dynamics
        for j in range(min(len(q_full), num_joints)):
            p.resetJointState(robot_id, j, q_full[j], dq_full[j])
        tau_full = p.calculateInverseDynamics(robot_id, q_full.tolist(), dq_full.tolist(), ddq_full.tolist())
        torques = [tau_full[i] if i < len(tau_full) else 0.0 for i in range(dof)]
        torques = np.clip(torques, -120.0, 120.0)
        if not np.all(np.isfinite(torques)):
            print(f"[WARN] Non-finite inverse dynamics torques: {torques}")
            return compute_torque_control(robot_id, joint_indices, q, dq, q_d, dq_d, ddq_d, dof, Kp=200.0, Kd=50.0)
        return torques
    except Exception as e:
        print(f"[ERROR] Inverse dynamics failed: {e}, inputs q={q.round(3)}, dq={dq.round(3)}, ddq_cmd={ddq_cmd.round(3)}")
        return compute_torque_control(robot_id, joint_indices, q, dq, q_d, dq_d, ddq_d, dof, Kp=200.0, Kd=50.0)