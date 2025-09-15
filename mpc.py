import casadi as ca
import numpy as np

def casadi_dh_transform(theta, d, a, alpha):
    ct = ca.cos(theta)
    st = ca.sin(theta)
    ca_ = ca.cos(alpha)
    sa = ca.sin(alpha)
    return ca.vertcat(
        ca.horzcat(ct, -st * ca_, st * sa, a * ct),
        ca.horzcat(st, ct * ca_, -ct * sa, a * st),
        ca.horzcat(0, sa, ca_, d),
        ca.horzcat(0, 0, 0, 1)
    )

def casadi_fk():
    q = ca.MX.sym('q', 6)
    dh_params = [
        (q[0], 0.089159, 0, ca.pi/2),
        (q[1] - ca.pi/2, 0, -0.425, 0),
        (q[2], 0, -0.39225, 0),
        (q[3], 0.10915, 0, ca.pi/2),
        (q[4], 0.09465, 0, -ca.pi/2),
        (q[5], 0.0823, 0, 0)
    ]
    T = ca.MX.eye(4)
    for theta, d, a, alpha in dh_params:
        T = T @ casadi_dh_transform(theta, d, a, alpha)
    pos = T[:3, 3]
    return ca.Function("fk", [q], [pos])

def solve_mpc(q0, dq0, ball_positions, ball_velocities, forward_kinematics_func, horizon=12, dt=1.0/240.0, dof=6):
    if len(ball_positions) < horizon or len(ball_velocities) < horizon:
        print("[ERROR] Ball trajectory too short")
        return None, None, None

    if not (np.all(np.isfinite(q0)) and np.all(np.isfinite(dq0)) and 
            np.all(np.isfinite(ball_positions)) and np.all(np.isfinite(ball_velocities))):
        print("[ERROR] Non-finite MPC inputs")
        return None, None, None

    q = ca.MX.sym('q', dof, horizon)
    dq = ca.MX.sym('dq', dof, horizon)
    ddq = ca.MX.sym('ddq', dof, horizon)

    cost = 0
    w_pos, w_vel, w_acc = 120.0, 10.0, 0.01
    w_acc_wrist = 0.05  # Higher penalty for wrist joint accelerations
    for n in range(horizon):
        qn = q[:, n]
        dqn = dq[:, n]
        ee_pos = forward_kinematics_func(qn)
        p_des = ca.DM(ball_positions[n])
        v_des = ca.DM(ball_velocities[n])
        v_ee = ca.MX.zeros(3)  # Simplified for stability
        cost += w_pos * ca.sumsqr(ee_pos - p_des)
        cost += w_vel * ca.sumsqr(v_ee - v_des)
        cost += w_acc * ca.sumsqr(ddq[0:4, n])  # Base and arm joints
        cost += w_acc_wrist * ca.sumsqr(ddq[4:6, n])  # Wrist joints

    g = []
    g.append(q[:, 0] - ca.DM(q0))
    g.append(dq[:, 0] - ca.DM(dq0))
    for n in range(horizon - 1):
        g.append(q[:, n+1] - (q[:, n] + dq[:, n] * dt))
        g.append(dq[:, n+1] - (dq[:, n] + ddq[:, n] * dt))
    g = ca.vertcat(*g)

    X = ca.vertcat(q.reshape((-1, 1)), dq.reshape((-1, 1)), ddq.reshape((-1, 1)))

    q_min = -2 * np.pi * np.ones(dof)
    q_max = 2 * np.pi * np.ones(dof)
    lbx = np.concatenate([np.tile(q_min, horizon), -10.0 * np.ones(dof * horizon), -20.0 * np.ones(dof * horizon)])
    ubx = np.concatenate([np.tile(q_max, horizon), 10.0 * np.ones(dof * horizon), 20.0 * np.ones(dof * horizon)])
    # Tighter wrist velocity and acceleration limits
    for i in range(4, 6):
        lbx[i * horizon:(i + 1) * horizon] = -2.0  # Wrist dq limit
        ubx[i * horizon:(i + 1) * horizon] = 2.0
        lbx[(i + dof) * horizon:(i + dof + 1) * horizon] = -6.0  # Wrist ddq limit
        ubx[(i + dof) * horizon:(i + dof + 1) * horizon] = 6.0

    nlp = {'x': X, 'f': cost, 'g': g}
    opts = {'ipopt': {'print_level': 0, 'max_iter': 80}}
    solver = ca.nlpsol('solver', 'ipopt', nlp, opts)

    x0 = np.zeros((X.shape[0], 1))
    for i in range(dof):
        x0[i * horizon:(i + 1) * horizon] = q0[i]

    try:
        sol = solver(x0=x0, lbg=-0.2, ubg=0.2, lbx=lbx, ubx=ubx)
        if not solver.stats()['success']:
            print(f"[ERROR] MPC failed: {solver.stats()['return_status']}")
            return None, None, None
        x_opt = sol['x'].full().flatten()
        q_opt = x_opt[0:dof * horizon].reshape((dof, horizon))
        dq_opt = x_opt[dof * horizon:2 * dof * horizon].reshape((dof, horizon))
        ddq_opt = x_opt[2 * dof * horizon:].reshape((dof, horizon))
        if not np.all(np.isfinite(q_opt)):
            print("[ERROR] Non-finite MPC solution")
            return None, None, None
        return q_opt, dq_opt, ddq_opt
    except Exception as e:
        print(f"[ERROR] MPC exception: {e}")
        return None, None, None