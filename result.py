import pybullet as p
import numpy as np
from Sim import PingPongEnv
from HL_paddle import predict_contact_time, compute_required_paddle_state
from mpc import solve_mpc, casadi_fk
from Low_LQR import compute_torque_control, compute_torque_control_with_inverse_dynamics
import time
import matplotlib.pyplot as plt

# Initialize environment
env = PingPongEnv(gui=True)
joint_indices = [0, 1, 2, 3, 4, 5]  # now 6 joints
paddle_link_index = 6
dof = 6
fk = casadi_fk()

# Control parameters
horizon = 20  # increase horizon for more time to intercept
dt = 1.0 / 240.0

# Plotting setup (same as before)
plt.ion()
fig, ax = plt.subplots(figsize=(10, 6))
ax.set_title('UR5 End Effector and Ball Z-Positions Over Time')
ax.set_xlabel('Time (s)')
ax.set_ylabel('Z-Position (m)')
ax.grid(True)
time_data = []
ball_z_data = []
ee_z_data = []
line_ball, = ax.plot([], [], 'b-', label='Ball Z', linewidth=2)
line_ee, = ax.plot([], [], 'r-', label='End Effector Z', linewidth=2)
ax.legend()

def update_plot(current_time, ball_z, ee_z):
    time_data.append(current_time)
    ball_z_data.append(ball_z)
    ee_z_data.append(ee_z)
    line_ball.set_data(time_data, ball_z_data)
    line_ee.set_data(time_data, ee_z_data)
    if len(time_data) > 0:
        ax.set_xlim(max(0, current_time - 10), current_time + 1)
        all_z = [z for z in (ball_z_data[-100:] + ee_z_data[-100:]) if np.isfinite(z)]
        if all_z:
            ax.set_ylim(min(all_z) - 0.1, max(all_z) + 0.1)
    plt.draw()
    plt.pause(0.001)

print("[INFO] Starting simulation...")
mpc_active = False
mpc_step = 0
q_traj = dq_traj = ddq_traj = None
start_time = time.time()
last_mpc_attempt = -1.0
target_height = 0.4
max_mpc_attempts_per_cycle = 3
mpc_attempts = 0

def predict_ball_trajectory(ball_pos, ball_vel, horizon, dt, gravity=np.array([0, 0, -9.81])):
    pos = np.array(ball_pos, dtype=float)
    vel = np.array(ball_vel, dtype=float)
    positions = []
    velocities = []
    for _ in range(horizon):
        positions.append(pos.copy())
        velocities.append(vel.copy())
        vel = vel + gravity * dt
        pos = pos + vel * dt
    return np.array(positions), np.array(velocities)

for step in range(10000000):
    current_time = time.time() - start_time
    q, dq = env.get_joint_states()
    ball_pos, ball_vel = env.get_ball_state()
    link_state = p.getLinkState(env.robot_id, paddle_link_index, computeForwardKinematics=True)
    pb_ee_pos = np.array(link_state[0])
    casadi_ee_pos = np.array(fk(np.array(q[:dof]))[0]).flatten()
    print(f"[DEBUG] PyBullet EE {pb_ee_pos.round(3)} vs CasADi EE {casadi_ee_pos.round(3)}")
    # Compute end effector position
    try:
        fk_out = fk(np.array(q[:dof]))
        ee_pos = np.array(fk_out[0]).flatten() if hasattr(fk_out[0], 'full') else np.array(fk_out[0]).flatten()
        ee_z = float(ee_pos[2])
        if step % 120 == 0:
            print(f"[INFO] Step {step}: Ball pos: {np.array(ball_pos).round(3)}, EE pos: {ee_pos.round(3)}")
    except Exception as e:
        print(f"[ERROR] FK failed: {e}")
        ee_z = 0.0
        ee_pos = np.array([0.0, 0.0, 0.0])

    update_plot(current_time, ball_pos[2], ee_z)

    # High-level controller
    if (not mpc_active and 
        0.2 < ball_pos[2] < 0.8 and
        ball_vel[2] < 0 and
        current_time - last_mpc_attempt > 0.2 and
        mpc_attempts < max_mpc_attempts_per_cycle):
        
        t_contact = predict_contact_time(ball_pos[2], ball_vel[2], target_height=target_height)
        if t_contact and 0.1 < t_contact < 1.2:
            # Predict full ball trajectory for horizon
            ball_positions, ball_velocities = predict_ball_trajectory(ball_pos, ball_vel, horizon, dt)
            # Compute paddle-target for the earliest contact (HL_paddle)
            paddle_target = compute_required_paddle_state(ball_pos, ball_vel, t_contact, h_bounce=target_height)
            if paddle_target is None:
                print("[SKIP] No valid paddle target from HL")
                mpc_attempts += 1
                last_mpc_attempt = current_time
                continue

            target_pos = paddle_target['contact_point']
            target_vel = paddle_target['paddle_velocity']

            target_distance = np.linalg.norm(target_pos - ee_pos)
            if target_distance < 1.0:
                print(f"[INFO] MPC attempt {mpc_attempts + 1}: Contact at {np.array(target_pos).round(3)} in {t_contact:.2f}s dist {target_distance:.3f}m")
                
                q_traj, dq_traj, ddq_traj = solve_mpc(
                    q0=q[:dof],
                    dq0=dq[:dof],
                    ball_positions=ball_positions,
                    ball_velocities=ball_velocities,
                    forward_kinematics_func=fk,
                    horizon=horizon,
                    dt=dt,
                    dof=dof
                )

                if q_traj is not None and np.all(np.isfinite(q_traj)):
                    print(f"[SUCCESS] MPC solved, traj shape: {q_traj.shape}")
                    mpc_active = True
                    mpc_step = 0
                    mpc_attempts = 0
                else:
                    print(f"[FAILED] MPC failed")
                    mpc_attempts += 1
            else:
                print(f"[SKIP] Target too far: {target_distance:.3f}m")
                mpc_attempts += 1
            last_mpc_attempt = current_time
        else:
            print(f"[SKIP] Invalid contact time: {t_contact}")
            mpc_attempts += 1
            last_mpc_attempt = current_time

    # Low-level control
    if mpc_active and q_traj is not None and mpc_step < horizon:
        try:
            q_des = q_traj[:, mpc_step]
            dq_des = dq_traj[:, mpc_step]
            ddq_des = ddq_traj[:, mpc_step]

            # Option A: PD control
            # torques = compute_torque_control(
            #     robot_id=env.robot_id,
            #     joint_indices=joint_indices,
            #     q=q[:dof],
            #     dq=dq[:dof],
            #     q_d=q_des,
            #     dq_d=dq_des,
            #     ddq_d=ddq_des,
            #     dof=dof,
            #     Kp=80.0,
            #     Kd=16.0
            # )

            # Optionally try inverse-dyn based torques (uncomment below)
            torques = compute_torque_control_with_inverse_dynamics(
                robot_id=env.robot_id,
                joint_indices=joint_indices,
                q=q[:dof],
                dq=dq[:dof],
                q_d=q_des,
                dq_d=dq_des,
                ddq_d=ddq_des,
                dof=dof,
                Kp=400.0,
                Kd=140.0
            )

            env.apply_joint_torques(torques)
            mpc_step += 1

            if mpc_step >= horizon:
                print("[INFO] MPC trajectory completed")
                mpc_active = False
                mpc_attempts = 0
        except Exception as e:
            print(f"[ERROR] Control failed: {e}")
            mpc_active = False
            env.apply_joint_torques([0.0] * len(joint_indices))
    else:
        # Hold position (home)
        try:
            home_joints = np.array([0.0, -np.pi/2, 0.0, 0.0, np.pi/2, 0.0])
            torques = compute_torque_control(
                robot_id=env.robot_id,
                joint_indices=joint_indices,
                q=q[:dof],
                dq=dq[:dof],
                q_d=home_joints,
                dq_d=np.zeros(dof),
                ddq_d=np.zeros(dof),
                dof=dof,
                Kp=20.0,
                Kd=4.0
            )
            env.apply_joint_torques(torques)
        except Exception as e:
            print(f"[ERROR] Holding control failed: {e}")
            env.apply_joint_torques([0.0] * len(joint_indices))
        mpc_active = False
        
    # Debug FK vs PyBullet



    env.step()
    time.sleep(dt)

# cleanup plotting (optional)
plt.ioff()
plt.savefig('simulation_plot.png')
plt.show(block=True)
print("[INFO] Simulation ended. Plot saved as 'simulation_plot.png'.")
