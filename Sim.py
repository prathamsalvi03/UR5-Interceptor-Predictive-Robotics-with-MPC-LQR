import pybullet as p
import pybullet_data
import time
import os
import numpy as np

class PingPongEnv:
    def __init__(self, urdf_root="ur_description/urdf", gui=True):
        self.urdf_root = urdf_root
        self.gui = gui
        if gui:
            p.connect(p.GUI)
        else:
            p.connect(p.DIRECT)
        p.setGravity(0, 0, -9.81)
        p.setTimeStep(1.0 / 240.0)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        self._load_world()

    def _load_world(self):
        self.plane_id = p.loadURDF("plane.urdf")
        p.changeDynamics(self.plane_id, -1, restitution=0.9, lateralFriction=0.5, spinningFriction=0.0, rollingFriction=0.0)
        
        arm_path = os.path.join(self.urdf_root, "ur5_robot.urdf")
        self.robot_id = p.loadURDF(arm_path, basePosition=[0, 0, 1], useFixedBase=True)
        start_pos = [0, 0, 1]
        start_orientation = p.getQuaternionFromEuler([0, 0, np.pi])
        p.resetBasePositionAndOrientation(self.robot_id, start_pos, start_orientation)
        
        home_joints = [np.pi/2, -np.pi/2, 0.0, 0.0, np.pi/2, 0.0]
        # Ensure we have at least 6 joints in the URDF
        self.num_joints = p.getNumJoints(self.robot_id)
        for i, angle in enumerate(home_joints):
            if i < self.num_joints:
                p.resetJointState(self.robot_id, i, angle)
                # disable motors except for torque control mode later
                p.setJointMotorControl2(self.robot_id, i, p.VELOCITY_CONTROL, force=0)
        
        # Create paddle as a separate body and attach to link 6 (end effector)
        paddle_shape = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.05, 0.05, 0.01])
        paddle_visual = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.05, 0.05, 0.01], rgbaColor=[0, 1, 0, 1])
        self.paddle_id = p.createMultiBody(
            baseMass=0.01,
            baseCollisionShapeIndex=paddle_shape,
            baseVisualShapeIndex=paddle_visual,
            basePosition=[0, 0, 0]
        )
        # Attach paddle as fixed link to the robot link index 6 (end effector) - keep as you had it
        p.createConstraint(
            parentBodyUniqueId=self.robot_id,
            parentLinkIndex=6,
            childBodyUniqueId=self.paddle_id,
            childLinkIndex=-1,
            jointType=p.JOINT_FIXED,
            jointAxis=[0, 0, 0],
            parentFramePosition=[0, 0, 0],
            childFramePosition=[0, 0, 0],
            parentFrameOrientation=[0, 0, 0, 1],
            childFrameOrientation=[0, 0, 0, 1]
        )
        p.changeDynamics(self.paddle_id, -1, restitution=0.9, lateralFriction=0.5)
        
        # Ball
        ball_radius = 0.02
        self.ball_id = p.createMultiBody(
            baseMass=0.0027,
            baseCollisionShapeIndex=p.createCollisionShape(p.GEOM_SPHERE, radius=ball_radius),
            baseVisualShapeIndex=p.createVisualShape(p.GEOM_SPHERE, radius=ball_radius, rgbaColor=[1, 0.5, 0, 1]),
            basePosition=[0.0, 0.3, 2.6]
        )
        p.changeDynamics(
            self.ball_id, -1,
            restitution=0.9,
            lateralFriction=0.2,
            rollingFriction=0.0,
            spinningFriction=0.0,
            linearDamping=0.0,
            angularDamping=0.0
        )
        
        p.setCollisionFilterPair(self.plane_id, self.ball_id, -1, -1, 1)
        p.setCollisionFilterPair(self.paddle_id, self.ball_id, -1, -1, 1)

    def get_ball_state(self):
        pos, _ = p.getBasePositionAndOrientation(self.ball_id)
        vel, _ = p.getBaseVelocity(self.ball_id)
        contacts = p.getContactPoints(self.ball_id, self.plane_id)
        if contacts:
            print(f"Ball-plane contact detected: {len(contacts)} points")
        contacts_paddle = p.getContactPoints(self.ball_id, self.paddle_id, linkIndexB=-1)
        if contacts_paddle:
            print(f"Ball-paddle contact detected: {len(contacts_paddle)} points")
        if not all(np.isfinite(pos)) or pos[2] < 0.0 or abs(pos[0]) > 0.5 or abs(pos[1]) > 0.5:
            print(f"Warning: Ball out of bounds {pos}. Resetting ball.")
            self.reset_ball()
            pos, _ = p.getBasePositionAndOrientation(self.ball_id)
            vel, _ = p.getBaseVelocity(self.ball_id)
        return pos, vel

    def get_joint_states(self):
        # return first 6 joints (UR5 typical)
        joint_indices = list(range(min(6, self.num_joints)))
        joint_states = p.getJointStates(self.robot_id, joint_indices)
        q = [s[0] for s in joint_states]
        dq = [s[1] for s in joint_states]
        return q, dq

    def apply_joint_torques(self, torques):
        # apply torques to the first 6 joints; caller must supply correct length
        joint_indices = list(range(min(6, self.num_joints)))
        if len(torques) != len(joint_indices):
            raise ValueError(f"Length of torques ({len(torques)}) must match number of controlled joints ({len(joint_indices)})")
        p.setJointMotorControlArray(
            bodyUniqueId=self.robot_id,
            jointIndices=joint_indices,
            controlMode=p.TORQUE_CONTROL,
            forces=torques
        )

    def step(self):
        p.stepSimulation()

    def reset_ball(self, pos=[0, 0.5, 1.0], vel=[0, 0, 0]):
        p.resetBasePositionAndOrientation(self.ball_id, pos, [0, 0, 0, 1])
        p.resetBaseVelocity(self.ball_id, vel, [0, 0, 0])
