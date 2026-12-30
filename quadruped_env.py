"""
VIGIL-RQ 20-Actuator Quadruped Gymnasium Environment for MuJoCo
================================================================
Designed for Sim-to-Real Deployment on Physical Robot:
- 12-DOF Action Space: [hip, thigh, knee] x 4 legs
  (Dual cross-coupled servos per thigh & knee driven in pure lockstep)
- Observation uses ONLY IMU (roll/pitch/gyro) + Action History + Phase
  (Zero servo potentiometer modifications required!)
- Control frequency: 50 Hz (matches Tang Nano 9K FPGA SPI refresh rate)
- Physics frequency: 500 Hz (10 substeps per control step)
"""

import os
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import mujoco

class VigilRQEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 50}

    def __init__(self, render_mode=None, domain_rand=True):
        super().__init__()
        self.render_mode = render_mode
        self.domain_rand = domain_rand

        # Path to MuJoCo model
        xml_path = os.path.join(os.path.dirname(__file__), "vigil_rq.xml")
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)

        # Simulation timing: 50 Hz control, 500 Hz physics (10 sub-steps)
        self.substeps = 10
        self.dt = self.model.opt.timestep * self.substeps  # 0.02s (50 Hz)

        # Nominal Standing Pose (radians)
        # 4 legs x 3 joints = 12 DOFs
        # Pattern: [hip, thigh, knee] for [FL, FR, RL, RR]
        # Rest pose from Blender CAD (qpos = 0 corresponds to CAD standing posture)
        self.nominal_pose = np.zeros(12, dtype=np.float32)

        # Action: 12-dim delta offsets added to nominal pose (clipped to ±0.35 rad)
        self.action_scale = 0.35
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(12,), dtype=np.float32
        )

        # Observation Space (22 dimensions):
        # - Roll, Pitch (2)
        # - Gyroscope wx, wy, wz (3)
        # - Previous Action (12)
        # - Target velocity vx, vy, yaw_rate (3)
        # - Gait cycle phase sin(phi), cos(phi) (2)
        self.obs_dim = 22
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.obs_dim,), dtype=np.float32
        )

        # Target command (forward velocity target: 0.4 m/s)
        self.cmd_vx = 0.40
        self.cmd_vy = 0.00
        self.cmd_wz = 0.00

        # Gait clock
        self.gait_phase = 0.0
        self.gait_freq = 1.5  # 1.5 Hz trot frequency

        # State tracking
        self.prev_action = np.zeros(12, dtype=np.float32)
        self.step_count = 0
        self.max_steps = 3000  # 60 seconds episode for expanded 11-stage agility maze

        # Viewer for rendering
        self.viewer = None

        # Cache foot body IDs for foot clearance reward
        try:
            self.foot_body_ids = [
                self.model.body("fl_foot").id,
                self.model.body("fr_foot").id,
                self.model.body("rl_foot").id,
                self.model.body("rr_foot").id,
            ]
        except AttributeError:
            self.foot_body_ids = [
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
                for name in ["fl_foot", "fr_foot", "rl_foot", "rr_foot"]
            ]

        # Agility course:
        # Checkpoint 1 (CP1): Walk Forward over Ramp 1 down South
        #   ( 0.00,  0.00) -> ( 0.00, -2.40)  yaw 0      forward
        # Checkpoint 2 (CP2): Shift Left across Stairs
        #   ( 0.00, -2.40) -> (-1.40, -2.40)  yaw 0      lateral (crab left)
        # Checkpoint 3 (CP3): Pivot 180 deg to face North
        #   (-1.40, -2.40) -> (-1.40, -2.40)  yaw +pi    pivot (180 deg turn in place)
        # Checkpoint 4 (CP4): Walk Forward over Ramp 2 up North
        #   (-1.40, -2.40) -> (-1.40, -0.40)  yaw +pi    forward
        # Checkpoint 5 (CP5): Turn Right 90 deg to face East
        #   (-1.40, -0.40) -> (-1.40, -0.40)  yaw +pi/2  pivot
        # Checkpoint 6 (CP6): Cone Gate East
        #   (-1.40, -0.40) -> (-0.70, -0.40)  yaw +pi/2  forward
        # Checkpoint 7 (CP7): Pivot 90 deg North
        #   (-0.70, -0.40) -> (-0.70, -0.40)  yaw +pi    pivot
        # Checkpoint 8 (CP8): Rock Bed High-Step North
        #   (-0.70, -0.40) -> (-0.70,  1.00)  yaw +pi    forward
        # Checkpoint 9 (CP9): Crab Right to Docking Lane
        #   (-0.70,  1.00) -> ( 0.00,  1.00)  yaw +pi    lateral
        # Checkpoint 10 (CP10): Reverse Docking onto Start Pad (dedicated backward-walking stage)
        #   ( 0.00,  1.00) -> ( 0.00,  0.00)  yaw +pi    reverse
        # Checkpoint 11 (CP11): Pivot 180 deg to Nominal Front
        #   ( 0.00,  0.00) -> ( 0.00,  0.00)  yaw 0      pivot
        self.checkpoints = [
            {"start": np.array([ 0.00,  0.00], dtype=np.float32), "pos": np.array([ 0.00, -2.40], dtype=np.float32), "yaw": 0.0,               "mode": "forward", "name": "CP1: Walk Forward over Ramp 1"},
            {"start": np.array([ 0.00, -2.40], dtype=np.float32), "pos": np.array([-1.40, -2.40], dtype=np.float32), "yaw": 0.0,               "mode": "lateral", "name": "CP2: Shift Left across Stairs"},
            {"start": np.array([-1.40, -2.40], dtype=np.float32), "pos": np.array([-1.40, -2.40], dtype=np.float32), "yaw": float(np.pi),       "mode": "pivot",   "name": "CP3: Pivot 180 deg North"},
            {"start": np.array([-1.40, -2.40], dtype=np.float32), "pos": np.array([-1.40, -0.40], dtype=np.float32), "yaw": float(np.pi),       "mode": "forward", "name": "CP4: Walk Forward over Ramp 2"},
            {"start": np.array([-1.40, -0.40], dtype=np.float32), "pos": np.array([-1.40, -0.40], dtype=np.float32), "yaw": float(np.pi / 2.0), "mode": "pivot",   "name": "CP5: Turn Right 90 deg East"},
            {"start": np.array([-1.40, -0.40], dtype=np.float32), "pos": np.array([-0.70, -0.40], dtype=np.float32), "yaw": float(np.pi / 2.0), "mode": "forward", "name": "CP6: Cone Gate East"},
            {"start": np.array([-0.70, -0.40], dtype=np.float32), "pos": np.array([-0.70, -0.40], dtype=np.float32), "yaw": float(np.pi),       "mode": "pivot",   "name": "CP7: Pivot 90 deg North"},
            {"start": np.array([-0.70, -0.40], dtype=np.float32), "pos": np.array([-0.70,  1.00], dtype=np.float32), "yaw": float(np.pi),       "mode": "forward", "name": "CP8: Rock Bed High-Step North"},
            {"start": np.array([-0.70,  1.00], dtype=np.float32), "pos": np.array([ 0.00,  1.00], dtype=np.float32), "yaw": float(np.pi),       "mode": "lateral", "name": "CP9: Crab Right to Docking Lane"},
            {"start": np.array([ 0.00,  1.00], dtype=np.float32), "pos": np.array([ 0.00,  0.00], dtype=np.float32), "yaw": float(np.pi),       "mode": "reverse", "name": "CP10: Reverse Docking onto Start Pad"},
            {"start": np.array([ 0.00,  0.00], dtype=np.float32), "pos": np.array([ 0.00,  0.00], dtype=np.float32), "yaw": 0.0,               "mode": "pivot",   "name": "CP11: Pivot 180 deg to Nominal Front"},
        ]
        self.current_cp_idx = 0
        self.prev_cp_dist = 2.40
        self.current_dist = 2.40
        self.current_delta_yaw = 0.0
        self.stage_s = 0.0
        self.stage_e_perp = 0.0
        self.prev_stage_s = 0.0
        self.last_reached = False

        # Cache terrain geom IDs for dynamic terrain randomization and collision tracking
        self.terrain_geom_ids = {
            "slopes": [
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)
                for name in ["slope_1", "slope_2"]
            ],
            "stairs": [
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)
                for name in ["stair_1", "stair_2", "stair_3"]
            ],
            "rocks": [
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"rock_{i}")
                for i in range(1, 7)
            ],
            "cones": [
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"obs_cone_{i}")
                for i in range(1, 7)
            ],
        }
        # Cache nominal rock XY so randomization jitters around a fixed base (prevents cumulative drift)
        self.rock_base_xy = {
            gid: self.model.geom_pos[gid][:2].copy()
            for gid in self.terrain_geom_ids["rocks"] if gid >= 0
        }
        self.reset_count = 0

    def _randomize_terrain(self):
        """Randomize slope angles, stair step elevations, and rock mounds every few runs to prevent overfitting."""
        # 1. Randomize slopes (gentle incline angle, low end always flush with floor Z=0 facing oncoming robot)
        slope_configs = [
            # slope_1: forward run, low end faces +Y (start)
            {"name": "slope_1", "sign": -1.0, "Ly": 0.40, "base_pos": [0.0, -0.90],   "pitch": (3.5, 5.5)},
            # slope_2: forward run north over Ramp 2, low end faces -Y
            {"name": "slope_2", "sign":  1.0, "Ly": 0.40, "base_pos": [-1.40, -1.40], "pitch": (3.5, 5.5)},
        ]
        for cfg in slope_configs:
            gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, cfg["name"])
            if gid >= 0:
                pitch_deg = float(self.np_random.uniform(*cfg["pitch"])) * cfg["sign"]
                pitch_rad = np.radians(pitch_deg)
                self.model.geom_quat[gid] = [float(np.cos(pitch_rad / 2.0)), float(np.sin(pitch_rad / 2.0)), 0.0, 0.0]
                z_center = float(cfg["Ly"] * np.sin(abs(pitch_rad)))
                self.model.geom_pos[gid][0] = cfg["base_pos"][0] + float(self.np_random.uniform(-0.03, 0.03))
                self.model.geom_pos[gid][1] = cfg["base_pos"][1] + float(self.np_random.uniform(-0.03, 0.03))
                self.model.geom_pos[gid][2] = z_center

        # 2. Randomize stairs (step height between 0.8cm and 2.5cm)
        base_h = float(self.np_random.uniform(0.007, 0.012))
        for i, gid in enumerate(self.terrain_geom_ids["stairs"]):
            if gid >= 0:
                h = base_h * (i + 1)
                self.model.geom_pos[gid][2] = h
                self.model.geom_size[gid][2] = h

        # 3. Randomize rocks (mound heights 0.8cm - 2.0cm, positions scattered)
        for gid in self.terrain_geom_ids["rocks"]:
            if gid >= 0:
                h = float(self.np_random.uniform(0.008, 0.020))
                self.model.geom_pos[gid][2] = h / 2.0
                self.model.geom_size[gid][2] = h
                base_xy = self.rock_base_xy.get(gid, self.model.geom_pos[gid][:2].copy())
                self.model.geom_pos[gid][0] = base_xy[0] + float(self.np_random.uniform(-0.04, 0.04))
                self.model.geom_pos[gid][1] = base_xy[1] + float(self.np_random.uniform(-0.04, 0.04))

    def _update_checkpoint_guidance(self):
        curr_x = self.data.qpos[0]
        curr_y = self.data.qpos[1]
        curr_pos = np.array([curr_x, curr_y], dtype=np.float32)

        qw, qx, qy, qz = self.data.qpos[3:7]
        curr_yaw = np.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))

        target_cp = self.checkpoints[self.current_cp_idx]
        start_pos = target_cp.get("start", curr_pos)
        target_pos = target_cp["pos"]
        target_yaw = target_cp["yaw"]
        stage_mode = target_cp.get("mode", "forward")

        delta_world = target_pos - curr_pos
        dist = float(np.linalg.norm(delta_world))
        delta_yaw = float((target_yaw - curr_yaw + np.pi) % (2.0 * np.pi) - np.pi)

        # Reached condition:
        # In pivot mode: robot is already on waypoint; reached when body aligns within ~28 deg
        # In translation mode: reached when within 0.35m of waypoint AND heading aligned within ~45 deg
        checkpoint_reached = False
        if stage_mode == "pivot":
            if dist < 0.45 and abs(delta_yaw) < 0.50:
                checkpoint_reached = True
        else:
            if dist < 0.35 and abs(delta_yaw) < 0.80:
                checkpoint_reached = True

        if checkpoint_reached:
            self.current_cp_idx = (self.current_cp_idx + 1) % len(self.checkpoints)
            target_cp = self.checkpoints[self.current_cp_idx]
            start_pos = target_cp.get("start", curr_pos)
            target_pos = target_cp["pos"]
            target_yaw = target_cp["yaw"]
            stage_mode = target_cp.get("mode", "forward")
            delta_world = target_pos - curr_pos
            dist = float(np.linalg.norm(delta_world))
            delta_yaw = float((target_yaw - curr_yaw + np.pi) % (2.0 * np.pi) - np.pi)

        # Calculate stage corridor progression coordinate (s) and cross-track deviation (e_perp)
        if stage_mode != "pivot":
            seg_vec = target_pos - start_pos
            seg_len = float(np.linalg.norm(seg_vec)) + 1e-6
            u_seg = seg_vec / seg_len
            n_seg = np.array([-u_seg[1], u_seg[0]], dtype=np.float32)
            ap_vec = curr_pos - start_pos
            s_raw = float(np.dot(ap_vec, u_seg))
            # Fold at the waypoint: s rises until the target, then FALLS if the robot overshoots.
            # => walking past the active checkpoint (e.g. toward an old one) is negative progress.
            self.stage_s = seg_len - abs(seg_len - s_raw)
            self.stage_e_perp = float(np.dot(ap_vec, n_seg))
        else:
            # Pivot progress = shrinking heading error
            self.stage_s = -abs(delta_yaw)
            self.stage_e_perp = dist

        # Update visual marker in 3D viewer
        try:
            site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "target_checkpoint_site")
            if site_id >= 0:
                self.model.site_pos[site_id][0] = target_pos[0]
                self.model.site_pos[site_id][1] = target_pos[1]
        except Exception:
            pass

        # Transform world delta to local robot CAD frame (Forward is -Y, Right is +X)
        cos_y = np.cos(curr_yaw)
        sin_y = np.sin(curr_yaw)
        dx_local =  delta_world[0] * cos_y + delta_world[1] * sin_y
        dy_local = -delta_world[0] * sin_y + delta_world[1] * cos_y

        dist_local = float(np.linalg.norm([dx_local, dy_local])) + 1e-6
        ux_local = dx_local / dist_local
        uy_local = dy_local / dist_local

        # Perpendicular evasion around obstacle cones ONLY if genuinely blocking travel path
        avoid_x = 0.0
        avoid_y = 0.0
        for gid in self.terrain_geom_ids.get("cones", []):
            if gid >= 0:
                cone_pos = self.model.geom_pos[gid]
                dc_world = cone_pos[:2] - curr_pos
                dc_dist = float(np.linalg.norm(dc_world))
                # Trigger if within 0.38m of cone
                if dc_dist < 0.38:
                    dc_x_local =  dc_world[0] * cos_y + dc_world[1] * sin_y
                    dc_y_local = -dc_world[0] * sin_y + dc_world[1] * cos_y
                    u_cone_x = dc_x_local / (dc_dist + 1e-6)
                    u_cone_y = dc_y_local / (dc_dist + 1e-6)

                    # Only if cone lies ahead along the TRAVEL direction (works for forward, crab, and reverse)
                    # and within 22cm of the travel line
                    dot = ux_local * u_cone_x + uy_local * u_cone_y
                    perp_off = abs(ux_local * dc_y_local - uy_local * dc_x_local)
                    if dot > 0.40 and perp_off < 0.22:
                        n_perp_x = -u_cone_y
                        n_perp_y =  u_cone_x
                        cross = ux_local * u_cone_y - uy_local * u_cone_x
                        side = 1.0 if cross >= 0.0 else -1.0
                        weight = (0.38 - dc_dist) / 0.38
                        avoid_x += side * n_perp_x * weight * 0.45
                        avoid_y += side * n_perp_y * weight * 0.45

        # Blend waypoint guidance with perpendicular avoidance
        guided_ux = ux_local + avoid_x
        guided_uy = uy_local + avoid_y
        norm_guided = float(np.linalg.norm([guided_ux, guided_uy])) + 1e-6
        guided_ux /= norm_guided
        guided_uy /= norm_guided

        # Target cruise speed: maintain positive forward drive (~0.40 m/s), pivot turn, or reverse (~-0.35 m/s)
        cruise_speed = 0.40
        if stage_mode == "pivot":
            # Turn on the spot, with a weak position hold so the robot stays inside the pivot radius
            cmd_vx = np.clip(-0.8 * dy_local, -0.12, 0.12)
            cmd_vy = np.clip( 0.8 * dx_local, -0.12, 0.12)
            cmd_wz = np.clip(2.5 * delta_yaw, -0.85, 0.85)
        elif stage_mode == "reverse":
            # Tail-first walking: forward command strictly <= 0, small lateral correction only
            cmd_vx = np.clip(-cruise_speed * guided_uy, -0.30, 0.0)
            cmd_vy = np.clip( cruise_speed * guided_ux, -0.15, 0.15)
            cmd_wz = np.clip( 2.0 * delta_yaw, -0.60, 0.60)
        elif stage_mode == "lateral":
            # Crab walk: lateral command dominant, small fore/aft correction only
            cmd_vx = np.clip(-cruise_speed * guided_uy, -0.15, 0.15)
            cmd_vy = np.clip( cruise_speed * guided_ux, -0.30, 0.30)
            cmd_wz = np.clip( 2.0 * delta_yaw, -0.60, 0.60)
        else:
            cmd_vx = np.clip(-cruise_speed * guided_uy, -0.15, 0.48)
            cmd_vy = np.clip( cruise_speed * guided_ux, -0.25, 0.25)
            cmd_wz = np.clip( 2.0 * delta_yaw, -0.75, 0.75)

        # If significant orientation deviation, slow translation to turn cleanly first
        if stage_mode != "pivot" and abs(delta_yaw) > 0.70:
            cmd_vx *= 0.15
            cmd_vy *= 0.20

        self.cmd_vx = float(cmd_vx)
        self.cmd_vy = float(cmd_vy)
        self.cmd_wz = float(cmd_wz)
        self.current_dist = float(dist)
        self.current_delta_yaw = float(delta_yaw)

        return dist, delta_yaw, checkpoint_reached

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)

        # Initial root pose (matching Blender standing height)
        self.data.qpos[0] = 0.0    # X
        self.data.qpos[1] = 0.0    # Y
        self.data.qpos[2] = 0.26   # Z standing height
        self.data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]  # Orientation quaternion (w, x, y, z)

        # Initialize joint angles to nominal pose + tiny noise
        noise = self.np_random.uniform(-0.03, 0.03, size=12)
        self.data.qpos[7:19] = self.nominal_pose + noise

        # Zero velocities
        self.data.qvel[:] = 0.0

        # Domain randomization (sim-to-real transfer)
        if self.domain_rand:
            friction = self.np_random.uniform(0.7, 1.2)
            self.model.geom_friction[0, 0] = friction
            base_mass = 1.30 * self.np_random.uniform(0.90, 1.10)
            self.model.body_mass[1] = base_mass

            # Randomize terrain (slopes, stairs, rock mounds) every 3 runs to prevent overfitting
            self.reset_count += 1
            if self.reset_count % 3 == 0:
                self._randomize_terrain()

        # Forward kinematics
        mujoco.mj_forward(self.model, self.data)

        # Reset checkpoint tracker to start of course
        self.current_cp_idx = 0
        self.last_reached = False
        dist, delta_yaw, _ = self._update_checkpoint_guidance()
        self.prev_cp_dist = dist
        self.current_dist = dist
        self.current_delta_yaw = delta_yaw
        self.prev_stage_s = self.stage_s

        self.gait_phase = 0.0
        self.step_count = 0
        self.prev_action = np.zeros(12, dtype=np.float32)

        return self._get_obs(), {}

    def step(self, action):
        action = np.clip(action, -1.0, 1.0)
        self.step_count += 1

        # Advance checkpoint path guidance & calculate dynamic velocity commands
        dist, delta_yaw, reached = self._update_checkpoint_guidance()
        self.last_reached = reached
        self.current_dist = dist
        self.current_delta_yaw = delta_yaw

        # Advance gait clock
        self.gait_phase += 2.0 * np.pi * self.gait_freq * self.dt
        if self.gait_phase > 2.0 * np.pi:
            self.gait_phase -= 2.0 * np.pi

        # Target angles = nominal + action * scale
        target_qpos = self.nominal_pose + action * self.action_scale

        # Send position command to 12 actuators and step physics
        self.data.ctrl[:] = target_qpos
        for _ in range(self.substeps):
            mujoco.mj_step(self.model, self.data)

        obs = self._get_obs()
        reward = self._compute_reward(action)
        terminated = self._is_terminated()
        truncated = self.step_count >= self.max_steps

        self.prev_action = action.copy()

        if self.render_mode == "human":
            self.render()

        info = getattr(self, "last_reward_info", {})
        return obs, reward, terminated, truncated, info

    def _get_obs(self):
        # Extract base quaternion (w, x, y, z)
        qw, qx, qy, qz = self.data.qpos[3:7]

        # Compute roll & pitch angles
        roll = np.arctan2(2.0 * (qw * qx + qy * qz), 1.0 - 2.0 * (qx * qx + qy * qy))
        pitch = np.arcsin(np.clip(2.0 * (qw * qy - qz * qx), -1.0, 1.0))

        # Base angular velocity (from root qvel)
        wx, wy, wz = self.data.qvel[3:6]

        # Gait phase indicators
        phase_sin = np.sin(self.gait_phase)
        phase_cos = np.cos(self.gait_phase)

        obs = np.concatenate([
            [roll, pitch],
            [wx, wy, wz],
            self.prev_action,
            [self.cmd_vx, self.cmd_vy, self.cmd_wz],
            [phase_sin, phase_cos]
        ]).astype(np.float32)

        return obs

    def _compute_reward(self, action):
        # Torso height and orientation
        z = self.data.qpos[2]
        qw, qx, qy, qz = self.data.qpos[3:7]
        roll = np.arctan2(2.0 * (qw * qx + qy * qz), 1.0 - 2.0 * (qx * qx + qy * qy))
        pitch = np.arcsin(np.clip(2.0 * (qw * qy - qz * qx), -1.0, 1.0))
        curr_yaw = np.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))

        # Linear velocity of torso in local robot CAD frame (-Y is Forward, +X is Lateral)
        cos_y = np.cos(curr_yaw)
        sin_y = np.sin(curr_yaw)
        vx_world = self.data.qvel[0]
        vy_world = self.data.qvel[1]
        vx_local =  vx_world * cos_y + vy_world * sin_y
        vy_local = -vx_world * sin_y + vy_world * cos_y
        v_forward = -vy_local
        v_lateral =  vx_local
        wz = self.data.qvel[5]

        # 1. Multiplicative Velocity Tracking:
        # All 3 components (vx, vy, wz) MUST be tracked simultaneously!
        # If the robot ignores lateral movement or turning, tracking reward collapses to zero.
        r_vel_x = float(np.exp(-((v_forward - self.cmd_vx) ** 2) / 0.08))
        r_vel_y = float(np.exp(-((v_lateral - self.cmd_vy) ** 2) / 0.06))
        r_vel_wz = float(np.exp(-((wz - self.cmd_wz) ** 2) / 0.10))
        r_tracking = 4.0 * (r_vel_x * r_vel_y * r_vel_wz)

        # 2. Stage Corridor Progress & Cross-Track Error Penalty
        target_cp = self.checkpoints[self.current_cp_idx]
        stage_mode = target_cp.get("mode", "forward")

        if self.last_reached:
            # Checkpoint was just cleared: reset progression baseline to prevent transition penalty glitch
            delta_s = 0.0
            self.prev_stage_s = self.stage_s
            self.prev_cp_dist = self.current_dist
            r_cp_bonus = 50.0
        else:
            r_cp_bonus = 0.0
            delta_s = self.stage_s - self.prev_stage_s
            self.prev_stage_s = self.stage_s

        # Progress normalisation: linear stages ~0.30 m/s, pivot ~0.6 rad/s
        norm = self.dt * (0.60 if stage_mode == "pivot" else 0.30)
        if delta_s > 0.0005:
            r_progress = 6.0 * float(np.clip(delta_s / norm, 0.0, 1.5))
        else:
            # Moving away from the ACTIVE checkpoint (incl. overshooting toward an old one) is penalised
            r_progress = -4.0 * float(np.clip(abs(delta_s) / norm, 0.0, 1.5))

        abs_e_perp = abs(self.stage_e_perp)
        if stage_mode != "pivot":
            # Cross-track deviation from the active stage line (A -> B)
            if abs_e_perp > 0.15:
                r_cross_track = -5.0 * float(np.clip((abs_e_perp - 0.15) / 0.20, 0.0, 1.5))
            else:
                r_cross_track = 0.5 * float(np.exp(-(abs_e_perp ** 2) / 0.005))
        else:
            # Pivot: penalise wandering away from the pivot point
            r_cross_track = -4.0 * float(np.clip((abs_e_perp - 0.25) / 0.20, 0.0, 1.5))

        # 3. Target-Projected Velocity Reward (velocity component pointing at the ACTIVE waypoint)
        delta_world = target_cp["pos"] - np.array([self.data.qpos[0], self.data.qpos[1]])
        dist_to_cp = float(np.linalg.norm(delta_world)) + 1e-6
        u_target_world = delta_world / dist_to_cp
        v_world = self.data.qvel[0:2]

        if stage_mode != "pivot" and dist_to_cp > 0.30:
            v_proj_target = float(np.dot(v_world, u_target_world))
            r_target_proj = 3.0 * float(np.clip(v_proj_target / 0.30, -1.0, 1.0))
        else:
            r_target_proj = 0.0

        # 4. Stage Target Heading Alignment (Cosine metric: +2.0 when aligned, 0 at 90 deg, -2.0 when backwards)
        r_path_heading = 2.0 * float(np.cos(self.current_delta_yaw))

        # 5. Pylon Proximity Repulsion & Collision Penalty
        # Early repulsion before collision occurs so robot learns to steer clear of cones
        r_cone_prox = 0.0
        curr_xy = self.data.qpos[0:2]
        for gid in self.terrain_geom_ids.get("cones", []):
            if gid >= 0:
                c_pos = self.model.geom_pos[gid][:2]
                d_c = float(np.linalg.norm(c_pos - curr_xy))
                if d_c < 0.25:
                    r_cone_prox -= 6.0 * float(((0.25 - d_c) / 0.25) ** 2)

        cone_contact = False
        cone_ids = set(self.terrain_geom_ids.get("cones", []))
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            if c.geom1 in cone_ids or c.geom2 in cone_ids:
                cone_contact = True
                break
        r_cone_penalty = -50.0 if cone_contact else 0.0

        # 6. Active Leg Actuation & Gait Coordination Penalties
        # Strictly penalizes passive rear legs, frozen knees, desynchronized diagonal pairs,
        # and unmoving joints to maximize locomotion efficiency and power delivery.
        is_moving = (abs(self.cmd_vx) > 0.05 or abs(self.cmd_vy) > 0.05 or abs(self.cmd_wz) > 0.05)
        if is_moving:
            # --- A. Foot Clearance & Dragging Penalty ---
            swing_sin = np.sin(self.gait_phase)
            # Pair A swings on sin > 0 (FL: foot 0, RR: foot 3)
            # Pair B swings on sin <= 0 (FR: foot 1, RL: foot 2)
            swing_foot_ids = [self.foot_body_ids[0], self.foot_body_ids[3]] if swing_sin > 0 else [self.foot_body_ids[1], self.foot_body_ids[2]]
            h_front_swing = float(self.data.xpos[swing_foot_ids[0]][2])
            h_rear_swing  = float(self.data.xpos[swing_foot_ids[1]][2])

            # Strong penalty if swing feet drag along floor (< 3.0cm clearance)
            p_rear_drag  = -5.0 * float(np.clip((0.030 - h_rear_swing) / 0.030, 0.0, 1.0))
            p_front_drag = -2.5 * float(np.clip((0.030 - h_front_swing) / 0.030, 0.0, 1.0))
            p_drag_penalty = p_rear_drag + p_front_drag

            # Reward clean apex foot clearance (target apex ~ 5.5cm)
            swing_heights = [h_front_swing, h_rear_swing]
            r_foot_clearance = float(np.mean([
                np.exp(-((h - 0.055) ** 2) / 0.001) if h > 0.025 else 0.0
                for h in swing_heights
            ]))

            # --- B. Rear Leg Inactivity Penalty (Especially Knees) ---
            # Rear knees: RL knee = action[8], RR knee = action[11]
            rl_knee = float(abs(action[8]))
            rr_knee = float(abs(action[11]))
            knee_thresh = 0.28
            p_rl_knee = float(np.clip((knee_thresh - rl_knee) / knee_thresh, 0.0, 1.0))
            p_rr_knee = float(np.clip((knee_thresh - rr_knee) / knee_thresh, 0.0, 1.0))
            p_rear_knee = -5.0 * (p_rl_knee + p_rr_knee)

            # All 6 rear joints: RL [6, 7, 8] and RR [9, 10, 11]
            rear_actions = np.abs(action[6:12])
            rear_thresh = 0.20
            p_rear_joints = -1.5 * float(np.sum(np.clip((rear_thresh - rear_actions) / rear_thresh, 0.0, 1.0)))

            # Physical joint velocity check: penalize if rear joints are physically stalled
            rear_qvel = np.abs(self.data.qvel[12:18])
            p_rear_vel = -0.8 * float(np.sum(np.clip((0.40 - rear_qvel) / 0.40, 0.0, 1.0)))

            # --- C. Coordinated Actuation Penalty (Opposite Legs Must Move Together) ---
            # Pair A: Front-Left (joints 0:3) <-> Rear-Right (joints 9:12)
            # Pair B: Front-Right (joints 3:6) <-> Rear-Left (joints 6:9)
            act_FL = float(np.mean(np.abs(action[0:3])))
            act_FR = float(np.mean(np.abs(action[3:6])))
            act_RL = float(np.mean(np.abs(action[6:9])))
            act_RR = float(np.mean(np.abs(action[9:12])))

            # Desynchronization error between opposite diagonal legs
            desync_A = abs(act_FL - act_RR)
            desync_B = abs(act_FR - act_RL)
            # Asymmetry lag: penalize if front leg drives while opposite rear leg is passive
            lag_A = max(0.0, act_FL - act_RR)
            lag_B = max(0.0, act_FR - act_RL)
            p_opposite_sync = -4.0 * float(desync_A + desync_B + 1.5 * (lag_A + lag_B))

            # --- D. All Joints Must Move Penalty ---
            # Every one of the 12 joints must actively participate (no dormant joints)
            all_actions = np.abs(action)
            all_thresh = 0.15
            p_all_joints = -1.0 * float(np.sum(np.clip((all_thresh - all_actions) / all_thresh, 0.0, 1.0)))

            # Reverse stages: reward rear foot lift during backward travel
            if stage_mode == "reverse":
                rear_swing_id = self.foot_body_ids[3] if swing_sin > 0 else self.foot_body_ids[2]
                h_rear = float(self.data.xpos[rear_swing_id][2])
                r_reverse_rear_lift = 2.5 * float(np.exp(-((h_rear - 0.060) ** 2) / 0.0008))
            else:
                r_reverse_rear_lift = 0.0
        else:
            r_foot_clearance = 0.0
            p_drag_penalty = 0.0
            p_rear_knee = 0.0
            p_rear_joints = 0.0
            p_rear_vel = 0.0
            p_opposite_sync = 0.0
            p_all_joints = 0.0
            r_reverse_rear_lift = 0.0

        # 7. Postural Stability, Height & Smoothness
        r_orient = float(np.exp(-(roll**2 + pitch**2) / 0.10))
        r_height = float(np.exp(-((z - 0.24) ** 2) / 0.01))
        r_torque = -0.001 * float(np.sum(np.square(self.data.qfrc_actuator[6:])))
        r_smooth = -0.02 * float(np.sum(np.square(action - self.prev_action)))
        r_alive = 0.50

        total_reward = (
            r_tracking
            + r_progress
            + r_cross_track
            + r_target_proj
            + r_reverse_rear_lift
            + r_path_heading
            + r_cp_bonus
            + r_cone_prox
            + r_cone_penalty
            + 1.5 * r_foot_clearance
            + p_drag_penalty
            + p_rear_knee
            + p_rear_joints
            + p_rear_vel
            + p_opposite_sync
            + p_all_joints
            + 1.0 * r_orient
            + 1.0 * r_height
            + r_torque
            + r_smooth
            + r_alive
        )

        # Store detailed physical & reward telemetry breakdown for TensorBoard
        self.last_reward_info = {
            "kinematics/v_forward_actual": float(v_forward),
            "kinematics/v_forward_cmd": float(self.cmd_vx),
            "kinematics/v_lateral_actual": float(v_lateral),
            "kinematics/v_lateral_cmd": float(self.cmd_vy),
            "kinematics/yaw_rate_actual": float(wz),
            "kinematics/yaw_rate_cmd": float(self.cmd_wz),
            "kinematics/torso_height_m": float(z),
            "kinematics/roll_deg": float(np.degrees(roll)),
            "kinematics/pitch_deg": float(np.degrees(pitch)),
            "gait/foot_clearance": float(r_foot_clearance),
            "gait/drag_penalty": float(-p_drag_penalty),
            "gait/rear_knee_penalty": float(-p_rear_knee),
            "gait/rear_joints_penalty": float(-p_rear_joints),
            "gait/opposite_sync_penalty": float(-p_opposite_sync),
            "gait/all_joints_penalty": float(-p_all_joints),
            "gait/torque_load": float(-r_torque),
            "gait/action_smoothness": float(-r_smooth),
            "navigation/cp_dist_m": float(self.current_dist),
            "navigation/cp_heading_err_deg": float(np.degrees(abs(self.current_delta_yaw))),
            "navigation/stage_cross_track_m": float(abs(self.stage_e_perp)),
            "navigation/cp_cleared": 1.0 if self.last_reached else 0.0,
            "navigation/cone_collision": 1.0 if cone_contact else 0.0,
            "rewards/total_reward": float(total_reward),
            "rewards/tracking_multiplicative": float(r_tracking),
            "rewards/stage_progress": float(r_progress),
            "rewards/cross_track_penalty": float(r_cross_track),
            "rewards/target_proj_velocity": float(r_target_proj),
            "rewards/reverse_rear_lift": float(r_reverse_rear_lift),
            "navigation/stage_index": float(self.current_cp_idx),
            "rewards/stage_heading_align": float(r_path_heading),
            "rewards/checkpoint_hit_bonus": float(r_cp_bonus),
            "rewards/cone_proximity_penalty": float(r_cone_prox),
            "rewards/cone_collision_penalty": float(r_cone_penalty),
            "rewards/foot_clearance_lift": float(1.5 * r_foot_clearance),
            "rewards/foot_drag_penalty": float(p_drag_penalty),
            "rewards/rear_knee_penalty": float(p_rear_knee),
            "rewards/rear_joints_penalty": float(p_rear_joints),
            "rewards/rear_vel_penalty": float(p_rear_vel),
            "rewards/opposite_sync_penalty": float(p_opposite_sync),
            "rewards/all_joints_penalty": float(p_all_joints),
            "rewards/upright_orient": float(1.0 * r_orient),
            "rewards/torso_height": float(1.0 * r_height),
            "rewards/torque_penalty": float(r_torque),
            "rewards/smoothness_penalty": float(r_smooth),
            "rewards/alive_bonus": float(r_alive),
        }

        return float(total_reward)

    def _is_terminated(self):
        z = self.data.qpos[2]
        qw, qx, qy, qz = self.data.qpos[3:7]
        roll = np.arctan2(2.0 * (qw * qx + qy * qz), 1.0 - 2.0 * (qx * qx + qy * qy))
        pitch = np.arcsin(np.clip(2.0 * (qw * qy - qz * qx), -1.0, 1.0))

        # Fall conditions: torso drops below 12cm or tilts > 45 degrees
        if z < 0.12:
            return True
        if abs(roll) > 0.80 or abs(pitch) > 0.80:
            return True
        return False

    def render(self):
        if self.render_mode == "human":
            if self.viewer is None:
                import mujoco.viewer
                self.viewer = mujoco.viewer.launch_passive(self.model, self.data)
            self.viewer.sync()

    def close(self):
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None
