"""
@author: Integrated by Assistant
Environment of an Unmanned Surface Vehicle with an
Adaptive Sliding Mode Controller and Lidar-based Collision Avoidance.
"""

import gymnasium as gym
from gymnasium import error, spaces
import numpy as np
from numba import njit

class UsvAsmcEnvAdvanced(gym.Env):
    metadata = {'render_modes': ['human', 'rgb_array'], 'render_fps': 120}

    def __init__(self, render_mode=None):
        super().__init__()
        self.render_mode = render_mode

        # ================= ASMC 动力学参数 =================
        self.integral_step = 0.01
        self.min_speed = 0.3
        self.X_u_dot = -2.25
        self.Y_v_dot = -23.13
        self.Y_r_dot = -1.31
        self.N_v_dot = -16.41
        self.N_r_dot = -2.79
        self.Xuu = 0
        self.Yvv = -99.99
        self.Yvr = -5.49
        self.Yrv = -5.49
        self.Yrr = -8.8
        self.Nvv = -5.49
        self.Nvr = -8.8
        self.Nrv = -8.8
        self.Nrr = -3.49
        self.m = 30
        self.Iz = 4.1
        self.B = 0.41
        self.c = 0.78

        self.k_u = 0.1
        self.k_psi = 0.2
        self.kmin_u = 0.05
        self.kmin_psi = 0.2
        self.k2_u = 0.02
        self.k2_psi = 0.1
        self.mu_u = 0.05
        self.mu_psi = 0.1
        self.lambda_u = 0.001
        self.lambda_psi = 1

        self.k_ak = 5.72
        self.k_ye = 0.5
        self.sigma_ye = 1.

        # ================= 激光雷达与障碍物参数 =================
        self.sensor_count = 128
        self.sensor_span = (2 / 3) * (2 * np.pi) # 雷达视角跨度
        self.sensor_max_range = 30.0             # 雷达最大探测距离
        self.sensor_resolution = self.sensor_span / self.sensor_count
        
        self.obstacle_n = 0
        self.obstacle_positions = None
        self.obstacle_radius = None
        self.sensor_data = np.zeros(shape=(self.sensor_count, 2))

        # ================= 状态记录 =================
        self.state = None
        self.velocity = None
        self.position = None
        self.aux_vars = None
        self.last = None
        self.target = None

        self.screen = None
        self.clock = None

        # ================= 场地边界 (放宽) =================
        self.max_y = 40    # 给横向极大的绕路空间
        self.min_y = -40
        self.max_x = 60    # 终点在30左右，给纵向留出冲刺空间
        self.min_x = -10

        # ================= 动作与状态空间 =================
        self.min_action = -np.pi/2
        self.max_action = np.pi/2

        self.c_action = 1. / np.power((self.max_action/2-self.min_action/2)/self.integral_step, 2)
        self.w_action = 0.2

        self.min_uv = -1.5
        self.max_uv = 1.5
        self.min_r = -1.
        self.max_r = 1.
        self.min_ye = -20
        self.max_ye = 20
        self.min_psi_ak = -np.pi
        self.max_psi_ak = np.pi

        # 基础 6 维状态 (u, v_ak, r, ye, psi_ak, action_last)
        base_low_state = np.array([self.min_uv, self.min_uv, self.min_r, self.min_ye, self.min_psi_ak, self.min_action], dtype=np.float32)
        base_high_state = np.array([self.max_uv, self.max_uv, self.max_r, self.max_ye, self.max_psi_ak, self.max_action], dtype=np.float32)

        # 加入 128 维雷达数据 (归一化到 0~1)
        self.low_state = np.concatenate([base_low_state, np.zeros(self.sensor_count, dtype=np.float32)])
        self.high_state = np.concatenate([base_high_state, np.ones(self.sensor_count, dtype=np.float32)])

        self.action_space = spaces.Box(low=self.min_action, high=self.max_action, shape=(1,), dtype=np.float32)
        self.observation_space = spaces.Box(low=self.low_state, high=self.high_state, dtype=np.float32)

    # ==================== 核心激光雷达计算逻辑 ====================
    def _compute_sensor_measurement(self):
        if self.obstacle_n == 0:
            obstacle_distances = np.array([self.sensor_max_range])
            sensors = np.zeros((self.sensor_count, 2))
            sensors[:, 1] = self.sensor_max_range
            return obstacle_distances, sensors

        obs_x, obs_y = self.obstacle_positions[:, 0], self.obstacle_positions[:, 1]
        obstacle_distances = np.hypot(obs_x - self.position[0], obs_y - self.position[1]) - self.obstacle_radius
        obstacle_distances = obstacle_distances.reshape(-1)

        sensors = self.compute_sensor_measurements(
            self.position,
            self.sensor_count,
            self.sensor_max_range,
            self.obstacle_radius,
            self.sensor_resolution,
            obs_x.reshape(-1, 1),
            obs_y.reshape(-1, 1),
            self.obstacle_n,
            obstacle_distances
        )
        return obstacle_distances, sensors

    @staticmethod
    def compute_sensor_measurements(position, sensor_count, sensor_max_range, radius, lidar_resolution, posx, posy, num_obs, distance):
        x, y, psi = position[0], position[1], position[2]
        obs_order = np.argsort(distance)

        sensors = np.vstack((-np.pi * 2 / 3 + np.arange(sensor_count) * lidar_resolution,
                             np.ones(sensor_count) * sensor_max_range)).T
        sensors[:, 0] += psi
        sensor_angles = sensors[:, 0]

        obstacle_positions = np.hstack((posx, posy))[obs_order]
        boat_position = np.array([x, y])
        
        ned_obstacle_positions = UsvAsmcEnvAdvanced.compute_obstacle_positions(sensor_angles, obstacle_positions, boat_position)
        new_dist = UsvAsmcEnvAdvanced._compute_sensor_distances(sensor_max_range, num_obs, sensors, radius, ned_obstacle_positions, obs_order)
        sensors[:, 1] = new_dist
        return sensors

    @staticmethod
    def compute_obstacle_positions(sensor_angles, obstacle_pos, boat_pos):
        sensor_angle_len = len(sensor_angles)
        c, s = np.cos(sensor_angles), np.sin(sensor_angles)
        rm = np.linalg.inv(np.array([c, -s, s, c]).T.reshape(sensor_angle_len, 2, 2))
        n = obstacle_pos - boat_pos
        obs_pos = np.inner(rm, n).transpose(0, 2, 1)
        obs_pos[:, :, 1] *= -1
        return obs_pos

    @staticmethod
    @njit
    def _compute_sensor_distances(sensor_max_range, num_obs, sensors, radius, ned_obstacle_positions, obs_order):
        new_distances = np.full(len(sensors), sensor_max_range, np.float64)
        for i in range(len(sensors)):
            for j in range(num_obs):
                (obs_x, obs_y) = ned_obstacle_positions[i][j]
                obs_idx = obs_order[j]
                if obs_x < 0: continue
                delta = (radius[obs_idx] * radius[obs_idx]) - (obs_y * obs_y)
                if delta < 0: continue
                new_distance = obs_x - np.sqrt(delta)
                if new_distance < sensor_max_range:
                    new_distances[i] = min(new_distance, sensors[i][1])
                    break
        return new_distances

    # ==================== 物理与逻辑步进 ====================
    def step(self, action):
        if isinstance(action, np.ndarray):
            action = action.item() 

        state = self.state
        velocity = self.velocity
        position = self.position
        aux_vars = self.aux_vars
        last = self.last
        target = self.target

        u, v_ak, r_ak, ye, psi_ak, action_last = state
        u, v, r = velocity
        x, y, psi = position
        e_u_int, Ka_u, Ka_psi = aux_vars
        x_dot_last, y_dot_last, psi_dot_last, u_dot_last, v_dot_last, r_dot_last, e_u_last, Ka_dot_u_last, Ka_dot_psi_last = last
        x_0, y_0, desired_speed, ak, x_d, y_d = target

        eta = np.array([x, y, psi])
        upsilon = np.array([u, v, r])
        eta_dot_last = np.array([x_dot_last, y_dot_last, psi_dot_last])
        upsilon_dot_last = np.array([u_dot_last, v_dot_last, r_dot_last])

        action_dot = (action - action_last)/self.integral_step
        action_last = action

        psi_d = action + ak
        psi_d = np.where(np.greater(np.abs(psi_d), np.pi), (np.sign(psi_d))*(np.abs(psi_d)-2*np.pi), psi_d)

        Xu = -25
        Xuu = 0
        if(abs(upsilon[0]) > 1.2):
            Xu = 64.55
            Xuu = -70.92

        Yv = 0.5*(-40*1000*abs(upsilon[1])) * (1.1+0.0045*(1.01/0.09) - 0.1*(0.27/0.09)+0.016*(np.power((0.27/0.09), 2)))
        Yr = 6*(-3.141592*1000) * np.sqrt(np.power(upsilon[0], 2)+np.power(upsilon[1], 2))*0.09*0.09*1.01
        Nv = 0.06*(-3.141592*1000) * np.sqrt(np.power(upsilon[0], 2)+np.power(upsilon[1], 2))*0.09*0.09*1.01
        Nr = 0.02*(-3.141592*1000) * np.sqrt(np.power(upsilon[0], 2)+np.power(upsilon[1], 2))*0.09*0.09*1.01*1.01

        g_u = 1 / (self.m - self.X_u_dot)
        g_psi = 1 / (self.Iz - self.N_r_dot)

        f_u = (((self.m - self.Y_v_dot)*upsilon[1]*upsilon[2] + (Xuu*np.abs(upsilon[0]) + Xu*upsilon[0])) / (self.m - self.X_u_dot))
        f_psi = (((-self.X_u_dot + self.Y_v_dot)*upsilon[0]*upsilon[1] + (Nr * upsilon[2])) / (self.Iz - self.N_r_dot))

        e_psi = psi_d - eta[2]
        e_psi = np.where(np.greater(np.abs(e_psi), np.pi), (np.sign(e_psi))*(np.abs(e_psi)-2*np.pi), e_psi)
        e_psi_dot = 0 - upsilon[2]

        abs_e_psi = np.abs(e_psi)
        u_psi = 1/(1 + np.exp(10*(abs_e_psi*(2/np.pi) - 0.5)))
        # u_d_high = (desired_speed - self.min_speed)*u_psi + self.min_speed
        u_d_high = (desired_speed - self.min_speed)*u_psi + self.min_speed
        u_d = u_d_high

        e_u = u_d - upsilon[0]
        e_u_int = self.integral_step*(e_u + e_u_last)/2 + e_u_int

        sigma_u = e_u + self.lambda_u * e_u_int
        sigma_psi = e_psi_dot + self.lambda_psi * e_psi

        Ka_dot_u = np.where(np.greater(Ka_u, self.kmin_u), self.k_u * np.sign(np.abs(sigma_u) - self.mu_u), self.kmin_u)
        Ka_dot_psi = np.where(np.greater(Ka_psi, self.kmin_psi), self.k_psi * np.sign(np.abs(sigma_psi) - self.mu_psi), self.kmin_psi)

        Ka_u = self.integral_step*(Ka_dot_u + Ka_dot_u_last)/2 + Ka_u
        Ka_dot_u_last = Ka_dot_u

        Ka_psi = self.integral_step*(Ka_dot_psi + Ka_dot_psi_last)/2 + Ka_psi
        Ka_dot_psi_last = Ka_dot_psi

        ua_u = (-Ka_u * np.power(np.abs(sigma_u), 0.5) * np.sign(sigma_u)) - (self.k2_u * sigma_u)
        ua_psi = (-Ka_psi * np.power(np.abs(sigma_psi), 0.5) * np.sign(sigma_psi)) - (self.k2_psi * sigma_psi)

        Tx = ((self.lambda_u * e_u) - f_u - ua_u) / g_u
        Tz = ((self.lambda_psi * e_psi) - f_psi - ua_psi) / g_psi

        Tport = (Tx / 2) + (Tz / self.B)
        Tstbd = (Tx / (2*self.c)) - (Tz / (self.B*self.c))

        Tport = float(np.clip(Tport, -30, 36.5))
        Tstbd = float(np.clip(Tstbd, -30, 36.5))

        M = np.array([[self.m - self.X_u_dot, 0, 0],
                      [0, self.m - self.Y_v_dot, 0 - self.Y_r_dot],
                      [0, 0 - self.N_v_dot, self.Iz - self.N_r_dot]])
        T = np.array([Tport + self.c*Tstbd, 0, 0.5*self.B*(Tport - self.c*Tstbd)], dtype=np.float32)
        CRB = np.array([[0, 0, 0 - self.m * upsilon[1]],
                        [0, 0, self.m * upsilon[0]],
                        [self.m * upsilon[1], 0 - self.m * upsilon[0], 0]], dtype=np.float32)
        CA = np.array([[0, 0, 2 * ((self.Y_v_dot*upsilon[1]) + ((self.Y_r_dot + self.N_v_dot)/2) * upsilon[2])],
                       [0, 0, 0 - self.X_u_dot * self.m * upsilon[0]],
                       [2*(((0 - self.Y_v_dot) * upsilon[1]) - ((self.Y_r_dot+self.N_v_dot)/2) * upsilon[2]), self.X_u_dot * self.m * upsilon[0], 0]], dtype=np.float32)
        C = CRB + CA

        Dl = np.array([[0 - Xu, 0, 0], [0, 0 - Yv, 0 - Yr], [0, 0 - Nv, 0 - Nr]], dtype=np.float32)
        Dn = np.array([[Xuu * abs(upsilon[0]), 0, 0],
                       [0, self.Yvv * abs(upsilon[1]) + self.Yvr * abs(upsilon[2]), self.Yrv * abs(upsilon[1]) + self.Yrr * abs(upsilon[2])],
                       [0, self.Nvv * abs(upsilon[1]) + self.Nvr * abs(upsilon[2]), self.Nrv * abs(upsilon[1]) + self.Nrr * abs(upsilon[2])]], dtype=np.float32)
        D = Dl - Dn

        upsilon_dot = np.matmul(np.linalg.inv(M), (T - np.matmul(C, upsilon) - np.matmul(D, upsilon)))
        upsilon = (self.integral_step) * (upsilon_dot + upsilon_dot_last)/2 + upsilon
        upsilon_dot_last = upsilon_dot

        J = np.array([[np.cos(eta[2]), -np.sin(eta[2]), 0],
                      [np.sin(eta[2]), np.cos(eta[2]), 0],
                      [0, 0, 1]], dtype=np.float32)
        eta_dot = np.matmul(J, upsilon)
        eta = (self.integral_step)*(eta_dot+eta_dot_last)/2 + eta
        eta_dot_last = eta_dot

        psi = eta[2]
        psi = np.where(np.greater(np.abs(psi), np.pi), (np.sign(psi))*(np.abs(psi)-2*np.pi), psi)
        psi_ak = psi - ak
        psi_ak = np.where(np.greater(np.abs(psi_ak), np.pi), (np.sign(psi_ak))*(np.abs(psi_ak)-2*np.pi), psi_ak)

        ye = -(eta[0] - x_0)*np.sin(ak) + (eta[1] - y_0)*np.cos(ak)
        ye_abs = np.abs(ye)

        u_ak, v_ak = self.body_to_path(upsilon[0], upsilon[1], psi_ak)
        
        # 更新状态变量 (物理层)
        self.state = np.array([upsilon[0], v_ak, upsilon[2], ye, psi_ak, action_last], dtype=np.float32)
        self.velocity = np.array([upsilon[0], upsilon[1], upsilon[2]], dtype=np.float32)
        self.position = np.array([eta[0], eta[1], psi], dtype=np.float32)
        self.aux_vars = np.array([e_u_int, Ka_u, Ka_psi], dtype=np.float32)
        
        e_u_last = e_u 
        self.last = np.array([eta_dot_last[0], eta_dot_last[1], eta_dot_last[2], 
                             upsilon_dot_last[0], upsilon_dot_last[1], upsilon_dot_last[2], 
                             e_u_last, Ka_dot_u_last, Ka_dot_psi_last], dtype=np.float32)
# 1. 简单的二极管碰撞检测 (取消复杂的预警扣分，把雷达最大距离利用到极致)
        obstacle_distances, self.sensor_data = self._compute_sensor_measurement()
        min_dist = np.min(obstacle_distances)
        
        collision_reward = 0.0
        terminated = False
        if min_dist < 0.2:
            collision_reward = -50.0  # 撞击扣分
            terminated = True
            
        # 2. 引入平滑动作惩罚 (防止鬼畜转向)
        # 注意：你的 action_dot 其实就是动作变化率，我们可以直接利用
        delta_action_reward = -0.5 * np.abs(action_dot)

        # 3. 把你的物理循迹分改为纯指数形式 (学习 SimpleEnv 的优雅)
        # 假设 ye_abs 是横向误差，psi_ak 是角度误差
        k_ye = 2.0  # 调节敏感度
        ye_reward = np.exp(-np.abs(ye_abs / k_ye)) 
        angle_reward = np.exp(-np.abs(psi_ak))
        
        # 4. 综合奖励
        reward = ye_reward + angle_reward + collision_reward + delta_action_reward
        
        # 5. 放宽越界惩罚 (只要没跑出几十米，就不强行结束回合，给它绕路的自由)
        if ye_abs > self.max_ye or np.abs(eta[0]) > self.max_x:
            terminated = True
            if min_dist >= 0.2: # 如果不是撞死的，算迷路
                reward = -10.0

        truncated = False

        # 合并 雷达数据 到 状态输出
        sensor_obs = (self.sensor_data[:, 1] / self.sensor_max_range).astype(np.float32)
        obs = np.concatenate([self.state, sensor_obs]).astype(np.float32)
        info = {} 

        return obs, reward, terminated, truncated, info

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        x = self.np_random.uniform(low=-2.5, high=2.5)
        y = self.np_random.uniform(low=-2.5, high=2.5)
        psi = self.np_random.uniform(low=-np.pi, high=np.pi)
        
        upsilon = np.array([0.,0.,0.])
        eta_dot_last = np.array([0.,0.,0.])
        upsilon_dot_last = np.array([0.,0.,0.])
        e_u_int = Ka_u = Ka_psi = e_u_last = Ka_dot_u_last = Ka_dot_psi_last = action_last = 0.

        x_0 = self.np_random.uniform(low=-2.5, high=2.5)
        y_0 = self.np_random.uniform(low=-2.5, high=2.5)
        x_d = self.np_random.uniform(low=15, high=30)
        y_d = y_0
        desired_speed = self.np_random.uniform(low=1.4, high=2.4)

        ak = np.arctan2(y_d-y_0, x_d-x_0)
        psi_ak = psi - ak
        psi_ak = np.where(np.greater(np.abs(psi_ak), np.pi), np.sign(psi_ak)*(np.abs(psi_ak)-2*np.pi), psi_ak)
        ye = -(x - x_0)*np.sin(ak) + (y - y_0)*np.cos(ak)

        u_ak, v_ak = self.body_to_path(upsilon[0], upsilon[1], psi_ak)

        self.state = np.array([upsilon[0], v_ak, upsilon[2], ye, psi_ak, action_last])
        self.velocity = np.array([upsilon[0], upsilon[1], upsilon[2]])
        self.position = np.array([x, y, psi])
        self.aux_vars = np.array([e_u_int, Ka_u, Ka_psi])
        self.last = np.array([eta_dot_last[0], eta_dot_last[1], eta_dot_last[2], 
                             upsilon_dot_last[0], upsilon_dot_last[1], upsilon_dot_last[2], 
                             e_u_last, Ka_dot_u_last, Ka_dot_psi_last])
        self.target = np.array([x_0, y_0, desired_speed, ak, x_d, y_d])

        # ==================== 生成随机障碍物 ====================
        self.obstacle_n = self.np_random.integers(5, 15)
        self.obstacle_positions = self.np_random.uniform(low=0, high=25, size=(self.obstacle_n, 2))
        self.obstacle_radius = self.np_random.uniform(0.5, 1.5, size=self.obstacle_n)
        
        # 确保障碍物不会生成在船的脸上
        dists_to_boat = np.hypot(self.obstacle_positions[:, 0] - x, self.obstacle_positions[:, 1] - y)
        valid_idx = dists_to_boat > 2.0
        self.obstacle_positions = self.obstacle_positions[valid_idx]
        self.obstacle_radius = self.obstacle_radius[valid_idx]
        self.obstacle_n = len(self.obstacle_positions)

        # 初始雷达扫描
        _, self.sensor_data = self._compute_sensor_measurement()
        sensor_obs = (self.sensor_data[:, 1] / self.sensor_max_range).astype(np.float32)

        obs = np.concatenate([self.state, sensor_obs]).astype(np.float32)
        info = {}
        return obs, info

    def render(self):
        import pygame
        if self.render_mode is None: return

        screen_width = 800
        screen_height = 400 

        if self.screen is None:
            pygame.init()
            if self.render_mode == "human":
                pygame.display.init()
                self.screen = pygame.display.set_mode((screen_width, screen_height))
            else: 
                self.screen = pygame.Surface((screen_width, screen_height))
        
        if self.clock is None: self.clock = pygame.time.Clock()

        world_width = self.max_x - self.min_x
        world_height = self.max_y - self.min_y
        scale_x = screen_width / world_width
        scale_y = screen_height / world_height

        def to_pygame(x, y):
            px = int((x - self.min_x) * scale_x)
            py = int((y - self.min_y) * scale_y)
            return (px, screen_height - py)

        canvas = pygame.Surface((screen_width, screen_height))
        canvas.fill((200, 230, 255)) 

        start_p = to_pygame(self.target[0], self.target[1])
        end_p = to_pygame(self.target[4], self.target[5])
        pygame.draw.line(canvas, (255, 255, 255), start_p, end_p, 2)

        # ==================== 绘制障碍物 ====================
        if self.obstacle_n > 0:
            for i in range(self.obstacle_n):
                obs_x, obs_y = self.obstacle_positions[i]
                obs_center = to_pygame(obs_x, obs_y)
                obs_radius_px = int(self.obstacle_radius[i] * scale_x)
                pygame.draw.circle(canvas, (100, 100, 100), obs_center, obs_radius_px)

        # ==================== 绘制雷达射线 ====================
        # 提取船的坐标
        boat_x, boat_y = self.position[0], self.position[1]
        
        if self.sensor_data is not None:
            for i in range(self.sensor_count):
                angle = self.sensor_data[i, 0]  # 射线的绝对角度
                dist = self.sensor_data[i, 1]   # 测到的距离
                
                # 计算射线终点的世界坐标
                end_x = boat_x + dist * np.cos(angle)
                end_y = boat_y + dist * np.sin(angle)
                
                # 转换到 Pygame 屏幕坐标
                start_px = to_pygame(boat_x, boat_y)
                end_px = to_pygame(end_x, end_y)
                
                # 如果射线扫到了障碍物（距离小于最大量程），画成醒目的红色；否则画成淡淡的绿色
                if dist < self.sensor_max_range:
                    pygame.draw.line(canvas, (255, 100, 100), start_px, end_px, 1) # 发现障碍物：红色
                else:
                    pygame.draw.line(canvas, (150, 230, 150), start_px, end_px, 1) # 安全地带：淡绿色
        # ==================== 绘制雷达射线 ====================
                   
        boat_x, boat_y, boat_psi = self.position[0], self.position[1], self.position[2]
        boat_center = to_pygame(boat_x, boat_y)

        b_l, b_w = 20, 10
        pts = [(b_l, 0), (-b_l/2, b_w), (-b_l/2, -b_w)]
        rotated_pts = []
        for pt in pts:
            rx = pt[0] * np.cos(-boat_psi) - pt[1] * np.sin(-boat_psi)
            ry = pt[0] * np.sin(-boat_psi) + pt[1] * np.cos(-boat_psi)
            rotated_pts.append((boat_center[0] + rx, boat_center[1] + ry))

        pygame.draw.polygon(canvas, (255, 50, 50), rotated_pts)

        if self.render_mode == "human":
            self.screen.blit(canvas, (0, 0))
            pygame.event.pump()
            pygame.display.flip()
            self.clock.tick(self.metadata["render_fps"])
        else:
            return np.transpose(np.array(pygame.surfarray.pixels3d(canvas)), axes=(1, 0, 2))

    def close(self):
        if self.screen is not None:
            import pygame
            pygame.display.quit()
            pygame.quit()

    def compute_reward(self, ye, psi_ak, action_dot):
        psi_ak = np.abs(psi_ak)
        reward_action = self.w_action*np.math.tanh(-self.c_action*np.power(action_dot, 2))
        reward_ye = np.where(np.greater(ye, self.sigma_ye), np.exp(-self.k_ye*ye), np.exp(-self.k_ye*np.power(ye, 2)/self.sigma_ye)).item()
        reward_ak = -np.exp(self.k_ak*(psi_ak - np.pi))
        reward = np.where(np.less(psi_ak, np.pi/2), reward_action + reward_ye, reward_ak).item()
        return reward

    def body_to_path(self, x2, y2, alpha):
        p = np.array([x2, y2])
        J = self.rotation_matrix(alpha)
        n = J.dot(p)
        return (n[0], n[1])

    def rotation_matrix(self, angle):
        return np.array([[np.math.cos(angle), -1*np.math.sin(angle)],
                         [np.math.sin(angle), np.math.cos(angle)]])