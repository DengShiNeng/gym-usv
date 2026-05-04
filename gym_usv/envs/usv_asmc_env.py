"""
@author: Alejandro Gonzalez 

Environment of an Unmanned Surface Vehicle with an
Adaptive Sliding Mode Controller to train guidance
laws on the OpenAI Gym library.
"""

import gymnasium as gym
from gymnasium import error, spaces, utils
from gymnasium.utils import seeding
import numpy as np

class UsvAsmcEnv(gym.Env):
    # metadata = {'render.modes': ['human', 'rgb-array'], 'render_fps': 30}
    metadata = {'render_modes': ['human', 'rgb_array'], 'render_fps': 30} # 修正点：改为下划线

    # def __init__(self):
    def __init__(self, render_mode=None): # 增加 render_mode 参数
        super().__init__()
        self.render_mode = render_mode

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

        self.state = None
        self.velocity = None
        self.position = None
        self.aux_vars = None
        self.last = None
        self.target = None

        self.screen = None
        self.clock = None
        self.isopen = False

        self.max_y = 10
        self.min_y = -10
        self.max_x = 30
        self.min_x = -10

        self.viewer = None

        #TODO Normalize action
        self.min_action = -np.pi/2
        self.max_action = np.pi/2

        self.c_action = 1. / np.power((self.max_action/2-self.min_action/2)/self.integral_step, 2)
        self.w_action = 0.2

        self.min_uv = -1.5
        self.max_uv = 1.5
        self.min_r = -1.
        self.max_r = 1.
        self.min_ye = -10
        self.max_ye = 10
        self.min_psi_ak = -np.pi
        self.max_psi_ak = np.pi

        self.low_state = np.array([self.min_uv, self.min_uv, self.min_r, self.min_ye, self.min_psi_ak, self.min_action], dtype=np.float32)
        self.high_state = np.array([self.max_uv, self.max_uv, self.max_r, self.max_ye, self.max_psi_ak, self.max_action], dtype=np.float32)

        self.action_space = spaces.Box(low=self.min_action, high=self.max_action,
                                       shape=(1,), dtype=np.float32)

        self.observation_space = spaces.Box(low=self.low_state, high=self.high_state,
                                            dtype=np.float32)


    def step(self, action):

        # === 核心修复：将输入的数组动作转为标量数字 ===
        if isinstance(action, np.ndarray):
            action = action.item() 
        # =========================================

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

        Yv = 0.5*(-40*1000*abs(upsilon[1])) * \
            (1.1+0.0045*(1.01/0.09) - 0.1*(0.27/0.09)+0.016*(np.power((0.27/0.09), 2)))
        Yr = 6*(-3.141592*1000) * \
            np.sqrt(np.power(upsilon[0], 2)+np.power(upsilon[1], 2))*0.09*0.09*1.01
        Nv = 0.06*(-3.141592*1000) * \
            np.sqrt(np.power(upsilon[0], 2)+np.power(upsilon[1], 2))*0.09*0.09*1.01
        Nr = 0.02*(-3.141592*1000) * \
            np.sqrt(np.power(upsilon[0], 2)+np.power(upsilon[1], 2))*0.09*0.09*1.01*1.01

        g_u = 1 / (self.m - self.X_u_dot)
        g_psi = 1 / (self.Iz - self.N_r_dot)

        f_u = (((self.m - self.Y_v_dot)*upsilon[1]*upsilon[2] + (Xuu*np.abs(upsilon[0]) + Xu*upsilon[0])) / (self.m - self.X_u_dot))
        f_psi = (((-self.X_u_dot + self.Y_v_dot)*upsilon[0]*upsilon[1] + (Nr * upsilon[2])) / (self.Iz - self.N_r_dot))

        e_psi = psi_d - eta[2]
        e_psi = np.where(np.greater(np.abs(e_psi), np.pi), (np.sign(e_psi))*(np.abs(e_psi)-2*np.pi), e_psi)
        e_psi_dot = 0 - upsilon[2]

        abs_e_psi = np.abs(e_psi)

        u_psi = 1/(1 + np.exp(10*(abs_e_psi*(2/np.pi) - 0.5)))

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

        Tport = np.where(np.greater(Tport, 36.5), 36.5, Tport)
        Tport = np.where(np.less(Tport, -30), -30, Tport)
        Tstbd = np.where(np.greater(Tstbd, 36.5), 36.5, Tstbd)
        Tstbd = np.where(np.less(Tstbd, -30), -30, Tstbd)

        # === 核心修复点：强制转换为标量 ===
        Tport = float(Tport) 
        Tstbd = float(Tstbd)
        # =================================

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

        Dl = np.array([[0 - Xu, 0, 0],
                       [0, 0 - Yv, 0 - Yr],
                       [0, 0 - Nv, 0 - Nr]], dtype=np.float32)

        Dn = np.array([[Xuu * abs(upsilon[0]), 0, 0],
                       [0, self.Yvv * abs(upsilon[1]) + self.Yvr * abs(upsilon[2]), self.Yrv *
                        abs(upsilon[1]) + self.Yrr * abs(upsilon[2])],
                       [0, self.Nvv * abs(upsilon[1]) + self.Nvr * abs(upsilon[2]), self.Nrv * abs(upsilon[1]) + self.Nrr * abs(upsilon[2])]], dtype=np.float32)

        D = Dl - Dn

        upsilon_dot = np.matmul(np.linalg.inv(
            M), (T - np.matmul(C, upsilon) - np.matmul(D, upsilon)))
        upsilon = (self.integral_step) * (upsilon_dot +
                                               upsilon_dot_last)/2 + upsilon  # integral
        upsilon_dot_last = upsilon_dot

        J = np.array([[np.cos(eta[2]), -np.sin(eta[2]), 0],
                      [np.sin(eta[2]), np.cos(eta[2]), 0],
                      [0, 0, 1]], dtype=np.float32)

        eta_dot = np.matmul(J, upsilon)  # transformation into local reference frame
        eta = (self.integral_step)*(eta_dot+eta_dot_last)/2 + eta  # integral
        eta_dot_last = eta_dot

        psi = eta[2]
        psi = np.where(np.greater(np.abs(psi), np.pi), (np.sign(psi))*(np.abs(psi)-2*np.pi), psi)

        psi_ak = psi - ak
        psi_ak = np.where(np.greater(np.abs(psi_ak), np.pi), (np.sign(psi_ak))*(np.abs(psi_ak)-2*np.pi), psi_ak)

        # ... 前面计算 ye 的代码 ...
        ye = -(eta[0] - x_0)*np.sin(ak) + (eta[1] - y_0)*np.cos(ak)
        ye_abs = np.abs(ye)

        # 1. 【补全缺失变量】计算 v_ak，否则 self.state 会报错
        u_ak, v_ak = self.body_to_path(upsilon[0], upsilon[1], psi_ak)

        # 2. 【核心修复】计算基础奖励 (调用类内部定义的 compute_reward)
        # 必须在 return 之前给 reward 赋值
        current_reward = self.compute_reward(ye_abs, psi_ak, action_dot)

        # 3. 判定 Terminated 并更新 reward
        if ye_abs > self.max_ye or np.abs(eta[0]) > self.max_x:
            terminated = True
            reward = -1.0  # 失败惩罚
        else:
            terminated = False
            reward = float(current_reward) # 正常行驶奖励，强制转为标量

        truncated = False

        # 更新状态记录 (确保所有变量如 v_ak 已经定义)
        self.state = np.array([upsilon[0], v_ak, upsilon[2], ye, psi_ak, action_last], dtype=np.float32)
        
        # ... 更新 self.velocity, self.position, self.aux_vars ...
        self.velocity = np.array([upsilon[0], upsilon[1], upsilon[2]], dtype=np.float32)
        self.position = np.array([eta[0], eta[1], psi], dtype=np.float32)
        self.aux_vars = np.array([e_u_int, Ka_u, Ka_psi], dtype=np.float32)

        # 4. 【关键更新】更新 e_u_last，否则积分逻辑会出问题
        e_u_last = e_u 
        self.last = np.array([eta_dot_last[0], eta_dot_last[1], eta_dot_last[2], 
                             upsilon_dot_last[0], upsilon_dot_last[1], upsilon_dot_last[2], 
                             e_u_last, Ka_dot_u_last, Ka_dot_psi_last], dtype=np.float32)

        obs = self.state.reshape(self.observation_space.shape[0]).astype(np.float32)
        info = {} 

        return obs, reward, terminated, truncated, info

        # ye_abs = np.abs(ye)

        # reward = self.compute_reward(ye_abs, psi_ak, action_dot)

        # u_ak, v_ak = self.body_to_path(upsilon[0], upsilon[1], psi_ak)

        # if ye_abs > self.max_ye or np.abs(eta[0]) > self.max_x:
        #     done = True
        #     reward = -1
        # else:
        #     done = False

        # self.state = np.array([upsilon[0], v_ak, upsilon[2], ye, psi_ak, action_last], dtype=np.float32)
        # self.velocity = np.array([upsilon[0], upsilon[1], upsilon[2]], dtype=np.float32)
        # self.position = np.array([eta[0], eta[1], psi], dtype=np.float32)
        # self.aux_vars = np.array([e_u_int, Ka_u, Ka_psi], dtype=np.float32)
        # self.last = np.array([eta_dot_last[0], eta_dot_last[1], eta_dot_last[2], upsilon_dot_last[0], upsilon_dot_last[1], upsilon_dot_last[2], e_u_last, Ka_dot_u_last, Ka_dot_psi_last], dtype=np.float32)

        # state = self.state.reshape(self.observation_space.shape[0]).astype(np.float32)

        # return state, reward, done, {}


    def reset(self, seed=None, options=None):
        # 核心修复：调用 super().reset
        super().reset(seed=seed)
        
        # 使用 self.np_random 代替 np.random 保证随机种子可控
        x = self.np_random.uniform(low=-2.5, high=2.5)
        y = self.np_random.uniform(low=-2.5, high=2.5)
        psi = self.np_random.uniform(low=-np.pi, high=np.pi)
        
        # ... [此处初始化 upsilon, eta_dot_last 等变量，与你原逻辑一致] ...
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
        self.position = np.array([x, y, psi]) # 修正：使用生成的随机值
        self.aux_vars = np.array([e_u_int, Ka_u, Ka_psi])
        self.last = np.array([eta_dot_last[0], eta_dot_last[1], eta_dot_last[2], 
                             upsilon_dot_last[0], upsilon_dot_last[1], upsilon_dot_last[2], 
                             e_u_last, Ka_dot_u_last, Ka_dot_psi_last])
        self.target = np.array([x_0, y_0, desired_speed, ak, x_d, y_d])

        obs = self.state.reshape(self.observation_space.shape[0]).astype(np.float32)
        info = {}

        # 核心修复：返回 (obs, info)
        return obs, info
    
    # def reset(self):

    #     x = np.random.uniform(low=-2.5, high=2.5)
    #     y = np.random.uniform(low=-2.5, high=2.5)
    #     psi = np.random.uniform(low=-np.pi, high=np.pi)
    #     eta = np.array([x, y])
    #     upsilon = np.array([0.,0.,0.])
    #     eta_dot_last = np.array([0.,0.,0.])
    #     upsilon_dot_last = np.array([0.,0.,0.])
    #     e_u_int = 0.
    #     Ka_u = 0.
    #     Ka_psi = 0.
    #     e_u_last = 0.
    #     Ka_dot_u_last = 0.
    #     Ka_dot_psi_last = 0.
    #     action_last = 0.

    #     x_0 = np.random.uniform(low=-2.5, high=2.5)
    #     y_0 = np.random.uniform(low=-2.5, high=2.5)
    #     x_d = np.random.uniform(low=15, high=30)
    #     y_d = y_0
    #     desired_speed = np.random.uniform(low=1.4, high=2.4)

    #     ak = np.math.atan2(y_d-y_0,x_d-x_0)
    #     ak = np.float32(ak)

    #     psi_ak = psi - ak
    #     psi_ak = np.where(np.greater(np.abs(psi_ak), np.pi), np.sign(psi_ak)*(np.abs(psi_ak)-2*np.pi), psi_ak)
    #     psi_ak = np.float32(psi_ak)
    #     ye = -(x - x_0)*np.math.sin(ak) + (y - y_0)*np.math.cos(ak)

    #     u_ak, v_ak = self.body_to_path(upsilon[0], upsilon[1], psi_ak)

    #     self.state = np.array([upsilon[0], v_ak, upsilon[2], ye, psi_ak, action_last])
    #     self.velocity = np.array([upsilon[0], upsilon[1], upsilon[2]])
    #     self.position = np.array([eta[0], eta[1], psi])
    #     self.aux_vars = np.array([e_u_int, Ka_u, Ka_psi])
    #     self.last = np.array([eta_dot_last[0], eta_dot_last[1], eta_dot_last[2], upsilon_dot_last[0], upsilon_dot_last[1], upsilon_dot_last[2], e_u_last, Ka_dot_u_last, Ka_dot_psi_last])
    #     self.target = np.array([x_0, y_0, desired_speed, ak, x_d, y_d])

    #     state = self.state.reshape(self.observation_space.shape[0]).astype(np.float32)

    #     return state

    def render(self):
        import pygame
        from pygame import gfxdraw

        if self.render_mode is None:
            return

        screen_width = 800
        screen_height = 400 # 宽度拉长一点，方便看小船航行

        # 1. 初始化 Pygame 窗口
        if self.screen is None:
            pygame.init()
            if self.render_mode == "human":
                pygame.display.init()
                self.screen = pygame.display.set_mode((screen_width, screen_height))
            else: # rgb_array
                self.screen = pygame.Surface((screen_width, screen_height))
        
        if self.clock is None:
            self.clock = pygame.time.Clock()

        # 2. 坐标转换逻辑 (根据你的世界坐标范围进行缩放)
        world_width = self.max_x - self.min_x
        world_height = self.max_y - self.min_y
        scale_x = screen_width / world_width
        scale_y = screen_height / world_height

        def to_pygame(x, y):
            # 将世界坐标 (x, y) 映射到屏幕 (px, py)
            px = int((x - self.min_x) * scale_x)
            py = int((y - self.min_y) * scale_y)
            # Pygame y轴向下，所以要做个镜像翻转
            return (px, screen_height - py)

        # 3. 绘图
        canvas = pygame.Surface((screen_width, screen_height))
        canvas.fill((200, 230, 255)) # 浅蓝色背景（代表水面）

        # 绘制目标路径 (直线)
        start_p = to_pygame(self.target[0], self.target[1])
        end_p = to_pygame(self.target[4], self.target[5])
        pygame.draw.line(canvas, (255, 255, 255), start_p, end_p, 2) # 白色航线

        # 绘制小船
        boat_x, boat_y = self.position[0], self.position[1]
        boat_psi = self.position[2]
        boat_center = to_pygame(boat_x, boat_y)

        # 创建一个小船的多边形 (尖头朝前)
        b_l, b_w = 20, 10
        # 定义相对于中心点的四个顶点
        pts = [
            (b_l, 0),          # 船头
            (-b_l/2, b_w),     # 左后
            (-b_l/2, -b_w)     # 右后
        ]
        
        # 旋转多边形
        rotated_pts = []
        for pt in pts:
            # 旋转矩阵计算 (注意：Pygame 坐标系与数学角度的对应)
            rx = pt[0] * np.cos(-boat_psi) - pt[1] * np.sin(-boat_psi)
            ry = pt[0] * np.sin(-boat_psi) + pt[1] * np.cos(-boat_psi)
            rotated_pts.append((boat_center[0] + rx, boat_center[1] + ry))

        pygame.draw.polygon(canvas, (255, 50, 50), rotated_pts) # 红色小船

        # 4. 显示输出
        if self.render_mode == "human":
            self.screen.blit(canvas, (0, 0))
            pygame.event.pump()
            pygame.display.flip()
            self.clock.tick(self.metadata["render_fps"])
        else:
            return np.transpose(
                np.array(pygame.surfarray.pixels3d(canvas)), axes=(1, 0, 2)
            )
        

    # def render(self, mode='human'):
    #     screen_width = 400
    #     screen_height = 800

    #     world_width = self.max_y - self.min_y
    #     scale = screen_width / world_width
    #     boat_width = 15
    #     boat_height = 20

    #     if self.viewer is None:
    #         from gymnasium.envs.classic_control import rendering
    #         self.viewer = rendering.Viewer(screen_width, screen_height)

    #         clearance = 10
    #         l, r, t, b = -boat_width/2, boat_width/2, boat_height, 0
    #         boat = rendering.FilledPolygon([(l,b), (l,t), (r,t), (r,b)])
    #         boat.add_attr(rendering.Transform(translation=(0, clearance)))
    #         self.boat_trans = rendering.Transform()
    #         boat.add_attr(self.boat_trans)
    #         self.viewer.add_geom(boat)

    #     x_0 = (self.target[0] - self.min_x)*scale
    #     y_0 = (self.target[1] - self.min_y)*scale
    #     x_d = (self.target[4] - self.min_x)*scale
    #     y_d = (self.target[5] - self.min_y)*scale
    #     start = (y_0, x_0)
    #     end = (y_d, x_d)

    #     self.viewer.draw_line(start, end)

    #     x = self.position[0]
    #     y = self.position[1]
    #     psi = self.position[2]

    #     self.boat_trans.set_translation((y-self.min_y)*scale, (x-self.min_x)*scale)
    #     self.boat_trans.set_rotation(-psi)

    #     self.viewer.draw_line(start, end)

    #     return self.viewer.render()

    def _create_image_array(self, screen, size):
        import pygame

        scaled_screen = pygame.transform.smoothscale(screen, size)
        return np.transpose(
            np.array(pygame.surfarray.pixels3d(scaled_screen)), axes=(1, 0, 2)
        )

    def close(self):
        if self.screen is not None:
            import pygame

            pygame.display.quit()
            self.isopen = False
            pygame.quit()

        if self.viewer:
            self.viewer.close()
            self.viewer = None

    def compute_reward(self, ye, psi_ak, action_dot):

        psi_ak = np.abs(psi_ak)

        reward_action = self.w_action*np.math.tanh(-self.c_action*np.power(action_dot, 2))
        reward_ye = np.where(np.greater(ye, self.sigma_ye), np.exp(-self.k_ye*ye), np.exp(-self.k_ye*np.power(ye, 2)/self.sigma_ye)).item()
        reward_ak = -np.exp(self.k_ak*(psi_ak - np.pi))

        reward = np.where(np.less(psi_ak, np.pi/2), reward_action + reward_ye, reward_ak).item()
        #reward = reward_action + reward_ye + reward_ak
        return reward

    def body_to_path(self, x2, y2, alpha):
        '''
        @name: body_to_path
        @brief: Coordinate transformation between body and path reference frames.
        @param: x2: target x coordinate in body reference frame
                y2: target y coordinate in body reference frame
        @return: path_x2: target x coordinate in path reference frame
                 path_y2: target y coordinate in path reference frame
        '''
        p = np.array([x2, y2])
        J = self.rotation_matrix(alpha)
        n = J.dot(p)
        path_x2 = n[0]
        path_y2 = n[1]
        return (path_x2, path_y2)

    def rotation_matrix(self, angle):
        '''
        @name: rotation_matrix
        @brief: Transformation matrix template.
        @param: angle: angle of rotation
        @return: J: transformation matrix
        '''
        J = np.array([[np.math.cos(angle), -1*np.math.sin(angle)],
                      [np.math.sin(angle), np.math.cos(angle)]])
        return (J)