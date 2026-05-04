import sys
import os

# 获取项目根目录（脚本的上级目录）
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)  # /home/cheng/Desktop/gym-usv

# 强制插入到 sys.path 最前面
if project_root not in sys.path:
    sys.path.insert(0, project_root)
    print(f"[DEBUG] Added {project_root} to sys.path")
    

import gymnasium as gym
from stable_baselines3 import SAC
import gym_usv
import numpy as np

# 1. 设置环境和模型路径
env_name = "usv-asmc-advanced-v0"
# 请修改为你在 models/ 下保存的实际模型文件名（例如 model_200000_steps.zip）
model_path = "models/usv_asmc_env_advanced1/model_5.zip" 

# 2. 创建测试环境
# 注意：测试时我们通常开启 "human" 模式来实时观看
env = gym.make(env_name, render_mode="human")

# 3. 加载训练好的模型
model = SAC.load(model_path)

print(f"成功加载模型: {model_path}")

# 4. 开始测试循环
obs, info = env.reset()
print("Observation shape:", obs.shape)
for i in range(5000):  # 运行 2000 个时间步
    # 使用 deterministic=True 保证输出的是模型认为的最优动作，而不是带噪声的探索动作
    action, _states = model.predict(obs, deterministic=True)
    
    # 执行动作
    obs, reward, terminated, truncated, info = env.step(action)
    
    # 实时渲染画面
    env.render()
    
    if terminated or truncated:
        print("回合结束，正在重置...")
        obs, info = env.reset()

env.close()