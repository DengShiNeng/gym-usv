import gymnasium as gym
import sys
import os

# 获取项目根目录（脚本的上级目录）
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)  # /home/cheng/Desktop/gym-usv

# 强制插入到 sys.path 最前面
if project_root not in sys.path:
    sys.path.insert(0, project_root)
    print(f"[DEBUG] Added {project_root} to sys.path")
import gym_usv

try:
    # 尝试加载你在 sb3_train.py 中使用的环境
    env = gym.make("usv-simple")
    print("成功！'usv-simple' 环境已就绪，无需 usv_libs_py。")
    obs, info = env.reset()
    print("Reset 成功，观测空间维度:", obs.shape)
except Exception as e:
    print("仍然报错:", e)