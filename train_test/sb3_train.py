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
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.vec_env import DummyVecEnv
import wandb
from stable_baselines3.common.callbacks import BaseCallback
import gym_usv
from torch import nn
from wandb_callback import WandbCallback
from config import config_sac

# env_name = "usv-asmc-v0"
env_name = "usv-pid-v0"
total_timesteps = 10e6

config = config_sac

run = wandb.init(
    project="usv-asmc-simple",
    config=config,
    sync_tensorboard=True,  # auto-upload sb3's tensorboard metrics
    save_code=True,  # optional
)

# 录制视频，查看运行过程
class VideoCallback(BaseCallback):
    def __init__(self, verbose=0):
        super(VideoCallback, self).__init__(verbose)

        self.video_filenames = set()

    def _on_training_start(self) -> None:
        pass

    def _on_rollout_start(self) -> None:
        pass

    def _on_step(self) -> bool:
        return True

    def _on_rollout_end(self) -> None:
        for filename in os.listdir(f"videos/{run.id}"):
            if filename not in self.video_filenames and filename.endswith(".mp4"):
                # wandb.log({f"videos": wandb.Video(f"videos/{run.id}/{filename}")})
                wandb.log({f"videos": wandb.Video(f"videos/{run.id}/{filename}", format="mp4")})
                self.video_filenames.add(filename)

    def _on_training_end(self) -> None:
        pass

def make_env():
    env = gym.make(env_name, render_mode="rgb_array")

    env = gym.wrappers.TimeLimit(env, max_episode_steps=2000)

    # env = gym.wrappers.FrameStack(env, 5)
    gym.wrappers.FrameStackObservation(env, 5)
    env = gym.wrappers.RecordEpisodeStatistics(env)  # record stats such as returns
    # 关键：添加视频录制 Wrapper
    env = gym.wrappers.RecordVideo(
        env, 
        video_folder=f"videos/{run.id}",
        episode_trigger=lambda x: x % 50 == 0 # 每50个回合录一个
    )
    return env

env = DummyVecEnv([make_env])

# --- 验证环境身份的代码 ---
print("\n" + "="*30)
print(f"当前运行的环境 ID: {env_name}")
print(f"环境的观测空间维度: {env.observation_space.shape}")
print("="*30 + "\n")

model = SAC("MlpPolicy", env, verbose=1, tensorboard_log=f"runs/{run.id}", **config)
model.learn(
    total_timesteps=total_timesteps,
    callback=[WandbCallback(
        gradient_save_freq=5000,
        model_save_freq=100000,
        model_save_path=f"models/usv_pid_env",
        verbose=1,
    ), 
    # VideoCallback()
    ],
)
run.finish()