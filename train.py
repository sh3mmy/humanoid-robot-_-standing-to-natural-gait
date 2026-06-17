# =============================================================================
# HUMANOID LOCOMOTION RL — TRAINING PIPELINE
# Project: humanoid-locomotion-rl
# Author:  Shemaiah Osuchukwu
# =============================================================================
# WHAT THIS SCRIPT DOES:
#   Trains a humanoid agent in MuJoCo using Proximal Policy Optimisation (PPO)
#   with curriculum learning stages, wandb metric logging, and screenshot
#   capture for portfolio documentation.
#
# HOW TO RUN:
#   python3 train.py --stage 1 --timesteps 500000
# =============================================================================

#imports

import os
import argparse
import numpy as np
import gymnasium as gym
import wandb
import imageio
import logging

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.monitor import Monitor


# -----------------------------------------------------------------------------
# SECTION 2 — ARGUMENT PARSER
# Allows you to pass --stage and --timesteps from the command line so you can
# run each curriculum stage independently without editing the script.
#
# WHAT TO WRITE:
#   Create an ArgumentParser with two arguments:
#     --stage      (int, default=1)  the curriculum stage number
#     --timesteps  (int, default=500000)  total training steps
#
#   https://docs.python.org/3/library/argparse.html
# -----------------------------------------------------------------------------

parser = argparse.ArgumentParser(description="Teach a humanoid how to human")

parser.add_argument("--stage", type=int, default=1,
                  help="The lesson the robot is currently on")
parser.add_argument("--timesteps", type=int, default=500000,
                  help="duration of the lesson in attempts")

args=parser.parse_args()

# -----------------------------------------------------------------------------
# SECTION 3 — CURRICULUM STAGE CONFIGURATION
# Each stage in the curriculum has a different reward shaping goal.
# This dictionary maps stage numbers to human-readable descriptions and
# any environment kwargs you want to pass for that stage.
#
# CURRICULUM STAGES:
#   Stage 1 — Maintain upright posture (balance, no falling)
#   Stage 2 — Weight shifting (transfer centre of mass side to side)
#   Stage 3 — Basic forward locomotion (walking)
#   Stage 4 — Human-like gait (natural joint angles, energy efficiency)
#   Stage 5 — Perturbation robustness (balance on uneven ground)
#
#
#   https://docs.python.org/3/tutorial/datastructures.html#dictionaries
# -----------------------------------------------------------------------------

STAGES = {
    1:{
        "name" : "Stage 1: Balance",
        "description" : "Maintaining an upright posture",
        "env_kwargs" : {},

    },
    2:{
        "name" : "Stage 2: Swaying",
        "description" : "Transfering weight from side to side",
        "env_kwargs" : {},
    },
    3:{
        "name" : "Stage 3: walking",
        "description" : "Basic forward locomotion",
        "env_kwargs" : {},
    },
    4:{
        "name" : "Stage 4: Walking Properly",
        "description" : "Maintaining a Human-like gait",
        "env_kwargs" : {},
    },
    5:{
        "name" : "Stage 5: balance on uneven ground",
        "description" : "Maintaining an upright posture despite Perturbations ",
        "env_kwargs" : {},
    },
}


# -----------------------------------------------------------------------------
# SECTION 4 — CUSTOM REWARD WRAPPER
# MuJoCo's default Humanoid-v5 reward function encourages forward speed.
# For curriculum learning you need to override this per stage.
#
# WHAT TO WRITE:
#   A class that inherits from gym.Wrapper. Override the step() method to:
#     1. Call the parent step() to get the default observation, reward, etc.
#     2. Compute your own reward on top (or instead of) the default one.
#     3. Return the modified reward.
#
#   Stage 1 reward components to implement:
#     + reward for keeping torso height above a threshold (not falling)
#     - penalty proportional to distance from upright orientation
#     - penalty for large joint velocities (penalise flailing)
#     - penalty for energy use (action magnitude squared)
#
# LEARN HOW:
#   Gymnasium wrappers:    https://gymnasium.farama.org/tutorials/gymnasium_basics/gymnasium_wrappers/
#   Humanoid observation:  https://gymnasium.farama.org/environments/mujoco/humanoid/
#   (The observation vector tells you torso height, joint angles, velocities)
# -----------------------------------------------------------------------------

class CurriculumRewardWrapper(gym.Wrapper):
    def _init_(self, env, stage):
        super().__init__(env)
        self.stage= self.stage
        self.min_torso_height = 1.0
        self.previous_joint_velocities = None
        self.perturbation_counter = 0
        self.perturbation_interval = 100

    def step(self,action):
        obs, reward, truncated, info =self.env.step(action)

        torso_height = obs[0] #z-height of torso centre of mass
        falling_forward= obs[26]
        falling_sideways= obs[25]
        joint_velocity= obs[22:44]# angular velocity of all the joints 
        waddle=0.4
        max_forward= 0.4
        min_backward= -0.2
        forward_velocity= obs[22]
        lateral_velocity= abs(obs[23])

        if self.stage==1:
            if torso_height>self.min_torso_height:
                standing_bonus= 1.0
            else:
                standing_bonus= -1.0

            if min_backward > falling_forward > max_forward:
                fall_penalty = -(abs(obs[26]))* 0.5
                standing_bonus=-1.0
        
            speeding_ticket= -np.sum(joint_velocity ** 2) * 0.01
            energy = -np.sum(action ** 2) * 0.01

            custom_reward = standing_bonus + fall_penalty + speeding_ticket + energy
            info["custom reward"] = custom_reward
            info["torso_height"] = torso_height
            info["standing_bonus"] = standing_bonus
            info["falling"] = fall_penalty
            info["speeding_ticket"] = speeding_ticket
            info["energy"] = energy

    
        
        
        



# -----------------------------------------------------------------------------
# SECTION 5 — WANDB LOGGING CALLBACK
# Stable Baselines 3 uses callbacks to run custom code during training.
# This callback logs episode reward and length to wandb so you get a live
# dashboard of training progress.
#
# WHAT TO WRITE:
#   A class that inherits from BaseCallback. Implement:
#     __init__()             : call super().__init__(), store screenshot interval
#     _on_step()             : called every environment step — log to wandb,
#                              save a screenshot every N steps using imageio
#     _on_training_end()     : save the final model and log a completion message
#
#   Logging to wandb inside _on_step():
#     - Access episode reward from self.locals["infos"]
#     - Call wandb.log({"episode_reward": value, "timestep": self.num_timesteps})
#
#   Saving a screenshot:
#     - Call self.training_env.render() to get an RGB array
#     - Use imageio.imwrite(filepath, rgb_array) to save it
#
# LEARN HOW:
#   SB3 callbacks:  https://stable-baselines3.readthedocs.io/en/master/guide/callbacks.html
#   wandb logging:  https://docs.wandb.ai/guides/track/log
#   imageio:        https://imageio.readthedocs.io/en/stable/
# -----------------------------------------------------------------------------

# class WandbScreenshotCallback(BaseCallback):
#     YOUR CODE HERE


# -----------------------------------------------------------------------------
# SECTION 6 — ENVIRONMENT FACTORY
# A function that creates, wraps, and normalises the environment for a given
# curriculum stage.
#
# WHAT TO WRITE:
#   A function make_env(stage_config) that:
#     1. Calls gym.make("Humanoid-v5", render_mode="rgb_array",
#                       **stage_config["env_kwargs"])
#     2. Wraps it with Monitor (for episode logging)
#     3. Wraps it with your CurriculumRewardWrapper
#     4. Returns a lambda that returns this wrapped env
#        (DummyVecEnv expects a list of callables)
#
#   Then outside the function, wrap the DummyVecEnv with VecNormalize to
#   normalise observations and rewards — this significantly improves training
#   stability on humanoid tasks.
#
# LEARN HOW:
#   VecNormalize:  https://stable-baselines3.readthedocs.io/en/master/guide/vec_envs.html
#   Monitor:       https://stable-baselines3.readthedocs.io/en/master/common/monitor.html
# -----------------------------------------------------------------------------

# def make_env(stage_config):
#     YOUR CODE HERE


# -----------------------------------------------------------------------------
# SECTION 7 — PPO MODEL CONFIGURATION
# PPO (Proximal Policy Optimisation) is the standard RL algorithm for
# continuous control tasks like humanoid locomotion. Used by OpenAI, DeepMind,
# and most robotics labs for this class of problem.
#
# WHAT TO WRITE:
#   Instantiate a PPO model with these parameters as a starting point:
#     policy         = "MlpPolicy"  (multi-layer perceptron — standard for state-based obs)
#     env            = your normalised VecEnv
#     learning_rate  = 3e-4
#     n_steps        = 2048         (steps collected before each update)
#     batch_size     = 64
#     n_epochs       = 10
#     gamma          = 0.99         (discount factor)
#     gae_lambda     = 0.95         (generalised advantage estimation)
#     clip_range     = 0.2          (PPO clip parameter)
#     verbose        = 1
#     tensorboard_log= "./results/tensorboard/"
#
#   If loading from a previous stage (curriculum continuation), load the saved
#   model weights using PPO.load() and set the new environment on it.
#
# LEARN HOW:
#   PPO docs:        https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html
#   Curriculum RL:   https://stable-baselines3.readthedocs.io/en/master/guide/examples.html
# -----------------------------------------------------------------------------

# model = YOUR CODE HERE


# -----------------------------------------------------------------------------
# SECTION 8 — WANDB INITIALISATION
# Initialise a wandb run before training starts. This creates the live
# dashboard you will share in your portfolio and reference on the call.
#
# WHAT TO WRITE:
#   Call wandb.init() with:
#     project  = "humanoid-locomotion-rl"
#     name     = the stage name from your config e.g. "stage1_balance"
#     config   = a dictionary of your hyperparameters (learning rate, batch
#                size, timesteps, stage number, reward components) so they
#                are logged alongside results for reproducibility
#
# LEARN HOW:
#   https://docs.wandb.ai/guides/track/launch
# -----------------------------------------------------------------------------

# wandb.init(YOUR CODE HERE)


# -----------------------------------------------------------------------------
# SECTION 9 — TRAINING LOOP
# This is where training actually runs. One line calls the whole pipeline.
#
# WHAT TO WRITE:
#   Call model.learn() with:
#     total_timesteps = args.timesteps
#     callback        = your WandbScreenshotCallback instance
#     progress_bar    = True
#
#   After training:
#     1. Save the model:        model.save(f"results/{stage_name}/model")
#     2. Save the VecNormalize: vec_env.save(f"results/{stage_name}/vecnorm.pkl")
#        (You must save this alongside the model — without it the normalisation
#         statistics are lost and the loaded model will behave incorrectly)
#     3. Close wandb:           wandb.finish()
#
# LEARN HOW:
#   model.learn():   https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html#stable_baselines3.ppo.PPO.learn
#   Saving models:   https://stable-baselines3.readthedocs.io/en/master/guide/save_format.html
# -----------------------------------------------------------------------------

# model.learn(YOUR CODE HERE)


# -----------------------------------------------------------------------------
# SECTION 10 — EVALUATION & SCREENSHOT CAPTURE
# After training, run the trained policy for a fixed number of episodes
# without exploration noise, capture frames, and save them as both individual
# screenshots and a video for your portfolio.
#
# WHAT TO WRITE:
#   A loop that:
#     1. Resets the environment
#     2. Runs the policy for up to 1000 steps using model.predict(obs, deterministic=True)
#     3. Captures a frame every 10 steps using env.render()
#     4. Saves individual frames to screenshots/ using imageio.imwrite()
#     5. After the loop, saves all frames as an MP4 to videos/ using
#        imageio.mimwrite(filepath, frames, fps=30)
#
# LEARN HOW:
#   model.predict():  https://stable-baselines3.readthedocs.io/en/master/modules/base.html
#   imageio video:    https://imageio.readthedocs.io/en/stable/examples.html
# -----------------------------------------------------------------------------

# YOUR CODE HERE


# =============================================================================
# DOCUMENTATION CHECKLIST
# Once this script is working, create the following documents in /docs:
#
#   stage1_balance.md
#     - What the stage is training
#     - Reward function design and rationale
#     - Hyperparameters chosen and why
#     - Training curve screenshots from wandb
#     - Observed agent behaviour at end of stage
#     - What failed and what you changed
#
#   reward_function_design.md
#     - The biological/mechanical rationale for each reward term
#     - How reward shaping changes across stages
#     - Trade-offs considered
#
#   mlops_pipeline.md
#     - Architecture diagram of the full pipeline
#     - wandb dashboard link
#     - How to reproduce a training run from scratch
#     - Checkpointing strategy and why it matters
#
#   architecture.md
#     - System diagram: env -> wrapper -> VecNormalize -> PPO -> callback -> wandb
#     - Description of each component and design decision
#     - Hardware used (GCP L4, CUDA version, PyTorch version)
#
# =============================================================================
