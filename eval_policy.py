"""
VIGIL-RQ Policy Visual Evaluator
=================================
Launches an interactive MuJoCo 3D viewer running the trained policy
so you can visually inspect foot clearance, gait stability, and posture.

Usage:
    python eval_policy.py --model checkpoints/best_model.zip
"""

import os
import time
import argparse
import numpy as np
from stable_baselines3 import PPO
from quadruped_env import VigilRQEnv

def evaluate():
    parser = argparse.ArgumentParser(description="Visualize trained policy in MuJoCo viewer")
    parser.add_argument("--model", type=str, default="checkpoints/best_model.zip", help="Path to model zip")
    parser.add_argument("--episodes", type=int, default=5, help="Number of episodes to render")
    args = parser.parse_args()

    if not os.path.exists(args.model):
        alt = "checkpoints/vigil_rq_final_model.zip"
        if os.path.exists(alt):
            args.model = alt
        else:
            print(f"❌ Model not found: {args.model}")
            return

    print(f"🎮 Loading model: {args.model}")
    model = PPO.load(args.model, device="cpu")

    # Launch environment with human rendering
    env = VigilRQEnv(render_mode="human", domain_rand=False)

    for ep in range(args.episodes):
        obs, _ = env.reset()
        done = False
        step = 0
        ep_reward = 0.0
        print(f"\n🎬 Starting Episode {ep+1}/{args.episodes}...")

        last_cp = env.current_cp_idx
        while not done:
            t0 = time.time()
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            ep_reward += reward
            step += 1
            done = terminated or truncated

            if env.current_cp_idx != last_cp:
                print(f"   🚩 Checkpoint {last_cp+1} CLEARED! Advancing to: {env.checkpoints[env.current_cp_idx]['name']} (Target: {env.checkpoints[env.current_cp_idx]['pos']})")
                last_cp = env.current_cp_idx

            if step % 50 == 0:
                cp_name = env.checkpoints[env.current_cp_idx]['name']
                print(f"   Step {step:04d} | Target: {cp_name} | Dist: {env.current_dist:.2f}m | Cmd: [Vx={env.cmd_vx:+.2f}, Vy={env.cmd_vy:+.2f}, Wz={env.cmd_wz:+.2f}] | Rew: {ep_reward:.1f}")

            # Enforce real-time 50 Hz playback (0.02s per step)
            elapsed = time.time() - t0
            if elapsed < env.dt:
                time.sleep(env.dt - elapsed)

        print(f"🏁 Episode {ep+1} finished in {step} steps. Cumulative Reward: {ep_reward:.2f}")

    env.close()

if __name__ == "__main__":
    evaluate()
