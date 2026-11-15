"""Train and evaluate a MaskablePPO agent on KadiEnv.

pip install stable-baselines3 sb3-contrib

Usage:
    python train.py train --steps 2000000
    python train.py eval --episodes 500
"""
import argparse
import csv

import matplotlib
matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3.common.callbacks import BaseCallback, CallbackList
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.callbacks import MaskableEvalCallback
from sb3_contrib.common.wrappers import ActionMasker
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.monitor import Monitor

from kadi_env import KadiEnv

MODEL_PATH = "kadi_maskable_ppo"
LOG_CSV = "training_log.csv"
PLOT_PATH = "training_curves.png"


class MetricsCallback(BaseCallback):
    """Records per-rollout win rate, episode reward/length and PPO losses."""

    KEYS = ["train/loss", "train/policy_gradient_loss", "train/value_loss",
            "train/entropy_loss", "train/approx_kl", "train/explained_variance"]

    def __init__(self):
        super().__init__()
        self.rows = []
        self._reset_window()

    def _reset_window(self):
        self.ep_rewards, self.ep_lens, self.wins = [], [], []

    def _on_step(self):
        for i, done in enumerate(self.locals["dones"]):
            if done:
                ep = self.locals["infos"][i].get("episode")
                if ep:
                    self.ep_rewards.append(ep["r"])
                    self.ep_lens.append(ep["l"])
                    self.wins.append(float(ep["r"] > 0))
        return True

    def _on_rollout_end(self):
        if not self.wins:
            return
        row = {
            "timesteps": self.num_timesteps,
            "win_rate": np.mean(self.wins),
            "ep_reward": np.mean(self.ep_rewards),
            "ep_len": np.mean(self.ep_lens),
        }
        # losses are from the previous update; absent on the first rollout
        for k in self.KEYS:
            row[k.split("/")[1]] = self.logger.name_to_value.get(k, np.nan)
        self.rows.append(row)
        self.logger.record("custom/win_rate", row["win_rate"])
        self._reset_window()

    def save(self):
        if not self.rows:
            return
        with open(LOG_CSV, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(self.rows[0]))
            w.writeheader()
            w.writerows(self.rows)


def smooth(y, k=10):
    y = np.asarray(y, dtype=float)
    if len(y) < k:
        return y
    return np.convolve(y, np.ones(k) / k, mode="valid")


def plot_metrics(rows, eval_log="evaluations.npz"):
    x = [r["timesteps"] for r in rows]
    panels = [("win_rate", "Training win rate"), ("ep_reward", "Episode reward"),
              ("ep_len", "Episode length"), ("value_loss", "Value loss"),
              ("entropy_loss", "Entropy loss"), ("approx_kl", "Approx KL")]
    fig, axes = plt.subplots(2, 4, figsize=(20, 8))
    axes = axes.ravel()
    for ax, (key, title) in zip(axes, panels):
        y = [r[key] for r in rows]
        ax.plot(x, y, alpha=0.3)
        ys = smooth(y)
        ax.plot(x[len(x) - len(ys):], ys)
        ax.set_title(title)
        ax.set_xlabel("timesteps")
        ax.grid(alpha=0.3)
    try:
        d = np.load(eval_log)
        axes[6].plot(d["timesteps"], d["results"].mean(axis=1))
        axes[6].set_title("Eval mean reward (deterministic)")
        axes[6].set_xlabel("timesteps")
        axes[6].grid(alpha=0.3)
    except FileNotFoundError:
        pass
    axes[7].axis("off")
    fig.tight_layout()
    fig.savefig(PLOT_PATH, dpi=120)
    print(f"saved {PLOT_PATH} and {LOG_CSV}")


def mask_fn(env):
    return env.unwrapped._mask(0)


def make_env():
    return ActionMasker(Monitor(KadiEnv()), mask_fn)


def train(steps, n_envs, seed):
    vec_env = make_vec_env(make_env, n_envs=n_envs, seed=seed)
    eval_env = make_vec_env(make_env, n_envs=1, seed=seed + 1000)

    model = MaskablePPO(
        "MultiInputPolicy",
        vec_env,
        n_steps=1024,
        batch_size=512,
        n_epochs=4,
        gamma=0.99,
        gae_lambda=0.95,
        ent_coef=0.01,
        learning_rate=3e-4,
        policy_kwargs=dict(net_arch=[256, 256]),
        tensorboard_log=None,
        seed=seed,
        verbose=1,
    )
    callback = MaskableEvalCallback(
        eval_env,
        eval_freq=max(20_000 // n_envs, 1),
        n_eval_episodes=100,
        best_model_save_path=".",
        log_path=".",
        deterministic=True,
    )
    metrics = MetricsCallback()
    try:
        model.learn(steps, callback=CallbackList([callback, metrics]))
    finally:  # still save and plot on Ctrl+C
        model.save(MODEL_PATH)
        metrics.save()
        if metrics.rows:
            plot_metrics(metrics.rows)
    print(f"saved {MODEL_PATH}.zip")


def evaluate(episodes, path):
    model = MaskablePPO.load(path)
    env = make_env()
    wins = losses = other = 0
    for ep in range(episodes):
        obs, _ = env.reset(seed=ep)
        done = False
        while not done:
            action, _ = model.predict(obs, action_masks=mask_fn(env), deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(int(action))
            done = terminated or truncated
        if terminated:
            wins += reward > 0
            losses += reward < 0
        else:
            other += 1
    print(f"wins {wins}  losses {losses}  truncated {other}  win rate {wins / episodes:.1%}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["train", "eval"])
    p.add_argument("--steps", type=int, default=2_000_000)
    p.add_argument("--envs", type=int, default=8)
    p.add_argument("--episodes", type=int, default=500)
    p.add_argument("--model", default="best_model")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    if a.mode == "train":
        train(a.steps, a.envs, a.seed)
    else:
        evaluate(a.episodes, a.model)
