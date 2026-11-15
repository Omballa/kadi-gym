"""Test a trained MaskablePPO agent against the random bot.

    python test_agent.py                      # stats over 1000 games using best_model.zip
    python test_agent.py --watch --games 2    # print games move by move
    python test_agent.py --model kadi_maskable_ppo --games 500
"""
import argparse

import numpy as np
from sb3_contrib import MaskablePPO

from kadi_env import KadiEnv, DRAW, DEMAND, FINISH, SUITS


def describe(env, a):
    if a == DRAW:
        return "draw"
    if a == FINISH:
        return "finish turn"
    if a >= DEMAND:
        return f"demand {SUITS[a - DEMAND]}"
    return env.deck_cards[a]


def play_game(env, policy, seed, watch=False):
    """policy(obs) -> action. Returns (reward, steps)."""
    obs, _ = env.reset(seed=seed)
    done, steps = False, 0
    while not done:
        if watch:
            env.render()
        a = int(policy(obs))
        if watch:
            print("Agent plays:", describe(env, a), "\n")
        obs, r, term, trunc, _ = env.step(a)
        if watch:
            print("Bot plays:", ", ".join(env.bot_log) or "(no bot turn)", "\n")
        done = term or trunc
        steps += 1
    if watch:
        print("Result:", "WIN" if r > 0 else "LOSS" if r < 0 else "TRUNCATED", "\n" + "-" * 40)
    return (r if term else 0.0), steps


def run(policy, games, label):
    env = KadiEnv()
    results = [play_game(env, policy, seed=10_000 + g) for g in range(games)]
    rewards = np.array([r for r, _ in results])
    wins, losses = int((rewards > 0).sum()), int((rewards < 0).sum())
    print(f"{label:>8}: win rate {wins / games:6.1%}  (W {wins} / L {losses} / "
          f"truncated {games - wins - losses})  avg length {np.mean([s for _, s in results]):.1f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="best_model")
    p.add_argument("--games", type=int, default=1000)
    p.add_argument("--watch", action="store_true", help="print each move")
    a = p.parse_args()

    model = MaskablePPO.load(a.model)
    rng = np.random.default_rng(0)

    def agent(obs):
        action, _ = model.predict(obs, action_masks=obs["action_mask"], deterministic=True)
        return action

    def random_agent(obs):
        return rng.choice(np.flatnonzero(obs["action_mask"]))

    if a.watch:
        env = KadiEnv(render_mode="human")
        for g in range(a.games):
            play_game(env, agent, seed=g, watch=True)
    else:
        run(agent, a.games, "trained")
        run(random_agent, a.games, "random")
