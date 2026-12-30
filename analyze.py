#!/usr/bin/env python3
"""Analyse training logs, evaluations and behaviour probes into a report.

Example::

    python analyze.py \
        --logs logs/run/progress.csv \
        --evals reports/run/eval_best_*.json \
        --config models/run_best.json \
        --probe reports/run/probe_best.json \
        --output reports/run/analysis_best.md \
        --json-output reports/run/analysis_best.json

The Markdown/JSON report contains:

* evaluation tables with Wilson 95% confidence intervals and model identity;
* training-health metrics with latest values and trends;
* automatic findings that map symptoms to likely causes and corrections;
* behaviour-probe summaries;
* a full metric glossary explaining what each metric means, what to change to
  improve it, and what that change affects.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from metric_guide import METRIC_GUIDE
from visualize import EvalRun, TrainingRun, load_eval_summary, load_training_log

TRAINING_METRICS: tuple[tuple[str, str], ...] = (
    ("poka/win_rate", "Training win rate (rolling)"),
    ("poka/loss_rate", "Training loss rate (rolling)"),
    ("poka/draw_rate", "Training draw rate (rolling)"),
    ("poka/truncation_rate", "Training truncation rate (rolling)"),
    ("rollout/ep_rew_mean", "Mean episode reward"),
    ("rollout/ep_len_mean", "Mean agent steps per episode"),
    ("poka/avg_episode_length", "Mean total moves per episode"),
    ("poka/total_episodes", "Total completed episodes"),
    ("train/entropy_loss", "Entropy loss (negative entropy)"),
    ("train/approx_kl", "Approx KL"),
    ("train/clip_fraction", "Clip fraction"),
    ("train/explained_variance", "Explained variance"),
    ("train/value_loss", "Value loss"),
    ("train/policy_gradient_loss", "Policy gradient loss"),
    ("train/loss", "Combined PPO loss"),
    ("train/learning_rate", "Learning rate"),
    ("train/n_updates", "PPO updates"),
    ("eval/win_rate", "Held-out eval win rate (mean)"),
    ("eval/loss_rate", "Held-out eval loss rate (mean)"),
    ("eval/draw_rate", "Held-out eval draw rate (mean)"),
    ("eval/truncation_rate", "Held-out eval truncation rate (mean)"),
    ("eval/mean_reward", "Held-out eval mean reward"),
    ("eval/mean_moves", "Held-out eval mean moves"),
)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyse Poka training/evaluation artifacts"
    )
    parser.add_argument("--logs", nargs="+", default=None)
    parser.add_argument("--evals", nargs="+", default=None)
    parser.add_argument("--probe", nargs="+", default=None)
    parser.add_argument("--config", default=None)
    parser.add_argument("--output", default="reports/analysis.md")
    parser.add_argument("--json-output", default=None)
    parser.add_argument("--title", default="Poka Run Analysis")
    return parser.parse_args(argv)


def _load_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _fmt_pct(value: float | None, digits: int = 1) -> str:
    if value is None:
        return "—"
    return f"{value * 100:.{digits}f}%"


def _fmt_num(value: float | None, digits: int = 4) -> str:
    if value is None:
        return "—"
    if abs(value) >= 1000:
        return f"{value:,.0f}"
    if abs(value) >= 1:
        return f"{value:.{min(digits, 3)}f}"
    return f"{value:.{digits}f}"


def _metric_points(run: TrainingRun, metric: str) -> list[tuple[float, float]]:
    return run.points(metric)


def _mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _metric_status(metric: str, latest: float | None) -> str:
    if latest is None:
        return "—"
    if metric in ("poka/truncation_rate", "eval/truncation_rate"):
        if latest < 0.02:
            return "good"
        if latest < 0.05:
            return "watch"
        return "bad"
    if metric in ("poka/draw_rate", "eval/draw_rate"):
        if latest < 0.02:
            return "good"
        if latest < 0.05:
            return "watch"
        return "bad"
    if metric == "train/approx_kl":
        if latest <= 0.05:
            return "good"
        if latest <= 0.1:
            return "watch"
        return "bad"
    if metric == "train/clip_fraction":
        if 0.02 <= latest <= 0.2:
            return "good"
        if latest <= 0.3:
            return "watch"
        return "bad"
    if metric == "train/explained_variance":
        if latest >= 0.2:
            return "good"
        if latest >= 0.0:
            return "watch"
        return "bad"
    if metric == "train/entropy_loss":
        if latest <= -0.1:
            return "good"
        if latest <= -0.02:
            return "watch"
        return "bad"
    if metric == "poka/total_episodes":
        if latest >= 500:
            return "good"
        if latest >= 100:
            return "watch"
        return "bad"
    if metric == "eval/win_rate":
        if latest >= 0.55:
            return "good"
        if latest >= 0.35:
            return "watch"
        return "bad"
    return "info"


def _summarise_training(runs: Sequence[TrainingRun]) -> dict[str, Any]:
    summaries: dict[str, Any] = {}
    for run in runs:
        metrics: dict[str, Any] = {}
        for metric, label in TRAINING_METRICS:
            points = run.points(metric)
            if not points:
                continue
            values = [value for _, value in points]
            latest = values[-1]
            recent = _mean(values[-min(5, len(values)) :])
            earlier_values = values[: -min(5, len(values))]
            earlier = _mean(earlier_values[-min(5, len(earlier_values)) :]) if earlier_values else None
            delta = (
                recent - earlier
                if recent is not None and earlier is not None
                else None
            )
            metrics[metric] = {
                "label": label,
                "latest": latest,
                "recent_mean": recent,
                "earlier_mean": earlier,
                "delta": delta,
                "status": _metric_status(metric, latest),
                "points": len(points),
            }
        summaries[run.label] = {
            "path": str(run.path),
            "max_timesteps": run.max_timesteps,
            "metrics": metrics,
        }
    return summaries


def _findings(
    *,
    runs: Sequence[TrainingRun],
    training_summary: dict[str, Any],
    evals: Sequence[EvalRun],
    raw_evals: Sequence[dict[str, Any]],
    probes: Sequence[dict[str, Any]],
    config: dict[str, Any] | None,
) -> list[dict[str, str]]:
    findings: list[dict[str, str]] = []

    def add(
        severity: str,
        title: str,
        evidence: str,
        likely_cause: str,
        recommendation: str,
        affects: str,
        metric: str = "",
    ) -> None:
        findings.append(
            {
                "severity": severity,
                "title": title,
                "metric": metric,
                "evidence": evidence,
                "likely_cause": likely_cause,
                "recommendation": recommendation,
                "affects": affects,
            }
        )

    primary_run = runs[-1] if runs else None
    primary_metrics: dict[str, Any] = {}
    if primary_run is not None:
        primary_name = primary_run.label
        primary_metrics = training_summary.get(primary_name, {}).get("metrics", {})

    def latest(metric: str) -> float | None:
        item = primary_metrics.get(metric)
        return item["latest"] if item else None

    def recent(metric: str) -> float | None:
        item = primary_metrics.get(metric)
        return item["recent_mean"] if item else None

    if primary_run is not None:
        ev = latest("train/explained_variance")
        ev_recent = recent("train/explained_variance")
        if ev is not None and (ev <= 0.0 or (ev_recent is not None and ev_recent <= 0.0)):
            add(
                "warn",
                "Critic is not explaining return variance",
                f"explained_variance latest={ev:.4f}, recent mean={ev_recent:.4f}.",
                "Sparse terminal reward over long episodes with a short credit horizon "
                "(gamma=0.99, gae_lambda=0.95) or too little critic capacity/data.",
                "Try --gamma 1.0 --gae-lambda 0.98-0.99, larger --n-steps/--batch-size, "
                "and/or separate/larger critic widths (--vf-hidden 256 256).",
                "Longer horizon raises advantage variance and changes value_loss scale; "
                "pair with larger batches and judge by explained_variance + held-out eval.",
                "train/explained_variance",
            )

        kl = latest("train/approx_kl")
        kl_recent = recent("train/approx_kl")
        if kl is not None and (kl > 0.1 or (kl_recent is not None and kl_recent > 0.08)):
            add(
                "bad" if (kl > 0.1 or (kl_recent or 0) > 0.1) else "warn",
                "PPO updates are too large / KL spike",
                f"approx_kl latest={kl:.4f}, recent mean={kl_recent:.4f}.",
                "Learning rate or number of epochs too high for the rollout size, or "
                "nonstationary opponents.",
                "Lower --learning-rate (try 1e-4), lower --n-epochs (try 5), increase "
                "--n-steps/--batch-size, or use --lr-schedule linear.",
                "Smaller updates improve stability but can slow learning and need more timesteps.",
                "train/approx_kl",
            )

        clip = recent("train/clip_fraction")
        if clip is not None and clip > 0.3:
            add(
                "warn",
                "High PPO clip fraction",
                f"clip_fraction recent mean={clip:.3f}.",
                "Policy ratios are moving far from the old policy (high LR/epochs or stale rollout).",
                "Lower learning rate/epochs or enlarge rollout/batch; check paired KL.",
                "Reduces policy update magnitude and variance; may slow progress.",
                "train/clip_fraction",
            )

        entropy = latest("train/entropy_loss")
        if entropy is not None and entropy > -0.02:
            add(
                "warn",
                "Policy entropy has collapsed",
                f"entropy_loss latest={entropy:.4f} (policy entropy ~{-entropy:.4f}).",
                "Exploration coefficient too low / policy committed too early, or narrow opponent set.",
                "Raise --ent-coef (0.02-0.03), diversify opponents (mixed/pool), inspect LR/epochs.",
                "More exploration slows sharpening and can improve robustness at the cost of convergence speed.",
                "train/entropy_loss",
            )

        trunc = latest("poka/truncation_rate")
        avg_len = latest("poka/avg_episode_length")
        if trunc is not None and trunc > 0.05:
            add(
                "warn",
                "High training truncation rate",
                f"truncation_rate latest={trunc:.3f}, avg_episode_length={avg_len}.",
                "Games are longer than --max-steps, or the agent is stalling/looping to avoid a loss (truncation gives 0 reward).",
                "Raise --max-steps consistently for training/eval (2000-3000); inspect probe voluntary picks and truncated failure seeds.",
                "Longer episodes increase rollout cost and can make credit assignment harder; truncation reward changes require approval.",
                "poka/truncation_rate",
            )

        draw = latest("poka/draw_rate")
        if draw is not None and draw > 0.05:
            add(
                "warn",
                "High training draw rate",
                f"draw_rate latest={draw:.3f}.",
                "Long pick-heavy games exhaust the deck/discard, or the agent cannot convert winning positions.",
                "Inspect draw failure seeds and probe pick/chain behaviour; train finishing with credit fix and diverse opponents.",
                "Draws return 0 reward and lower win rate; rule/reward changes are approval-gated.",
                "poka/draw_rate",
            )

        total_ep = latest("poka/total_episodes")
        if total_ep is not None and total_ep < 200:
            add(
                "info",
                "Small training episode sample",
                f"total_episodes={total_ep:.0f}.",
                "Short run, long episodes, or small rollout.",
                "Increase --timesteps/--n-envs; confirm changes with held-out evaluation rather than rolling training stats.",
                "More data reduces gradient/selection noise and increases wall-clock time.",
                "poka/total_episodes",
            )

        max_steps = None
        if config is not None:
            raw = config.get("max_steps")
            if isinstance(raw, (int, float)) and not isinstance(raw, bool):
                max_steps = float(raw)
        if max_steps and avg_len is not None and avg_len > 0.85 * max_steps:
            add(
                "warn",
                "Episodes are close to the step limit",
                f"avg_episode_length={avg_len:.1f} vs max_steps={max_steps:.0f}.",
                "Games genuinely need more moves, or policy stalling.",
                "Raise --max-steps in both training and evaluation and inspect failure seeds.",
                "Truncation rate and reward signal quality.",
                "poka/avg_episode_length",
            )

        win = latest("poka/win_rate")
        if evals and win is not None:
            eval_win = _mean([item.win_rate for item in evals])
            if eval_win is not None and win - eval_win > 0.15:
                add(
                    "warn",
                    "Training win rate is much higher than held-out eval",
                    f"training rolling win={win:.3f} vs held-out mean win={eval_win:.3f}.",
                    "Training rolling window is stochastic/noisy over 100 episodes, or the policy relies on stochastic sampling / overfits the training opponent.",
                    "Judge promotion with fixed-seed deterministic eval (500+ episodes), inspect deterministic vs stochastic gap, diversify opponents.",
                    "Model selection validity; deterministic eval is the web-serving mode.",
                    "poka/win_rate",
                )

    if config is not None:
        if config.get("obs_version") is None:
            add(
                "info",
                "Sidecar has no observation schema version",
                "config file has no obs_version field (older run artifact).",
                "Artifact was written before schema versioning.",
                "Regenerate sidecar or retrain; evaluation now infers v1/v2 from the model observation shape.",
                "Model/encoder compatibility and web/eval loading.",
                "artifact.model_identity",
            )

    # Evaluation-level findings.
    if evals:
        for item in evals:
            if item.truncation_rate > 0.05:
                add(
                    "warn",
                    f"High evaluation truncation rate ({item.model} · {item.matchup})",
                    f"truncation={item.truncation_rate:.1%}, mean moves={item.mean_episode_moves:.1f}.",
                    "See evaluation matchups --max-steps or stalling.",
                    "Raise --max-steps for both training and evaluation and inspect failure seeds.",
                    "Outcome classification and reward (truncation = 0).",
                    "eval/truncation_rate",
                )
            if item.draw_rate > 0.05:
                add(
                    "warn",
                    f"High evaluation draw rate ({item.model} · {item.matchup})",
                    f"draw={item.draw_rate:.1%}.",
                    "Deck exhaustion from long games or inability to finish.",
                    "Inspect draw failure seeds/probe behaviour; improve finishing play.",
                    "Win rate denominator and 0 reward for draws.",
                    "eval/draw_rate",
                )
            if item.episodes < 500:
                add(
                    "info",
                    f"Evaluation sample is small ({item.model} · {item.matchup})",
                    f"{item.episodes} episodes, win CI95={item.ci_low:.1%}-{item.ci_high:.1%}.",
                    "Quick/smoke evaluation.",
                    "Use 500+ episodes for checkpoint decisions, 1000 for final comparisons.",
                    "Confidence interval width and promotion risk.",
                    "eval/win_rate_ci95",
                )
            if item.win_rate < 0.35:
                add(
                    "warn",
                    f"Low held-out win rate ({item.model} · {item.matchup})",
                    f"win={item.win_rate:.1%} (95% CI {item.ci_low:.1%}-{item.ci_high:.1%}), loss={item.loss_rate:.1%}.",
                    "Weak policy, credit assignment, opponent specialisation, or insufficient training for this table size.",
                    "Check matched training config, fix gamma/GAE, diversify opponents/player counts, and evaluate checkpoints.",
                    "Serving strength; compare candidates only on the same fixed seed set.",
                    "eval/win_rate",
                )

        # Opponent / player-count specialisation for each model name.
        by_model: dict[str, list[EvalRun]] = {}
        for item in evals:
            by_model.setdefault(item.model, []).append(item)
        for model_name, model_evals in by_model.items():
            by_opponent: dict[str, list[float]] = {}
            by_players: dict[int, list[float]] = {}
            for item in model_evals:
                by_opponent.setdefault(item.opponent, []).append(item.win_rate)
                by_players.setdefault(item.players, []).append(item.win_rate)
            opp_means = {k: sum(v) / len(v) for k, v in by_opponent.items()}
            if len(opp_means) > 1:
                best_opp = max(opp_means, key=opp_means.get)
                worst_opp = min(opp_means, key=opp_means.get)
                if opp_means[best_opp] - opp_means[worst_opp] > 0.2:
                    add(
                        "warn",
                        f"Opponent specialisation detected ({model_name})",
                        f"win vs {best_opp}={opp_means[best_opp]:.1%} vs {worst_opp}={opp_means[worst_opp]:.1%}.",
                        "Training against a single fixed opponent or too narrow a pool.",
                        "Train with --opponent mixed or --opponent pool with --league-models; evaluate across all built-in opponents.",
                        "Robustness vs different play styles; harder/more varied opponents can slow apparent training win rate.",
                        "eval/win_rate",
                    )
            player_means = {
                players: sum(values) / len(values)
                for players, values in by_players.items()
            }
            if len(player_means) > 1:
                best_p = max(player_means, key=player_means.get)
                worst_p = min(player_means, key=player_means.get)
                if player_means[best_p] - player_means[worst_p] > 0.2:
                    add(
                        "warn",
                        f"Player-count transfer gap ({model_name})",
                        f"win at {best_p}p={player_means[best_p]:.1%} vs {worst_p}p={player_means[worst_p]:.1%}.",
                        "Policy trained mostly at one player count; hand-count/table dynamics differ.",
                        "Train with --players 3/4 and mixed/pool opponents; evaluate each player count separately.",
                        "Cross-table generalisation; multi-player games have different episode lengths/win probabilities.",
                        "eval/win_rate",
                    )

    # Behaviour-probe findings.
    for probe in probes:
        label = f"{probe.get('model', 'model')} · {probe.get('players')}p vs {probe.get('opponent')}"
        metrics = probe.get("metrics", {})
        opportunities = probe.get("opportunities", {})
        voluntary = metrics.get("voluntary_pick_rate")
        if voluntary is not None and voluntary > 0.35:
            add(
                "warn",
                f"High voluntary pick rate ({label})",
                f"{voluntary:.1%} of picks were chosen while another legal action existed "
                f"({probe.get('actions', {}).get('pick_voluntary', 0)} voluntary picks).",
                "Sparse-reward ambiguity between playing and passing, or policy avoiding shedding/finishing.",
                "Fix gamma/GAE credit horizon and opponent diversity; inspect the phase/action breakdown and failure seeds.",
                "Game length and card advantage; picking draws a card and ends the turn.",
                "probe.voluntary_pick_rate",
            )
        elif voluntary is not None and voluntary > 0.15:
            add(
                "info",
                f"Notable voluntary pick rate ({label})",
                f"{voluntary:.1%} of picks were voluntary.",
                "Could be strategic (passing a bad hand) or a sign of uncertainty; compare with the heuristic bot on the same seeds.",
                "Run the same probe with the heuristic opponent or inspect seeded games before changing hyperparameters.",
                "Shedding speed and game length.",
                "probe.voluntary_pick_rate",
            )
        ace_opps = int(opportunities.get("ace_nullify", 0))
        ace_rate = metrics.get("ace_nullify_rate", 0.0)
        if ace_opps >= 5 and ace_rate < 0.02:
            add(
                "warn",
                f"Aces are almost never used to nullify penalties ({label})",
                f"ace_nullify_rate={ace_rate:.1%} over {ace_opps} legal opportunities.",
                "Policy has not learned the strategic value of Aces, or credit signal is too weak/noisy.",
                "Train longer with credit fix (gamma/GAE) and diverse opponents; inspect observation match features and entropy.",
                "Penalty absorption and hand size; holding Aces too long can lose tempo, using them badly wastes escapes.",
                "probe.ace_nullify_rate",
            )
        suit_opps = int(opportunities.get("ace_suit", 0))
        suit_rate = metrics.get("ace_suit_rate", 0.0)
        if suit_opps >= 10 and suit_rate < 0.01:
            add(
                "info",
                f"Ace suit-changes rarely used ({label})",
                f"ace_suit_rate={suit_rate:.1%} over {suit_opps} legal opportunities.",
                "May be strategic card preservation, or the policy has not learned suit control.",
                "Inspect seeded games and phase/action counts; train longer with credit fix if behavior looks passive.",
                "Tempo and suit control; an Ace ends the turn and consumes a wild card.",
                "probe.ace_suit_rate",
            )
        penalty_opps = int(opportunities.get("penalty", 0))
        pick_rate = metrics.get("penalty_pick_rate", 0.0)
        add_rate = metrics.get("penalty_add_rate", 0.0)
        if penalty_opps >= 10 and pick_rate > 0.75 and add_rate < 0.05:
            add(
                "warn",
                f"Agent usually picks penalties instead of responding ({label})",
                f"penalty decisions={penalty_opps}, penalty_pick_rate={pick_rate:.1%}, penalty_add_rate={add_rate:.1%}.",
                "Policy has not learned penalty stacking/nullification or is risk-averse under sparse reward.",
                "Credit fix + more opponent diversity/data; inspect penalty_total feature and penalty failure seeds.",
                "Hand size and loss risk; always picking gives opponents free card advantage.",
                "probe.penalty_response",
            )
        chain_rate = metrics.get("chain_end_turn_rate")
        if chain_rate is not None and int(opportunities.get("chain_decision", 0)) >= 20:
            if chain_rate > 0.9:
                add(
                    "info",
                    f"Agent ends chains almost immediately ({label})",
                    f"chain_end_turn_rate={chain_rate:.1%} over {opportunities.get('chain_decision')} chain decisions.",
                    "May be conservative, or has not learned same-rank shedding.",
                    "Inspect whether extra same-rank cards are usually available; credit fix and more data if passive.",
                    "Shedding speed and hand size; chaining specials can also leave a cardless non-win.",
                    "probe.chain_and_end_turn",
                )

    if probes:
        failures = [
            failure
            for probe in probes
            for failure in probe.get("failures", [])
        ]
        if failures:
            sample = ", ".join(
                f"{failure['seed']}({failure['outcome']})" for failure in failures[:8]
            )
            add(
                "info",
                "Failure seeds available for replay",
                f"{len(failures)} non-win probe episodes; first seeds: {sample}.",
                "Normal losses/draws/truncations; replaying specific seeds shows whether failures are strategic or rule outcomes.",
                "Replay selected seeds with play.py/web or the probe; use them as qualitative regression checks.",
                "No hyperparameter change by itself; helps target the real failure mode.",
            )

    # Artifact identity / duplicate-weight warnings.
    hashes: dict[str, set[str]] = {}
    names_by_hash: dict[str, set[str]] = {}
    for raw in raw_evals:
        digest = raw.get("model_sha256")
        model_name = str(raw.get("model", ""))
        if digest:
            names_by_hash.setdefault(digest, set()).add(model_name)
    for digest, names in names_by_hash.items():
        if len(names) > 1:
            add(
                "warn",
                "Different model names share identical weights",
                f"SHA-256 {digest[:12]}… is referenced by: {', '.join(sorted(names))}.",
                "A model was copied/aliased across names or stale evaluation files were reused.",
                "Regenerate each evaluation with explicit unique model paths and verify the JSON model/hash fields before comparing.",
                "Trust in baseline/comparison numbers; identical weights cannot explain different model names.",
                "artifact.model_identity",
            )
    name_hashes: dict[str, set[str]] = {}
    for raw in raw_evals:
        digest = raw.get("model_sha256")
        model_name = str(raw.get("model", ""))
        if digest and model_name:
            name_hashes.setdefault(model_name, set()).add(digest)
    for name, digests in name_hashes.items():
        if len(digests) > 1:
            add(
                "warn",
                "Same model name evaluated with different weights",
                f"{name} has {len(digests)} different hashes across evaluation files.",
                "Model file was overwritten between evaluations or evaluation outputs are stale.",
                "Use unique run names/paths and regenerate the affected evaluation files.",
                "Comparability of eval numbers and model selection.",
                "artifact.model_identity",
            )
    for raw in raw_evals:
        model_path = raw.get("model_path")
        digest = raw.get("model_sha256")
        if model_path and digest and Path(model_path).is_file():
            try:
                sha = hashlib.sha256()
                with Path(model_path).open("rb") as handle:
                    for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                        sha.update(chunk)
                current = sha.hexdigest()
            except OSError:
                current = None
            if current and current != digest:
                add(
                    "warn",
                    "Stale evaluation JSON",
                    f"{raw.get('model')} hash {digest[:12]}… != current model file {model_path} hash {current[:12]}….",
                    "Model file changed after the evaluation was written.",
                    "Re-run evaluate.py for this model before using the JSON for promotion.",
                    "All evaluation conclusions for that JSON.",
                    "artifact.model_identity",
                )
    if config is not None and raw_evals:
        configured_version = config.get("obs_version")
        for raw in raw_evals:
            eval_version = raw.get("obs_version")
            if (
                configured_version is not None
                and eval_version is not None
                and int(configured_version) != int(eval_version)
            ):
                add(
                    "warn",
                    "Observation version mismatch between sidecar and evaluation",
                    f"sidecar obs_version={configured_version}, eval obs_version={eval_version}.",
                    "Evaluation was run with a different encoder/model than the sidecar describes.",
                    "Re-run evaluation with the matching model/sidecar and regenerate reports.",
                    "Observation/action compatibility and all model comparisons.",
                    "artifact.model_identity",
                )

    # Positive confirmation when the basics look healthy.
    if evals and not any(item["severity"] in ("bad", "warn") for item in findings):
        mean_win = _mean([item.win_rate for item in evals]) or 0.0
        add(
            "good",
            "No major health warnings in the supplied metrics",
            f"Mean held-out win rate={mean_win:.1%}; supplied health metrics look within typical bands.",
            "No single symptom stands out in this snapshot.",
            "Promote only if the paired held-out eval improves over the baseline CI; keep evaluating checkpoints and the full opponent/player matrix.",
            "Do not overfit to this small/particular slice; keep fixed seeds and enough episodes.",
        )

    order = {"bad": 0, "warn": 1, "info": 2, "good": 3}
    findings.sort(key=lambda item: order.get(item["severity"], 9))
    return findings


def _verdict(evals: Sequence[EvalRun], findings: Sequence[dict[str, str]]) -> str:
    if not evals:
        return (
            "No evaluation summaries were supplied, so this report covers training "
            "health only. Run evaluate.py on fixed seeds and re-run analyze.py "
            "before selecting a model."
        )
    mean_win = _mean([item.win_rate for item in evals]) or 0.0
    worst_trunc = max(item.truncation_rate for item in evals)
    worst_draw = max(item.draw_rate for item in evals)
    bad_count = sum(1 for item in findings if item["severity"] == "bad")
    warn_count = sum(1 for item in findings if item["severity"] == "warn")
    parts = [
        f"Mean held-out win rate across supplied matchups is {mean_win:.1%} "
        f"(max truncation {worst_trunc:.1%}, max draw {worst_draw:.1%})."
    ]
    if bad_count:
        parts.append(f"{bad_count} high-severity finding(s) need attention before promotion.")
    elif warn_count:
        parts.append(f"{warn_count} warning(s) should be checked before promotion.")
    else:
        parts.append("No major metric warnings were detected in the supplied artifacts.")
    parts.append(
        "Promote only when the paired fixed-seed evaluation improves over the "
        "baseline with confidence intervals, across the required opponents/player "
        "counts, with healthy PPO diagnostics."
    )
    return " ".join(parts)


def _render_markdown(
    *,
    title: str,
    training_summary: dict[str, Any],
    evals: Sequence[EvalRun],
    raw_evals: Sequence[dict[str, Any]],
    probes: Sequence[dict[str, Any]],
    config: dict[str, Any] | None,
    findings: Sequence[dict[str, str]],
    verdict: str,
) -> str:
    lines: list[str] = []
    lines.append(f"# {title}")
    lines.append("")
    lines.append(
        f"Generated {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}."
    )
    lines.append("")
    lines.append("## Verdict")
    lines.append("")
    lines.append(verdict)
    lines.append("")

    if config:
        lines.append("## Run configuration")
        lines.append("")
        keys = [
            "players",
            "opponent",
            "league_models",
            "timesteps",
            "trained_timesteps",
            "seed",
            "max_steps",
            "obs_version",
            "observation_size",
            "gamma",
            "gae_lambda",
            "ent_coef",
            "vf_coef",
            "learning_rate",
            "lr_schedule",
            "lr_end",
            "n_steps",
            "batch_size",
            "n_epochs",
            "n_envs",
            "vec_env",
            "hidden",
            "net_arch",
            "snapshot_freq",
            "eval_freq",
            "eval_episodes",
            "eval_seed",
            "eval_opponents",
            "init_from",
            "parent_model",
            "model_path",
            "best_model",
            "best_timesteps",
            "league_snapshots",
        ]
        lines.append("| Setting | Value |")
        lines.append("| --- | --- |")
        for key in keys:
            if key in config:
                lines.append(f"| `{key}` | `{config[key]}` |")
        lines.append("")

    if evals:
        lines.append("## Held-out evaluation")
        lines.append("")
        lines.append(
            "| Model | Matchup | Episodes | Win (95% CI) | Loss | Draw | Trunc | "
            "Mean reward | Mean moves | Hash |"
        )
        lines.append("| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |")
        for item in evals:
            raw: dict[str, Any] = {}
            for candidate in raw_evals:
                if (
                    str(candidate.get("opponent", "")) == item.opponent
                    and int(candidate.get("players", 0)) == item.players
                    and int(candidate.get("episodes", 0)) == item.episodes
                    and Path(str(candidate.get("model", ""))).stem == item.model
                ):
                    raw = candidate
                    break
            digest = str(raw.get("model_sha256", ""))[:10] or "—"
            lines.append(
                f"| {item.model} | {item.matchup} | {item.episodes} | "
                f"{_fmt_pct(item.win_rate)} ({_fmt_pct(item.ci_low)}–{_fmt_pct(item.ci_high)}) | "
                f"{_fmt_pct(item.loss_rate)} | {_fmt_pct(item.draw_rate)} | "
                f"{_fmt_pct(item.truncation_rate)} | {item.mean_reward:+.3f} | "
                f"{item.mean_episode_moves:.1f} | `{digest}` |"
            )
        lines.append("")
        # Failure seeds summary from raw evals.
        for raw in raw_evals:
            failures = raw.get("failure_seeds")
            if isinstance(failures, dict) and any(failures.values()):
                counts = ", ".join(
                    f"{key}: {len(value)}" for key, value in failures.items() if value
                )
                lines.append(
                    f"- Failure seeds for `{raw.get('model')}` vs "
                    f"`{raw.get('opponent')}` ({raw.get('players')}p): {counts}."
                )
        lines.append("")

    if training_summary:
        lines.append("## Training metrics")
        lines.append("")
        for run_label, run_data in training_summary.items():
            lines.append(
                f"### `{run_label}` ({run_data.get('max_timesteps', 0):,.0f} timesteps)"
            )
            lines.append("")
            lines.append(
                "| Metric | Latest | Recent mean | Earlier mean | Change | Status |"
            )
            lines.append("| --- | ---: | ---: | ---: | ---: | --- |")
            for metric, info in run_data.get("metrics", {}).items():
                delta_text = (
                    "—" if info["delta"] is None else f"{info['delta']:+.4f}"
                )
                lines.append(
                    f"| `{metric}` ({info['label']}) | {_fmt_num(info['latest'])} | "
                    f"{_fmt_num(info['recent_mean'])} | {_fmt_num(info['earlier_mean'])} | "
                    f"{delta_text} | {info['status']} |"
                )
            lines.append("")

    if findings:
        lines.append("## Findings and recommended changes")
        lines.append("")
        for finding in findings:
            lines.append(
                f"### [{finding['severity'].upper()}] {finding['title']}"
            )
            lines.append("")
            lines.append(f"- **Evidence:** {finding['evidence']}")
            if finding["metric"]:
                lines.append(f"- **Metric:** `{finding['metric']}`")
            lines.append(f"- **Likely cause:** {finding['likely_cause']}")
            lines.append(f"- **Recommended change:** {finding['recommendation']}")
            lines.append(f"- **What it affects:** {finding['affects']}")
            lines.append("")

    if probes:
        lines.append("## Behaviour probes")
        lines.append("")
        for probe in probes:
            lines.append(
                f"### `{probe.get('model')}` · {probe.get('players')}p vs "
                f"`{probe.get('opponent')}` · {probe.get('episodes')} episodes"
            )
            lines.append("")
            lines.append(
                f"Outcomes: win {_fmt_pct(probe.get('win_rate'))}, "
                f"loss {_fmt_pct(probe.get('loss_rate'))}, "
                f"draw {_fmt_pct(probe.get('draw_rate'))}, "
                f"trunc {_fmt_pct(probe.get('truncation_rate'))}; "
                f"mean reward {probe.get('mean_reward', 0):+.3f}; "
                f"mean moves {probe.get('mean_episode_moves', 0):.1f}; "
                f"mean agent decisions {probe.get('mean_agent_decisions', 0):.1f}."
            )
            lines.append("")
            lines.append("| Probe metric | Value |")
            lines.append("| --- | ---: |")
            for key, value in probe.get("metrics", {}).items():
                if isinstance(value, float):
                    display = f"{value:.1%}" if key.endswith("_rate") else f"{value:.3f}"
                else:
                    display = str(value)
                lines.append(f"| `{key}` | {display} |")
            lines.append("")
            actions = probe.get("actions", {})
            if actions:
                lines.append(
                    "Action counts: "
                    + ", ".join(f"`{key}`={value}" for key, value in sorted(actions.items()))
                    + "."
                )
                lines.append("")
            phases = probe.get("phase_actions", {})
            if phases:
                lines.append("| Phase | Action breakdown |")
                lines.append("| --- | --- |")
                for phase, counts in phases.items():
                    breakdown = ", ".join(
                        f"{key}={value}" for key, value in sorted(counts.items())
                    )
                    lines.append(f"| `{phase}` | {breakdown} |")
                lines.append("")
            failures = probe.get("failures", [])
            if failures:
                sample = ", ".join(
                    f"{item['seed']}({item['outcome']})" for item in failures[:10]
                )
                lines.append(
                    f"Non-win seeds: {len(failures)} total; first: {sample}."
                )
                lines.append("")

    artifact_rows: list[tuple[str, str]] = []
    for run_label, run_data in training_summary.items():
        artifact_rows.append(("training_log", f"{run_label}: {run_data['path']}"))
    for raw in raw_evals:
        artifact_rows.append(
            (
                "eval",
                f"{raw.get('model')} | {raw.get('players')}p vs {raw.get('opponent')} | "
                f"sha256={str(raw.get('model_sha256', '—'))[:16]}… | file={raw.get('model_path', raw.get('model'))}",
            )
        )
    for probe in probes:
        artifact_rows.append(
            (
                "probe",
                f"{probe.get('model')} | {probe.get('players')}p vs {probe.get('opponent')} | "
                f"sha256={str(probe.get('model_sha256', '—'))[:16]}…",
            )
        )
    if artifact_rows:
        lines.append("## Artifacts verified")
        lines.append("")
        for kind, text in artifact_rows:
            lines.append(f"- **{kind}**: {text}")
        lines.append("")

    lines.append("## Metric guide: what each metric means, what to change, what it affects")
    lines.append("")
    lines.append(
        "| Metric | Area | What it means | Healthy / expected | Warning signs | What to change to improve | What it affects |"
    )
    lines.append("| --- | --- | --- | --- | --- | --- | --- |")
    for item in METRIC_GUIDE:
        lines.append(
            "| `{metric}` | {area} | {meaning} | {healthy} | {warning} | "
            "{change} | {affects} |".format(
                **{key: str(value).replace("|", "\\|") for key, value in item.items()}
            )
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    runs: list[TrainingRun] = []
    for path in args.logs or []:
        runs.append(load_training_log(Path(path)))
    evals: list[EvalRun] = []
    raw_evals: list[dict[str, Any]] = []
    for path in args.evals or []:
        eval_path = Path(path)
        evals.append(load_eval_summary(eval_path))
        raw_evals.append(_load_json(eval_path))
    probes: list[dict[str, Any]] = [
        _load_json(Path(path)) for path in (args.probe or [])
    ]
    config: dict[str, Any] | None = None
    if args.config:
        loaded = _load_json(args.config)
        if isinstance(loaded, dict):
            config = loaded

    training_summary = _summarise_training(runs)
    findings = _findings(
        runs=runs,
        training_summary=training_summary,
        evals=evals,
        raw_evals=raw_evals,
        probes=probes,
        config=config,
    )
    verdict = _verdict(evals, findings)
    markdown = _render_markdown(
        title=args.title,
        training_summary=training_summary,
        evals=evals,
        raw_evals=raw_evals,
        probes=probes,
        config=config,
        findings=findings,
        verdict=verdict,
    )
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(markdown, encoding="utf-8")
    print(f"Wrote analysis report to {output_path}")

    if args.json_output:
        json_path = Path(args.json_output)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "title": args.title,
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "verdict": verdict,
            "findings": findings,
            "training": training_summary,
            "config": config,
            "evals": raw_evals,
            "probes": probes,
        }
        json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Wrote analysis JSON to {json_path}")

    print(verdict)
    for finding in findings:
        if finding["severity"] in ("bad", "warn"):
            print(f"  [{finding['severity'].upper()}] {finding['title']}: {finding['evidence']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
