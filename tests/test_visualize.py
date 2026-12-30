"""Tests for the dependency-free training/evaluation visualizer."""

from __future__ import annotations

import json
from pathlib import Path

from visualize import (
    bar_chart_svg,
    line_chart_svg,
    load_eval_summary,
    load_training_log,
    main,
    stacked_rate_chart_svg,
    wilson_interval,
)


def _write_progress_csv(path: Path, rows: list[str], header: str | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if header is None:
        header = (
            "time/total_timesteps,rollout/ep_rew_mean,poka/win_rate,"
            "poka/loss_rate,poka/draw_rate,poka/truncation_rate,"
            "poka/total_episodes,poka/avg_episode_length,"
            "train/policy_gradient_loss,train/value_loss,train/entropy_loss,"
            "train/approx_kl,train/clip_fraction,train/explained_variance"
        )
    path.write_text(header + "\n" + "\n".join(rows) + "\n", encoding="utf-8")


def _eval_payload(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "model": "models/demo_ppo.zip",
        "episodes": 200,
        "players": 2,
        "opponent": "heuristic",
        "seed": 10_000,
        "stochastic": False,
        "wins": 120,
        "losses": 70,
        "draws": 5,
        "truncations": 5,
        "win_rate": 0.6,
        "loss_rate": 0.35,
        "draw_rate": 0.025,
        "truncation_rate": 0.025,
        "mean_reward": 0.25,
        "mean_episode_moves": 145.2,
    }
    payload.update(overrides)
    return payload


def test_visualize_builds_report_and_charts(tmp_path: Path) -> None:
    logs_a = tmp_path / "logs" / "run_a" / "progress.csv"
    _write_progress_csv(
        logs_a,
        [
            "1024,0.0,0.0,0.0,0.0,1.0,2,1000,,,,,,",
            "2048,0.25,0.25,0.0,0.0,0.75,4,980,-0.02,0.05,-0.82,0.006,0.03,-0.8",
            "4096,0.5,0.5,0.25,0.0,0.25,8,900,-0.015,0.02,-0.75,0.004,0.02,0.2",
        ],
    )
    logs_b = tmp_path / "logs" / "run_b" / "progress.csv"
    _write_progress_csv(
        logs_b,
        ["1024,0.1,0.1,0.1,0.0,0.8,5,990,,,,,,"],
    )
    eval_one = tmp_path / "eval_one.json"
    eval_one.write_text(json.dumps(_eval_payload()), encoding="utf-8")
    eval_two = tmp_path / "eval_two.json"
    old_style = _eval_payload(
        model=None,
        players=4,
        opponent="mixed",
        wins=80,
        losses=110,
        draws=10,
        truncations=0,
        win_rate=0.4,
        loss_rate=0.55,
        draw_rate=0.05,
        truncation_rate=0.0,
        mean_reward=-0.3,
        mean_episode_moves=210.5,
    )
    del old_style["model"]
    eval_two.write_text(json.dumps(old_style), encoding="utf-8")

    report = tmp_path / "reports" / "report.html"
    charts = tmp_path / "reports" / "charts"
    code = main(
        [
            "--logs",
            str(logs_a),
            str(logs_b),
            "--eval",
            str(eval_one),
            str(eval_two),
            "--output",
            str(report),
            "--charts-dir",
            str(charts),
        ]
    )
    assert code == 0
    html_text = report.read_text(encoding="utf-8")
    assert "<!doctype html>" in html_text
    assert "<svg" in html_text
    assert "Evaluation outcomes by matchup" in html_text
    assert "Win rate (95% CI)" in html_text
    assert "60.0%" in html_text
    assert "Training" in html_text
    assert "Outcome rates (rolling window)" in html_text
    assert "run_a" in html_text and "run_b" in html_text
    assert "eval_two" in html_text  # model fallback to file stem
    assert "<script" not in html_text
    assert "<link" not in html_text
    assert "src=" not in html_text

    expected_charts = {
        "eval_outcomes.svg",
        "eval_mean_reward.svg",
        "eval_mean_moves.svg",
        "train_win_rates.svg",
        "train_ep_rew_mean.svg",
        "train_policy_gradient_loss.svg",
        "train_approx_kl.svg",
    }
    written = {path.name for path in charts.glob("*.svg")}
    assert expected_charts <= written
    for name in expected_charts:
        assert (charts / name).read_text(encoding="utf-8").startswith("<svg")


def test_load_training_log_accepts_directory_and_missing_columns(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    _write_progress_csv(
        run_dir / "progress.csv",
        ["0.1", "0.2"],
        header="some/other_metric",
    )
    run = load_training_log(run_dir)
    assert run.label == "run"
    assert run.timesteps == [1.0, 2.0]
    assert run.points("some/other_metric") == [(1.0, 0.1), (2.0, 0.2)]
    assert run.points("missing") == []
    assert run.latest("missing") is None


def test_wilson_interval_and_eval_summary_rates(tmp_path: Path) -> None:
    low, high = wilson_interval(60, 100)
    assert 0.5 < low < 0.6 < high < 0.7
    summary = tmp_path / "eval.json"
    payload = _eval_payload(wins=60, losses=30, draws=5, truncations=5, episodes=100)
    del payload["win_rate"]
    del payload["loss_rate"]
    del payload["draw_rate"]
    del payload["truncation_rate"]
    summary.write_text(json.dumps(payload), encoding="utf-8")
    item = load_eval_summary(summary)
    assert item.win_rate == 0.6
    assert item.loss_rate == 0.3
    assert item.model == "demo_ppo"
    assert item.ci_low < item.win_rate < item.ci_high


def test_visualize_eval_only_and_no_input_error(
    tmp_path: Path, monkeypatch
) -> None:
    eval_path = tmp_path / "eval.json"
    eval_path.write_text(json.dumps(_eval_payload()), encoding="utf-8")
    report = tmp_path / "eval_report.html"
    charts = tmp_path / "charts"
    code = main(
        [
            "--eval",
            str(eval_path),
            "--output",
            str(report),
            "--charts-dir",
            str(charts),
        ]
    )
    assert code == 0
    html_text = report.read_text(encoding="utf-8")
    assert "Evaluation" in html_text
    assert "<h2>Training</h2>" not in html_text
    assert (charts / "eval_outcomes.svg").is_file()

    monkeypatch.chdir(tmp_path)
    assert main([]) == 1


def test_chart_primitives_handle_degenerate_data() -> None:
    assert line_chart_svg(
        [{"name": "only", "points": [(0.0, 0.0)]}], title="One point"
    ).startswith("<svg")
    assert line_chart_svg([{"name": "empty", "points": []}], title="Empty") == ""
    assert bar_chart_svg(
        ["A"], [0.0], title="Zero bar", y_zero=True
    ).startswith("<svg")
    assert stacked_rate_chart_svg(
        ["A"], [("Win", [0.0], "#72BC3C")], title="Zero stack"
    ).startswith("<svg")
    assert line_chart_svg(
        [{"name": "flat", "points": [(0, 1), (10, 1)]}],
        title="Flat",
        percent=True,
        y_min=0.0,
        y_max=1.0,
    ).startswith("<svg")


def test_visualize_warns_about_duplicate_weights(tmp_path: Path) -> None:
    digest = "a" * 64
    eval_one = tmp_path / "eval_one.json"
    eval_one.write_text(
        json.dumps(
            _eval_payload(
                model="models/run_a.zip",
                model_path="models/run_a.zip",
                model_sha256=digest,
            )
        ),
        encoding="utf-8",
    )
    eval_two = tmp_path / "eval_two.json"
    eval_two.write_text(
        json.dumps(
            _eval_payload(
                model="models/run_b.zip",
                model_path="models/run_b.zip",
                model_sha256=digest,
            )
        ),
        encoding="utf-8",
    )
    report = tmp_path / "report.html"
    code = main(
        [
            "--eval",
            str(eval_one),
            str(eval_two),
            "--output",
            str(report),
            "--charts-dir",
            str(tmp_path / "charts"),
        ]
    )
    assert code == 0
    html_text = report.read_text(encoding="utf-8")
    assert "Artifact warnings" in html_text
    assert "share identical weights" in html_text
    assert "Metric guide" in html_text
