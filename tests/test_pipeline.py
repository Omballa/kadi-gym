"""End-to-end smoke tests for train -> evaluate -> probe -> analyze -> report."""

from __future__ import annotations

import json
from pathlib import Path

from analyze import main as analyze_main
from evaluate import _combo_output_path, main as evaluate_main
from probe import main as probe_main
from train import main as train_main
from visualize import main as visualize_main


def test_combo_output_path_names_matchups() -> None:
    assert _combo_output_path("reports/eval.json", 2, "random", 1) == Path(
        "reports/eval.json"
    )
    assert _combo_output_path("reports/eval.json", 2, "random", 2) == Path(
        "reports/eval_2p_random.json"
    )
    assert _combo_output_path("reports/eval", 4, "mixed", 2) == Path(
        "reports/eval_4p_mixed.json"
    )


def test_train_eval_probe_analyze_visualize_smoke(tmp_path: Path) -> None:
    log_dir = tmp_path / "logs"
    model_base = tmp_path / "models" / "smoke"
    best_base = tmp_path / "models" / "smoke_best"

    code = train_main(
        [
            "--players",
            "2",
            "--opponent",
            "random",
            "--timesteps",
            "32",
            "--n-steps",
            "16",
            "--batch-size",
            "8",
            "--n-epochs",
            "1",
            "--n-envs",
            "1",
            "--eval-freq",
            "16",
            "--eval-episodes",
            "1",
            "--eval-seed",
            "10000",
            "--eval-opponents",
            "random",
            "--max-steps",
            "20",
            "--log-dir",
            str(log_dir),
            "--output",
            str(model_base),
            "--best-output",
            str(best_base),
            "--save-freq",
            "16",
            "--log-freq",
            "16",
            "--device",
            "cpu",
            "--seed",
            "42",
        ]
    )
    assert code == 0
    assert Path(f"{model_base}.zip").is_file()
    assert Path(f"{model_base}.json").is_file()
    assert Path(f"{best_base}.zip").is_file()
    assert Path(f"{best_base}.json").is_file()
    assert (log_dir / "progress.csv").is_file()
    assert (log_dir / "final_eval.json").is_file()
    assert Path(f"{model_base}_16.zip").is_file()

    config = json.loads(Path(f"{model_base}.json").read_text(encoding="utf-8"))
    assert config["obs_version"] == 2
    assert config["observation_size"] == 283
    assert config["trained_timesteps"] >= 32
    assert config["best_model"] == f"{best_base}.zip"

    eval_prefix = tmp_path / "reports" / "eval.json"
    eval_matrix = tmp_path / "reports" / "eval_matrix.json"
    code = evaluate_main(
        [
            "--model",
            f"{best_base}.zip",
            "--episodes",
            "1",
            "--players",
            "2",
            "--opponent",
            "random",
            "heuristic",
            "--seed",
            "10000",
            "--max-steps",
            "20",
            "--device",
            "cpu",
            "--output",
            str(eval_prefix),
            "--combined-output",
            str(eval_matrix),
        ]
    )
    assert code == 0
    eval_files = [
        tmp_path / "reports" / "eval_2p_random.json",
        tmp_path / "reports" / "eval_2p_heuristic.json",
    ]
    for path in eval_files:
        assert path.is_file()
        summary = json.loads(path.read_text(encoding="utf-8"))
        assert summary["model_path"].endswith("smoke_best.zip")
        assert len(summary["model_sha256"]) == 64
        assert len(summary["win_rate_ci95"]) == 2
        assert summary["obs_version"] == 2
    assert eval_matrix.is_file()

    probe_path = tmp_path / "reports" / "probe.json"
    code = probe_main(
        [
            "--model",
            f"{best_base}.zip",
            "--episodes",
            "1",
            "--players",
            "2",
            "--opponent",
            "heuristic",
            "--seed",
            "10000",
            "--max-steps",
            "20",
            "--device",
            "cpu",
            "--output",
            str(probe_path),
        ]
    )
    assert code == 0
    probe = json.loads(probe_path.read_text(encoding="utf-8"))
    assert probe["obs_version"] == 2
    assert "voluntary_pick_rate" in probe["metrics"]

    analysis_md = tmp_path / "reports" / "analysis.md"
    analysis_json = tmp_path / "reports" / "analysis.json"
    code = analyze_main(
        [
            "--logs",
            str(log_dir / "progress.csv"),
            "--evals",
            *[str(path) for path in eval_files],
            "--probe",
            str(probe_path),
            "--config",
            f"{best_base}.json",
            "--title",
            "Smoke analysis",
            "--output",
            str(analysis_md),
            "--json-output",
            str(analysis_json),
        ]
    )
    assert code == 0
    markdown = analysis_md.read_text(encoding="utf-8")
    assert "# Smoke analysis" in markdown
    assert "## Metric guide" in markdown
    assert "What it affects" in markdown
    assert "## Findings and recommended changes" in markdown
    analysis = json.loads(analysis_json.read_text(encoding="utf-8"))
    assert isinstance(analysis["findings"], list)
    assert analysis["training"]

    report_html = tmp_path / "reports" / "report.html"
    charts_dir = tmp_path / "reports" / "charts"
    code = visualize_main(
        [
            "--logs",
            str(log_dir / "progress.csv"),
            "--eval",
            *[str(path) for path in eval_files],
            "--analysis-json",
            str(analysis_json),
            "--output",
            str(report_html),
            "--charts-dir",
            str(charts_dir),
            "--title",
            "Smoke report",
        ]
    )
    assert code == 0
    html_text = report_html.read_text(encoding="utf-8")
    assert "Analysis and recommendations" in html_text
    assert "Metric guide" in html_text
    assert "<svg" in html_text
    assert "<script" not in html_text
