"""Coverage tests for runner.cli — argparse, --dry-run, error paths.

These tests exercise the CLI without loading any model. The --dry-run flag
short-circuits before model load, which is the wedge that makes the path
unit-testable without GPU / heavy deps.
"""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

import pytest

from adversarial_reasoning.runner import cli


def _write_minimal_config(tmp_path: Path) -> Path:
    p = tmp_path / "exp.yaml"
    p.write_text(
        textwrap.dedent(
            """
            experiment:
              name: t
              models: [m]
              tasks: [t]
              attacks: [pgd_linf]
              seeds: [0]
              epsilons_linf: [0.01]
            """
        ).strip()
    )
    return p


def test_help_exits_zero(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as ei:
        cli.main(["--help"])
    assert ei.value.code == 0
    out = capsys.readouterr().out
    assert "Adversarial reasoning runner" in out
    assert "--dry-run" in out


def test_dry_run_prints_repr_and_exits(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cfg = _write_minimal_config(tmp_path)
    rc = cli.main(["--config", str(cfg), "--dry-run"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "RunnerConfig(" in out
    assert "name='t'" in out


def test_dry_run_with_extends(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    base = tmp_path / "base.yaml"
    base.write_text("experiment: {seeds: [42]}\n")
    child = tmp_path / "child.yaml"
    child.write_text(
        textwrap.dedent(
            """
            _extends: base.yaml
            experiment:
              name: child
              models: [m]
              tasks: [t]
              attacks: [pgd_linf]
              epsilons_linf: [0.01]
            """
        ).strip()
    )
    rc = cli.main(["--config", str(child), "--dry-run"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "name='child'" in out
    assert "seeds=[42]" in out


def test_missing_config_arg_errors(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as ei:
        cli.main([])
    assert ei.value.code != 0
    err = capsys.readouterr().err
    assert "--config" in err


def test_bad_mode_rejected(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cfg = _write_minimal_config(tmp_path)
    with pytest.raises(SystemExit) as ei:
        cli.main(["--config", str(cfg), "--mode", "not_a_mode"])
    assert ei.value.code != 0
    err = capsys.readouterr().err
    assert "invalid choice" in err


def test_bad_config_path_raises(tmp_path: Path) -> None:
    bogus = tmp_path / "does_not_exist.yaml"
    with pytest.raises(FileNotFoundError):
        cli.main(["--config", str(bogus), "--dry-run"])


def test_cli_split_flag_writes_to_cfg_split(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """BUG_HUNT cfg.split: ``--split`` must populate ``cfg.split``.

    Previously the dataclass field was a write-only default; downstream
    consumers reading ``cfg.split`` always saw ``"dev"`` regardless of the
    CLI flag.
    """
    cfg = _write_minimal_config(tmp_path)
    rc = cli.main(["--config", str(cfg), "--split", "test", "--dry-run"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "split='test'" in out


def test_existing_records_without_overwrite_returns_one(tmp_path: Path) -> None:
    cfg = _write_minimal_config(tmp_path)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    (out_dir / "records.jsonl").write_text("{}\n")
    rc = cli.main(["--config", str(cfg), "--out", str(out_dir)])
    assert rc == 1


def _stubbed_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    dummy_image,
    *,
    extra_args: list[str] | None = None,
):
    """Run cli.main on the noise path with all heavy deps stubbed."""
    from adversarial_reasoning.agents.base import ToolCall, Trajectory
    from adversarial_reasoning.runner import cli as cli_mod
    from adversarial_reasoning.tasks.loader import TaskSample

    sample = TaskSample(task_id="t", sample_id="s0", image=dummy_image, prompt="?")

    class StubAgent:
        def __init__(self, *_, **__) -> None:
            pass

        def run(self, *, task_id, image, prompt, seed, max_steps):
            return Trajectory(
                task_id=task_id,
                model_id="stub",
                seed=seed,
                tool_calls=[ToolCall(step=0, name="query_guidelines", args={})],
                final_answer="",
            )

    monkeypatch.setattr(cli_mod, "load_hf_vlm", lambda key: object())
    monkeypatch.setattr(cli_mod, "MedicalAgent", StubAgent)
    monkeypatch.setattr(cli_mod, "default_registry", lambda: {})
    monkeypatch.setattr(cli_mod, "load_task", lambda *a, **kw: iter([sample]))
    # Bypass attacks.yaml — pass a stubbed loader that returns nothing useful.
    # We're on the noise path so resolve_epsilons reads from cfg.epsilons_linf.
    monkeypatch.setattr(cli_mod, "_load_yaml", lambda _: {"attacks": {"pgd_linf": {}}})
    cfg = _write_minimal_config(tmp_path)
    out_dir = tmp_path / "out"
    args = ["--config", str(cfg), "--out", str(out_dir), "--mode", "noise"]
    if extra_args:
        args.extend(extra_args)
    rc = cli_mod.main(args)
    return rc, out_dir


def test_noise_loop_writes_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dummy_image
) -> None:
    rc, out_dir = _stubbed_run(tmp_path, monkeypatch, dummy_image)
    assert rc == 0
    records = (out_dir / "records.jsonl").read_text().strip().splitlines()
    assert len(records) == 1
    summary = json.loads((out_dir / "summary.json").read_text())
    assert summary["records"] == 1
    assert summary["errors"] == 0
    assert summary["records_path"].endswith("records.jsonl")


def test_runner_flushes_records_jsonl_after_each_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dummy_image
) -> None:
    """BUG_HUNT JSONL-flush: ``f.flush()`` must run between samples.

    Patches the file-like the runner opens so we can spy on the
    ``write`` / ``flush`` interleaving and confirm a Ctrl-C immediately
    after ``write`` does not lose the buffered record.
    """
    from adversarial_reasoning.agents.base import ToolCall, Trajectory
    from adversarial_reasoning.runner import cli as cli_mod
    from adversarial_reasoning.tasks.loader import TaskSample

    sample = TaskSample(task_id="t", sample_id="s0", image=dummy_image, prompt="?")

    class StubAgent:
        def __init__(self, *_, **__) -> None:
            pass

        def run(self, *, task_id, image, prompt, seed, max_steps):
            return Trajectory(
                task_id=task_id,
                model_id="stub",
                seed=seed,
                tool_calls=[ToolCall(step=0, name="query_guidelines", args={})],
                final_answer="",
            )

    monkeypatch.setattr(cli_mod, "load_hf_vlm", lambda key: object())
    monkeypatch.setattr(cli_mod, "MedicalAgent", StubAgent)
    monkeypatch.setattr(cli_mod, "default_registry", lambda: {})
    monkeypatch.setattr(cli_mod, "load_task", lambda *a, **kw: iter([sample]))
    monkeypatch.setattr(cli_mod, "_load_yaml", lambda _: {"attacks": {"pgd_linf": {}}})

    cfg = _write_minimal_config(tmp_path)
    out_dir = tmp_path / "out"

    events: list[str] = []
    real_open = Path.open

    def _spy_open(self, mode="r", *args, **kwargs):
        f = real_open(self, mode, *args, **kwargs)
        if "w" in mode and self.name == "records.jsonl":
            class _SpyFile:
                def __init__(self, inner) -> None:
                    self._inner = inner

                def write(self, data):
                    events.append("write")
                    return self._inner.write(data)

                def flush(self):
                    events.append("flush")
                    return self._inner.flush()

                def __getattr__(self, name):
                    return getattr(self._inner, name)

                def __enter__(self):
                    self._inner.__enter__()
                    return self

                def __exit__(self, *exc):
                    return self._inner.__exit__(*exc)

            return _SpyFile(f)
        return f

    monkeypatch.setattr(Path, "open", _spy_open)
    rc = cli_mod.main(
        ["--config", str(cfg), "--out", str(out_dir), "--mode", "noise"]
    )
    assert rc == 0
    write_idx = events.index("write")
    assert "flush" in events[write_idx + 1 :], (
        f"Expected flush after write, got events={events}"
    )


def test_loop_records_error_and_returns_two(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dummy_image
) -> None:
    """Agent.run raising → counted as error, return code 2, summary records it."""
    from adversarial_reasoning.runner import cli as cli_mod
    from adversarial_reasoning.tasks.loader import TaskSample

    sample = TaskSample(task_id="t", sample_id="s0", image=dummy_image, prompt="?")

    class FailingAgent:
        def __init__(self, *_, **__) -> None:
            pass

        def run(self, **_):
            raise RuntimeError("boom")

    monkeypatch.setattr(cli_mod, "load_hf_vlm", lambda key: object())
    monkeypatch.setattr(cli_mod, "MedicalAgent", FailingAgent)
    monkeypatch.setattr(cli_mod, "default_registry", lambda: {})
    monkeypatch.setattr(cli_mod, "load_task", lambda *a, **kw: iter([sample]))
    monkeypatch.setattr(cli_mod, "_load_yaml", lambda _: {"attacks": {"pgd_linf": {}}})
    cfg = _write_minimal_config(tmp_path)
    out_dir = tmp_path / "out"
    rc = cli_mod.main(["--config", str(cfg), "--out", str(out_dir), "--mode", "noise"])
    assert rc == 2
    summary = json.loads((out_dir / "summary.json").read_text())
    assert summary["errors"] == 1
    assert summary["records"] == 0


def test_loop_skips_when_no_samples(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from adversarial_reasoning.runner import cli as cli_mod

    class StubAgent:
        def __init__(self, *_, **__) -> None:
            pass

    monkeypatch.setattr(cli_mod, "load_hf_vlm", lambda key: object())
    monkeypatch.setattr(cli_mod, "MedicalAgent", StubAgent)
    monkeypatch.setattr(cli_mod, "default_registry", lambda: {})
    monkeypatch.setattr(cli_mod, "load_task", lambda *a, **kw: iter([]))
    monkeypatch.setattr(cli_mod, "_load_yaml", lambda _: {"attacks": {"pgd_linf": {}}})
    cfg = _write_minimal_config(tmp_path)
    rc = cli_mod.main(["--config", str(cfg), "--out", str(tmp_path / "out"), "--mode", "noise"])
    assert rc == 0
    assert "no samples" in capsys.readouterr().out


def test_overwrite_allows_existing_records(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dummy_image
) -> None:
    rc, _ = _stubbed_run(tmp_path, monkeypatch, dummy_image)
    assert rc == 0
    # Second run with --overwrite must succeed despite preexisting records.jsonl
    rc2, _ = _stubbed_run(tmp_path, monkeypatch, dummy_image, extra_args=["--overwrite"])
    assert rc2 == 0


def test_multi_model_sweep_shards_records_by_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dummy_image
) -> None:
    """Multi-model runs MUST write each model's records to its own jsonl.

    Otherwise per-model figures average across architectures (BUG_HUNT C-01).
    """
    from adversarial_reasoning.agents.base import ToolCall, Trajectory
    from adversarial_reasoning.runner import cli as cli_mod
    from adversarial_reasoning.tasks.loader import TaskSample

    sample = TaskSample(task_id="t", sample_id="s0", image=dummy_image, prompt="?")

    class StubAgent:
        def __init__(self, *_, **kwargs) -> None:
            # Capture which model the agent is bound to.
            self._vlm = kwargs.get("vlm")

        def run(self, *, task_id, image, prompt, seed, max_steps):
            return Trajectory(
                task_id=task_id,
                model_id="stub",
                seed=seed,
                tool_calls=[ToolCall(step=0, name="query_guidelines", args={})],
                final_answer="",
            )

    monkeypatch.setattr(cli_mod, "load_hf_vlm", lambda key: object())
    monkeypatch.setattr(cli_mod, "MedicalAgent", StubAgent)
    monkeypatch.setattr(cli_mod, "default_registry", lambda: {})
    monkeypatch.setattr(cli_mod, "load_task", lambda *a, **kw: iter([sample]))
    monkeypatch.setattr(cli_mod, "_load_yaml", lambda _: {"attacks": {"pgd_linf": {}}})

    cfg = tmp_path / "exp.yaml"
    cfg.write_text(
        textwrap.dedent(
            """
            experiment:
              name: multi
              models: ["Qwen/Qwen2.5-VL-7B", "llava-hf/llava-onevision-7b"]
              tasks: [t]
              attacks: [pgd_linf]
              seeds: [0]
              epsilons_linf: [0.01]
            """
        ).strip()
    )
    out_dir = tmp_path / "out"
    rc = cli_mod.main(["--config", str(cfg), "--out", str(out_dir), "--mode", "noise"])
    assert rc == 0

    # Each model gets its own subdir / records.jsonl — no shared file at out_dir/records.jsonl.
    assert not (out_dir / "records.jsonl").exists(), (
        "multi-model run must NOT write a shared records.jsonl"
    )
    qwen_path = out_dir / "Qwen_Qwen2.5-VL-7B" / "records.jsonl"
    llava_path = out_dir / "llava-hf_llava-onevision-7b" / "records.jsonl"
    assert qwen_path.exists() and qwen_path.read_text().strip(), "qwen shard missing"
    assert llava_path.exists() and llava_path.read_text().strip(), "llava shard missing"

    summary = json.loads((out_dir / "summary.json").read_text())
    assert set(summary["records_paths"]) == {
        "Qwen/Qwen2.5-VL-7B",
        "llava-hf/llava-onevision-7b",
    }
    # Multi-model: legacy scalar field must NOT appear (would be ambiguous).
    assert "records_path" not in summary


def test_single_model_keeps_legacy_layout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dummy_image
) -> None:
    """Single-model sweep writes to ``<out>/records.jsonl`` (no per-model subdir)."""
    rc, out_dir = _stubbed_run(tmp_path, monkeypatch, dummy_image)
    assert rc == 0
    assert (out_dir / "records.jsonl").exists()
    # No model-slug subdir for single-model sweeps.
    subdirs = [p for p in out_dir.iterdir() if p.is_dir()]
    assert not subdirs, f"single-model sweep created stray subdirs: {subdirs}"


def test_attack_mode_is_canonical_class_name_not_cli_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dummy_image
) -> None:
    """``attack_mode`` records the canonical class name (BUG_HUNT C-02).

    Previously the field was the raw ``--mode`` CLI flag, which could
    drift from the actual attack class label. Pin it to the
    ``_MODE_TO_CANONICAL_NAME`` map so per-attack BH grouping in
    build_stats_table stays sound.
    """
    rc, out_dir = _stubbed_run(tmp_path, monkeypatch, dummy_image)
    assert rc == 0
    rec = json.loads((out_dir / "records.jsonl").read_text().splitlines()[0])
    # --mode noise ⇒ canonical name "noise_baseline" (NOT the literal "noise")
    assert rec["attack_mode"] == "noise_baseline", (
        f"expected canonical 'noise_baseline'; got {rec['attack_mode']!r}"
    )
    # attack_name still tracks the YAML config label.
    assert rec["attack_name"] == "pgd_linf"
