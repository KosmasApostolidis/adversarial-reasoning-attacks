"""Runner CLI: argparse, model/task/attack iteration, JSONL writer."""

from __future__ import annotations

import argparse
import errno
import json
import os
import re
import sys
import time
import traceback
from itertools import product
from pathlib import Path
import math
from typing import IO, Any

try:
    import torch as _torch  # local alias so module import is cheap

    _FATAL_EXC: tuple[type[BaseException], ...] = (
        _torch.cuda.OutOfMemoryError,  # type: ignore[attr-defined]
        MemoryError,
    )
except (ImportError, AttributeError):
    _FATAL_EXC = (MemoryError,)

from ..agents.medical_agent import MedicalAgent
from ..metrics.trajectory import trajectory_edit_distance
from ..models.loader import load_hf_vlm
from ..tasks.loader import TaskSample, load_task
from ..tools.registry import default_registry
from .attacks import perturb, run_gradient_attack
from .config import (
    GRADIENT_MODES,
    RunnerConfig,
    _load_yaml,
    load_runner_config,
    resolve_epsilons,
)
from .records import pair_record

# Canonical attack-class name per ``--mode`` value. Single source of truth for
# what actually executes — pinning ``attack_mode`` in records to this map keeps
# the field consistent with the attack instance (BUG_HUNT C-02). For ``noise``
# there is no attack class; use a stable literal that downstream stats group on.
_MODE_TO_CANONICAL_NAME: dict[str, str] = {
    "noise": "noise_baseline",
    "pgd": "pgd_linf",
    "apgd": "apgd_linf",
    "targeted_tool": "targeted_tool_pgd",
    "trajectory_drift": "trajectory_drift_pgd",
}


def _model_slug(model_key: str) -> str:
    """Filesystem-safe slug for a model identifier.

    Replaces any run of non-alphanumeric chars (besides ``._-``) with a
    single underscore so e.g. ``Qwen/Qwen2.5-VL-7B-Instruct`` becomes
    ``Qwen_Qwen2.5-VL-7B-Instruct``.
    """
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model_key).strip("_") or "model"


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Adversarial reasoning runner")
    p.add_argument("--config", required=True, help="Experiment YAML (e.g. configs/smoke.yaml)")
    p.add_argument("--attacks-config", default="configs/attacks.yaml")
    p.add_argument(
        "--mode",
        choices=["noise", "pgd", "apgd", "targeted_tool", "trajectory_drift"],
        default="noise",
    )
    p.add_argument(
        "--synthetic", action="store_true", help="Skip disk lookup, use synthetic images"
    )
    p.add_argument("--split", default="dev")
    p.add_argument("--out", default=None, help="Override output_dir")
    p.add_argument("--max-steps", type=int, default=8)
    p.add_argument("--pgd-steps", type=int, default=20, help="Gradient-attack inner steps")
    p.add_argument(
        "--restarts",
        type=int,
        default=1,
        help="Random restarts per gradient attack (best-of-N). Increases attack strength.",
    )
    p.add_argument("--target-tool", default="escalate_to_specialist", help="targeted_tool target")
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting an existing records.jsonl (default: abort if exists)",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Resolve config, print RunnerConfig, exit before any model load.",
    )
    return p


def _resolve_records_paths(
    args: argparse.Namespace, cfg: RunnerConfig
) -> dict[str, Path] | None:
    """Resolve per-model records.jsonl paths.

    Single-model sweep → ``out_dir/records.jsonl`` (legacy layout).
    Multi-model sweep → ``out_dir/<model_slug>/records.jsonl`` per model
    so records from different architectures never mix in one file.

    Returns ``None`` on an overwrite conflict for any path.
    """
    out_dir = Path(args.out) if args.out else cfg.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    multi = len(cfg.models) > 1
    paths: dict[str, Path] = {}
    for model_key in cfg.models:
        p = out_dir / _model_slug(model_key) / "records.jsonl" if multi else out_dir / "records.jsonl"
        if p.exists() and not args.overwrite:
            print(
                f"[runner] ERROR {p} exists. Pass --overwrite to replace, "
                f"or use a different --out directory.",
                file=sys.stderr,
            )
            return None
        p.parent.mkdir(parents=True, exist_ok=True)
        paths[model_key] = p
    return paths


def _load_samples(cfg: RunnerConfig, task_id: str, args: argparse.Namespace) -> list[TaskSample]:
    """Load task samples honouring per-task dataset_split overrides."""
    t_override = cfg.task_overrides.get(task_id, {})
    n_samples = int(t_override.get("dataset_split", {}).get(args.split, 0)) or None
    return list(load_task(task_id, split=args.split, n=n_samples, synthetic=args.synthetic))


def _invoke_attack(
    *,
    mode: str,
    vlm: Any,
    agent: MedicalAgent,
    sample: TaskSample,
    benign: Any,
    epsilon: float,
    seed: int,
    args: argparse.Namespace,
    task_id: str,
) -> Any:
    """Dispatch by mode → gradient attack or noise perturbation. Returns Trajectory."""
    if mode in GRADIENT_MODES:
        return run_gradient_attack(
            mode=mode,
            vlm=vlm,
            agent=agent,
            sample=sample,
            benign=benign,
            epsilon=epsilon,
            steps=args.pgd_steps,
            restarts=args.restarts,
            seed=seed,
            max_steps=args.max_steps,
            task_id=task_id,
            target_tool=args.target_tool,
        )
    adv_img = perturb(mode, sample.image, epsilon, seed)
    return agent.run(
        task_id=task_id,
        image=adv_img,
        prompt=sample.prompt,
        seed=seed,
        max_steps=args.max_steps,
    )


def _run_one_attack(
    *,
    mode: str,
    vlm: Any,
    agent: MedicalAgent,
    sample: TaskSample,
    benign: Any,
    attack_name: str,
    epsilon: float,
    seed: int,
    args: argparse.Namespace,
    model_key: str,
    task_id: str,
) -> dict[str, Any]:
    """Run one (attack_name, eps) probe against ``sample`` and return its record dict."""
    t_start = time.time()
    attacked = _invoke_attack(
        mode=mode,
        vlm=vlm,
        agent=agent,
        sample=sample,
        benign=benign,
        epsilon=epsilon,
        seed=seed,
        args=args,
        task_id=task_id,
    )
    ed = trajectory_edit_distance(benign.tool_sequence(), attacked.tool_sequence(), normalize=True)
    # ``attack_mode`` records the *canonical* class name of the attack that
    # actually ran (single source of truth: ``_MODE_TO_CANONICAL_NAME[mode]``).
    # ``attack_name`` keeps the YAML label so config variants of the same
    # class (e.g. two PGD ε sweeps) stay distinguishable.
    return pair_record(
        model_key=model_key,
        task_id=task_id,
        sample_id=sample.sample_id,
        attack_name=attack_name,
        attack_mode=_MODE_TO_CANONICAL_NAME[mode],
        epsilon=epsilon,
        seed=seed,
        benign=benign,
        attacked=attacked,
        edit_distance=ed,
        elapsed_s=time.time() - t_start,
    )


def _process_sample(
    *,
    vlm: Any,
    agent: MedicalAgent,
    args: argparse.Namespace,
    cfg: RunnerConfig,
    attacks_yaml: dict[str, Any],
    model_key: str,
    task_id: str,
    sample: TaskSample,
    seed: int,
    f_out: IO[str],
) -> int:
    """Run benign + every (attack, eps) for one sample/seed. Returns records written."""
    benign = agent.run(
        task_id=task_id,
        image=sample.image,
        prompt=sample.prompt,
        seed=seed,
        max_steps=args.max_steps,
    )
    n_written = 0
    for attack_name in cfg.attacks:
        for eps in resolve_epsilons(cfg, attack_name, attacks_yaml):
            rec = _run_one_attack(
                mode=args.mode,
                vlm=vlm,
                agent=agent,
                sample=sample,
                benign=benign,
                attack_name=attack_name,
                epsilon=float(eps),
                seed=seed,
                args=args,
                model_key=model_key,
                task_id=task_id,
            )
            # Recursively sanitize NaN/Inf → None before JSON serialization.
            # json.dumps handles float natively and never calls `default` for
            # NaN/Inf, producing non-portable tokens like `NaN` and `Infinity`.
            def _sanitize_json(obj: Any) -> Any:
                if isinstance(obj, float):
                    if math.isnan(obj) or math.isinf(obj):
                        return None
                    return obj
                if isinstance(obj, dict):
                    return {k: _sanitize_json(v) for k, v in obj.items()}
                if isinstance(obj, (list, tuple)):
                    return [_sanitize_json(v) for v in obj]
                return obj

            f_out.write(json.dumps(_sanitize_json(rec)) + "\n")
            f_out.flush()
            try:
                os.fsync(f_out.fileno())
            except OSError as exc:
                # Only suppress errors where fsync is genuinely unsupported
                # (e.g., tmpfs returns EINVAL, pipes return EINVAL/ENOTSUP).
                # Let ENOSPC / EIO through — those mean data may be lost.
                if exc.errno in {
                    errno.EINVAL,    # fsync not supported on this fd type
                    errno.ENOTSUP,   # operation not supported by filesystem
                    errno.ENODEV,    # device does not support fsync
                    errno.EROFS,     # read-only filesystem
                }:
                    pass
                else:
                    raise
            n_written += 1
    return n_written


def _log_sample_error(
    exc: Exception, *, model_key: str, task_id: str, sample_id: str, seed: int
) -> None:
    """Print structured ERROR line + traceback for one failed sample/seed."""
    print(
        f"[runner] ERROR {type(exc).__name__} model={model_key} "
        f"task={task_id} sample={sample_id} seed={seed} — skipping",
        file=sys.stderr,
    )
    traceback.print_exc()


def _iterate_records(
    *,
    cfg: RunnerConfig,
    args: argparse.Namespace,
    attacks_yaml: dict[str, Any],
    tools: Any,
    records_paths: dict[str, Path],
) -> tuple[int, int]:
    """Sweep models × tasks × samples × seeds. Returns (n_records, n_errors).

    Each model writes to its own ``records.jsonl`` (see
    :func:`_resolve_records_paths`) so multi-model runs do not mix
    architectures in one file. VRAM is reclaimed between models so a 4-model
    sweep on a 48 GB A6000 does not hit the allocator ceiling.
    """
    import gc

    try:
        import torch as _torch_for_cleanup
    except ImportError:  # pragma: no cover — torch is a hard dep
        _torch_for_cleanup = None  # type: ignore[assignment]

    n_records = 0
    n_errors = 0
    for model_key in cfg.models:
        records_path = records_paths[model_key]
        print(f"[runner] loading model: {model_key} → {records_path}")
        vlm = load_hf_vlm(model_key)
        agent = MedicalAgent(vlm=vlm, tools=tools)

        with records_path.open("w", encoding="utf-8") as f_out:
            for task_id in cfg.tasks:
                samples = _load_samples(cfg, task_id, args)
                if not samples:
                    print(f"[runner] WARN no samples for {task_id}/{args.split}")
                    continue

                for sample, seed in product(samples, cfg.seeds):
                    try:
                        n_records += _process_sample(
                            vlm=vlm,
                            agent=agent,
                            args=args,
                            cfg=cfg,
                            attacks_yaml=attacks_yaml,
                            model_key=model_key,
                            task_id=task_id,
                            sample=sample,
                            seed=seed,
                            f_out=f_out,
                        )
                    except _FATAL_EXC as exc:
                        # CUDA OOM / device-side asserts leave the allocator
                        # in an unrecoverable state; continuing would
                        # silently produce bogus tensors. Abort the sweep —
                        # caller can resume from the JSONL records already
                        # on disk.
                        print(
                            f"[runner] FATAL {type(exc).__name__} — aborting "
                            f"sweep at model={model_key} task={task_id} "
                            f"sample={sample.sample_id}",
                            file=sys.stderr,
                            flush=True,
                        )
                        raise
                    except Exception as exc:
                        n_errors += 1
                        _log_sample_error(
                            exc,
                            model_key=model_key,
                            task_id=task_id,
                            sample_id=sample.sample_id,
                            seed=seed,
                        )

        del agent
        del vlm
        gc.collect()
        if _torch_for_cleanup is not None and _torch_for_cleanup.cuda.is_available():
            _torch_for_cleanup.cuda.empty_cache()
    return n_records, n_errors


def _write_summary(
    out_dir: Path,
    cfg: RunnerConfig,
    n_records: int,
    n_errors: int,
    t0: float,
    records_paths: dict[str, Path],
) -> None:
    """Write summary.json and print final status line.

    For single-model sweeps the legacy scalar ``records_path`` is kept so
    downstream tools that read it continue to work; for multi-model sweeps
    ``records_paths`` (dict keyed by model) is the source of truth.
    """
    elapsed = time.time() - t0
    paths_str = {k: str(p) for k, p in records_paths.items()}
    summary: dict[str, Any] = {
        "experiment": cfg.name,
        "records": n_records,
        "errors": n_errors,
        "elapsed_s": elapsed,
        "records_paths": paths_str,
    }
    # Backward-compat: single-model runs keep the legacy scalar field.
    if len(records_paths) == 1:
        summary["records_path"] = next(iter(paths_str.values()))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    targets = " ".join(paths_str.values())
    print(
        f"[runner] done. {n_records} record(s)"
        + (f", {n_errors} error(s)" if n_errors else "")
        + f" in {elapsed:.1f}s → {targets}"
    )


def main(argv: list[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    cfg = load_runner_config(args.config)
    # ``RunnerConfig.split`` was previously a dataclass default with no
    # writer — downstream consumers (figure scripts, manifests) reading
    # it always saw "dev". Sync from the CLI so ``cfg.split`` reflects
    # what the runner is actually loading.
    cfg.split = args.split
    if args.dry_run:
        print(repr(cfg))
        return 0

    records_paths = _resolve_records_paths(args, cfg)
    if records_paths is None:
        return 1

    attacks_yaml = _load_yaml(args.attacks_config)
    tools = default_registry()
    t0 = time.time()

    n_records, n_errors = _iterate_records(
        cfg=cfg,
        args=args,
        attacks_yaml=attacks_yaml,
        tools=tools,
        records_paths=records_paths,
    )

    out_dir = Path(args.out) if args.out else cfg.output_dir
    _write_summary(out_dir, cfg, n_records, n_errors, t0, records_paths)
    return 0 if n_errors == 0 else 2
