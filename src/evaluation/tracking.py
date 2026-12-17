"""Record experiments and store out-of-fold predictions and fitted models locally."""

import json
import pickle
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from src.config import EXPERIMENTS_DIR, MODELS_DIR, OOF_DIR, ROOT, ensure_dirs

RUNS_LOG = EXPERIMENTS_DIR / "runs.jsonl"
SUMMARY_MD = EXPERIMENTS_DIR / "summary.md"

STAGE_ORDER = [
    "stage0_baselines",
    "stage1_prep",
    "stage2_features",
    "stage3_models",
    "stage4_tuned_20f",
    "stage5_ensembles",
]


def _git_head() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True
        )
        return out.strip()
    except Exception:
        return "unknown"


def save_oof(run_id: str, oof_by_repeat: dict[int, np.ndarray], meta: dict | None = None) -> Path:
    """Save OOF predictions per repeat as a compressed .npz archive."""
    ensure_dirs()
    path = OOF_DIR / f"{run_id}.npz"
    payload = {f"r{r}": np.asarray(arr, dtype=float) for r, arr in oof_by_repeat.items()}
    if meta is not None:
        payload["meta_json"] = np.array([json.dumps(meta, ensure_ascii=False)])
    np.savez_compressed(path, **payload)
    return path


def load_oof(run_id: str) -> dict[int, np.ndarray]:
    """Load cached OOF predictions keyed by integer repeat id."""
    path = OOF_DIR / f"{run_id}.npz"
    data = np.load(path, allow_pickle=False)
    out = {}
    for k in data.files:
        if k.startswith("r") and k[1:].isdigit():
            out[int(k[1:])] = data[k]
    return out


def save_checkpoint(run_id: str, payload) -> Path:
    """Persist fitted fold models or metadata via pickle under artifacts/models/."""
    ensure_dirs()
    path = MODELS_DIR / f"{run_id}.pkl"
    with open(path, "wb") as f:
        pickle.dump(payload, f)
    return path


def load_runs() -> list[dict]:
    """Read all recorded runs from experiments/runs.jsonl."""
    if not RUNS_LOG.exists():
        return []
    runs = []
    with open(RUNS_LOG, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                runs.append(json.loads(line))
    return runs


def log_run(
    run_id: str,
    stage: str,
    model_family: str,
    config: dict,
    metrics: dict,
    runtime_s: float,
    checkpoint_path: str | Path | None = None,
    notes: str = "",
):
    """Append or replace a run entry in runs.jsonl and regenerate summary.md."""
    ensure_dirs()
    record = {
        "run_id": run_id,
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_head": _git_head(),
        "stage": stage,
        "model_family": model_family,
        "config": config,
        "metrics": metrics,
        "runtime_s": round(float(runtime_s), 2),
        "checkpoint": str(checkpoint_path) if checkpoint_path else None,
        "notes": notes,
    }
    existing = [r for r in load_runs() if not (r["run_id"] == run_id and r["stage"] == stage)]
    existing.append(record)
    with open(RUNS_LOG, "w", encoding="utf-8") as f:
        for r in existing:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    render_summary(existing)


def render_summary(runs: list[dict] | None = None):
    """Write experiments/summary.md grouped by stage and sorted by val_rmse."""
    ensure_dirs()
    if runs is None:
        runs = load_runs()
    by_stage: dict[str, list[dict]] = {}
    for r in runs:
        by_stage.setdefault(r["stage"], []).append(r)

    ordered_stages = [s for s in STAGE_ORDER if s in by_stage] + sorted(
        s for s in by_stage if s not in STAGE_ORDER
    )

    lines = [
        "# ETR Experiment Tracking Summary",
        "",
        f"Total logged runs: **{len(runs)}** (all evaluated strictly on the 4,823 grouped dev rows; lockbox untouched).",
        "",
    ]

    for stage in ordered_stages:
        lines.append(f"## {stage}")
        lines.append("")
        lines.append(
            "| Run ID | Family | Folds | Train RMSE | Val RMSE | Overfit Gap | Fold SD | Max Fold | Long71 | Top >=3.5k Bias | Best Iter | Time (s) | Notes |"
        )
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
        stage_runs = sorted(by_stage[stage], key=lambda x: x["metrics"].get("val_rmse", 9999.0))
        for r in stage_runs:
            m = r["metrics"]
            tr_r = f"{m['train_rmse']:.2f}" if "train_rmse" in m and m["train_rmse"] is not None else "—"
            gap = f"{m['overfit_gap']:+.2f}" if "overfit_gap" in m and m["overfit_gap"] is not None else "—"
            b_it = f"{m['best_iter_mean']:.0f}" if "best_iter_mean" in m and m["best_iter_mean"] is not None else "—"
            top_bias = m.get("buckets", {}).get("3500_plus", {}).get("bias")
            tb_str = f"{top_bias:+.1f}" if top_bias is not None else "—"
            notes = r.get("notes", "").replace("|", "/")
            lines.append(
                f"| `{r['run_id']}` | {r['model_family']} | {m.get('n_folds_total', '?')} | "
                f"{tr_r} | **{m['val_rmse']:.2f}** | {gap} | {m['fold_sd']:.2f} | "
                f"{m['max_fold']:.2f} | {m['long71_rmse']:.2f} | {tb_str} | {b_it} | {r['runtime_s']:.1f} | {notes} |"
            )
        lines.append("")

    SUMMARY_MD.write_text("\n".join(lines), encoding="utf-8")
