"""One-command preflight, environment setup, dataset fetch, evaluation & analysis runner.

Checks and prepares everything needed to reproduce AdRec-GenAI locally on CPU
(or GPU if available), without retraining models:
  1. Verifies repository structure, pre-built embeddings, and v1 checkpoints.
  2. Updates LLM-rec/config/base.yaml paths dynamically from the current repo root.
  3. Checks/creates .venv (preferring `uv` if installed) and installs dependencies
     from requirements.txt (safely skipping non-PyPI `pyyaml-safe-loader`).
  4. Checks kuairec/data/ CSVs and downloads KuaiRec 2.0 via tools/download_kuairec.py
     if big_matrix.csv is missing.
  5. Evaluates A2, B2, and B2-Gen v1 checkpoints via kuairec.test.main.
  6. Runs eval_baselines.py, analyze_transformer_results.py,
     rerank_popularity_debias.py, and generate_paper_figures_v2.py.
  7. Streams all output to terminal, logs.txt, and writes REPRODUCTION_REPORT.md.

Usage:
    python reproduce.py
    python reproduce.py --device cpu
    python reproduce.py --check-only
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "kuairec" / "data"
EMB_DIR = ROOT / "kuairec" / "embeddings"
BASE_CONFIG = ROOT / "LLM-rec" / "config" / "base.yaml"
REQUIREMENTS = ROOT / "requirements.txt"
DOWNLOAD_SCRIPT = ROOT / "tools" / "download_kuairec.py"
CKPT_V1_ROOT = ROOT / "LLM-rec" / "outputs" / "checkpoints_v1_uniform_negatives"
OUTPUTS_DIR = ROOT / "LLM-rec" / "outputs"
IMG_DIR = (
    ROOT
    / "Generative_AI_for_Short_Video_Feed_Recommendation_on_KuaiRec__A_Proxy_Study_for_In_Feed_Ad_Optimization"
    / "img"
)

REQUIRED_EMBEDDINGS = [
    "item_llm_embeddings.npy",
    "user_llm_embeddings.npy",
    "user_llm_embeddings_generative.npy",
]
REQUIRED_MLP_METRICS = [
    "a1_baseline_mlp.json",
    "b1_llm_mlp.json",
    "b1_gen_llm_mlp.json",
]
REQUIRED_SCRIPTS = [
    ROOT / "tools" / "download_kuairec.py",
    ROOT / "kuairec" / "train" / "dataset.py",
    ROOT / "kuairec" / "test" / "main.py",
    ROOT / "LLM-rec" / "src" / "eval_baselines.py",
    ROOT / "LLM-rec" / "src" / "analyze_transformer_results.py",
    ROOT / "LLM-rec" / "src" / "rerank_popularity_debias.py",
    ROOT / "LLM-rec" / "src" / "generate_paper_figures_v2.py",
]
REQUIRED_PACKAGES = [
    "torch",
    "pandas",
    "numpy",
    "yaml",
    "tqdm",
    "sklearn",
    "matplotlib",
    "sentence_transformers",
    "tensorboard",
]


@dataclass
class StepRecord:
    """Captured metadata and output summary for a single pipeline step."""

    name: str
    command: str
    status: str
    duration_sec: float
    output_tail: str = ""
    artifact: str = ""


class DualLogger:
    """Writes structured log lines simultaneously to stdout and logs.txt."""

    def __init__(self, log_path: Path) -> None:
        self.log_path = log_path
        self._fh = log_path.open("w", encoding="utf-8")

    def log(self, message: str = "") -> None:
        print(message, flush=True)
        self._fh.write(message + "\n")
        self._fh.flush()

    def write_raw(self, text: str) -> None:
        sys.stdout.write(text)
        sys.stdout.flush()
        self._fh.write(text)
        self._fh.flush()

    def banner(self, title: str) -> None:
        line = "=" * 72
        self.log(f"\n{line}\n[{_utc_now()}] {title}\n{line}")

    def close(self) -> None:
        self._fh.close()


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _venv_python(venv_dir: Path) -> Path:
    if os.name == "nt":
        return venv_dir / "Scripts" / "python.exe"
    return venv_dir / "bin" / "python"


def _format_cmd(cmd: Sequence[str]) -> str:
    if os.name == "nt":
        return subprocess.list2cmdline(list(cmd))
    return shlex.join(list(cmd))


def _run_step(
    logger: DualLogger,
    name: str,
    cmd: Sequence[str],
    *,
    env_extra: dict[str, str] | None = None,
    artifact: str = "",
) -> StepRecord:
    """Execute a command, tee output to terminal + logs.txt, and return a StepRecord."""
    cmd_str = _format_cmd(cmd)
    logger.banner(f"STEP: {name}")
    logger.log(f"$ {cmd_str}\n")

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    if env_extra:
        env.update(env_extra)

    t0 = time.time()
    captured_lines: list[str] = []
    proc = subprocess.Popen(
        list(cmd),
        cwd=str(ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        logger.write_raw(line)
        captured_lines.append(line.rstrip("\r\n"))

    returncode = proc.wait()
    elapsed = time.time() - t0
    status = "PASSED" if returncode == 0 else f"FAILED (exit {returncode})"
    logger.log(f"\n--> [{status}] {name} finished in {elapsed:.1f}s")

    tail = "\n".join(captured_lines[-25:])
    record = StepRecord(
        name=name,
        command=cmd_str,
        status=status,
        duration_sec=elapsed,
        output_tail=tail,
        artifact=artifact,
    )
    if returncode != 0:
        raise RuntimeError(f"Step '{name}' failed with exit code {returncode}")
    return record


def _check_repo_assets(logger: DualLogger) -> dict[str, Path]:
    """Verify static scripts, pre-built embeddings, and v1 checkpoints exist."""
    logger.banner("PREFLIGHT 1/4: Checking repository files, embeddings & checkpoints")
    missing: list[str] = []

    for path in REQUIRED_SCRIPTS + [BASE_CONFIG, REQUIREMENTS]:
        if not path.exists():
            missing.append(str(path.relative_to(ROOT)))

    for fname in REQUIRED_EMBEDDINGS:
        p = EMB_DIR / fname
        if p.exists() and p.stat().st_size > 0:
            logger.log(f"  [OK] embedding : {p.relative_to(ROOT)} ({p.stat().st_size / (1024**2):.1f} MB)")
        else:
            missing.append(str(p.relative_to(ROOT)))

    for fname in REQUIRED_MLP_METRICS:
        p = OUTPUTS_DIR / "metrics" / fname
        if p.exists():
            logger.log(f"  [OK] mlp metric: {p.relative_to(ROOT)}")
        else:
            logger.log(f"  [WARN] optional MLP metric missing: {p.relative_to(ROOT)}")

    ckpts: dict[str, Path] = {}
    for model_key in ("a2_id_transformer", "b2_llm_transformer", "b2_gen_llm_transformer"):
        model_dir = CKPT_V1_ROOT / model_key
        if not model_dir.exists():
            missing.append(str(model_dir.relative_to(ROOT)))
            continue
        candidates = sorted(
            (p for p in model_dir.iterdir() if p.is_dir() and "global_step" in p.name),
            key=lambda p: int(p.name.split("global_step")[1].split(".")[0]),
        )
        if not candidates or not (candidates[-1] / "model.pt").exists():
            missing.append(f"{model_dir.relative_to(ROOT)}/global_step*/model.pt")
            continue
        ckpt_file = candidates[-1] / "model.pt"
        ckpts[model_key] = ckpt_file
        logger.log(f"  [OK] checkpoint: {ckpt_file.relative_to(ROOT)}")

    if missing:
        for item in missing:
            logger.log(f"  [MISSING] {item}")
        raise FileNotFoundError("Missing required repository assets:\n  - " + "\n  - ".join(missing))

    return ckpts


def _sync_base_yaml(logger: DualLogger, device_mode: str) -> tuple[bool, str]:
    """Update LLM-rec/config/base.yaml paths dynamically from current ROOT."""
    logger.banner("PREFLIGHT 2/4: Syncing LLM-rec/config/base.yaml paths to current workspace")
    original = BASE_CONFIG.read_text(encoding="utf-8")
    big_path = (DATA_DIR / "big_matrix.csv").as_posix()
    small_path = (DATA_DIR / "small_matrix.csv").as_posix()

    updated = re.sub(
        r'(big_matrix_path:\s*)"[^"]*"',
        lambda m: f'{m.group(1)}"{big_path}"',
        original,
    )
    updated = re.sub(
        r'(small_matrix_path:\s*)"[^"]*"',
        lambda m: f'{m.group(1)}"{small_path}"',
        updated,
    )
    updated = re.sub(
        r'(matrix:\s*)"[^"]*"',
        lambda m: f'{m.group(1)}"big"',
        updated,
    )

    if device_mode in ("cpu", "cuda", "mps"):
        if re.search(r"^\s*#?\s*device:\s*\S+", updated, flags=re.MULTILINE):
            updated = re.sub(
                r"^\s*#?\s*device:\s*\S+.*$",
                f"  device: {device_mode}      # set dynamically by reproduce.py",
                updated,
                count=1,
                flags=re.MULTILINE,
            )

    changed = updated != original
    if changed:
        BASE_CONFIG.write_text(updated, encoding="utf-8")
        logger.log(f"  [UPDATED] {BASE_CONFIG.relative_to(ROOT)}")
    else:
        logger.log(f"  [OK] {BASE_CONFIG.relative_to(ROOT)} already points to {ROOT.as_posix()}")

    logger.log(f"    big_matrix_path   = {big_path}")
    logger.log(f"    small_matrix_path = {small_path}")
    return changed, big_path


def _ensure_venv_and_deps(
    logger: DualLogger, steps: list[StepRecord]
) -> tuple[Path, str]:
    """Ensure .venv exists and all required packages (minus pyyaml-safe-loader) are installed."""
    logger.banner("PREFLIGHT 3/4: Checking .venv and Python dependencies")
    venv_dir = ROOT / ".venv"
    venv_py = _venv_python(venv_dir)
    uv_bin = shutil.which("uv")
    logger.log(f"  Host Python : {sys.executable} ({platform.python_version()})")
    logger.log(f"  uv detected : {uv_bin or 'no (will fall back to venv + pip)'}")

    if not venv_py.exists():
        cmd = [uv_bin, "venv", str(venv_dir)] if uv_bin else [sys.executable, "-m", "venv", str(venv_dir)]
        steps.append(_run_step(logger, "Create .venv virtual environment", cmd, artifact=".venv/"))
    else:
        logger.log(f"  [OK] Existing venv found at {venv_py}")

    # Check if all required packages are importable inside .venv
    check_code = (
        "import importlib.util; "
        f"mods = {REQUIRED_PACKAGES!r}; "
        "missing = [m for m in mods if importlib.util.find_spec(m) is None]; "
        "print('MISSING:' + ','.join(missing)) if missing else print('ALL_OK')"
    )
    probe = subprocess.run(
        [str(venv_py), "-c", check_code],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    probe_out = (probe.stdout or "").strip()
    need_install = probe.returncode != 0 or not probe_out.startswith("ALL_OK")

    if need_install:
        logger.log(f"  Dependencies check: {probe_out or probe.stderr.strip()} — installing...")
        clean_lines = [
            ln
            for ln in REQUIREMENTS.read_text(encoding="utf-8").splitlines()
            if ln.strip() and "pyyaml-safe-loader" not in ln
        ]
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".txt", prefix="adrec_reqs_", delete=False, encoding="utf-8"
        ) as tf:
            tf.write("\n".join(clean_lines) + "\n")
            tmp_req_path = Path(tf.name)
        try:
            if uv_bin:
                cmd = [uv_bin, "pip", "install", "--python", str(venv_py), "-r", str(tmp_req_path)]
            else:
                steps.append(
                    _run_step(logger, "Upgrade pip in .venv", [str(venv_py), "-m", "pip", "install", "--upgrade", "pip"])
                )
                cmd = [str(venv_py), "-m", "pip", "install", "-r", str(tmp_req_path)]
            steps.append(
                _run_step(
                    logger,
                    "Install dependencies (skipping non-PyPI pyyaml-safe-loader)",
                    cmd,
                    artifact=".venv/",
                )
            )
        finally:
            tmp_req_path.unlink(missing_ok=True)
    else:
        logger.log("  [OK] All required packages already installed in .venv")

    info_proc = subprocess.run(
        [
            str(venv_py),
            "-c",
            "import sys, torch, pandas, sentence_transformers; "
            "print(f'{sys.version.split()[0]}|{torch.__version__}|{torch.cuda.is_available()}|{pandas.__version__}|{sentence_transformers.__version__}')",
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    env_summary = info_proc.stdout.strip()
    logger.log(f"  [OK] Runtime probe (py|torch|cuda|pandas|st): {env_summary}")
    return venv_py, env_summary


def _ensure_dataset(logger: DualLogger, venv_py: Path, steps: list[StepRecord]) -> dict[str, float]:
    """Ensure kuairec/data/big_matrix.csv is present; download if absent."""
    logger.banner("PREFLIGHT 4/4: Checking KuaiRec CSV dataset in kuairec/data/")
    big_csv = DATA_DIR / "big_matrix.csv"
    if not big_csv.exists() or big_csv.stat().st_size == 0:
        logger.log("  big_matrix.csv not found — invoking tools/download_kuairec.py ...")
        steps.append(
            _run_step(
                logger,
                "Download & extract KuaiRec 2.0 CSVs",
                [str(venv_py), str(DOWNLOAD_SCRIPT), "--with-captions"],
                artifact="kuairec/data/",
            )
        )
    else:
        logger.log(f"  [OK] Found existing {big_csv.relative_to(ROOT)} ({big_csv.stat().st_size / (1024**2):.1f} MB)")

    if not big_csv.exists() or big_csv.stat().st_size == 0:
        raise FileNotFoundError(
            f"Unable to locate or download {big_csv}. Please place KuaiRec CSVs in {DATA_DIR} manually."
        )

    csv_sizes = {
        p.name: round(p.stat().st_size / (1024**2), 2)
        for p in sorted(DATA_DIR.glob("*.csv"))
    }
    for name, mb in csv_sizes.items():
        logger.log(f"  [CSV] {name:<32s} {mb:>8.2f} MB")
    return csv_sizes


def _resolve_device(requested: str, env_summary: str) -> str:
    if requested != "auto":
        return requested
    cuda_flag = env_summary.split("|")[2].strip().lower() == "true"
    return "cuda" if cuda_flag else "cpu"


def _load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _write_markdown_report(
    report_path: Path,
    *,
    started_at: str,
    finished_at: str,
    device: str,
    env_summary: str,
    csv_sizes: dict[str, float],
    steps: list[StepRecord],
    eval_dir: Path,
    heuristics_out: Path,
    analysis_out: Path,
    debias_out: Path,
    log_path: Path,
) -> None:
    py_ver, torch_ver, cuda_avail, pandas_ver, st_ver = env_summary.split("|")
    lines: list[str] = [
        "# AdRec-GenAI Local Reproduction Report",
        "",
        f"- **Started:** {started_at}",
        f"- **Finished:** {finished_at}",
        f"- **OS / Host:** {platform.system()} {platform.release()} ({platform.machine()})",
        f"- **Repo Root:** `{ROOT.as_posix()}`",
        f"- **Environment (`.venv`):** Python `{py_ver}`, PyTorch `{torch_ver}` (CUDA available: `{cuda_avail}`), pandas `{pandas_ver}`, sentence-transformers `{st_ver}`",
        f"- **Execution Device:** `{device}`",
        f"- **Full Terminal Log:** [{log_path.name}]({log_path.name})",
        "",
        "## 1. Preflight & Dataset Verification (`kuairec/data/`)",
        "",
        "| CSV File | Size (MB) |",
        "|---|---:|",
    ]
    for name, mb in csv_sizes.items():
        lines.append(f"| `{name}` | {mb:.2f} |")

    lines.extend([
        "",
        "## 2. Executed Commands & Timings",
        "",
        "| # | Step | Status | Duration | Output / Artifact | Command |",
        "|---:|---|---|---:|---|---|",
    ])
    for idx, st in enumerate(steps, start=1):
        art = f"`{st.artifact}`" if st.artifact else "-"
        lines.append(
            f"| {idx} | {st.name} | {st.status} | {st.duration_sec:.1f}s | {art} | `{st.command}` |"
        )

    # Transformer & baseline comparison table
    if analysis_out.exists():
        analysis = _load_json(analysis_out)
        results = analysis.get("results", {})
        sig = analysis.get("significance_paired_bootstrap_hit_rate", {})
        proto = analysis.get("protocol", {})

        lines.extend([
            "",
            "## 3. Transformer Ranking & Baseline Results (`big_matrix`)",
            "",
            f"Protocol: `users_evaluated={proto.get('users_evaluated')}`, `num_items={proto.get('num_items')}`, "
            f"`maxlen={proto.get('maxlen')}`, `topk={proto.get('topk')}`, `head_percent={proto.get('head_percent')}`",
            "",
            "| Model / Baseline | Hit@10 | NDCG@10 | 95% CI (Hit@10) | Head Hit@10 | Tail Hit@10 |",
            "|---|---:|---:|---|---:|---:|",
        ])
        for label in (
            "popularity",
            "random",
            "A2_ID_Transformer",
            "B2_LLM_Transformer",
            "B2_Gen_LLM_Transformer",
        ):
            if label not in results:
                continue
            r = results[label]
            ci = r.get("hit_rate_ci95", [0.0, 0.0])
            lines.append(
                f"| `{label}` | {r['hit_rate@10']*100:.2f}% | {r['ndcg@10']*100:.2f}% | "
                f"[{ci[0]*100:.2f}%, {ci[1]*100:.2f}%] | "
                f"{r.get('head_hit_rate@10', 0.0)*100:.2f}% | {r.get('tail_hit_rate@10', 0.0)*100:.2f}% |"
            )

        if sig:
            lines.extend([
                "",
                "### Paired Bootstrap Significance Tests (Hit@10)",
                "",
                "| Comparison | Mean Diff | 95% CI (pp) | Approx. p-value | Significant (α=0.05) |",
                "|---|---:|---|---:|:---:|",
            ])
            for pair, s in sig.items():
                ci = s["ci95"]
                lines.append(
                    f"| `{pair}` | {s['mean_diff']*100:+.3f}pp | [{ci[0]*100:.3f}, {ci[1]*100:.3f}] | "
                    f"{s['p_value_approx']:.4f} | {'Yes' if s['significant_at_0.05'] else 'No'} |"
                )

    # MLP metrics (from committed JSONs)
    mlp_rows: list[tuple[str, dict]] = []
    for label, fname in (
        ("A1 Baseline MLP (ID only)", "a1_baseline_mlp.json"),
        ("B1 LLM-MLP (raw user profile)", "b1_llm_mlp.json"),
        ("B1-Gen LLM-MLP (Mistral-7B summary)", "b1_gen_llm_mlp.json"),
    ):
        p = OUTPUTS_DIR / "metrics" / fname
        if p.exists():
            mlp_rows.append((label, _load_json(p)))
    if mlp_rows:
        lines.extend([
            "",
            "## 4. MLP Regression Metrics (Pre-computed Reference)",
            "",
            "| Variant | Best Epoch | Best Val MSE | Best Val RMSE |",
            "|---|---:|---:|---:|",
        ])
        for label, data in mlp_rows:
            mse = float(data["best_val_loss"])
            lines.append(f"| {label} | {data['best_epoch']} | {mse:.6f} | {mse**0.5:.6f} |")

    # Popularity debiasing sweep
    if debias_out.exists():
        debias = _load_json(debias_out)
        lines.extend([
            "",
            "## 5. Popularity Debiasing Rerank Sweep",
            "",
            "| Model | λ = 0.00 Hit@10 (Head / Tail) | λ = 0.10 Hit@10 (Head / Tail) | λ = 1.00 Hit@10 (Head / Tail) |",
            "|---|---|---|---|",
        ])
        for label in ("A2_ID_Transformer", "B2_LLM_Transformer", "B2_Gen_LLM_Transformer"):
            if label not in debias:
                continue
            d = debias[label]
            cells = []
            for lam_key in ("0.0", "0.1", "1.0"):
                r = d.get(lam_key, {})
                cells.append(
                    f"{r.get('hit_rate@10', 0)*100:.2f}% ({r.get('head_hit_rate@10', 0)*100:.2f}% / {r.get('tail_hit_rate@10', 0)*100:.2f}%)"
                )
            lines.append(f"| `{label}` | {cells[0]} | {cells[1]} | {cells[2]} |")

    lines.extend([
        "",
        "## 6. Generated Output Locations",
        "",
        f"- **Transformer Evaluation Results:** `{eval_dir.relative_to(ROOT).as_posix()}/`",
        f"- **Heuristic Baselines JSON:** `{heuristics_out.relative_to(ROOT).as_posix()}`",
        f"- **Transformer Analysis JSON:** `{analysis_out.relative_to(ROOT).as_posix()}`",
        f"- **Popularity Debias Sweep JSON:** `{debias_out.relative_to(ROOT).as_posix()}`",
        f"- **Paper Figures:** `{IMG_DIR.relative_to(ROOT).as_posix()}/`",
        "",
        "## 7. Detailed Step Output Tails",
        "",
    ])
    for st in steps:
        lines.extend([
            f"### {st.name} ({st.status}, {st.duration_sec:.1f}s)",
            "",
            "```text",
            st.output_tail or "(no output)",
            "```",
            "",
        ])

    report_path.write_text("\n".join(lines), encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="End-to-end preflight, setup, evaluation, and analysis script for AdRec-GenAI."
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda", "mps"],
        default="auto",
        help="Execution device (default: auto -> cuda if available else cpu).",
    )
    parser.add_argument(
        "--eval-dir",
        type=Path,
        default=OUTPUTS_DIR / "eval_results_local",
        help="Output directory for transformer evaluation artifacts.",
    )
    parser.add_argument(
        "--log-file",
        type=Path,
        default=ROOT / "logs.txt",
        help="Path to plain-text execution log (default: logs.txt).",
    )
    parser.add_argument(
        "--report-file",
        type=Path,
        default=ROOT / "REPRODUCTION_REPORT.md",
        help="Path to final Markdown report (default: REPRODUCTION_REPORT.md).",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Run preflight, venv, path sync, and dataset checks without running evaluation/analysis.",
    )
    parser.add_argument(
        "--skip-figures",
        action="store_true",
        help="Skip regenerating paper PNG figures.",
    )
    args = parser.parse_args(argv)

    started_at = _utc_now()
    logger = DualLogger(args.log_file.resolve())
    steps: list[StepRecord] = []

    eval_dir = args.eval_dir.resolve()
    metrics_dir = OUTPUTS_DIR / "metrics"
    heuristics_out = metrics_dir / "heuristic_baselines_local.json"
    analysis_out = metrics_dir / "transformer_analysis_local.json"
    debias_out = metrics_dir / "popularity_debias_sweep_local.json"

    try:
        ckpts = _check_repo_assets(logger)
        venv_py, env_summary = _ensure_venv_and_deps(logger, steps)
        device = _resolve_device(args.device, env_summary)
        _sync_base_yaml(logger, device)
        csv_sizes = _ensure_dataset(logger, venv_py, steps)

        if args.check_only:
            logger.banner("PREFLIGHT COMPLETE (--check-only specified; skipping evaluation/analysis)")
            return 0

        py_env = {
            "PYTHONPATH": str(ROOT),
            "KUAIREC_MATRIX": "big",
        }

        # 1. Evaluate A2, B2, B2-Gen v1 checkpoints
        eval_specs = [
            (
                "Evaluate A2 (ID-Transformer, v1)",
                "a2_id_transformer",
                [],
            ),
            (
                "Evaluate B2 (LLM-Transformer raw user emb, v1)",
                "b2_llm_transformer",
                ["--use-llm-emb", "--use-user-llm"],
            ),
            (
                "Evaluate B2-Gen (LLM-Transformer generative user emb, v1)",
                "b2_gen_llm_transformer",
                [
                    "--use-llm-emb",
                    "--use-user-llm",
                    "--user-llm-path",
                    str(EMB_DIR / "user_llm_embeddings_generative.npy"),
                ],
            ),
        ]
        for label, model_key, extra_flags in eval_specs:
            res_dir = eval_dir / model_key
            cmd = [
                str(venv_py),
                "-m",
                "kuairec.test.main",
                "--dataset-root",
                str(DATA_DIR),
                "--device",
                device,
                "--checkpoint",
                str(ckpts[model_key]),
                "--result-dir",
                str(res_dir),
                *extra_flags,
            ]
            steps.append(
                _run_step(
                    logger,
                    label,
                    cmd,
                    env_extra=py_env,
                    artifact=res_dir.relative_to(ROOT).as_posix(),
                )
            )

        # 2. Heuristic baselines
        steps.append(
            _run_step(
                logger,
                "Run heuristic baselines (Popularity & Random)",
                [
                    str(venv_py),
                    str(ROOT / "LLM-rec" / "src" / "eval_baselines.py"),
                    "--maxlen",
                    "150",
                    "--out",
                    str(heuristics_out),
                ],
                env_extra=py_env,
                artifact=heuristics_out.relative_to(ROOT).as_posix(),
            )
        )

        # 3. Consolidated transformer analysis + paired bootstrap significance
        steps.append(
            _run_step(
                logger,
                "Run transformer head/tail & bootstrap significance analysis",
                [
                    str(venv_py),
                    str(ROOT / "LLM-rec" / "src" / "analyze_transformer_results.py"),
                    "--eval-dir",
                    str(eval_dir),
                    "--out",
                    str(analysis_out),
                ],
                env_extra=py_env,
                artifact=analysis_out.relative_to(ROOT).as_posix(),
            )
        )

        # 4. Popularity debiasing rerank sweep
        steps.append(
            _run_step(
                logger,
                "Run popularity debiasing rerank sweep",
                [
                    str(venv_py),
                    str(ROOT / "LLM-rec" / "src" / "rerank_popularity_debias.py"),
                    "--out",
                    str(debias_out),
                ],
                env_extra=py_env,
                artifact=debias_out.relative_to(ROOT).as_posix(),
            )
        )

        # 5. Regenerate paper figures
        if not args.skip_figures:
            steps.append(
                _run_step(
                    logger,
                    "Regenerate paper figures",
                    [str(venv_py), str(ROOT / "LLM-rec" / "src" / "generate_paper_figures_v2.py")],
                    env_extra=py_env,
                    artifact=IMG_DIR.relative_to(ROOT).as_posix(),
                )
            )

        finished_at = _utc_now()
        _write_markdown_report(
            args.report_file.resolve(),
            started_at=started_at,
            finished_at=finished_at,
            device=device,
            env_summary=env_summary,
            csv_sizes=csv_sizes,
            steps=steps,
            eval_dir=eval_dir,
            heuristics_out=heuristics_out,
            analysis_out=analysis_out,
            debias_out=debias_out,
            log_path=args.log_file.resolve(),
        )
        logger.banner("ALL STEPS COMPLETED SUCCESSFULLY")
        logger.log(f"  Plain-text log  : {args.log_file.resolve()}")
        logger.log(f"  Markdown report : {args.report_file.resolve()}")
        return 0

    except Exception as exc:
        logger.log(f"\n[FATAL] {exc}")
        return 1
    finally:
        logger.close()


if __name__ == "__main__":
    raise SystemExit(main())
