"""Controlled inference benchmark comparing PyTorch Eager (CPU) and ONNX Runtime (CPU).

Measures both:
1. Single-image steady-state latency (batch_size=1) and derived single-image throughput
   (defined as 1000 / median_latency_ms).
2. Sustained batch inference latency & throughput (batch_size=32), measured separately
   to avoid conflating single-image latency reciprocal with sustained batch throughput.
"""

from __future__ import annotations

import csv
import gc
import json
import os
import platform
import shutil
import statistics
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
import onnx
import onnxruntime as ort
import torch

from src.baseline import PyTorchBaseline
from src.dataset import DatasetConfig, generate_dataset
from src.evaluate import evaluate_correctness
from src.export_onnx import DEFAULT_ONNX_PATH
from src.optimized import ONNXRuntimeCandidate
from src.train import DEFAULT_WEIGHTS_PATH, PROJECT_ROOT

RAW_DIR = PROJECT_ROOT / "results" / "raw"
SUMMARY_DIR = PROJECT_ROOT / "results" / "summary"


def compute_latency_stats(latencies_ms: List[float]) -> Dict[str, float]:
    """Compute descriptive statistics for a list of latency observations in milliseconds."""
    if not latencies_ms:
        raise ValueError("latencies_ms must be non-empty")
    arr = np.asarray(latencies_ms, dtype=np.float64)
    q25, q50, q75 = np.percentile(arr, [25, 50, 75])
    return {
        "count": int(arr.size),
        "median_ms": float(q50),
        "mean_ms": float(np.mean(arr)),
        "std_ms": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "iqr_ms": float(q75 - q25),
        "q25_ms": float(q25),
        "q75_ms": float(q75),
        "min_ms": float(np.min(arr)),
        "max_ms": float(np.max(arr)),
    }


def compute_derived_single_image_throughput(median_latency_ms: float) -> float:
    """Derived throughput (images/s) as reciprocal of median single-image latency."""
    if median_latency_ms <= 0:
        raise ValueError("median_latency_ms must be positive")
    return 1000.0 / median_latency_ms


def compute_batch_throughput(batch_size: int, total_batches: int, total_time_s: float) -> float:
    """Sustained batch throughput (images/s) from total processed images / total timed seconds."""
    if batch_size <= 0 or total_batches <= 0 or total_time_s <= 0:
        raise ValueError("batch_size, total_batches, and total_time_s must be positive")
    return (batch_size * total_batches) / total_time_s


def compute_comparison_metrics(
    baseline_median_ms: float,
    candidate_median_ms: float,
    baseline_throughput: float,
    candidate_throughput: float,
) -> Dict[str, float]:
    """Compute speedup, latency reduction (%), and throughput improvement (%)."""
    if baseline_median_ms <= 0 or candidate_median_ms <= 0:
        raise ValueError("Median latencies must be positive")
    if baseline_throughput <= 0 or candidate_throughput <= 0:
        raise ValueError("Throughputs must be positive")

    speedup = baseline_median_ms / candidate_median_ms
    latency_reduction_pct = ((baseline_median_ms - candidate_median_ms) / baseline_median_ms) * 100.0
    throughput_improvement_pct = (
        (candidate_throughput - baseline_throughput) / baseline_throughput
    ) * 100.0
    return {
        "speedup": float(speedup),
        "latency_reduction_pct": float(latency_reduction_pct),
        "throughput_improvement_pct": float(throughput_improvement_pct),
    }


def _safe_cmd(cmd: List[str]) -> str | None:
    if shutil.which(cmd[0]) is None:
        return None
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=5, check=False)
        out = proc.stdout.strip() or proc.stderr.strip()
        return out if out else None
    except Exception:
        return None


def collect_environment_metadata(num_threads: int, active_ort_providers: List[str]) -> Dict[str, Any]:
    cpu_model = platform.processor() or "unknown"
    lscpu_out = _safe_cmd(["lscpu"])
    if lscpu_out:
        for line in lscpu_out.splitlines():
            if line.lower().startswith("model name:"):
                cpu_model = line.split(":", 1)[1].strip()
                break

    os_pretty = platform.platform()
    os_release = Path("/etc/os-release")
    if os_release.exists():
        for line in os_release.read_text(encoding="utf-8").splitlines():
            if line.startswith("PRETTY_NAME="):
                os_pretty = line.split("=", 1)[1].strip().strip('"')
                break

    mem_total_gb = None
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                kb = int(line.split()[1])
                mem_total_gb = round(kb / (1024 * 1024), 2)
                break

    disk_usage = shutil.disk_usage(PROJECT_ROOT)

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "os": os_pretty,
        "kernel": platform.release(),
        "architecture": platform.machine(),
        "cpu_model": cpu_model,
        "logical_cpu_count": os.cpu_count(),
        "ram_total_gib": mem_total_gb,
        "disk_total_gib": round(disk_usage.total / (1024**3), 2),
        "disk_free_gib": round(disk_usage.free / (1024**3), 2),
        "nvidia_smi_available": shutil.which("nvidia-smi") is not None,
        "nvcc_available": shutil.which("nvcc") is not None,
        "python_version": platform.python_version(),
        "pytorch_version": torch.__version__,
        "pytorch_cuda_available": bool(torch.cuda.is_available()),
        "onnx_version": onnx.__version__,
        "onnxruntime_version": ort.__version__,
        "onnxruntime_available_providers": list(ort.get_available_providers()),
        "onnxruntime_active_providers": list(active_ort_providers),
        "execution_mode_label": "CPU-based inference runtime optimization (no compatible GPU available)",
        "configured_threads": {
            "pytorch_num_threads": num_threads,
            "onnxruntime_intra_op_num_threads": num_threads,
            "onnxruntime_inter_op_num_threads": 1,
        },
    }


def _time_round(
    fn: Callable[[Any], Any],
    inputs: List[Any],
    warmup_iters: int,
    timed_iters: int,
) -> Tuple[List[float], float]:
    n_inputs = len(inputs)
    for i in range(warmup_iters):
        _ = fn(inputs[i % n_inputs])

    gc.collect()
    latencies_ms: List[float] = []
    round_start = time.perf_counter()
    for i in range(timed_iters):
        sample = inputs[i % n_inputs]
        t0 = time.perf_counter()
        _ = fn(sample)
        t1 = time.perf_counter()
        latencies_ms.append((t1 - t0) * 1000.0)
    round_end = time.perf_counter()
    return latencies_ms, (round_end - round_start)


def run_benchmark(
    weights_path: Path = DEFAULT_WEIGHTS_PATH,
    onnx_path: Path = DEFAULT_ONNX_PATH,
    num_threads: int = 4,
    warmup_iters: int = 20,
    single_timed_iters: int = 100,
    batch_size: int = 32,
    batch_timed_iters: int = 50,
    rounds: int = 5,
) -> Dict[str, Any]:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)

    # Step 1 & 2: Verify models load and pass correctness BEFORE measuring performance.
    correctness = evaluate_correctness(
        weights_path=weights_path,
        onnx_path=onnx_path,
        num_threads=num_threads,
    )
    if not correctness["passed"]:
        raise RuntimeError(
            "Correctness validation failed before benchmarking; refusing to record performance results."
        )

    cfg = DatasetConfig()
    _, _, x_test, _ = generate_dataset(cfg)

    # Inspect active providers once before isolated timing rounds, then release session
    probe_candidate = ONNXRuntimeCandidate(
        onnx_path=onnx_path,
        intra_op_num_threads=num_threads,
        inter_op_num_threads=1,
    )
    active_ort_providers = list(probe_candidate.active_providers)
    del probe_candidate
    gc.collect()

    env_meta = collect_environment_metadata(
        num_threads=num_threads,
        active_ort_providers=active_ort_providers,
    )

    # Pre-build deterministic single-image inputs (exact same samples for both runtimes)
    single_np_inputs = [
        np.ascontiguousarray(x_test[i : i + 1], dtype=np.float32)
        for i in range(min(len(x_test), single_timed_iters))
    ]
    single_pt_inputs = [torch.from_numpy(arr) for arr in single_np_inputs]

    # Pre-build deterministic batch inputs (batch_size=32) from held-out test set
    n_full_batches = len(x_test) // batch_size
    batch_np_inputs = [
        np.ascontiguousarray(x_test[i * batch_size : (i + 1) * batch_size], dtype=np.float32)
        for i in range(n_full_batches)
    ]
    batch_pt_inputs = [torch.from_numpy(arr) for arr in batch_np_inputs]

    # --- Regime 1: Single-image latency benchmark ---
    # Each runtime is instantiated and released outside the timed window per round
    # to prevent OpenMP vs ONNX Runtime thread-pool spin contention on a 4-vCPU VM.
    single_raw_rows: List[Dict[str, Any]] = []
    single_round_rows: List[Dict[str, Any]] = []
    single_all: Dict[str, List[float]] = {"pytorch_eager": [], "onnxruntime_cpu": []}

    for r in range(1, rounds + 1):
        # Alternate execution order across rounds to reduce systematic thermal/OS drift bias
        order = (
            ("pytorch_eager", "onnxruntime_cpu")
            if r % 2 == 1
            else ("onnxruntime_cpu", "pytorch_eager")
        )
        for impl in order:
            if impl == "pytorch_eager":
                runner_pt = PyTorchBaseline(weights_path=weights_path, num_threads=num_threads)
                lats, elapsed_s = _time_round(
                    runner_pt.infer_tensor,
                    single_pt_inputs,
                    warmup_iters=warmup_iters,
                    timed_iters=single_timed_iters,
                )
                del runner_pt
                gc.collect()
            else:
                runner_ort = ONNXRuntimeCandidate(
                    onnx_path=onnx_path,
                    intra_op_num_threads=num_threads,
                    inter_op_num_threads=1,
                )
                lats, elapsed_s = _time_round(
                    runner_ort.infer_array,
                    single_np_inputs,
                    warmup_iters=warmup_iters,
                    timed_iters=single_timed_iters,
                )
                del runner_ort
                gc.collect()

            single_all[impl].extend(lats)
            stats = compute_latency_stats(lats)
            derived_tps = compute_derived_single_image_throughput(stats["median_ms"])

            for idx, val in enumerate(lats, start=1):
                single_raw_rows.append(
                    {
                        "round": r,
                        "implementation": impl,
                        "iteration": idx,
                        "latency_ms": round(val, 6),
                    }
                )
            single_round_rows.append(
                {
                    "round": r,
                    "implementation": impl,
                    "batch_size": 1,
                    "iterations": single_timed_iters,
                    "median_ms": round(stats["median_ms"], 6),
                    "mean_ms": round(stats["mean_ms"], 6),
                    "std_ms": round(stats["std_ms"], 6),
                    "iqr_ms": round(stats["iqr_ms"], 6),
                    "min_ms": round(stats["min_ms"], 6),
                    "max_ms": round(stats["max_ms"], 6),
                    "derived_throughput_img_s": round(derived_tps, 4),
                    "total_round_time_s": round(elapsed_s, 6),
                }
            )

    # --- Regime 2: Sustained batch inference throughput benchmark ---
    batch_raw_rows: List[Dict[str, Any]] = []
    batch_round_rows: List[Dict[str, Any]] = []
    batch_all: Dict[str, List[float]] = {"pytorch_eager": [], "onnxruntime_cpu": []}
    batch_total_time: Dict[str, float] = {"pytorch_eager": 0.0, "onnxruntime_cpu": 0.0}

    for r in range(1, rounds + 1):
        order = (
            ("pytorch_eager", "onnxruntime_cpu")
            if r % 2 == 1
            else ("onnxruntime_cpu", "pytorch_eager")
        )
        for impl in order:
            if impl == "pytorch_eager":
                runner_pt = PyTorchBaseline(weights_path=weights_path, num_threads=num_threads)
                lats, elapsed_s = _time_round(
                    runner_pt.infer_tensor,
                    batch_pt_inputs,
                    warmup_iters=warmup_iters,
                    timed_iters=batch_timed_iters,
                )
                del runner_pt
                gc.collect()
            else:
                runner_ort = ONNXRuntimeCandidate(
                    onnx_path=onnx_path,
                    intra_op_num_threads=num_threads,
                    inter_op_num_threads=1,
                )
                lats, elapsed_s = _time_round(
                    runner_ort.infer_array,
                    batch_np_inputs,
                    warmup_iters=warmup_iters,
                    timed_iters=batch_timed_iters,
                )
                del runner_ort
                gc.collect()

            batch_all[impl].extend(lats)
            batch_total_time[impl] += elapsed_s
            stats = compute_latency_stats(lats)
            sustained_tps = compute_batch_throughput(batch_size, batch_timed_iters, elapsed_s)

            for idx, val in enumerate(lats, start=1):
                batch_raw_rows.append(
                    {
                        "round": r,
                        "implementation": impl,
                        "iteration": idx,
                        "batch_size": batch_size,
                        "batch_latency_ms": round(val, 6),
                    }
                )
            batch_round_rows.append(
                {
                    "round": r,
                    "implementation": impl,
                    "batch_size": batch_size,
                    "iterations": batch_timed_iters,
                    "median_batch_ms": round(stats["median_ms"], 6),
                    "mean_batch_ms": round(stats["mean_ms"], 6),
                    "std_batch_ms": round(stats["std_ms"], 6),
                    "iqr_batch_ms": round(stats["iqr_ms"], 6),
                    "min_batch_ms": round(stats["min_ms"], 6),
                    "max_batch_ms": round(stats["max_ms"], 6),
                    "sustained_throughput_img_s": round(sustained_tps, 4),
                    "total_round_time_s": round(elapsed_s, 6),
                }
            )

    # Save raw CSV files
    _write_csv(
        RAW_DIR / "single_image_latencies.csv",
        single_raw_rows,
        ["round", "implementation", "iteration", "latency_ms"],
    )
    _write_csv(
        RAW_DIR / "single_image_rounds.csv",
        single_round_rows,
        [
            "round",
            "implementation",
            "batch_size",
            "iterations",
            "median_ms",
            "mean_ms",
            "std_ms",
            "iqr_ms",
            "min_ms",
            "max_ms",
            "derived_throughput_img_s",
            "total_round_time_s",
        ],
    )
    _write_csv(
        RAW_DIR / "batch_latencies.csv",
        batch_raw_rows,
        ["round", "implementation", "iteration", "batch_size", "batch_latency_ms"],
    )
    _write_csv(
        RAW_DIR / "batch_rounds.csv",
        batch_round_rows,
        [
            "round",
            "implementation",
            "batch_size",
            "iterations",
            "median_batch_ms",
            "mean_batch_ms",
            "std_batch_ms",
            "iqr_batch_ms",
            "min_batch_ms",
            "max_batch_ms",
            "sustained_throughput_img_s",
            "total_round_time_s",
        ],
    )

    # Aggregate statistics across all timed observations
    pt_single_stats = compute_latency_stats(single_all["pytorch_eager"])
    ort_single_stats = compute_latency_stats(single_all["onnxruntime_cpu"])
    pt_single_tps = compute_derived_single_image_throughput(pt_single_stats["median_ms"])
    ort_single_tps = compute_derived_single_image_throughput(ort_single_stats["median_ms"])
    single_cmp = compute_comparison_metrics(
        baseline_median_ms=pt_single_stats["median_ms"],
        candidate_median_ms=ort_single_stats["median_ms"],
        baseline_throughput=pt_single_tps,
        candidate_throughput=ort_single_tps,
    )

    # Round-level consistency metrics for single-image latency
    pt_round_medians = [
        row["median_ms"] for row in single_round_rows if row["implementation"] == "pytorch_eager"
    ]
    ort_round_medians = [
        row["median_ms"] for row in single_round_rows if row["implementation"] == "onnxruntime_cpu"
    ]

    pt_batch_stats = compute_latency_stats(batch_all["pytorch_eager"])
    ort_batch_stats = compute_latency_stats(batch_all["onnxruntime_cpu"])
    pt_batch_tps = compute_batch_throughput(
        batch_size, batch_timed_iters * rounds, batch_total_time["pytorch_eager"]
    )
    ort_batch_tps = compute_batch_throughput(
        batch_size, batch_timed_iters * rounds, batch_total_time["onnxruntime_cpu"]
    )
    batch_cmp = compute_comparison_metrics(
        baseline_median_ms=pt_batch_stats["median_ms"],
        candidate_median_ms=ort_batch_stats["median_ms"],
        baseline_throughput=pt_batch_tps,
        candidate_throughput=ort_batch_tps,
    )

    summary = {
        "environment": env_meta,
        "protocol": {
            "timing_mechanism": "time.perf_counter()",
            "timing_boundary": (
                "Steady-state forward pass only: torch.inference_mode() model(x_tensor) "
                "for PyTorch Eager; session.run([output_name], {input_name: x_np}) for ONNX Runtime. "
                "Excludes model loading, ONNX export, dataset generation, and disk I/O."
            ),
            "warmup_iterations_per_round": warmup_iters,
            "single_image_timed_iterations_per_round": single_timed_iters,
            "batch_size": batch_size,
            "batch_timed_iterations_per_round": batch_timed_iters,
            "rounds": rounds,
            "order_alternation": True,
        },
        "correctness": correctness,
        "single_image": {
            "batch_size": 1,
            "throughput_definition": "Derived reciprocal of median single-image latency (1000 / median_ms)",
            "pytorch_eager": {
                **pt_single_stats,
                "derived_throughput_img_s": float(pt_single_tps),
                "round_median_std_ms": float(statistics.stdev(pt_round_medians))
                if len(pt_round_medians) > 1
                else 0.0,
                "round_medians_ms": pt_round_medians,
            },
            "onnxruntime_cpu": {
                **ort_single_stats,
                "derived_throughput_img_s": float(ort_single_tps),
                "round_median_std_ms": float(statistics.stdev(ort_round_medians))
                if len(ort_round_medians) > 1
                else 0.0,
                "round_medians_ms": ort_round_medians,
            },
            "comparison": single_cmp,
        },
        "batch_inference": {
            "batch_size": batch_size,
            "throughput_definition": "Sustained batch throughput = (batch_size * total_batches) / total_timed_seconds",
            "pytorch_eager": {
                **pt_batch_stats,
                "sustained_throughput_img_s": float(pt_batch_tps),
                "total_timed_seconds": float(batch_total_time["pytorch_eager"]),
            },
            "onnxruntime_cpu": {
                **ort_batch_stats,
                "sustained_throughput_img_s": float(ort_batch_tps),
                "total_timed_seconds": float(batch_total_time["onnxruntime_cpu"]),
            },
            "comparison": batch_cmp,
        },
    }

    (SUMMARY_DIR / "benchmark_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    summary_csv_rows = [
        {
            "regime": "single_image",
            "batch_size": 1,
            "implementation": "pytorch_eager",
            "median_ms": round(pt_single_stats["median_ms"], 6),
            "mean_ms": round(pt_single_stats["mean_ms"], 6),
            "std_ms": round(pt_single_stats["std_ms"], 6),
            "iqr_ms": round(pt_single_stats["iqr_ms"], 6),
            "min_ms": round(pt_single_stats["min_ms"], 6),
            "max_ms": round(pt_single_stats["max_ms"], 6),
            "throughput_img_s": round(pt_single_tps, 4),
            "throughput_type": "derived_single_image_reciprocal",
            "speedup_vs_baseline": 1.0,
            "latency_reduction_pct": 0.0,
            "throughput_improvement_pct": 0.0,
        },
        {
            "regime": "single_image",
            "batch_size": 1,
            "implementation": "onnxruntime_cpu",
            "median_ms": round(ort_single_stats["median_ms"], 6),
            "mean_ms": round(ort_single_stats["mean_ms"], 6),
            "std_ms": round(ort_single_stats["std_ms"], 6),
            "iqr_ms": round(ort_single_stats["iqr_ms"], 6),
            "min_ms": round(ort_single_stats["min_ms"], 6),
            "max_ms": round(ort_single_stats["max_ms"], 6),
            "throughput_img_s": round(ort_single_tps, 4),
            "throughput_type": "derived_single_image_reciprocal",
            "speedup_vs_baseline": round(single_cmp["speedup"], 4),
            "latency_reduction_pct": round(single_cmp["latency_reduction_pct"], 4),
            "throughput_improvement_pct": round(single_cmp["throughput_improvement_pct"], 4),
        },
        {
            "regime": "batch_inference",
            "batch_size": batch_size,
            "implementation": "pytorch_eager",
            "median_ms": round(pt_batch_stats["median_ms"], 6),
            "mean_ms": round(pt_batch_stats["mean_ms"], 6),
            "std_ms": round(pt_batch_stats["std_ms"], 6),
            "iqr_ms": round(pt_batch_stats["iqr_ms"], 6),
            "min_ms": round(pt_batch_stats["min_ms"], 6),
            "max_ms": round(pt_batch_stats["max_ms"], 6),
            "throughput_img_s": round(pt_batch_tps, 4),
            "throughput_type": "sustained_batch_throughput",
            "speedup_vs_baseline": 1.0,
            "latency_reduction_pct": 0.0,
            "throughput_improvement_pct": 0.0,
        },
        {
            "regime": "batch_inference",
            "batch_size": batch_size,
            "implementation": "onnxruntime_cpu",
            "median_ms": round(ort_batch_stats["median_ms"], 6),
            "mean_ms": round(ort_batch_stats["mean_ms"], 6),
            "std_ms": round(ort_batch_stats["std_ms"], 6),
            "iqr_ms": round(ort_batch_stats["iqr_ms"], 6),
            "min_ms": round(ort_batch_stats["min_ms"], 6),
            "max_ms": round(ort_batch_stats["max_ms"], 6),
            "throughput_img_s": round(ort_batch_tps, 4),
            "throughput_type": "sustained_batch_throughput",
            "speedup_vs_baseline": round(batch_cmp["speedup"], 4),
            "latency_reduction_pct": round(batch_cmp["latency_reduction_pct"], 4),
            "throughput_improvement_pct": round(batch_cmp["throughput_improvement_pct"], 4),
        },
    ]

    _write_csv(
        SUMMARY_DIR / "benchmark_summary.csv",
        summary_csv_rows,
        list(summary_csv_rows[0].keys()),
    )

    return summary


def _write_csv(path: Path, rows: List[Dict[str, Any]], fieldnames: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    res = run_benchmark()
    si = res["single_image"]
    bi = res["batch_inference"]
    print("=== SINGLE-IMAGE BENCHMARK (batch=1) ===")
    print(
        f"PyTorch Eager    : median={si['pytorch_eager']['median_ms']:.4f} ms, "
        f"IQR={si['pytorch_eager']['iqr_ms']:.4f} ms, "
        f"derived_tps={si['pytorch_eager']['derived_throughput_img_s']:.2f} img/s"
    )
    print(
        f"ONNX Runtime CPU : median={si['onnxruntime_cpu']['median_ms']:.4f} ms, "
        f"IQR={si['onnxruntime_cpu']['iqr_ms']:.4f} ms, "
        f"derived_tps={si['onnxruntime_cpu']['derived_throughput_img_s']:.2f} img/s"
    )
    print(
        f"Comparison       : speedup={si['comparison']['speedup']:.3f}x, "
        f"latency_reduction={si['comparison']['latency_reduction_pct']:.2f}%, "
        f"throughput_improvement={si['comparison']['throughput_improvement_pct']:.2f}%"
    )
    print("\n=== BATCH INFERENCE BENCHMARK (batch=32) ===")
    print(
        f"PyTorch Eager    : median_batch={bi['pytorch_eager']['median_ms']:.4f} ms, "
        f"sustained_tps={bi['pytorch_eager']['sustained_throughput_img_s']:.2f} img/s"
    )
    print(
        f"ONNX Runtime CPU : median_batch={bi['onnxruntime_cpu']['median_ms']:.4f} ms, "
        f"sustained_tps={bi['onnxruntime_cpu']['sustained_throughput_img_s']:.2f} img/s"
    )
    print(
        f"Comparison       : speedup={bi['comparison']['speedup']:.3f}x, "
        f"latency_reduction={bi['comparison']['latency_reduction_pct']:.2f}%, "
        f"throughput_improvement={bi['comparison']['throughput_improvement_pct']:.2f}%"
    )
