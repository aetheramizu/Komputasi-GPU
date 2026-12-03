"""Automated tests for performance metric calculations and benchmark artifact integrity."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from src.benchmark import (
    RAW_DIR,
    SUMMARY_DIR,
    compute_batch_throughput,
    compute_comparison_metrics,
    compute_derived_single_image_throughput,
    compute_latency_stats,
)


def test_latency_stats_calculation() -> None:
    samples = [1.0, 2.0, 3.0, 4.0, 5.0]
    stats = compute_latency_stats(samples)
    assert stats["count"] == 5
    assert stats["median_ms"] == pytest.approx(3.0)
    assert stats["mean_ms"] == pytest.approx(3.0)
    assert stats["min_ms"] == pytest.approx(1.0)
    assert stats["max_ms"] == pytest.approx(5.0)
    assert stats["iqr_ms"] == pytest.approx(2.0)


def test_comparison_metrics_positive_speedup() -> None:
    pt_med = 2.0
    ort_med = 1.0
    pt_tps = compute_derived_single_image_throughput(pt_med)
    ort_tps = compute_derived_single_image_throughput(ort_med)
    assert pt_tps == pytest.approx(500.0)
    assert ort_tps == pytest.approx(1000.0)

    cmp_res = compute_comparison_metrics(pt_med, ort_med, pt_tps, ort_tps)
    assert cmp_res["speedup"] == pytest.approx(2.0)
    assert cmp_res["latency_reduction_pct"] == pytest.approx(50.0)
    assert cmp_res["throughput_improvement_pct"] == pytest.approx(100.0)


def test_comparison_metrics_negative_improvement_when_slower() -> None:
    pt_med = 1.0
    ort_med = 2.0
    pt_tps = compute_derived_single_image_throughput(pt_med)
    ort_tps = compute_derived_single_image_throughput(ort_med)
    cmp_res = compute_comparison_metrics(pt_med, ort_med, pt_tps, ort_tps)
    assert cmp_res["speedup"] == pytest.approx(0.5)
    assert cmp_res["latency_reduction_pct"] == pytest.approx(-100.0)
    assert cmp_res["throughput_improvement_pct"] == pytest.approx(-50.0)


def test_batch_throughput_calculation() -> None:
    tps = compute_batch_throughput(batch_size=32, total_batches=50, total_time_s=0.5)
    assert tps == pytest.approx(3200.0)


def test_saved_benchmark_files_valid_if_present() -> None:
    summary_json = SUMMARY_DIR / "benchmark_summary.json"
    summary_csv = SUMMARY_DIR / "benchmark_summary.csv"
    single_raw = RAW_DIR / "single_image_latencies.csv"
    single_rounds = RAW_DIR / "single_image_rounds.csv"

    if not summary_json.exists():
        pytest.skip("Benchmark has not been executed yet")

    data = json.loads(summary_json.read_text(encoding="utf-8"))
    assert data["correctness"]["passed"] is True
    assert data["single_image"]["pytorch_eager"]["median_ms"] > 0
    assert data["single_image"]["onnxruntime_cpu"]["median_ms"] > 0

    # Cross-check metric formulas against stored values
    si = data["single_image"]
    recomputed = compute_comparison_metrics(
        si["pytorch_eager"]["median_ms"],
        si["onnxruntime_cpu"]["median_ms"],
        si["pytorch_eager"]["derived_throughput_img_s"],
        si["onnxruntime_cpu"]["derived_throughput_img_s"],
    )
    assert si["comparison"]["speedup"] == pytest.approx(recomputed["speedup"], rel=1e-6)
    assert si["comparison"]["latency_reduction_pct"] == pytest.approx(
        recomputed["latency_reduction_pct"], rel=1e-6
    )

    for path in (summary_csv, single_raw, single_rounds):
        assert path.exists()
        with path.open("r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) > 0


def test_saved_gpu_benchmark_files_valid_if_present() -> None:
    gpu_json = SUMMARY_DIR / "gpu_benchmark_summary.json"
    gpu_csv = SUMMARY_DIR / "gpu_benchmark_summary.csv"
    gpu_rounds = RAW_DIR / "gpu_rounds.csv"

    if not gpu_json.exists():
        pytest.skip("GPU benchmark has not been imported yet")

    data = json.loads(gpu_json.read_text(encoding="utf-8"))
    assert "Tesla T4" in data["environment"]["gpu_name"]
    for model_name in ("SmallLineCNN", "MediumLineCNN"):
        assert data["correctness"][model_name]["passed"] is True
        assert data["correctness"][model_name]["agreement_ort_vs_pt_cuda_fp32"] == 300
        assert model_name in data["benchmarks"]

    for path in (gpu_csv, gpu_rounds):
        assert path.exists()
        with path.open("r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) > 0
