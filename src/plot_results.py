"""Generate academic-grade Matplotlib charts strictly from saved CPU and GPU benchmark outputs."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.train import PROJECT_ROOT

SUMMARY_JSON = PROJECT_ROOT / "results" / "summary" / "benchmark_summary.json"
GPU_SUMMARY_JSON = PROJECT_ROOT / "results" / "summary" / "gpu_benchmark_summary.json"
SINGLE_ROUNDS_CSV = PROJECT_ROOT / "results" / "raw" / "single_image_rounds.csv"
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"


def _configure_academic_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 10,
            "axes.edgecolor": "black",
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "grid.color": "#cccccc",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.dpi": 300,
        }
    )


def generate_cpu_charts(
    summary_path: Path = SUMMARY_JSON,
    single_rounds_path: Path = SINGLE_ROUNDS_CSV,
    figures_dir: Path = FIGURES_DIR,
) -> Dict[str, str]:
    if not summary_path.exists():
        raise FileNotFoundError(f"Benchmark summary not found: {summary_path}")
    if not single_rounds_path.exists():
        raise FileNotFoundError(f"Round-level CSV not found: {single_rounds_path}")

    data = json.loads(summary_path.read_text(encoding="utf-8"))
    if not data.get("correctness", {}).get("passed", False):
        raise RuntimeError("Cannot generate CPU charts when correctness validation did not pass.")

    figures_dir.mkdir(parents=True, exist_ok=True)
    _configure_academic_style()

    si = data["single_image"]
    bi = data["batch_inference"]

    # 1. Median Single-Image Latency Comparison (CPU VM ARM64)
    labels = ["PyTorch Eager\n(CPU ARM64)", "ONNX Runtime\n(CPUExecutionProvider)"]
    medians = [si["pytorch_eager"]["median_ms"], si["onnxruntime_cpu"]["median_ms"]]
    err_low = [
        medians[0] - si["pytorch_eager"]["q25_ms"],
        medians[1] - si["onnxruntime_cpu"]["q25_ms"],
    ]
    err_high = [
        si["pytorch_eager"]["q75_ms"] - medians[0],
        si["onnxruntime_cpu"]["q75_ms"] - medians[1],
    ]

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    bars = ax.bar(
        labels,
        medians,
        width=0.45,
        color=["#4a4a4a", "#a6a6a6"],
        edgecolor="black",
        linewidth=1.0,
        yerr=[err_low, err_high],
        capsize=6,
        error_kw={"ecolor": "black", "elinewidth": 1.1},
        zorder=3,
    )
    ax.set_ylabel("Latensi Median per Citra (ms)")
    ax.set_title(
        "VM CPU ARM64: Latensi Median Inferensi Citra Tunggal (Batch = 1)\n"
        "(Error bar menunjukkan Rentang Interkuartil Q25–Q75)"
    )
    ax.set_ylim(0, max(si["pytorch_eager"]["q75_ms"], si["onnxruntime_cpu"]["q75_ms"]) * 1.28)
    ax.set_axisbelow(True)
    for bar, med, hi in zip(bars, medians, err_high):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            med + hi + ax.get_ylim()[1] * 0.03,
            f"{med:.3f} ms",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
            color="black",
        )
    fig.tight_layout()
    latency_path = figures_dir / "latency_comparison.png"
    fig.savefig(latency_path, bbox_inches="tight")
    plt.close(fig)

    # 2. Throughput Comparison (CPU VM ARM64)
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 4.2))
    short_labels = ["PyTorch Eager", "ONNX Runtime"]

    single_tps = [
        si["pytorch_eager"]["derived_throughput_img_s"],
        si["onnxruntime_cpu"]["derived_throughput_img_s"],
    ]
    batch_tps = [
        bi["pytorch_eager"]["sustained_throughput_img_s"],
        bi["onnxruntime_cpu"]["sustained_throughput_img_s"],
    ]

    b1 = axes[0].bar(
        short_labels,
        single_tps,
        width=0.48,
        color=["#4a4a4a", "#a6a6a6"],
        edgecolor="black",
        linewidth=1.0,
        zorder=3,
    )
    axes[0].set_ylabel("Throughput (citra/detik)")
    axes[0].set_title("Throughput Turunan Citra Tunggal\n(Batch = 1, 1000 / median ms)")
    axes[0].set_ylim(0, max(single_tps) * 1.22)
    axes[0].set_axisbelow(True)
    for bar, val in zip(b1, single_tps):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2.0,
            val + axes[0].get_ylim()[1] * 0.025,
            f"{val:,.1f}",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )

    b2 = axes[1].bar(
        short_labels,
        batch_tps,
        width=0.48,
        color=["#4a4a4a", "#a6a6a6"],
        edgecolor="black",
        linewidth=1.0,
        zorder=3,
    )
    axes[1].set_ylabel("Throughput (citra/detik)")
    axes[1].set_title(f"Throughput Batch Berkelanjutan\n(Batch = {bi['batch_size']}, terukur langsung)")
    axes[1].set_ylim(0, max(batch_tps) * 1.22)
    axes[1].set_axisbelow(True)
    for bar, val in zip(b2, batch_tps):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2.0,
            val + axes[1].get_ylim()[1] * 0.025,
            f"{val:,.1f}",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )

    fig.suptitle("VM CPU ARM64: Perbandingan Throughput Inferensi PyTorch Eager vs ONNX Runtime", y=1.02)
    fig.tight_layout()
    throughput_path = figures_dir / "throughput_comparison.png"
    fig.savefig(throughput_path, bbox_inches="tight")
    plt.close(fig)

    # 3. Round-to-round variability (CPU VM ARM64)
    pt_rounds: Dict[int, float] = {}
    ort_rounds: Dict[int, float] = {}
    with single_rounds_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            r_num = int(row["round"])
            med = float(row["median_ms"])
            if row["implementation"] == "pytorch_eager":
                pt_rounds[r_num] = med
            elif row["implementation"] == "onnxruntime_cpu":
                ort_rounds[r_num] = med

    rounds_sorted = sorted(pt_rounds.keys())
    pt_vals = [pt_rounds[r] for r in rounds_sorted]
    ort_vals = [ort_rounds[r] for r in rounds_sorted]

    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    ax.plot(
        rounds_sorted,
        pt_vals,
        marker="o",
        linestyle="-",
        linewidth=1.8,
        color="#222222",
        label="PyTorch Eager (CPU ARM64)",
    )
    ax.plot(
        rounds_sorted,
        ort_vals,
        marker="s",
        linestyle="--",
        linewidth=1.8,
        color="#777777",
        label="ONNX Runtime (CPUExecutionProvider)",
    )
    ax.set_xticks(rounds_sorted)
    ax.set_xlabel("Ronde Pengujian Independen")
    ax.set_ylabel("Latensi Median per Citra (ms)")
    ax.set_title("VM CPU ARM64: Konsistensi Latensi Median Citra Tunggal Antar Ronde")
    ax.set_ylim(0, max(pt_vals + ort_vals) * 1.25)
    ax.legend(frameon=True, facecolor="white", edgecolor="black")
    ax.set_axisbelow(True)
    fig.tight_layout()
    variability_path = figures_dir / "round_variability.png"
    fig.savefig(variability_path, bbox_inches="tight")
    plt.close(fig)

    return {
        "latency_comparison": str(latency_path),
        "throughput_comparison": str(throughput_path),
        "round_variability": str(variability_path),
    }


def generate_gpu_charts(
    gpu_summary_path: Path = GPU_SUMMARY_JSON,
    figures_dir: Path = FIGURES_DIR,
) -> Dict[str, str]:
    if not gpu_summary_path.exists():
        return {}

    gdata = json.loads(gpu_summary_path.read_text(encoding="utf-8"))
    for model_name, corr in gdata["correctness"].items():
        if not corr.get("passed", False):
            raise RuntimeError(f"Cannot generate GPU charts: correctness failed for {model_name}.")

    figures_dir.mkdir(parents=True, exist_ok=True)
    _configure_academic_style()

    gpu_name = gdata["environment"]["gpu_name"]
    small = gdata["benchmarks"]["SmallLineCNN"]
    med = gdata["benchmarks"]["MediumLineCNN"]

    # Chart 4: SmallLineCNN (32x32) Batch Scaling Throughput (Colab CPU vs Tesla T4 GPU)
    batches_s = [1, 32, 256]
    x = np.arange(len(batches_s))
    w = 0.19

    series_s = [
        ("PyTorch CPU (Xeon)", [small[f"batch_{b}"]["pytorch_cpu_fp32"]["throughput_img_s"] for b in batches_s], "#2b2b2b", ""),
        ("PyTorch CUDA FP32 (Dev)", [small[f"batch_{b}"]["pytorch_cuda_fp32_device"]["throughput_img_s"] for b in batches_s], "#666666", ""),
        ("ORT CUDA FP32 (IOBind)", [small[f"batch_{b}"]["ort_cuda_fp32_iobinding"]["throughput_img_s"] for b in batches_s], "#a8a8a8", "//"),
        ("PyTorch CUDA FP16 (Dev)", [small[f"batch_{b}"]["pytorch_cuda_fp16_device"]["throughput_img_s"] for b in batches_s], "#dedede", ".."),
    ]

    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    for i, (label, vals, color, hatch) in enumerate(series_s):
        offset = (i - 1.5) * w
        bars = ax.bar(
            x + offset,
            vals,
            width=w,
            label=label,
            color=color,
            edgecolor="black",
            linewidth=0.9,
            hatch=hatch,
            zorder=3,
        )
        for bar, val in zip(bars, vals):
            lbl = f"{val/1000:.1f}k" if val >= 10000 else f"{val:,.0f}"
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                val * 1.12,
                lbl,
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="bold",
                rotation=0,
            )

    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([f"Batch = {b}" for b in batches_s])
    ax.set_ylabel("Throughput (citra/detik, skala log)")
    ax.set_title(f"Skalabilitas Throughput SmallLineCNN (32x32) pada Google Colab ({gpu_name})")
    ax.set_ylim(500, 600000)
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="black", fontsize=8.5)
    ax.set_axisbelow(True)
    fig.tight_layout()
    small_gpu_path = figures_dir / "gpu_small_batch_scaling.png"
    fig.savefig(small_gpu_path, bbox_inches="tight")
    plt.close(fig)

    # Chart 5: MediumLineCNN (128x128) — CPU vs GPU (batch=32) and FP32 Convergence vs FP16 Tensor Cores (batch=128)
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 4.4))

    # Left panel: Batch=32 Throughput (CPU vs GPU runtimes)
    b32_labels = [
        "PT CPU\n(Xeon)",
        "PT CUDA\nFP32 (Dev)",
        "ORT CUDA\nFP32 (IOB)",
        "PT CUDA\nFP16 (Dev)",
    ]
    b32_vals = [
        med["batch_32"]["pytorch_cpu_fp32"]["throughput_img_s"],
        med["batch_32"]["pytorch_cuda_fp32_device"]["throughput_img_s"],
        med["batch_32"]["ort_cuda_fp32_iobinding"]["throughput_img_s"],
        med["batch_32"]["pytorch_cuda_fp16_device"]["throughput_img_s"],
    ]
    bars_l = axes[0].bar(
        b32_labels,
        b32_vals,
        width=0.52,
        color=["#2b2b2b", "#666666", "#a8a8a8", "#dedede"],
        edgecolor="black",
        linewidth=0.9,
        zorder=3,
    )
    axes[0].set_ylabel("Throughput Berkelanjutan (citra/detik)")
    axes[0].set_title("MediumLineCNN (128x128), Batch = 32\nCPU Xeon vs NVIDIA Tesla T4")
    axes[0].set_ylim(0, max(b32_vals) * 1.22)
    axes[0].tick_params(axis="x", labelsize=8.5)
    axes[0].set_axisbelow(True)
    for bar, val in zip(bars_l, b32_vals):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2.0,
            val + axes[0].get_ylim()[1] * 0.025,
            f"{val:,.0f}",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
        )

    # Right panel: Batch=128 Latency (ms) — showing FP32 convergence & FP16 Tensor Core speedup
    b128_labels = [
        "PT CUDA\nFP32 (E2E)",
        "PT CUDA\nFP32 (Dev)",
        "ORT CUDA\nFP32 (IOB)",
        "PT CUDA\nFP16 (Dev)",
    ]
    b128_vals = [
        med["batch_128"]["pytorch_cuda_fp32_e2e"]["median_ms"],
        med["batch_128"]["pytorch_cuda_fp32_device"]["median_ms"],
        med["batch_128"]["ort_cuda_fp32_iobinding"]["median_ms"],
        med["batch_128"]["pytorch_cuda_fp16_device"]["median_ms"],
    ]
    bars_r = axes[1].bar(
        b128_labels,
        b128_vals,
        width=0.52,
        color=["#444444", "#777777", "#b0b0b0", "#e2e2e2"],
        edgecolor="black",
        linewidth=0.9,
        zorder=3,
    )
    axes[1].set_ylabel("Latensi Median per Batch (ms)")
    axes[1].set_title("MediumLineCNN (128x128), Batch = 128\nKonvergensi FP32 vs Akselerasi FP16 Tensor Core")
    axes[1].set_ylim(0, max(b128_vals) * 1.22)
    axes[1].tick_params(axis="x", labelsize=8.5)
    axes[1].set_axisbelow(True)
    for bar, val in zip(bars_r, b128_vals):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2.0,
            val + axes[1].get_ylim()[1] * 0.025,
            f"{val:.2f} ms",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
        )

    fig.suptitle(f"Performa MediumLineCNN (404.963 parameter) pada Google Colab ({gpu_name})", y=1.02)
    fig.tight_layout()
    med_gpu_path = figures_dir / "gpu_medium_comparison.png"
    fig.savefig(med_gpu_path, bbox_inches="tight")
    plt.close(fig)

    # Chart 6: PCIe Transfer Overhead (End-to-End vs Device-Resident / IO Binding)
    cases = [
        ("Small\nB=1", small["batch_1"]),
        ("Small\nB=32", small["batch_32"]),
        ("Small\nB=256", small["batch_256"]),
        ("Medium\nB=1", med["batch_1"]),
        ("Medium\nB=32", med["batch_32"]),
    ]
    x_c = np.arange(len(cases))
    wc = 0.20

    pt_e2e = [c[1]["pytorch_cuda_fp32_e2e"]["median_ms"] for c in cases]
    pt_dev = [c[1]["pytorch_cuda_fp32_device"]["median_ms"] for c in cases]
    ort_e2e = [c[1]["ort_cuda_fp32_e2e"]["median_ms"] for c in cases]
    ort_iob = [c[1]["ort_cuda_fp32_iobinding"]["median_ms"] for c in cases]

    fig, ax = plt.subplots(figsize=(8.2, 4.5))
    ax.bar(x_c - 1.5 * wc, pt_e2e, wc, label="PyTorch CUDA E2E (H2D+Compute+D2H)", color="#333333", edgecolor="black", zorder=3)
    ax.bar(x_c - 0.5 * wc, pt_dev, wc, label="PyTorch CUDA Device-Resident", color="#777777", edgecolor="black", zorder=3)
    ax.bar(x_c + 0.5 * wc, ort_e2e, wc, label="ORT CUDA E2E (session.run)", color="#b0b0b0", edgecolor="black", hatch="//", zorder=3)
    ax.bar(x_c + 1.5 * wc, ort_iob, wc, label="ORT CUDA IO Binding (Device-Resident)", color="#e6e6e6", edgecolor="black", hatch="..", zorder=3)

    ax.set_xticks(x_c)
    ax.set_xticklabels([c[0] for c in cases])
    ax.set_ylabel("Latensi Median (ms)")
    ax.set_title(f"Dampak Overhead Transfer Memori PCIe (End-to-End vs Device-Resident) pada {gpu_name}")
    ax.set_ylim(0, max(pt_e2e) * 1.25)
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="black", fontsize=8.3)
    ax.set_axisbelow(True)
    fig.tight_layout()
    overhead_path = figures_dir / "gpu_e2e_vs_device_overhead.png"
    fig.savefig(overhead_path, bbox_inches="tight")
    plt.close(fig)

    return {
        "gpu_small_batch_scaling": str(small_gpu_path),
        "gpu_medium_comparison": str(med_gpu_path),
        "gpu_e2e_vs_device_overhead": str(overhead_path),
    }


def generate_charts() -> Dict[str, str]:
    out = {}
    out.update(generate_cpu_charts())
    out.update(generate_gpu_charts())
    return out


if __name__ == "__main__":
    paths = generate_charts()
    for name, path in paths.items():
        print(f"Generated {name}: {path}")
