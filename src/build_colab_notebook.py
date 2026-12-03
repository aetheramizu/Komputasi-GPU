"""Build a self-contained Google Colab GPU benchmark notebook (colab/gpu_benchmark_colab.ipynb)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK_PATH = PROJECT_ROOT / "colab" / "gpu_benchmark_colab.ipynb"


def _md_cell(source: str) -> Dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in source.splitlines()],
    }


def _code_cell(source: str) -> Dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in source.splitlines()],
    }


CELL_1_SETUP = r'''# 1. Install ONNX & ONNX Runtime GPU and audit Colab GPU environment
!pip install -q onnx onnxscript onnxruntime-gpu

import os, platform, shutil, subprocess, json
from datetime import datetime, timezone
import numpy as np
import torch
import onnx
import onnxruntime as ort

# Ensure ONNX Runtime can find CUDA/cuDNN shared libraries bundled with PyTorch if needed
if hasattr(ort, "preload_dlls"):
    try:
        ort.preload_dlls()
    except Exception as e:
        print("preload_dlls note:", e)

def safe_cmd(cmd):
    if shutil.which(cmd[0]) is None:
        return None
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    return (proc.stdout or proc.stderr).strip()

nvidia_smi_out = safe_cmd(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,compute_cap", "--format=csv,noheader"])
nvcc_out = safe_cmd(["nvcc", "--version"])
lscpu_out = safe_cmd(["lscpu"])

cpu_model = platform.processor() or "unknown"
if lscpu_out:
    for line in lscpu_out.splitlines():
        if line.lower().startswith("model name:"):
            cpu_model = line.split(":", 1)[1].strip()
            break

assert torch.cuda.is_available(), "CUDA GPU is NOT active! Please switch Colab Runtime -> Change runtime type -> T4 GPU."

gpu_name = torch.cuda.get_device_name(0)
gpu_props = torch.cuda.get_device_properties(0)
gpu_vram_gib = round(gpu_props.total_memory / (1024**3), 2)

ENV_META = {
    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    "platform": "Google Colab GPU Runtime",
    "os": platform.platform(),
    "architecture": platform.machine(),
    "cpu_model": cpu_model,
    "logical_cpu_count": os.cpu_count(),
    "python_version": platform.python_version(),
    "pytorch_version": torch.__version__,
    "pytorch_cuda_version": torch.version.cuda,
    "cudnn_version": torch.backends.cudnn.version(),
    "gpu_name": gpu_name,
    "gpu_vram_gib": gpu_vram_gib,
    "gpu_compute_capability": f"{gpu_props.major}.{gpu_props.minor}",
    "nvidia_smi": nvidia_smi_out,
    "nvcc_version": nvcc_out.splitlines()[-1] if nvcc_out else None,
    "onnx_version": onnx.__version__,
    "onnxruntime_version": ort.__version__,
    "onnxruntime_available_providers": list(ort.get_available_providers()),
}

print(json.dumps(ENV_META, indent=2))
assert "CUDAExecutionProvider" in ort.get_available_providers(), (
    f"CUDAExecutionProvider missing! Available: {ort.get_available_providers()}"
)
print("GPU environment verified successfully.")
'''

CELL_2_MODELS = r'''# 2. Deterministic synthetic dataset generator & CNN models (SmallLineCNN 32x32 + MediumLineCNN 128x128)
import random
import torch.nn as nn

CLASS_NAMES = ("vertical", "horizontal", "diagonal")

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def _draw_vertical(rng, h, w):
    img = np.zeros((h, w), dtype=np.float32)
    num_lines = int(rng.integers(2, 5))
    cols = rng.choice(np.arange(2, w - 2), size=num_lines, replace=False)
    for col in cols:
        thickness = int(rng.integers(1, max(3, w // 16 + 1)))
        intensity = float(rng.uniform(0.75, 1.0))
        img[:, col:min(w, col + thickness)] = np.maximum(img[:, col:min(w, col + thickness)], intensity)
    return img

def _draw_horizontal(rng, h, w):
    img = np.zeros((h, w), dtype=np.float32)
    num_lines = int(rng.integers(2, 5))
    rows = rng.choice(np.arange(2, h - 2), size=num_lines, replace=False)
    for row in rows:
        thickness = int(rng.integers(1, max(3, h // 16 + 1)))
        intensity = float(rng.uniform(0.75, 1.0))
        img[row:min(h, row + thickness), :] = np.maximum(img[row:min(h, row + thickness), :], intensity)
    return img

def _draw_diagonal(rng, h, w):
    img = np.zeros((h, w), dtype=np.float32)
    num_lines = int(rng.integers(2, 5))
    offsets = rng.choice(np.arange(-h // 2, w // 2), size=num_lines, replace=False)
    anti_diag = bool(rng.integers(0, 2))
    rows_idx, cols_idx = np.indices((h, w))
    for offset in offsets:
        thickness = int(rng.integers(1, max(3, h // 16 + 1)))
        intensity = float(rng.uniform(0.75, 1.0))
        dist = np.abs((cols_idx - rows_idx) - offset) if not anti_diag else np.abs((cols_idx + rows_idx) - (w - 1 + offset))
        mask = dist < thickness
        img[mask] = np.maximum(img[mask], intensity)
    return img

def generate_dataset(image_size=32, train_per_class=400, test_per_class=100, noise_std=0.08, seed=42):
    def _split(n_per_cls, split_seed):
        rng = np.random.default_rng(split_seed)
        fns = (_draw_vertical, _draw_horizontal, _draw_diagonal)
        xs, ys = [], []
        for cls_idx, fn in enumerate(fns):
            for _ in range(n_per_cls):
                base = fn(rng, image_size, image_size)
                noise = rng.normal(0.0, noise_std, size=(image_size, image_size)).astype(np.float32)
                xs.append(np.clip(base + noise, 0.0, 1.0)[np.newaxis, :, :])
                ys.append(cls_idx)
        x = np.stack(xs, axis=0).astype(np.float32)
        y = np.asarray(ys, dtype=np.int64)
        perm = rng.permutation(len(y))
        return np.ascontiguousarray(x[perm]), np.ascontiguousarray(y[perm])
    return (*_split(train_per_class, seed), *_split(test_per_class, seed + 10_000))

class SmallLineCNN(nn.Module):
    def __init__(self, in_channels=1, num_classes=3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))

class MediumLineCNN(nn.Module):
    def __init__(self, in_channels=1, num_classes=3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))

def count_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)

print("SmallLineCNN params :", count_params(SmallLineCNN()))
print("MediumLineCNN params:", count_params(MediumLineCNN()))
'''

CELL_3_TRAIN_EXPORT = r'''# 3. Train both models once deterministically & export to ONNX (dynamic batch)
from pathlib import Path
from torch.utils.data import DataLoader, TensorDataset

WORK_DIR = Path("/content/gpu_ai_opt")
WORK_DIR.mkdir(parents=True, exist_ok=True)

def train_and_export(name, model_cls, image_size, epochs=10, batch_size=32, lr=1e-3, seed=42):
    set_seed(seed)
    x_train, y_train, x_test, y_test = generate_dataset(image_size=image_size, seed=seed)
    device = torch.device("cuda")
    model = model_cls().to(device)
    ds = TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train))
    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, generator=gen)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    crit = nn.CrossEntropyLoss()

    for epoch in range(epochs):
        model.train()
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad()
            loss = crit(model(bx), by)
            loss.backward()
            opt.step()

    model.eval()
    with torch.inference_mode():
        logits = model(torch.from_numpy(x_test).to(device))
        test_acc = float((logits.argmax(dim=1).cpu().numpy() == y_test).mean())

    model_cpu = model.to("cpu").eval()
    pt_path = WORK_DIR / f"{name}.pt"
    onnx_path = WORK_DIR / f"{name}.onnx"
    torch.save(model_cpu.state_dict(), pt_path)

    dummy = torch.randn(1, 1, image_size, image_size, dtype=torch.float32)
    try:
        batch_dim = torch.export.Dim("batch_size", min=1, max=1024)
        prog = torch.onnx.export(
            model_cpu,
            (dummy,),
            input_names=["input"],
            output_names=["logits"],
            dynamic_shapes={"x": {0: batch_dim}},
            opset_version=18,
            dynamo=True,
        )
        prog.save(str(onnx_path))
        export_mode = "dynamo"
    except Exception:
        torch.onnx.export(
            model_cpu,
            dummy,
            str(onnx_path),
            input_names=["input"],
            output_names=["logits"],
            dynamic_axes={"input": {0: "batch_size"}, "logits": {0: "batch_size"}},
            opset_version=18,
            do_constant_folding=True,
            dynamo=False,
        )
        export_mode = "torchscript_fallback"

    om = onnx.load(str(onnx_path))
    onnx.checker.check_model(om)

    info = {
        "model_name": name,
        "trainable_parameters": count_params(model_cpu),
        "input_shape": [1, image_size, image_size],
        "epochs": epochs,
        "test_accuracy": round(test_acc, 6),
        "onnx_opset": int(om.opset_import[0].version),
        "onnx_export_mode": export_mode,
        "onnx_file_size_bytes": onnx_path.stat().st_size,
        "pt_path": str(pt_path),
        "onnx_path": str(onnx_path),
    }
    print(f"{name}: params={info['trainable_parameters']:,}, test_acc={test_acc*100:.2f}%, onnx_size={info['onnx_file_size_bytes']:,} B")
    return info, x_test, y_test

small_info, x_test_small, y_test_small = train_and_export("SmallLineCNN", SmallLineCNN, image_size=32, epochs=12)
med_info, x_test_med, y_test_med = train_and_export("MediumLineCNN", MediumLineCNN, image_size=128, epochs=8)
'''

CELL_4_CORRECTNESS = r'''# 4. Validate correctness across PyTorch CPU, PyTorch CUDA FP32, PyTorch CUDA FP16, and ONNX Runtime CUDA
def make_ort_cuda_session(onnx_path):
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(
        str(onnx_path),
        sess_options=so,
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    active = sess.get_providers()
    assert "CUDAExecutionProvider" in active, f"CUDAExecutionProvider NOT active! Active: {active}"
    return sess

def validate_model(name, model_cls, info, x_test, y_test):
    # PyTorch CPU FP32
    m_cpu = model_cls().eval()
    m_cpu.load_state_dict(torch.load(info["pt_path"], map_location="cpu", weights_only=True))
    with torch.inference_mode():
        pt_cpu_logits = m_cpu(torch.from_numpy(x_test)).numpy()

    # PyTorch CUDA FP32
    m_gpu = model_cls().to("cuda").eval()
    m_gpu.load_state_dict(torch.load(info["pt_path"], map_location="cuda", weights_only=True))
    with torch.inference_mode():
        pt_gpu_fp32_logits = m_gpu(torch.from_numpy(x_test).to("cuda")).cpu().numpy()

    # PyTorch CUDA FP16
    m_gpu_fp16 = model_cls().to("cuda").half().eval()
    m_gpu_fp16.load_state_dict(torch.load(info["pt_path"], map_location="cuda", weights_only=True))
    with torch.inference_mode():
        pt_gpu_fp16_logits = m_gpu_fp16(torch.from_numpy(x_test).to("cuda").half()).float().cpu().numpy()

    # ONNX Runtime CUDA FP32
    sess = make_ort_cuda_session(info["onnx_path"])
    inp_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name
    ort_cuda_logits = sess.run([out_name], {inp_name: np.ascontiguousarray(x_test, dtype=np.float32)})[0]
    active_providers = list(sess.get_providers())
    del sess

    preds_cpu = pt_cpu_logits.argmax(axis=1)
    preds_gpu32 = pt_gpu_fp32_logits.argmax(axis=1)
    preds_gpu16 = pt_gpu_fp16_logits.argmax(axis=1)
    preds_ort = ort_cuda_logits.argmax(axis=1)

    diff_ort_vs_pt32 = np.abs(pt_gpu_fp32_logits - ort_cuda_logits)
    diff_fp16_vs_pt32 = np.abs(pt_gpu_fp32_logits - pt_gpu_fp16_logits)
    diff_gpu_vs_cpu = np.abs(pt_cpu_logits - pt_gpu_fp32_logits)

    n = int(len(y_test))
    rep = {
        "model_name": name,
        "num_test_samples": n,
        "active_ort_providers": active_providers,
        "pytorch_cpu_accuracy": round(float((preds_cpu == y_test).mean()), 6),
        "pytorch_cuda_fp32_accuracy": round(float((preds_gpu32 == y_test).mean()), 6),
        "pytorch_cuda_fp16_accuracy": round(float((preds_gpu16 == y_test).mean()), 6),
        "ort_cuda_fp32_accuracy": round(float((preds_ort == y_test).mean()), 6),
        "agreement_ort_vs_pt_cuda_fp32": int((preds_ort == preds_gpu32).sum()),
        "agreement_fp16_vs_pt_cuda_fp32": int((preds_gpu16 == preds_gpu32).sum()),
        "agreement_gpu_vs_cpu": int((preds_gpu32 == preds_cpu).sum()),
        "max_abs_diff_ort_vs_pt_cuda_fp32": float(diff_ort_vs_pt32.max()),
        "mean_abs_diff_ort_vs_pt_cuda_fp32": float(diff_ort_vs_pt32.mean()),
        "max_abs_diff_fp16_vs_pt_cuda_fp32": float(diff_fp16_vs_pt32.max()),
        "max_abs_diff_gpu_vs_cpu": float(diff_gpu_vs_cpu.max()),
        "ort_fp32_allclose_passed": bool(np.allclose(pt_gpu_fp32_logits, ort_cuda_logits, rtol=1e-4, atol=1e-4)),
        "passed": bool(
            (preds_ort == preds_gpu32).all()
            and (preds_gpu16 == preds_gpu32).all()
            and np.allclose(pt_gpu_fp32_logits, ort_cuda_logits, rtol=1e-4, atol=1e-4)
        ),
    }
    print(json.dumps(rep, indent=2))
    assert rep["passed"], f"Correctness check failed for {name}!"
    return rep

corr_small = validate_model("SmallLineCNN", SmallLineCNN, small_info, x_test_small, y_test_small)
corr_med = validate_model("MediumLineCNN", MediumLineCNN, med_info, x_test_med, y_test_med)
'''

CELL_5_BENCHMARK = r'''# 5. Controlled GPU & Colab-CPU Benchmark (proper CUDA synchronization + end-to-end vs device-resident)
import csv, gc, time, statistics

def stats_ms(vals):
    arr = np.asarray(vals, dtype=np.float64)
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

def time_sync(fn, warmup_iters, timed_iters, sync_cuda=True):
    for _ in range(warmup_iters):
        fn()
    if sync_cuda:
        torch.cuda.synchronize()
    gc.collect()
    lats = []
    t_round0 = time.perf_counter()
    for _ in range(timed_iters):
        if sync_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        if sync_cuda:
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        lats.append((t1 - t0) * 1000.0)
    t_round1 = time.perf_counter()
    return lats, (t_round1 - t_round0)

def benchmark_workload(name, model_cls, info, x_test, batch_sizes, rounds=5, warmup=20):
    image_size = info["input_shape"][1]
    cpu_threads = os.cpu_count() or 2
    torch.set_num_threads(cpu_threads)

    m_cpu = model_cls().eval()
    m_cpu.load_state_dict(torch.load(info["pt_path"], map_location="cpu", weights_only=True))

    m_gpu32 = model_cls().to("cuda").eval()
    m_gpu32.load_state_dict(torch.load(info["pt_path"], map_location="cuda", weights_only=True))

    m_gpu16 = model_cls().to("cuda").half().eval()
    m_gpu16.load_state_dict(torch.load(info["pt_path"], map_location="cuda", weights_only=True))

    ort_sess = make_ort_cuda_session(info["onnx_path"])
    inp_name = ort_sess.get_inputs()[0].name
    out_name = ort_sess.get_outputs()[0].name

    workload_results = {}
    round_rows = []

    for bs in batch_sizes:
        # Build deterministic batch of size bs by cycling x_test
        idxs = np.arange(bs) % len(x_test)
        x_np = np.ascontiguousarray(x_test[idxs], dtype=np.float32)
        x_cpu_t = torch.from_numpy(x_np)
        x_gpu32_t = x_cpu_t.to("cuda")
        x_gpu16_t = x_gpu32_t.half()

        # Pre-allocate ORT CUDA IO Binding (device-resident input & output)
        io_binding = ort_sess.io_binding()
        ort_in_val = ort.OrtValue.ortvalue_from_numpy(x_np, "cuda", 0)
        ort_out_val = ort.OrtValue.ortvalue_from_shape_and_type([bs, 3], np.float32, "cuda", 0)
        io_binding.bind_ortvalue_input(inp_name, ort_in_val)
        io_binding.bind_ortvalue_output(out_name, ort_out_val)

        # Choose timed iterations cleanly per batch size
        if bs == 1:
            n_iters = 100
        elif bs <= 32:
            n_iters = 50
        else:
            n_iters = 30

        impls = [
            ("pytorch_cuda_fp32_e2e", lambda: _pt_cuda_e2e(m_gpu32, x_np), True),
            ("pytorch_cuda_fp32_device", lambda: _pt_cuda_dev(m_gpu32, x_gpu32_t), True),
            ("pytorch_cuda_fp16_device", lambda: _pt_cuda_dev(m_gpu16, x_gpu16_t), True),
            ("ort_cuda_fp32_e2e", lambda: ort_sess.run([out_name], {inp_name: x_np})[0], True),
            ("ort_cuda_fp32_iobinding", lambda: _ort_cuda_iobind(ort_sess, io_binding), True),
        ]
        # Include Colab host CPU reference for batch 1 & 32 (and skip slow huge CPU batches on 128x128)
        if not (image_size >= 128 and bs > 32):
            impls.insert(0, ("pytorch_cpu_fp32", lambda: _pt_cpu(m_cpu, x_cpu_t), False))

        all_lats = {k: [] for k, _, _ in impls}
        all_time_s = {k: 0.0 for k, _, _ in impls}
        all_total_iters = {k: 0 for k, _, _ in impls}
        round_medians = {k: [] for k, _, _ in impls}

        for r in range(1, rounds + 1):
            order = list(impls) if r % 2 == 1 else list(reversed(impls))
            for impl_name, fn, sync_cuda in order:
                if impl_name == "pytorch_cpu_fp32" and image_size >= 128 and bs == 32:
                    iters_now, warm_now = 5, 2
                elif impl_name == "pytorch_cpu_fp32" and image_size >= 128 and bs == 1:
                    iters_now, warm_now = 30, 5
                else:
                    iters_now, warm_now = n_iters, warmup
                lats, elapsed_s = time_sync(fn, warmup_iters=warm_now, timed_iters=iters_now, sync_cuda=sync_cuda)
                st = stats_ms(lats)
                all_lats[impl_name].extend(lats)
                all_time_s[impl_name] += elapsed_s
                all_total_iters[impl_name] += iters_now
                round_medians[impl_name].append(st["median_ms"])

                tps = (1000.0 / st["median_ms"]) if bs == 1 else ((bs * iters_now) / elapsed_s)
                round_rows.append({
                    "model": name,
                    "batch_size": bs,
                    "round": r,
                    "implementation": impl_name,
                    "iterations": iters_now,
                    "median_ms": round(st["median_ms"], 6),
                    "mean_ms": round(st["mean_ms"], 6),
                    "iqr_ms": round(st["iqr_ms"], 6),
                    "throughput_img_s": round(tps, 4),
                })
            print(f"  [{name} batch={bs}] completed round {r}/{rounds}", flush=True)

        bs_summary = {}
        for impl_name, _, _ in impls:
            st = stats_ms(all_lats[impl_name])
            if bs == 1:
                tps = 1000.0 / st["median_ms"]
                tps_label = "derived_single_image_reciprocal"
            else:
                tps = (bs * all_total_iters[impl_name]) / all_time_s[impl_name]
                tps_label = "sustained_batch_throughput"
            bs_summary[impl_name] = {
                **st,
                "throughput_img_s": float(tps),
                "throughput_type": tps_label,
                "round_median_std_ms": float(statistics.stdev(round_medians[impl_name])) if len(round_medians[impl_name]) > 1 else 0.0,
                "round_medians_ms": [round(v, 6) for v in round_medians[impl_name]],
            }
        workload_results[f"batch_{bs}"] = bs_summary
        print(f"Done {name} batch={bs}:")
        for k, v in bs_summary.items():
            print(f"  {k:26s} median={v['median_ms']:.4f} ms (IQR={v['iqr_ms']:.4f}) | tps={v['throughput_img_s']:,.1f} img/s")

    del ort_sess, m_gpu32, m_gpu16, m_cpu
    torch.cuda.empty_cache()
    gc.collect()
    return workload_results, round_rows

def _pt_cpu(model, x_t):
    with torch.inference_mode():
        return model(x_t)

def _pt_cuda_dev(model, x_t):
    with torch.inference_mode():
        return model(x_t)

def _pt_cuda_e2e(model, x_np):
    with torch.inference_mode():
        x_g = torch.from_numpy(x_np).to("cuda")
        out = model(x_g)
        return out.cpu().numpy()

def _ort_cuda_iobind(sess, io_binding):
    sess.run_with_iobinding(io_binding)
    io_binding.synchronize_outputs()

res_small, rows_small = benchmark_workload("SmallLineCNN", SmallLineCNN, small_info, x_test_small, batch_sizes=[1, 32, 256])
res_med, rows_med = benchmark_workload("MediumLineCNN", MediumLineCNN, med_info, x_test_med, batch_sizes=[1, 32, 128])
'''

CELL_6_EXPORT = r'''# 6. Save all structured GPU results and print compact summary JSON
import zipfile

OUT_DIR = WORK_DIR / "gpu_results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

full_summary = {
    "environment": ENV_META,
    "protocol": {
        "timing_mechanism": "time.perf_counter() with explicit torch.cuda.synchronize() before & after timed calls",
        "rounds": 5,
        "warmup_iterations_per_round": 20,
        "order_alternation": True,
        "timing_boundaries": {
            "e2e": "Includes Host-to-Device (H2D) transfer, GPU kernel execution, and Device-to-Host (D2H) copy",
            "device / iobinding": "Excludes PCIe H2D/D2H copy (tensors pre-resident on GPU VRAM)",
        },
    },
    "models": {
        "SmallLineCNN": small_info,
        "MediumLineCNN": med_info,
    },
    "correctness": {
        "SmallLineCNN": corr_small,
        "MediumLineCNN": corr_med,
    },
    "benchmarks": {
        "SmallLineCNN": res_small,
        "MediumLineCNN": res_med,
    },
}

summary_json_path = OUT_DIR / "gpu_benchmark_summary.json"
summary_json_path.write_text(json.dumps(full_summary, indent=2), encoding="utf-8")

all_round_rows = rows_small + rows_med
rounds_csv_path = OUT_DIR / "gpu_rounds.csv"
with rounds_csv_path.open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(all_round_rows[0].keys()))
    w.writeheader()
    w.writerows(all_round_rows)

summary_csv_rows = []
for model_name, bdict in full_summary["benchmarks"].items():
    for bkey, idict in bdict.items():
        bs = int(bkey.split("_")[1])
        for impl_name, metrics in idict.items():
            summary_csv_rows.append({
                "model": model_name,
                "batch_size": bs,
                "implementation": impl_name,
                "median_ms": round(metrics["median_ms"], 6),
                "mean_ms": round(metrics["mean_ms"], 6),
                "std_ms": round(metrics["std_ms"], 6),
                "iqr_ms": round(metrics["iqr_ms"], 6),
                "min_ms": round(metrics["min_ms"], 6),
                "max_ms": round(metrics["max_ms"], 6),
                "throughput_img_s": round(metrics["throughput_img_s"], 4),
                "throughput_type": metrics["throughput_type"],
            })

summary_csv_path = OUT_DIR / "gpu_benchmark_summary.csv"
with summary_csv_path.open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(summary_csv_rows[0].keys()))
    w.writeheader()
    w.writerows(summary_csv_rows)

zip_path = Path("/content/gpu_results.zip")
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
    for p in (summary_json_path, summary_csv_path, rounds_csv_path):
        zf.write(p, arcname=p.name)

print("ALL_GPU_BENCHMARKS_DONE")
print("Saved zip:", zip_path, f"({zip_path.stat().st_size:,} bytes)")
print("=== GPU_SUMMARY_JSON_BEGIN ===")
print(summary_json_path.read_text(encoding="utf-8"))
print("=== GPU_SUMMARY_JSON_END ===")

try:
    from google.colab import files
    files.download(str(zip_path))
except Exception as e:
    print("Auto-download skipped (download /content/gpu_results.zip manually from Files sidebar):", e)
'''


def build_notebook() -> Path:
    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.12",
            },
            "accelerator": "GPU",
            "colab": {
                "provenance": [],
                "gpuType": "T4",
            },
        },
        "cells": [
            _md_cell(
                "# GPU Computing Project — CNN Inference Optimization on NVIDIA GPU (Google Colab)\n\n"
                "Compares PyTorch CUDA (FP32 & FP16) vs ONNX Runtime `CUDAExecutionProvider` "
                "(standard end-to-end & device-resident IO Binding) + Colab CPU reference across "
                "`SmallLineCNN` (`1x32x32`) and `MediumLineCNN` (`1x128x128`)."
            ),
            _code_cell(CELL_1_SETUP),
            _code_cell(CELL_2_MODELS),
            _code_cell(CELL_3_TRAIN_EXPORT),
            _code_cell(CELL_4_CORRECTNESS),
            _code_cell(CELL_5_BENCHMARK),
            _code_cell(CELL_6_EXPORT),
        ],
    }
    NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    NOTEBOOK_PATH.write_text(json.dumps(nb, indent=2), encoding="utf-8")
    return NOTEBOOK_PATH


if __name__ == "__main__":
    p = build_notebook()
    print(f"Built Colab notebook: {p} ({p.stat().st_size:,} bytes)")
