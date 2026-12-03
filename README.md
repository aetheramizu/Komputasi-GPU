# Optimasi Inferensi CNN untuk Klasifikasi Citra Menggunakan ONNX Runtime

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aetheramizu/Komputasi-GPU/blob/main/colab/gpu_benchmark_colab.ipynb)

**Analisis Performa CPU ARM64, Akselerasi GPU NVIDIA Tesla T4, dan Kesetaraan Hasil Prediksi**

Repositori ini berisi kode sumber, skrip pengujian otomatis, data mentah & ringkasan benchmark, visualisasi grafik, notebook Google Colab, serta laporan akademik untuk proyek mata kuliah **GPU Computing**. Proyek ini mengevaluasi perbandingan performa inferensi dan kesetaraan hasil prediksi model *Convolutional Neural Network* (CNN) antara **PyTorch Eager** (baseline) dan **ONNX Runtime** (kandidat teroptimasi) pada dua lingkungan perangkat keras nyata yang diaudit secara terpisah:

1. **Eksperimen 1 — Optimasi Runtime CPU (VM Linux ARM64):** Ubuntu 24.04.5 LTS (`aarch64`), ARM Neoverse-N1 (4 vCPU, RAM 23,41 GiB, tanpa GPU), membandingkan **PyTorch `2.15.0+cpu`** melawan **ONNX Runtime `1.32.0` (`CPUExecutionProvider`)** pada `SmallLineCNN` (`1×32×32`, 25.587 parameter).
2. **Eksperimen 2 — Akselerasi & Optimasi GPU (Google Colab NVIDIA Tesla T4):** NVIDIA Tesla T4 (15.360 MiB VRAM, Compute Capability `7.5`, CUDA `13.0`, cuDNN `9.28.1`), membandingkan **PyTorch `2.14.1+cu130` (FP32 E2E/Device & FP16 Tensor Core)** melawan **ONNX Runtime `1.32.0` (`CUDAExecutionProvider` E2E & IO Binding)** serta referensi CPU Xeon host pada `SmallLineCNN` (`1×32×32`) dan `MediumLineCNN` (`1×128×128`, 404.963 parameter).

---

## Dokumen Laporan Publik

| Dokumen | Deskripsi | Berkas |
| :--- | :--- | :--- |
| **Laporan Teknis Lengkap** | Laporan akademik lengkap (18 bagian, 8 tabel, 6 grafik, dan daftar pustaka) | [`report/01_laporan_teknis.docx`](report/01_laporan_teknis.docx) |
| **Ringkasan Eksperimen** | Ringkasan eksekutif 2–4 halaman untuk presentasi kelas | [`report/02_ringkasan_eksperimen.docx`](report/02_ringkasan_eksperimen.docx) |
| **Notebook GPU Google Colab** | Notebook *self-contained* lengkap dengan kode & output terverifikasi Tesla T4 | [`colab/gpu_benchmark_colab.ipynb`](colab/gpu_benchmark_colab.ipynb) |

---

## Ringkasan Hasil Terukur

### 1. Validasi Kebenaran & Kesetaraan Numerik (`300` sampel uji *held-out*)

Sebelum hasil benchmark diterima, seluruh implementasi divalidasi kesetaraan prediksi kelas (`argmax`) dan selisih numerik logitnya pada dataset sintetis 3 kelas (`vertical`, `horizontal`, `diagonal`, `seed=42`):

| Lingkungan & Model | Pasangan Perbandingan | Kesepakatan Kelas | `max_abs_diff` Logit | Status |
| :--- | :--- | :---: | :---: | :---: |
| **VM ARM64 — `SmallLineCNN`** | ORT CPU FP32 vs PyTorch CPU FP32 | `300/300` (**100%**) | `1.907e-06` | Lulus (`allclose 1e-4`) |
| **Colab T4 — `SmallLineCNN`** | ORT CUDA FP32 vs PyTorch CUDA FP32 | `300/300` (**100%**) | `1.431e-06` | Lulus (`allclose 1e-4`) |
| **Colab T4 — `SmallLineCNN`** | PyTorch CUDA FP16 vs CUDA FP32 | `300/300` (**100%**) | `8.682e-03` | Setara (kelas 100%) |
| **Colab T4 — `MediumLineCNN`** | ORT CUDA FP32 vs PyTorch CUDA FP32 | `300/300` (**100%**) | `1.907e-06` | Lulus (`allclose 1e-4`) |
| **Colab T4 — `MediumLineCNN`** | PyTorch CUDA FP16 vs CUDA FP32 | `300/300` (**100%**) | `6.512e-03` | Setara (kelas 100%) |

> **Catatan:** Akurasi uji 100% pada dataset pola garis sintetis hanya berfungsi sebagai *sanity check* keterlatihan model dan bukan bukti performa klasifikasi pada citra dunia nyata.

### 2. Eksperimen 1 — VM CPU ARM64 (`SmallLineCNN`, 4 thread, 5 ronde terisolasi)

| Rezim Pengujian | PyTorch Eager (CPU) | ONNX Runtime (`CPUExecutionProvider`) | Speedup | Reduksi Latensi | Peningkatan Throughput |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Citra Tunggal (`batch = 1`)** — Latensi Median (IQR) | `0.5759 ms` (`0.0596`) | **`0.0952 ms`** (`0.0139`) | **6.051×** | **83.47%** | — |
| **Citra Tunggal (`batch = 1`)** — Throughput Turunan\* | `1,736.4 img/s` | **`10,506.3 img/s`** | — | — | **+505.07%** |
| **Batch Berkelanjutan (`batch = 32`)** — Latensi Median (IQR) | `4.1880 ms` (`0.2725`) | **`1.7030 ms`** (`0.0718`) | **2.459×** | **59.34%** | — |
| **Batch Berkelanjutan (`batch = 32`)** — Throughput Berkelanjutan | `6,950.8 img/s` | **`18,328.9 img/s`** | — | — | **+163.69%** |

*\*Throughput turunan citra tunggal dihitung sebagai `1000 / median_ms` dan dibedakan secara eksplisit dari throughput batch berkelanjutan yang diukur langsung.*

### 3. Eksperimen 2 — Google Colab NVIDIA Tesla T4 (5 ronde, `torch.cuda.synchronize()`)

| Model & Ukuran Batch | PyTorch CPU (Xeon) | PyTorch CUDA FP32 (Device) | ORT CUDA FP32 (IO Binding) | PyTorch CUDA FP16 (Device) | Temuan Utama |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`SmallLineCNN` (32×32) `B=1`** | `0.7064 ms` (`1,416/s`) | `0.5316 ms` (`1,881/s`) | **`0.2310 ms` (`4,329/s`)** | `0.6524 ms` (`1,533/s`) | ORT IO Binding **2.30×** lebih cepat dari PT CUDA (*launch-overhead bound*) |
| **`SmallLineCNN` (32×32) `B=32`** | `7.1992 ms` (`2,612/s`) | `0.5340 ms` (`55,152/s`) | **`0.4122 ms` (`73,968/s`)** | `0.6410 ms` (`47,178/s`) | GPU **28.3×** throughput CPU Xeon |
| **`SmallLineCNN` (32×32) `B=256`** | `68.319 ms` (`2,938/s`) | `1.6938 ms` (`147,783/s`) | `1.6515 ms` (`153,110/s`) | **`1.2678 ms` (`197,237/s`)** | Tensor Core FP16 aktif (**67.1×** CPU Xeon) |
| **`MediumLineCNN` (128×128) `B=1`** | `10.886 ms` (`92/s`) | `0.6508 ms` (`1,537/s`) | **`0.4876 ms` (`2,051/s`)** | `0.7702 ms` (`1,298/s`) | ORT IO Binding **22.3×** lebih cepat dari CPU Xeon |
| **`MediumLineCNN` (128×128) `B=32`** | `426.24 ms` (`75/s`) | `5.6286 ms` (`5,698/s`) | `5.4105 ms` (`5,956/s`) | **`3.3573 ms` (`9,634/s`)** | GPU **78.8×** (FP32) hingga **127.0×** (FP16) atas CPU Xeon |
| **`MediumLineCNN` (128×128) `B=128`** | *(dilewati)* | `33.119 ms` (`3,855/s`) | `33.277 ms` (`3,881/s`) | **`13.000 ms` (`9,907/s`)** | FP32 berkonvergensi (~1.00×, *compute-bound*); **FP16 2.55× lebih cepat** |

---

## Visualisasi Hasil Benchmark

| Latensi Citra Tunggal CPU ARM64 | Skalabilitas Batch `SmallLineCNN` di Tesla T4 |
| :---: | :---: |
| ![Latensi CPU ARM64](results/figures/latency_comparison.png) | ![Skalabilitas Batch SmallLineCNN](results/figures/gpu_small_batch_scaling.png) |

| Performa `MediumLineCNN` (CPU vs GPU & FP16) | Overhead Transfer PCIe (E2E vs Device / IO Binding) |
| :---: | :---: |
| ![Performa MediumLineCNN](results/figures/gpu_medium_comparison.png) | ![Overhead PCIe](results/figures/gpu_e2e_vs_device_overhead.png) |

---

## Intisari Analisis Teknis

- **Optimasi Runtime Graf (ONNX Runtime):** Paling berdampak pada CPU ARM64 (`6.05×` di `batch=1`) dan beban GPU kecil (`2.30×` di `SmallLineCNN batch=1` IO Binding) karena fusi operator (`Conv2d + BatchNorm2d`) serta penghapusan *dispatch overhead* Python per lapisan.
- **Overhead Peluncuran Kernel & PCIe pada Beban Kecil:** Pada `SmallLineCNN batch=1`, PyTorch CUDA E2E (`0.633 ms`) lebih lambat daripada ONNX Runtime CPU ARM64 (`0.095 ms`) akibat latensi peluncuran kernel CUDA, transfer PCIe, dan rendahnya okupansi SM GPU.
- **Konvergensi *Compute-Bound* & Akselerasi FP16 Tensor Core:** Saat beban menjadi *compute-bound* penuh (`MediumLineCNN batch=128`), PyTorch CUDA FP32 (`33.12 ms`) dan ONNX Runtime CUDA FP32 (`33.28 ms`) berkonvergensi karena keduanya mengeksekusi kernel cuDNN FP32 serupa; peningkatan performa berikutnya datang dari **FP16 Tensor Core** (`13.00 ms`, **2.55×** lebih cepat).
- **Dampak Transfer Memori PCIe:** Pada `SmallLineCNN batch=256`, salinan Host-to-Device/Device-to-Host menambah penalti `~27.8%` (`1.69 ms → 2.17 ms`), sedangkan pada `MediumLineCNN batch=128` penaltinya menyusut menjadi `~3.2%` karena komputasi kernel jauh lebih dominan.

---

## Struktur Repositori

```text
.
├── README.md
├── requirements.txt
├── pytest.ini
├── .gitignore
├── colab/
│   ├── gpu_benchmark_colab.ipynb      # Notebook Colab (kode lengkap + output Tesla T4 terverifikasi)
│   └── run_gpu_benchmark_colab.py     # Skrip single-file untuk eksekusi via Colab / google-colab-cli
├── src/
│   ├── dataset.py                     # Generator dataset sintetis 3 kelas (deterministik, seed=42)
│   ├── model.py                       # Arsitektur SmallLineCNN (25.587 parameter)
│   ├── train.py                       # Pelatihan deterministik & penyimpanan checkpoint
│   ├── export_onnx.py                 # Ekspor ONNX opset 18 (dynamic batch) & validasi graf
│   ├── baseline.py                    # Wrapper baseline PyTorch Eager CPU
│   ├── optimized.py                   # Wrapper kandidat ONNX Runtime CPU
│   ├── evaluate.py                    # Validasi kesetaraan prediksi & toleransi numerik
│   ├── benchmark.py                   # Benchmark terkontrol CPU ARM64 (isolasi thread pool per ronde)
│   ├── build_colab_notebook.py        # Generator notebook GPU Google Colab
│   ├── plot_results.py                # Generator 6 grafik akademik 300 DPI (3 CPU + 3 GPU)
│   └── generate_reports.py            # Generator dokumen Word (.docx) dari artefak terverifikasi
├── tests/
│   ├── test_correctness.py            # Uji dataset, dimensi model, validitas ONNX, kesetaraan output
│   └── test_metrics.py                # Uji rumus metrik & integritas hasil benchmark CPU/GPU
├── results/
│   ├── raw/                           # CSV observasi mentah & per ronde (CPU + GPU)
│   ├── summary/                       # JSON & CSV ringkasan agregat (CPU + GPU)
│   └── figures/                       # 6 grafik PNG 300 DPI (3 CPU + 3 GPU)
└── report/
    ├── 01_laporan_teknis.docx         # Laporan teknis lengkap (publik)
    └── 02_ringkasan_eksperimen.docx   # Ringkasan eksperimen untuk presentasi (publik)
```

---

## Panduan Reproduksi

### 1. Reproduksi Eksperimen CPU Lokal (Linux ARM64 / x86_64)

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -r requirements.txt

.venv/bin/python -m src.train
.venv/bin/python -m src.export_onnx
.venv/bin/python -m src.evaluate
.venv/bin/python -m src.benchmark
.venv/bin/python -m src.plot_results
.venv/bin/pytest -v
```

### 2. Reproduksi Eksperimen GPU NVIDIA Tesla T4 (Google Colab)

- **Via Browser (1 Klik):** Klik tombol **Open in Colab** di bagian atas README ini → pastikan **Runtime → Change runtime type → T4 GPU** → jalankan **Runtime → Run all**.
- **Via Terminal (`google-colab-cli`):**
  ```bash
  colab --auth=adc new -s gpu_bench --gpu T4
  colab --auth=adc exec -s gpu_bench --timeout 600 -f colab/run_gpu_benchmark_colab.py
  colab --auth=adc download -s gpu_bench /content/gpu_results.zip ./results/gpu_results.zip
  colab --auth=adc stop -s gpu_bench
  ```

### 3. Regenerasi Grafik & Dokumen Laporan (`.docx`)

```bash
.venv/bin/python -m src.plot_results
.venv/bin/python -m src.generate_reports
```

---

## Batasan Eksperimen

- **Dataset Sintetis:** Pola garis 3 kelas dirancang untuk konsistensi pengukuran inferensi; akurasi 100% tidak dapat digeneralisasikan ke citra dunia nyata.
- **Cakupan Runtime:** Meskipun `TensorrtExecutionProvider` terdeteksi tersedia pada instalasi Colab, kompilasi engine TensorRT dan kuantisasi INT8 belum diuji dalam studi ini.
- **Lingkungan Cloud & Perangkat Edge:** Pengukuran dijalankan pada VM cloud (ARM64 dan Tesla T4 berbagi host); hasil ini tidak dapat langsung digeneralisasikan ke perangkat *edge* seperti NVIDIA Jetson (memori terpadu & batas daya 7W–25W) tanpa pengujian ulang di perangkat target.
