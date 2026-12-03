"""Generate all four academic Microsoft Word (.docx) reports strictly from verified CPU and GPU results."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, Sequence

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Inches, Pt, RGBColor

from src.train import PROJECT_ROOT

SUMMARY_DIR = PROJECT_ROOT / "results" / "summary"
RAW_DIR = PROJECT_ROOT / "results" / "raw"
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"
REPORT_DIR = PROJECT_ROOT / "report"

BLACK = RGBColor(0, 0, 0)


def _load_project_data() -> Dict[str, Any]:
    benchmark = json.loads((SUMMARY_DIR / "benchmark_summary.json").read_text(encoding="utf-8"))
    training = json.loads((SUMMARY_DIR / "training_summary.json").read_text(encoding="utf-8"))
    onnx_info = json.loads((SUMMARY_DIR / "onnx_export_info.json").read_text(encoding="utf-8"))
    gpu_path = SUMMARY_DIR / "gpu_benchmark_summary.json"
    gpu_benchmark = json.loads(gpu_path.read_text(encoding="utf-8")) if gpu_path.exists() else None

    if not benchmark.get("correctness", {}).get("passed", False):
        raise RuntimeError("Refusing to generate final reports: CPU correctness check did not pass.")
    if gpu_benchmark is None:
        raise RuntimeError("Expected verified GPU benchmark results at results/summary/gpu_benchmark_summary.json.")
    for mname, corr in gpu_benchmark["correctness"].items():
        if not corr.get("passed", False):
            raise RuntimeError(f"Refusing to generate final reports: GPU correctness failed for {mname}.")

    with (RAW_DIR / "single_image_rounds.csv").open("r", encoding="utf-8") as f:
        single_rounds = list(csv.DictReader(f))
    with (RAW_DIR / "batch_rounds.csv").open("r", encoding="utf-8") as f:
        batch_rounds = list(csv.DictReader(f))

    return {
        "benchmark": benchmark,
        "gpu": gpu_benchmark,
        "training": training,
        "onnx_info": onnx_info,
        "single_rounds": single_rounds,
        "batch_rounds": batch_rounds,
    }


def _create_academic_doc() -> Document:
    doc = Document()

    for section in doc.sections:
        section.page_width = Cm(21.0)
        section.page_height = Cm(29.7)
        section.top_margin = Cm(2.54)
        section.bottom_margin = Cm(2.54)
        section.left_margin = Cm(2.54)
        section.right_margin = Cm(2.54)
        _add_page_number_footer(section)

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(12)
    normal.font.color.rgb = BLACK
    rpr = normal.element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    for attr in ("ascii", "hAnsi", "cs", "eastAsia"):
        rfonts.set(qn(f"w:{attr}"), "Times New Roman")

    normal.paragraph_format.line_spacing = 1.5
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    return doc


def _add_page_number_footer(section: Any) -> None:
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)

    run = p.add_run()
    run.font.name = "Times New Roman"
    run.font.size = Pt(10)
    run.font.color.rgb = BLACK

    fld_begin = parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="begin"/>')
    instr = parse_xml(f'<w:instrText {nsdecls("w")} xml:space="preserve"> PAGE </w:instrText>')
    fld_sep = parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="separate"/>')
    fld_end = parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="end"/>')
    run._r.append(fld_begin)
    run._r.append(instr)
    run._r.append(fld_sep)
    run._r.append(fld_end)


def _style_run(run: Any, size_pt: float = 12, bold: bool = False, italic: bool = False) -> None:
    run.font.name = "Times New Roman"
    run.font.size = Pt(size_pt)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = BLACK


def _add_title(doc: Document, title: str, subtitle: str | None = None) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(6)
    r = p.add_run(title)
    _style_run(r, size_pt=14, bold=True)

    if subtitle:
        ps = doc.add_paragraph()
        ps.alignment = WD_ALIGN_PARAGRAPH.CENTER
        ps.paragraph_format.first_line_indent = Cm(0)
        ps.paragraph_format.line_spacing = 1.15
        ps.paragraph_format.space_before = Pt(0)
        ps.paragraph_format.space_after = Pt(12)
        rs = ps.add_run(subtitle)
        _style_run(rs, size_pt=11, italic=True)


def _add_heading(doc: Document, text: str, level: int = 1) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.line_spacing = 1.5
    if level == 1:
        p.paragraph_format.space_before = Pt(12)
        p.paragraph_format.space_after = Pt(4)
        size = 13
    else:
        p.paragraph_format.space_before = Pt(8)
        p.paragraph_format.space_after = Pt(3)
        size = 12
    r = p.add_run(text)
    _style_run(r, size_pt=size, bold=True)


def _add_body(
    doc: Document,
    text: str,
    indent: bool = True,
    italic: bool = False,
    bold_prefix: str | None = None,
    align: Any = WD_ALIGN_PARAGRAPH.JUSTIFY,
) -> None:
    p = doc.add_paragraph()
    p.alignment = align
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.first_line_indent = Cm(1.25) if indent else Cm(0)
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(6)
    if bold_prefix:
        rb = p.add_run(bold_prefix)
        _style_run(rb, size_pt=12, bold=True)
    r = p.add_run(text)
    _style_run(r, size_pt=12, italic=italic)


def _add_bullet(doc: Document, text: str, bold_prefix: str | None = None) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.left_indent = Cm(1.25)
    p.paragraph_format.first_line_indent = Cm(-0.5)
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(3)
    rb_dot = p.add_run("- ")
    _style_run(rb_dot, size_pt=12)
    if bold_prefix:
        rb = p.add_run(bold_prefix)
        _style_run(rb, size_pt=12, bold=True)
    r = p.add_run(text)
    _style_run(r, size_pt=12)


def _set_table_borders(table: Any) -> None:
    tbl_pr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="6" w:space="0" w:color="000000"/>'
        '<w:bottom w:val="single" w:sz="6" w:space="0" w:color="000000"/>'
        '<w:left w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
        '<w:right w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
        '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
        '<w:insideV w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
        "</w:tblBorders>"
    )
    tbl_pr.append(borders)


def _add_table(
    doc: Document,
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    caption: str | None = None,
    font_size: float = 10.0,
) -> None:
    if caption:
        pc = doc.add_paragraph()
        pc.alignment = WD_ALIGN_PARAGRAPH.LEFT
        pc.paragraph_format.first_line_indent = Cm(0)
        pc.paragraph_format.keep_with_next = True
        pc.paragraph_format.space_before = Pt(6)
        pc.paragraph_format.space_after = Pt(3)
        rc = pc.add_run(caption)
        _style_run(rc, size_pt=11, bold=True)

    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True
    _set_table_borders(table)

    hdr_cells = table.rows[0].cells
    for idx, h in enumerate(headers):
        p = hdr_cells[idx].paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.first_line_indent = Cm(0)
        p.paragraph_format.line_spacing = 1.15
        p.paragraph_format.space_before = Pt(2)
        p.paragraph_format.space_after = Pt(2)
        r = p.add_run(str(h))
        _style_run(r, size_pt=font_size, bold=True)

    for row_idx, row_vals in enumerate(rows, start=1):
        cells = table.rows[row_idx].cells
        for col_idx, val in enumerate(row_vals):
            p = cells[col_idx].paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if col_idx == 0 else WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.first_line_indent = Cm(0)
            p.paragraph_format.line_spacing = 1.15
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(2)
            r = p.add_run(str(val))
            _style_run(r, size_pt=font_size)

    spacer = doc.add_paragraph()
    spacer.paragraph_format.first_line_indent = Cm(0)
    spacer.paragraph_format.space_before = Pt(0)
    spacer.paragraph_format.space_after = Pt(4)


def _add_figure(doc: Document, image_path: Path, caption: str, width_inches: float = 5.6) -> None:
    if not image_path.exists():
        raise FileNotFoundError(f"Figure asset missing: {image_path}")
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.first_line_indent = Cm(0)
    p_img.paragraph_format.keep_with_next = True
    p_img.paragraph_format.space_before = Pt(6)
    p_img.paragraph_format.space_after = Pt(3)
    p_img.add_run().add_picture(str(image_path), width=Inches(width_inches))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.first_line_indent = Cm(0)
    p_cap.paragraph_format.line_spacing = 1.15
    p_cap.paragraph_format.space_before = Pt(0)
    p_cap.paragraph_format.space_after = Pt(8)
    rc = p_cap.add_run(caption)
    _style_run(rc, size_pt=10.5, italic=True)


def _gpu_derived_metrics(gpu: Dict[str, Any]) -> Dict[str, float]:
    sm = gpu["benchmarks"]["SmallLineCNN"]
    md = gpu["benchmarks"]["MediumLineCNN"]
    return {
        "sm_b1_ort_vs_pt_dev": sm["batch_1"]["pytorch_cuda_fp32_device"]["median_ms"]
        / sm["batch_1"]["ort_cuda_fp32_iobinding"]["median_ms"],
        "sm_b1_ort_vs_pt_e2e": sm["batch_1"]["pytorch_cuda_fp32_e2e"]["median_ms"]
        / sm["batch_1"]["ort_cuda_fp32_e2e"]["median_ms"],
        "sm_b32_ort_vs_cpu_tps": sm["batch_32"]["ort_cuda_fp32_iobinding"]["throughput_img_s"]
        / sm["batch_32"]["pytorch_cpu_fp32"]["throughput_img_s"],
        "sm_b256_fp16_vs_cpu_tps": sm["batch_256"]["pytorch_cuda_fp16_device"]["throughput_img_s"]
        / sm["batch_256"]["pytorch_cpu_fp32"]["throughput_img_s"],
        "sm_b256_fp16_vs_fp32_dev": sm["batch_256"]["pytorch_cuda_fp32_device"]["median_ms"]
        / sm["batch_256"]["pytorch_cuda_fp16_device"]["median_ms"],
        "md_b1_ort_vs_cpu": md["batch_1"]["pytorch_cpu_fp32"]["median_ms"]
        / md["batch_1"]["ort_cuda_fp32_iobinding"]["median_ms"],
        "md_b1_ort_vs_pt_dev": md["batch_1"]["pytorch_cuda_fp32_device"]["median_ms"]
        / md["batch_1"]["ort_cuda_fp32_iobinding"]["median_ms"],
        "md_b32_ort_vs_cpu": md["batch_32"]["pytorch_cpu_fp32"]["median_ms"]
        / md["batch_32"]["ort_cuda_fp32_iobinding"]["median_ms"],
        "md_b32_fp16_vs_cpu": md["batch_32"]["pytorch_cpu_fp32"]["median_ms"]
        / md["batch_32"]["pytorch_cuda_fp16_device"]["median_ms"],
        "md_b128_fp16_vs_fp32_dev": md["batch_128"]["pytorch_cuda_fp32_device"]["median_ms"]
        / md["batch_128"]["pytorch_cuda_fp16_device"]["median_ms"],
        "md_b128_ort_vs_pt_dev": md["batch_128"]["pytorch_cuda_fp32_device"]["median_ms"]
        / md["batch_128"]["ort_cuda_fp32_iobinding"]["median_ms"],
        "sm_b256_pcie_pt_pct": (
            (
                sm["batch_256"]["pytorch_cuda_fp32_e2e"]["median_ms"]
                - sm["batch_256"]["pytorch_cuda_fp32_device"]["median_ms"]
            )
            / sm["batch_256"]["pytorch_cuda_fp32_device"]["median_ms"]
        )
        * 100.0,
        "md_b128_pcie_pt_pct": (
            (
                md["batch_128"]["pytorch_cuda_fp32_e2e"]["median_ms"]
                - md["batch_128"]["pytorch_cuda_fp32_device"]["median_ms"]
            )
            / md["batch_128"]["pytorch_cuda_fp32_device"]["median_ms"]
        )
        * 100.0,
    }


def build_technical_report(data: Dict[str, Any], out_path: Path) -> None:
    """Document 1: 01_laporan_teknis.docx (complete 18-section report covering CPU ARM64 + Tesla T4 GPU)."""
    b = data["benchmark"]
    g = data["gpu"]
    gm = _gpu_derived_metrics(g)

    env = b["environment"]
    genv = g["environment"]
    proto = b["protocol"]
    corr = b["correctness"]
    gcorr_s = g["correctness"]["SmallLineCNN"]
    gcorr_m = g["correctness"]["MediumLineCNN"]
    si = b["single_image"]
    bi = b["batch_inference"]
    tr = data["training"]
    ox = data["onnx_info"]

    pt_si = si["pytorch_eager"]
    ort_si = si["onnxruntime_cpu"]
    cmp_si = si["comparison"]
    pt_bi = bi["pytorch_eager"]
    ort_bi = bi["onnxruntime_cpu"]
    cmp_bi = bi["comparison"]

    sm = g["benchmarks"]["SmallLineCNN"]
    md = g["benchmarks"]["MediumLineCNN"]

    doc = _create_academic_doc()

    # 1. Title
    _add_title(
        doc,
        "Optimasi Inferensi CNN untuk Klasifikasi Citra Menggunakan ONNX Runtime: "
        "Analisis Performa CPU ARM64, Akselerasi GPU NVIDIA Tesla T4, dan Kesetaraan Hasil Prediksi",
        "Laporan Teknis Proyek Mata Kuliah GPU Computing",
    )

    # 2. Abstract
    _add_heading(doc, "Abstrak", level=1)
    _add_body(
        doc,
        f"Efisiensi tahap inferensi pada model Convolutional Neural Network (CNN) merupakan aspek krusial "
        f"dalam komputasi kecerdasan buatan pada perangkat CPU maupun akselerator GPU. Penelitian ini "
        f"mengevaluasi performa latensi, throughput, dan kesetaraan hasil prediksi antara PyTorch Eager "
        f"sebagai baseline dan ONNX Runtime sebagai kandidat runtime teroptimasi melalui dua lingkungan "
        f"terpisah yang diaudit secara eksplisit: (1) optimasi runtime berbasis CPU pada mesin virtual "
        f"{env['os']} {env['architecture']} (ARM {env['cpu_model']}, {env['logical_cpu_count']} logical CPU, "
        f"tanpa GPU) menggunakan CPUExecutionProvider; serta (2) akselerasi dan optimasi inferensi GPU pada "
        f"Google Colab dengan {genv['gpu_name']} (VRAM {genv['gpu_vram_gib']:.2f} GiB, CUDA "
        f"{genv['pytorch_cuda_version']}, cuDNN {genv['cudnn_version']}) menggunakan PyTorch CUDA (FP32 dan "
        f"FP16) serta ONNX Runtime CUDAExecutionProvider (mode end-to-end dan IO Binding). Pengujian "
        f"mencakup dua arsitektur CNN deterministik pada dataset pola garis sintetis 3 kelas: SmallLineCNN "
        f"(1x32x32, {tr['trainable_parameters']:,} parameter) dan MediumLineCNN (1x128x128, "
        f"{g['models']['MediumLineCNN']['trainable_parameters']:,} parameter). Validasi kebenaran pada 300 "
        f"sampel uji menunjukkan kesepakatan prediksi 100% di seluruh runtime dengan selisih absolut maksimum "
        f"logit FP32 sebesar {corr['max_abs_diff']:.3e} (CPU ARM64), {gcorr_s['max_abs_diff_ort_vs_pt_cuda_fp32']:.3e} "
        f"(SmallLineCNN GPU), dan {gcorr_m['max_abs_diff_ort_vs_pt_cuda_fp32']:.3e} (MediumLineCNN GPU). "
        f"Pada VM CPU ARM64, ONNX Runtime menurunkan latensi median citra tunggal SmallLineCNN dari "
        f"{pt_si['median_ms']:.4f} ms menjadi {ort_si['median_ms']:.4f} ms (speedup {cmp_si['speedup']:.3f}x) "
        f"dan mempercepat batch = 32 sebesar {cmp_bi['speedup']:.3f}x. Pada GPU {genv['gpu_name']}, "
        f"eksperimen membuktikan empat karakteristik fundamental komputasi GPU: pada beban kecil "
        f"(SmallLineCNN batch = 1), overhead peluncuran kernel dan transfer PCIe membatasi PyTorch CUDA "
        f"({sm['batch_1']['pytorch_cuda_fp32_e2e']['median_ms']:.4f} ms), sedangkan ONNX Runtime CUDA IO "
        f"Binding memangkasnya menjadi {sm['batch_1']['ort_cuda_fp32_iobinding']['median_ms']:.4f} ms "
        f"(speedup {gm['sm_b1_ort_vs_pt_dev']:.2f}x terhadap PyTorch CUDA device); peningkatan batch ke 256 "
        f"melambungkan throughput hingga {sm['batch_256']['pytorch_cuda_fp16_device']['throughput_img_s']:,.0f} "
        f"citra/detik ({gm['sm_b256_fp16_vs_cpu_tps']:.1f}x CPU); pada MediumLineCNN batch = 32, GPU mencapai "
        f"percepatan {gm['md_b32_ort_vs_cpu']:.1f}x (ORT FP32) hingga {gm['md_b32_fp16_vs_cpu']:.1f}x (FP16) "
        f"terhadap CPU Xeon; dan pada MediumLineCNN batch = 128 yang bersifat compute-bound, PyTorch CUDA "
        f"FP32 dan ONNX Runtime CUDA FP32 berkonvergensi (~{gm['md_b128_ort_vs_pt_dev']:.2f}x) sehingga "
        f"lonjakan performa berikutnya berasal dari akselerasi FP16 Tensor Core ({gm['md_b128_fp16_vs_fp32_dev']:.2f}x "
        f"lebih cepat dari FP32).",
        indent=False,
    )

    # 3. Keywords
    _add_body(
        doc,
        "GPU Computing, Convolutional Neural Network, inferensi AI, PyTorch CUDA, ONNX Runtime, "
        "CPUExecutionProvider, CUDAExecutionProvider, IO Binding, FP16 Tensor Core, latensi, throughput.",
        indent=False,
        bold_prefix="Kata Kunci: ",
    )

    # 4. Introduction
    _add_heading(doc, "1. Pendahuluan", level=1)
    _add_body(
        doc,
        "Penerapan model pembelajaran mendalam pada sistem nyata tidak hanya ditentukan oleh akurasi "
        "pelatihan, tetapi juga efisiensi eksekusi pada tahap inferensi. Model Convolutional Neural Network "
        "(CNN) harus dieksekusi berulang kali dengan batasan waktu respons (latency) dan kapasitas pemrosesan "
        "(throughput) yang ketat. Meskipun PyTorch mode eager menawarkan fleksibilitas tinggi untuk "
        "pengembangan, eksekusi imperatif operator demi operator menimbulkan overhead dispatch Python pada "
        "CPU maupun overhead peluncuran kernel pada GPU.",
    )
    _add_body(
        doc,
        "Ekspor model ke format Open Neural Network Exchange (ONNX) dan eksekusi menggunakan ONNX Runtime "
        "menjadi pendekatan standar untuk optimasi inferensi lintas perangkat keras. Dalam konteks mata kuliah "
        "GPU Computing, sangat penting untuk memahami tidak hanya bagaimana optimasi graf bekerja pada CPU, "
        "tetapi juga bagaimana perilaku eksekusi berubah secara mendasar saat dijalankan pada GPU NVIDIA "
        "nyata—termasuk pengaruh ukuran batch, transfer memori Host-to-Device/Device-to-Host (H2D/D2H) "
        "melalui bus PCIe, teknik IO Binding, sifat compute-bound versus launch-overhead-bound, serta "
        "akselerasi presisi campuran FP16 pada Tensor Core. Proyek ini mengevaluasi kedua lingkungan secara "
        "terukur, terpisah, dan dapat direproduksi.",
    )

    # 5. Background and problem statement
    _add_heading(doc, "2. Latar Belakang dan Rumusan Masalah", level=1)
    _add_body(
        doc,
        "Audit awal pada mesin virtual kerja lokal (Ubuntu ARM64) menunjukkan ketiadaan GPU NVIDIA, sehingga "
        "eksperimen pada VM tersebut secara jujur dijalankan sebagai studi optimasi runtime berbasis CPU "
        "(CPUExecutionProvider). Untuk menjawab kebutuhan analisis akselerasi GPU secara empiris tanpa "
        "membuat klaim spekulatif, eksperimen kedua dirancang dan dijalankan pada runtime GPU Google Colab "
        f"yang dilengkapi {genv['gpu_name']} (CUDA {genv['pytorch_cuda_version']}).",
    )
    _add_body(
        doc,
        "Rumusan masalah utama penelitian ini adalah: bagaimana perbandingan latensi, throughput, dan "
        "kesetaraan hasil prediksi antara PyTorch Eager dan ONNX Runtime dalam kondisi terkontrol pada "
        "eksekusi CPU ARM64 serta eksekusi GPU NVIDIA Tesla T4 (termasuk variasi ukuran model, ukuran batch, "
        "IO Binding, dan presisi FP16)?",
    )
    _add_body(doc, "Pertanyaan pendukung yang dijawab secara empiris meliputi:", indent=False)
    _add_bullet(doc, "Apakah seluruh implementasi CPU dan GPU (FP32 maupun FP16) menghasilkan prediksi kelas yang setara secara fungsional dan akurat secara numerik?")
    _add_bullet(doc, "Seberapa besar reduksi latensi dan peningkatan throughput ONNX Runtime dibandingkan PyTorch Eager pada CPU ARM64 dan GPU Tesla T4?")
    _add_bullet(doc, "Bagaimana pengaruh ukuran batch, ukuran model (32x32 vs 128x128), dan overhead transfer PCIe terhadap keuntungan penggunaan GPU?")
    _add_bullet(doc, "Kapan optimasi runtime graf (ONNX Runtime) paling berdampak dibandingkan optimasi presisi perangkat keras (FP16 Tensor Core)?")
    _add_bullet(doc, "Batasan apa saja yang mencegah generalisasi langsung hasil ini ke perangkat edge seperti NVIDIA Jetson atau dataset citra dunia nyata?")

    # 6. Project objectives
    _add_heading(doc, "3. Tujuan Proyek", level=1)
    _add_bullet(doc, "Membangun pipeline pelatihan, ekspor ONNX, validasi kebenaran otomatis, dan benchmark terkontrol yang dapat direproduksi pada CPU ARM64 dan GPU CUDA.")
    _add_bullet(doc, "Mengukur perbandingan baseline PyTorch Eager melawan ONNX Runtime pada CPUExecutionProvider dan CUDAExecutionProvider dengan batas pengukuran waktu yang eksplisit dan tersinkronisasi.")
    _add_bullet(doc, "Mengkuantifikasi dampak ukuran batch, skala model, transfer memori PCIe (end-to-end vs device-resident / IO Binding), dan akselerasi FP16 pada GPU NVIDIA Tesla T4.")
    _add_bullet(doc, "Menyajikan analisis berbasis bukti terukur dengan pemisahan tegas antara fakta empiris, penjelasan teoritis, hipotesis, dan batasan eksperimen.")

    # 7. Theoretical foundation
    _add_heading(doc, "4. Landasan Teori", level=1)
    _add_heading(doc, "4.1 Inferensi AI dan Convolutional Neural Network (CNN)", level=2)
    _add_body(
        doc,
        "Inferensi AI adalah eksekusi forward pass pada jaringan saraf terlatih untuk menghasilkan prediksi "
        "tanpa pembaruan gradien. CNN memanfaatkan lapisan konvolusi 2D, Batch Normalization, aktivasi ReLU, "
        "pooling spasial, dan lapisan linear untuk mengekstraksi fitur hierarkis dari citra (LeCun et al., "
        "1998; Ioffe & Szegedy, 2015). Operasi konvolusi pada tensor berdimensi besar memiliki tingkat "
        "paralelisme data tinggi yang sangat cocok dipetakan ke ribuan inti komputasi (CUDA cores dan Tensor "
        "Cores) pada GPU.",
    )
    _add_heading(doc, "4.2 PyTorch Eager Mode pada CPU dan CUDA", level=2)
    _add_body(
        doc,
        "PyTorch Eager mengeksekusi setiap operasi tensor secara imperatif melalui dispatcher Python-ke-C++ "
        "(Paszke et al., 2019). Pada CPU, setiap modul memicu panggilan terpisah ke kernel komputasi; pada "
        "GPU CUDA, setiap operasi memicu peluncuran kernel asinkron ke antrean stream GPU. Oleh karena itu, "
        "pengukuran waktu GPU yang valid wajib menyertakan sinkronisasi perangkat (torch.cuda.synchronize()) "
        "sebelum dan sesudah jendela pengukuran agar waktu yang dicatat mencakup penyelesaian seluruh kernel "
        "GPU, bukan sekadar waktu pengiriman instruksi dari CPU.",
    )
    _add_heading(doc, "4.3 ONNX, ONNX Runtime, Execution Providers, dan IO Binding", level=2)
    _add_body(
        doc,
        "ONNX menyediakan format graf komputasi standar terbuka, sedangkan ONNX Runtime menerapkan optimasi "
        "graf statis seperti constant folding dan operator fusion (misalnya penggabungan Conv2d+BatchNorm2d) "
        "sebelum menjalankan graf melalui Execution Provider (EP). Pada CPU, CPUExecutionProvider memakai "
        "kernel MLAS berbasis SIMD (NEON/ASIMD pada ARM64). Pada GPU NVIDIA, CUDAExecutionProvider memetakan "
        "operator ke kernel CUDA/cuDNN. Secara baku, pemanggilan session.run() menerima larik NumPy di RAM "
        "host sehingga menyertakan salinan memori Host-to-Device (H2D) dan Device-to-Host (D2H) lewat PCIe; "
        "fitur IO Binding memungkinkan tensor masukan dan keluaran diikat langsung di VRAM GPU untuk "
        "mengeliminasi salinan memori berulang.",
    )
    _add_heading(doc, "4.4 Latensi, Throughput, Launch Overhead, dan Akselerasi FP16", level=2)
    _add_body(
        doc,
        "Latensi inferensi (ms) mengukur waktu penyelesaian satu unit pemrosesan dengan median dan "
        "Interquartile Range (IQR) sebagai statistik tahan pencilan, sedangkan throughput (citra/detik) "
        "mengukur kapasitas pemrosesan total. Untuk citra tunggal (batch = 1), throughput turunan "
        "(1000 / median_ms) dibedakan secara tegas dari throughput batch berkelanjutan yang diukur langsung "
        "(total citra / total waktu). Pada GPU arsitektur Turing seperti NVIDIA Tesla T4 (Compute Capability "
        "7.5), unit Tensor Core mempercepat perkalian matriks dan konvolusi presisi setengah (FP16) secara "
        "signifikan ketika ukuran batch dan dimensi tensor cukup besar untuk memenuhi okupansi Streaming "
        "Multiprocessor (SM); sebaliknya, pada batch sangat kecil, overhead peluncuran kernel dan konversi "
        "tata letak memori dapat menutupi keuntungan FP16.",
    )

    # 8. System specifications
    _add_heading(doc, "5. Spesifikasi Sistem", level=1)
    _add_body(
        doc,
        "Eksperimen dijalankan pada dua platform terpisah yang diaudit secara independen. Hasil dari kedua "
        "platform selalu dilabeli sesuai perangkat keras masing-masing dan tidak dicampuradukkan. Tabel 1 "
        "merangkum spesifikasi terukur aktual dari VM CPU ARM64 dan runtime GPU Google Colab.",
    )
    _add_table(
        doc,
        headers=["Komponen", "Lingkungan 1: VM Lokal (CPU ARM64)", "Lingkungan 2: Google Colab (GPU CUDA)"],
        rows=[
            ["Sistem Operasi", f"{env['os']} (Kernel {env['kernel']})", genv["os"]],
            ["Arsitektur Host", env["architecture"], genv["architecture"]],
            [
                "Prosesor (CPU)",
                f"ARM {env['cpu_model']} ({env['logical_cpu_count']} logical CPU)",
                f"{genv['cpu_model']} ({genv['logical_cpu_count']} logical CPU)",
            ],
            ["Memori Host (RAM)", f"{env['ram_total_gib']:.2f} GiB total", "Standar Colab Runtime"],
            [
                "GPU & VRAM",
                "Tidak tersedia (Virtio Display; tanpa CUDA/TensorRT)",
                f"NVIDIA {genv['gpu_name']} ({genv['gpu_vram_gib']:.2f} GiB / 15.360 MiB, CC {genv['gpu_compute_capability']})",
            ],
            ["Driver / CUDA / cuDNN", "nvidia-smi & nvcc tidak tersedia", f"Driver 580.82.07 / CUDA {genv['pytorch_cuda_version']} / cuDNN {genv['cudnn_version']}"],
            ["Versi Python", env["python_version"], genv["python_version"]],
            ["PyTorch", f"{env['pytorch_version']} (CUDA: False)", f"{genv['pytorch_version']} (CUDA: True)"],
            ["ONNX / ONNX Runtime", f"ONNX {env['onnx_version']} / ORT {env['onnxruntime_version']}", f"ONNX {genv['onnx_version']} / ORT {genv['onnxruntime_version']}"],
            ["Execution Provider Aktif", ", ".join(env["onnxruntime_active_providers"]), "CUDAExecutionProvider (fallback: CPUExecutionProvider)"],
        ],
        caption="Tabel 1. Spesifikasi Perangkat Keras dan Perangkat Lunak Kedua Lingkungan Eksperimen",
        font_size=9.5,
    )

    # 9. Dataset and model design
    _add_heading(doc, "6. Desain Dataset dan Model", level=1)
    _add_body(
        doc,
        f"Seluruh eksperimen menggunakan dataset sintetis 3 kelas (garis vertikal, horizontal, dan diagonal) "
        f"yang dibangkitkan deterministik dengan seed = {tr['dataset']['seed']} (1.200 sampel latih dan 300 "
        f"sampel uji held-out yang terpisah, noise Gaussian std = {tr['dataset']['noise_std']}). Dataset "
        f"sintetis ini dirancang khusus untuk mengontrol dimensi masukan dan keterulangan benchmark; akurasi "
        f"100% pada dataset sintetis tidak merepresentasikan kualitas klasifikasi pada citra dunia nyata.",
    )
    _add_body(
        doc,
        f"Dua model CNN diuji agar kontras antara beban ringan dan beban komputasi berat pada GPU terlihat "
        f"secara nyata: (1) SmallLineCNN ({tr['trainable_parameters']:,} parameter, masukan 1x32x32, 3 blok "
        f"Conv2d+BatchNorm2d+ReLU dengan kanal 16-32-64, MaxPool2d, AdaptiveAvgPool2d, dan kepala klasifikasi "
        f"64->32->3) yang dijalankan pada VM CPU ARM64 dan Colab Tesla T4; serta (2) MediumLineCNN "
        f"({g['models']['MediumLineCNN']['trainable_parameters']:,} parameter, masukan 1x128x128, 4 blok "
        f"Conv2d+BatchNorm2d+ReLU dengan kanal 32-64-128-256, kepala 256->64->3) yang dijalankan pada Colab "
        f"Tesla T4 untuk mengevaluasi skalabilitas GPU ketika ukuran peta fitur dan FLOP meningkat drastis. "
        f"Kedua model dilatih satu kali dengan Adam (lr = 1e-3, CrossEntropyLoss) dan diekspor ke ONNX opset "
        f"{ox['opset_version']} dengan sumbu batch dinamis.",
    )

    # 10. Experimental methodology
    _add_heading(doc, "7. Metodologi Eksperimen", level=1)
    _add_body(
        doc,
        "Pengukuran performa dirancang secara terkontrol dengan prinsip fair benchmarking. Pada VM CPU ARM64, "
        f"kedua runtime memakai 4 thread identik, 20 warm-up per ronde, {proto['rounds']} ronde independen "
        "dengan urutan eksekusi bergantian, serta isolasi siklus hidup sesi runtime per ronde di luar jendela "
        "waktu untuk mencegah kontensi antara thread pool OpenMP PyTorch dan spinning pool ONNX Runtime.",
    )
    _add_body(
        doc,
        "Pada Google Colab NVIDIA Tesla T4, setiap pemanggilan berwaktu menggunakan time.perf_counter() yang "
        "diapit torch.cuda.synchronize() sebelum dan sesudah inferensi (serta io_binding.synchronize_outputs() "
        "untuk ORT IO Binding) selama 5 ronde independen dengan 20 iterasi warm-up per ronde dan pergantian "
        "urutan eksekusi antar ronde. Untuk memisahkan overhead komunikasi bus PCIe dari komputasi murni GPU, "
        "pengukuran dibagi menjadi dua batas waktu: (a) End-to-End (E2E), yang mencakup salinan input dari "
        "RAM host ke VRAM GPU (H2D), eksekusi kernel GPU, dan salinan output kembali ke RAM host (D2H); serta "
        "(b) Device-Resident / IO Binding, di mana tensor sudah berada di VRAM GPU sehingga mengisolasi waktu "
        "peluncuran dan eksekusi kernel GPU. Pengujian mencakup batch = 1, 32, 256 untuk SmallLineCNN dan "
        "batch = 1, 32, 128 untuk MediumLineCNN.",
    )

    # 11. Baseline implementation
    _add_heading(doc, "8. Implementasi Baseline (PyTorch Eager CPU & CUDA)", level=1)
    _add_body(
        doc,
        "Baseline CPU diimplementasikan pada src/baseline.py (PyTorchBaseline) dengan model.eval(), "
        "torch.inference_mode(), dan torch.set_num_threads(4). Pada eksperimen GPU Google Colab "
        "(colab/gpu_benchmark_colab.ipynb), baseline GPU PyTorch Eager dijalankan dalam tiga varian terukur: "
        "PyTorch CUDA FP32 End-to-End (memindahkan input NumPy ke CUDA lalu menyalin output ke CPU), PyTorch "
        "CUDA FP32 Device-Resident (input sudah berada di VRAM), serta varian presisi setengah PyTorch CUDA "
        "FP16 Device-Resident (.half()) untuk mengevaluasi akselerasi Tensor Core Tesla T4, ditambah referensi "
        "PyTorch CPU pada prosesor Xeon host Colab yang sama.",
    )

    # 12. Candidate optimized implementation
    _add_heading(doc, "9. Implementasi Kandidat Teroptimasi (ONNX Runtime CPU & CUDA)", level=1)
    _add_body(
        doc,
        "Model terlatih yang sama diekspor ke ONNX opset 18 dengan dimensi batch dinamis dan diverifikasi "
        "melalui onnx.checker.check_model. Pada VM ARM64 (src/optimized.py), ONNX Runtime dijalankan melalui "
        "CPUExecutionProvider dengan ORT_ENABLE_ALL dan 4 thread intra-op. Pada Google Colab Tesla T4, "
        "ONNX Runtime GPU (onnxruntime-gpu 1.32.0) dijalankan melalui CUDAExecutionProvider dengan optimasi "
        "graf ORT_ENABLE_ALL dalam dua mode: (1) mode standar session.run() dengan input/output NumPy host "
        "(E2E), dan (2) mode IO Binding (run_with_iobinding dengan OrtValue teralokasi di perangkat CUDA 0) "
        "untuk menghilangkan salinan H2D/D2H berulang.",
    )

    # 13. Correctness validation
    _add_heading(doc, "10. Validasi Kebenaran dan Kesetaraan Hasil", level=1)
    _add_body(
        doc,
        "Validasi kebenaran dijalankan pada seluruh 300 sampel uji held-out sebelum pengukuran benchmark "
        "diterima. Selisih numerik FP32 sekitar 10^-6 antar runtime merupakan konsekuensi wajar dari "
        "penggabungan operator (Conv+BatchNorm folding) dan urutan akumulasi floating-point paralel pada "
        "SIMD CPU maupun kernel cuDNN GPU. Pada varian FP16, selisih logit berada pada kisaran 10^-3 karena "
        "presisi mantisa 10-bit FP16 lebih rendah dibanding 23-bit FP32, namun kesepakatan prediksi kelas "
        "(argmax) tetap mencapai 100% (300/300) pada kedua model.",
    )
    _add_table(
        doc,
        headers=["Lingkungan & Model", "Pasangan Perbandingan", "Kesepakatan Kelas", "Max Abs Diff Logit", "Status"],
        rows=[
            [
                "VM ARM64 — SmallLineCNN",
                "ORT CPU FP32 vs PyTorch CPU FP32",
                f"{corr['prediction_agreement_count']}/300 (100%)",
                f"{corr['max_abs_diff']:.3e}",
                "Lulus (allclose 1e-4)",
            ],
            [
                "Colab T4 — SmallLineCNN",
                "ORT CUDA FP32 vs PyTorch CUDA FP32",
                f"{gcorr_s['agreement_ort_vs_pt_cuda_fp32']}/300 (100%)",
                f"{gcorr_s['max_abs_diff_ort_vs_pt_cuda_fp32']:.3e}",
                "Lulus (allclose 1e-4)",
            ],
            [
                "Colab T4 — SmallLineCNN",
                "PyTorch CUDA FP16 vs CUDA FP32",
                f"{gcorr_s['agreement_fp16_vs_pt_cuda_fp32']}/300 (100%)",
                f"{gcorr_s['max_abs_diff_fp16_vs_pt_cuda_fp32']:.3e}",
                "Setara (kelas 100%)",
            ],
            [
                "Colab T4 — MediumLineCNN",
                "ORT CUDA FP32 vs PyTorch CUDA FP32",
                f"{gcorr_m['agreement_ort_vs_pt_cuda_fp32']}/300 (100%)",
                f"{gcorr_m['max_abs_diff_ort_vs_pt_cuda_fp32']:.3e}",
                "Lulus (allclose 1e-4)",
            ],
            [
                "Colab T4 — MediumLineCNN",
                "PyTorch CUDA FP16 vs CUDA FP32",
                f"{gcorr_m['agreement_fp16_vs_pt_cuda_fp32']}/300 (100%)",
                f"{gcorr_m['max_abs_diff_fp16_vs_pt_cuda_fp32']:.3e}",
                "Setara (kelas 100%)",
            ],
        ],
        caption="Tabel 2. Hasil Validasi Kebenaran dan Kesetaraan Numerik pada CPU ARM64 dan GPU Tesla T4",
        font_size=9.5,
    )

    # 14. Benchmark results
    _add_heading(doc, "11. Hasil Benchmark", level=1)
    _add_heading(doc, "11.1 Hasil Eksperimen 1: Optimasi Runtime CPU (VM Linux ARM64)", level=2)
    _add_body(
        doc,
        "Tabel 3 dan Tabel 4 merangkum hasil benchmark aktual pada VM ARM Neoverse-N1 (4 thread), sedangkan "
        "Tabel 5 menunjukkan konsistensi latensi median citra tunggal lintas lima ronde independen.",
    )
    _add_table(
        doc,
        headers=["Rezim & Implementasi (VM ARM64)", "Median (ms)", "Mean (ms)", "IQR (ms)", "Min / Max (ms)", "Throughput (citra/detik)"],
        rows=[
            [
                "Batch=1: PyTorch Eager CPU",
                f"{pt_si['median_ms']:.4f}",
                f"{pt_si['mean_ms']:.4f}",
                f"{pt_si['iqr_ms']:.4f}",
                f"{pt_si['min_ms']:.4f} / {pt_si['max_ms']:.4f}",
                f"{pt_si['derived_throughput_img_s']:,.2f}*",
            ],
            [
                "Batch=1: ONNX Runtime CPU",
                f"{ort_si['median_ms']:.4f}",
                f"{ort_si['mean_ms']:.4f}",
                f"{ort_si['iqr_ms']:.4f}",
                f"{ort_si['min_ms']:.4f} / {ort_si['max_ms']:.4f}",
                f"{ort_si['derived_throughput_img_s']:,.2f}*",
            ],
            [
                "Batch=32: PyTorch Eager CPU",
                f"{pt_bi['median_ms']:.4f}",
                f"{pt_bi['mean_ms']:.4f}",
                f"{pt_bi['iqr_ms']:.4f}",
                f"{pt_bi['min_ms']:.4f} / {pt_bi['max_ms']:.4f}",
                f"{pt_bi['sustained_throughput_img_s']:,.2f}**",
            ],
            [
                "Batch=32: ONNX Runtime CPU",
                f"{ort_bi['median_ms']:.4f}",
                f"{ort_bi['mean_ms']:.4f}",
                f"{ort_bi['iqr_ms']:.4f}",
                f"{ort_bi['min_ms']:.4f} / {ort_bi['max_ms']:.4f}",
                f"{ort_bi['sustained_throughput_img_s']:,.2f}**",
            ],
        ],
        caption="Tabel 3. Hasil Benchmark CPU ARM64 — SmallLineCNN (*throughput turunan 1000/median_ms; **throughput batch berkelanjutan)",
        font_size=9.5,
    )
    _add_table(
        doc,
        headers=["Rezim Pengujian (VM ARM64)", "Speedup (x)", "Reduksi Latensi (%)", "Peningkatan Throughput (%)"],
        rows=[
            ["Citra Tunggal (Batch = 1)", f"{cmp_si['speedup']:.3f}x", f"{cmp_si['latency_reduction_pct']:.2f}%", f"{cmp_si['throughput_improvement_pct']:.2f}%"],
            ["Batch Berkelanjutan (Batch = 32)", f"{cmp_bi['speedup']:.3f}x", f"{cmp_bi['latency_reduction_pct']:.2f}%", f"{cmp_bi['throughput_improvement_pct']:.2f}%"],
        ],
        caption="Tabel 4. Perbandingan Performa ONNX Runtime CPU terhadap PyTorch Eager CPU pada VM ARM64",
    )

    round_map: Dict[int, Dict[str, Any]] = {}
    for row in data["single_rounds"]:
        round_map.setdefault(int(row["round"]), {})[row["implementation"]] = row
    round_rows = []
    for r_num in sorted(round_map.keys()):
        r_pt = round_map[r_num]["pytorch_eager"]
        r_ort = round_map[r_num]["onnxruntime_cpu"]
        sp = float(r_pt["median_ms"]) / float(r_ort["median_ms"])
        round_rows.append(
            [
                f"Ronde {r_num}",
                f"{float(r_pt['median_ms']):.4f}",
                f"{float(r_pt['iqr_ms']):.4f}",
                f"{float(r_ort['median_ms']):.4f}",
                f"{float(r_ort['iqr_ms']):.4f}",
                f"{sp:.3f}x",
            ]
        )
    _add_table(
        doc,
        headers=["Ronde", "PyTorch Median (ms)", "PyTorch IQR (ms)", "ORT Median (ms)", "ORT IQR (ms)", "Speedup Ronde"],
        rows=round_rows,
        caption="Tabel 5. Konsistensi Latensi Median Citra Tunggal Antar Ronde pada VM ARM64",
    )

    _add_figure(
        doc,
        FIGURES_DIR / "latency_comparison.png",
        "Gambar 1. Latensi median inferensi citra tunggal (batch = 1) pada VM CPU ARM64 dengan error bar IQR (Q25–Q75).",
        width_inches=5.2,
    )
    _add_figure(
        doc,
        FIGURES_DIR / "throughput_comparison.png",
        "Gambar 2. Perbandingan throughput turunan (batch = 1) dan throughput berkelanjutan (batch = 32) pada VM CPU ARM64.",
        width_inches=5.8,
    )
    _add_figure(
        doc,
        FIGURES_DIR / "round_variability.png",
        "Gambar 3. Konsistensi latensi median inferensi citra tunggal lintas lima ronde pada VM CPU ARM64.",
        width_inches=5.4,
    )

    _add_heading(doc, "11.2 Hasil Eksperimen 2: Akselerasi dan Optimasi GPU (Google Colab NVIDIA Tesla T4)", level=2)
    _add_body(
        doc,
        "Tabel 6 dan Tabel 7 menyajikan hasil pengukuran tersinkronisasi pada NVIDIA Tesla T4 untuk "
        "SmallLineCNN (1x32x32) dan MediumLineCNN (1x128x128) beserta referensi PyTorch CPU pada host Xeon "
        "Colab yang sama. Tabel 8 merangkum metrik perbandingan utama dari eksperimen GPU.",
    )

    impl_labels = {
        "pytorch_cpu_fp32": "PyTorch CPU FP32 (Xeon)",
        "pytorch_cuda_fp32_e2e": "PyTorch CUDA FP32 (E2E)",
        "pytorch_cuda_fp32_device": "PyTorch CUDA FP32 (Device)",
        "pytorch_cuda_fp16_device": "PyTorch CUDA FP16 (Device)",
        "ort_cuda_fp32_e2e": "ORT CUDA FP32 (E2E)",
        "ort_cuda_fp32_iobinding": "ORT CUDA FP32 (IO Binding)",
    }

    rows_t6 = []
    for bs in (1, 32, 256):
        bdict = sm[f"batch_{bs}"]
        for key, lbl in impl_labels.items():
            if key not in bdict:
                continue
            v = bdict[key]
            rows_t6.append(
                [
                    f"B={bs} | {lbl}",
                    f"{v['median_ms']:.4f}",
                    f"{v['iqr_ms']:.4f}",
                    f"{v['throughput_img_s']:,.1f}",
                ]
            )
    _add_table(
        doc,
        headers=["Batch & Implementasi (SmallLineCNN 32x32)", "Median (ms)", "IQR (ms)", "Throughput (citra/detik)"],
        rows=rows_t6,
        caption="Tabel 6. Hasil Benchmark SmallLineCNN pada Google Colab NVIDIA Tesla T4 (batch = 1, 32, 256)",
        font_size=9.0,
    )

    rows_t7 = []
    for bs in (1, 32, 128):
        bdict = md[f"batch_{bs}"]
        for key, lbl in impl_labels.items():
            if key not in bdict:
                continue
            v = bdict[key]
            rows_t7.append(
                [
                    f"B={bs} | {lbl}",
                    f"{v['median_ms']:.4f}",
                    f"{v['iqr_ms']:.4f}",
                    f"{v['throughput_img_s']:,.1f}",
                ]
            )
    _add_table(
        doc,
        headers=["Batch & Implementasi (MediumLineCNN 128x128)", "Median (ms)", "IQR (ms)", "Throughput (citra/detik)"],
        rows=rows_t7,
        caption="Tabel 7. Hasil Benchmark MediumLineCNN pada Google Colab NVIDIA Tesla T4 (batch = 1, 32, 128)",
        font_size=9.0,
    )

    _add_table(
        doc,
        headers=["Perbandingan Kunci (Tesla T4)", "Rasio Speedup / Perubahan", "Makna Teknis Utama"],
        rows=[
            [
                "SmallLineCNN B=1: ORT CUDA IOB vs PT CUDA Dev",
                f"{gm['sm_b1_ort_vs_pt_dev']:.2f}x ({sm['batch_1']['pytorch_cuda_fp32_device']['median_ms']:.3f} -> {sm['batch_1']['ort_cuda_fp32_iobinding']['median_ms']:.3f} ms)",
                "ORT mengurangi overhead dispatch peluncuran kernel pada model kecil",
            ],
            [
                "SmallLineCNN B=32: ORT CUDA IOB vs PT CPU Xeon",
                f"{gm['sm_b32_ort_vs_cpu_tps']:.1f}x throughput ({sm['batch_32']['pytorch_cpu_fp32']['throughput_img_s']:,.0f} -> {sm['batch_32']['ort_cuda_fp32_iobinding']['throughput_img_s']:,.0f} img/s)",
                "Paralelisme batch GPU melampaui overhead peluncuran kernel secara drastis",
            ],
            [
                "SmallLineCNN B=256: PT CUDA FP16 vs PT CPU Xeon",
                f"{gm['sm_b256_fp16_vs_cpu_tps']:.1f}x throughput ({sm['batch_256']['pytorch_cuda_fp16_device']['throughput_img_s']:,.0f} img/s)",
                "Tensor Core FP16 aktif optimal pada batch besar (1,34x di atas FP32)",
            ],
            [
                "MediumLineCNN B=1: ORT CUDA IOB vs PT CPU Xeon",
                f"{gm['md_b1_ort_vs_cpu']:.1f}x ({md['batch_1']['pytorch_cpu_fp32']['median_ms']:.2f} -> {md['batch_1']['ort_cuda_fp32_iobinding']['median_ms']:.3f} ms)",
                "Pada citra 128x128, GPU unggul jauh bahkan pada batch = 1",
            ],
            [
                "MediumLineCNN B=32: PT CUDA FP16 vs PT CPU Xeon",
                f"{gm['md_b32_fp16_vs_cpu']:.1f}x ({md['batch_32']['pytorch_cpu_fp32']['median_ms']:.1f} -> {md['batch_32']['pytorch_cuda_fp16_device']['median_ms']:.2f} ms)",
                "Lonjakan masif komputasi paralel GPU pada beban konvolusi menengah",
            ],
            [
                "MediumLineCNN B=128: ORT IOB vs PT CUDA Dev (FP32)",
                f"{gm['md_b128_ort_vs_pt_dev']:.2f}x ({md['batch_128']['pytorch_cuda_fp32_device']['median_ms']:.2f} vs {md['batch_128']['ort_cuda_fp32_iobinding']['median_ms']:.2f} ms)",
                "Konvergensi compute-bound: kedua runtime memanggil kernel cuDNN FP32 serupa",
            ],
            [
                "MediumLineCNN B=128: PT CUDA FP16 vs PT CUDA FP32",
                f"{gm['md_b128_fp16_vs_fp32_dev']:.2f}x ({md['batch_128']['pytorch_cuda_fp32_device']['median_ms']:.2f} -> {md['batch_128']['pytorch_cuda_fp16_device']['median_ms']:.2f} ms)",
                "Akselerasi Tensor Core FP16 menjadi penentu utama saat beban compute-bound",
            ],
        ],
        caption="Tabel 8. Ringkasan Metrik Perbandingan Kunci Eksperimen GPU NVIDIA Tesla T4",
        font_size=9.2,
    )

    _add_figure(
        doc,
        FIGURES_DIR / "gpu_small_batch_scaling.png",
        "Gambar 4. Skalabilitas throughput SmallLineCNN (32x32) lintas ukuran batch (1, 32, 256) pada Google Colab Tesla T4 (skala logaritmik).",
        width_inches=5.9,
    )
    _add_figure(
        doc,
        FIGURES_DIR / "gpu_medium_comparison.png",
        "Gambar 5. Performa MediumLineCNN (128x128) pada Tesla T4: dominasi GPU atas CPU di batch = 32 (kiri) serta konvergensi FP32 dan lonjakan FP16 Tensor Core di batch = 128 (kanan).",
        width_inches=6.0,
    )
    _add_figure(
        doc,
        FIGURES_DIR / "gpu_e2e_vs_device_overhead.png",
        "Gambar 6. Perbandingan latensi End-to-End (mencakup transfer PCIe H2D/D2H) melawan Device-Resident / IO Binding pada Tesla T4.",
        width_inches=5.9,
    )

    # 15. Performance analysis and discussion
    _add_heading(doc, "12. Analisis Performa dan Pembahasan", level=1)
    _add_body(
        doc,
        "Gabungan eksperimen CPU ARM64 dan GPU NVIDIA Tesla T4 mengungkapkan lima temuan teknis utama yang "
        "saling melengkapi dalam disiplin GPU Computing:",
        indent=False,
    )
    _add_body(
        doc,
        f"Pada VM ARM64, ONNX Runtime (CPUExecutionProvider) mencapai speedup {cmp_si['speedup']:.3f}x pada "
        f"batch = 1 dan {cmp_bi['speedup']:.3f}x pada batch = 32. Penurunan rasio speedup saat batch dinaikkan "
        "menunjukkan bahwa pada model CNN sangat kecil (25.587 parameter, 32x32), PyTorch Eager di batch = 1 "
        "didominasi overhead interpretasi Python dan dispatch operator, sedangkan ONNX Runtime mengeksekusi "
        "graf terfusi (Conv+BatchNorm) langsung di C++ memakai kernel SIMD MLAS ARM64.",
        bold_prefix="1. Dominasi Overhead Dispatch pada CPU (VM ARM64): ",
    )
    _add_body(
        doc,
        f"Pada SmallLineCNN batch = 1, PyTorch CUDA E2E ({sm['batch_1']['pytorch_cuda_fp32_e2e']['median_ms']:.4f} ms) "
        f"hanya 1,12x lebih cepat daripada PyTorch CPU Xeon ({sm['batch_1']['pytorch_cpu_fp32']['median_ms']:.4f} ms), "
        f"dan bahkan lebih lambat daripada ONNX Runtime CPU pada VM ARM64 ({ort_si['median_ms']:.4f} ms). Hal ini "
        "membuktikan secara empiris bahwa untuk beban kerja yang terlalu kecil, GPU tidak otomatis lebih cepat "
        "karena overhead peluncuran kernel CUDA, transfer memori PCIe, dan rendahnya pemanfaatan core GPU "
        "(low SM occupancy). Namun, ONNX Runtime CUDA IO Binding tetap mampu memangkas latensi GPU batch = 1 "
        f"sebesar {gm['sm_b1_ort_vs_pt_dev']:.2f}x terhadap PyTorch CUDA device karena fusi graf mengurangi "
        "jumlah peluncuran kernel per inferensi.",
        bold_prefix="2. Mengapa GPU Bisa Tidak Optimal pada Beban Kecil (Launch-Overhead Bound): ",
    )
    _add_body(
        doc,
        f"Begitu ukuran batch dinaikkan dari 1 ke 32 pada SmallLineCNN, latensi median PyTorch CUDA device "
        f"hampir tidak berubah ({sm['batch_1']['pytorch_cuda_fp32_device']['median_ms']:.4f} ms vs "
        f"{sm['batch_32']['pytorch_cuda_fp32_device']['median_ms']:.4f} ms) sehingga throughput melonjak "
        f"lebih dari 29 kali lipat. Pada batch = 256, throughput mencapai "
        f"{sm['batch_256']['ort_cuda_fp32_iobinding']['throughput_img_s']:,.0f} citra/detik (ORT FP32) dan "
        f"{sm['batch_256']['pytorch_cuda_fp16_device']['throughput_img_s']:,.0f} citra/detik (PT FP16). "
        f"Pada MediumLineCNN (128x128) dengan beban FLOP jauh lebih besar, GPU mendominasi CPU bahkan sejak "
        f"batch = 1 ({gm['md_b1_ort_vs_cpu']:.1f}x) dan melebar hingga {gm['md_b32_ort_vs_cpu']:.1f}x (FP32) "
        f"serta {gm['md_b32_fp16_vs_cpu']:.1f}x (FP16) pada batch = 32.",
        bold_prefix="3. Titik Balik Skalabilitas Paralelisme GPU: ",
    )
    _add_body(
        doc,
        f"Pada MediumLineCNN batch = 128, latensi PyTorch CUDA FP32 device "
        f"({md['batch_128']['pytorch_cuda_fp32_device']['median_ms']:.2f} ms) dan ONNX Runtime CUDA FP32 IO "
        f"Binding ({md['batch_128']['ort_cuda_fp32_iobinding']['median_ms']:.2f} ms) hampir identik "
        f"(rasio {gm['md_b128_ort_vs_pt_dev']:.2f}x). Penjelasan teoritisnya adalah pada rezim fully "
        "compute-bound / memory-bandwidth-bound, sebagian besar waktu dihabiskan di dalam kernel konvolusi "
        "cuDNN FP32 yang identik pada kedua runtime sehingga optimasi dispatch host tidak lagi dominan. Pada "
        "titik inilah pengurangan presisi ke FP16 Tensor Core memberikan lompatan performa berikutnya: "
        f"latensi turun drastis menjadi {md['batch_128']['pytorch_cuda_fp16_device']['median_ms']:.2f} ms "
        f"(speedup {gm['md_b128_fp16_vs_fp32_dev']:.2f}x atas FP32). Sebaliknya, pada batch = 1, FP16 tercatat "
        f"lebih lambat dari FP32 ({sm['batch_1']['pytorch_cuda_fp16_device']['median_ms']:.4f} vs "
        f"{sm['batch_1']['pytorch_cuda_fp32_device']['median_ms']:.4f} ms pada SmallLineCNN; "
        f"{md['batch_1']['pytorch_cuda_fp16_device']['median_ms']:.4f} vs "
        f"{md['batch_1']['pytorch_cuda_fp32_device']['median_ms']:.4f} ms pada MediumLineCNN), suatu temuan "
        "negatif yang jujur karena ukuran matriks batch = 1 terlalu kecil untuk menjenuhkan tile Tensor Core.",
        bold_prefix="4. Konvergensi Compute-Bound FP32 dan Peran FP16 Tensor Core: ",
    )
    _add_body(
        doc,
        f"Perbandingan mode End-to-End melawan Device-Resident / IO Binding (Gambar 6) mengkuantifikasi biaya "
        f"bus PCIe secara langsung. Pada SmallLineCNN batch = 256, salinan H2D/D2H menambah penalti "
        f"{gm['sm_b256_pcie_pt_pct']:.1f}% pada PyTorch CUDA ({sm['batch_256']['pytorch_cuda_fp32_device']['median_ms']:.3f} "
        f"-> {sm['batch_256']['pytorch_cuda_fp32_e2e']['median_ms']:.3f} ms). Sebaliknya, pada MediumLineCNN "
        f"batch = 128 di mana waktu komputasi kernel mencapai ~33 ms, overhead PCIe hanya sekitar "
        f"{gm['md_b128_pcie_pt_pct']:.1f}%. Hal ini menegaskan pentingnya meminimalkan transfer host-device "
        "terutama untuk pipeline inferensi berlatensi sub-milidetik.",
        bold_prefix="5. Kuantifikasi Overhead Transfer Memori PCIe: ",
    )

    # 16. Limitations
    _add_heading(doc, "13. Batasan Eksperimen", level=1)
    _add_bullet(
        doc,
        "Dataset pola garis sintetis dirancang untuk eksperimen inferensi terkontrol; akurasi 100% pada "
        "300 sampel uji tidak boleh diinterpretasikan sebagai bukti kemampuan klasifikasi pada citra dunia nyata.",
        bold_prefix="Dataset Sintetis: ",
    )
    _add_bullet(
        doc,
        "Meskipun TensorrtExecutionProvider terdeteksi tersedia pada instalasi onnxruntime-gpu Colab, "
        "eksperimen ini belum menjalankan kompilasi engine TensorRT maupun kuantisasi INT8 dengan kalibrasi.",
        bold_prefix="Belum Mencakup TensorRT dan INT8: ",
    )
    _add_bullet(
        doc,
        "Kedua lingkungan eksperimen berjalan pada mesin virtual cloud (Oracle Cloud ARM64 dan Google Colab "
        "Tesla T4 bersama). Variasi kecil antar ronde atau ekor latensi (tail latency) dapat dipengaruhi "
        "aktivitas hypervisor dan thermal clock boost GPU.",
        bold_prefix="Lingkungan Virtualisasi Cloud: ",
    )
    _add_bullet(
        doc,
        "Hasil pada Tesla T4 (GPU server PCIe 70W, memori GDDR6 diskrit) tidak dapat digeneralisasikan "
        "langsung ke perangkat edge seperti NVIDIA Jetson (memori terpadu/unified memory, batas daya 7W–25W, "
        "arsitektur Ampere/Orin atau Maxwell/Nano) tanpa pengujian ulang di perangkat target.",
        bold_prefix="Generalisasi ke Perangkat Edge (NVIDIA Jetson): ",
    )

    # 17. Conclusion and future work
    _add_heading(doc, "14. Kesimpulan dan Saran Pengembangan", level=1)
    _add_body(
        doc,
        f"Proyek ini berhasil mengevaluasi optimasi inferensi CNN secara terkontrol dan dapat direproduksi "
        f"pada dua platform berbeda dengan kesetaraan prediksi 100% di seluruh konfigurasi. Pada VM CPU "
        f"ARM64, ONNX Runtime (CPUExecutionProvider) memberikan percepatan {cmp_si['speedup']:.3f}x (batch = 1) "
        f"dan {cmp_bi['speedup']:.3f}x (batch = 32) terhadap PyTorch Eager. Pada Google Colab NVIDIA Tesla T4, "
        f"ONNX Runtime CUDAExecutionProvider + IO Binding unggul signifikan pada rezim launch-overhead-bound "
        f"(hingga {gm['sm_b1_ort_vs_pt_dev']:.2f}x di SmallLineCNN batch = 1), sedangkan peningkatan ukuran "
        f"batch dan beban model memperlihatkan dominasi komputasi paralel GPU hingga {gm['md_b32_ort_vs_cpu']:.1f}x "
        f"(FP32) dan {gm['md_b32_fp16_vs_cpu']:.1f}x (FP16) atas CPU Xeon, serta konvergensi FP32 pada rezim "
        f"compute-bound (MediumLineCNN batch = 128) di mana akselerasi FP16 Tensor Core menghadirkan tambahan "
        f"percepatan {gm['md_b128_fp16_vs_fp32_dev']:.2f}x.",
    )
    _add_body(
        doc,
        "Pengembangan lanjutan yang disarankan meliputi: (1) pengujian TensorrtExecutionProvider (FP16 dan "
        "INT8 terkalibrasi) serta perbandingan dengan torch.compile / CUDA Graphs; (2) pengujian pada "
        "perangkat edge NVIDIA Jetson dengan pengukuran konsumsi daya (watt) dan efisiensi energi "
        "(citra/joule); serta (3) evaluasi pada arsitektur CNN skala produksi (mis. MobileNetV3 atau ResNet-50) "
        "dengan dataset citra nyata.",
    )

    # 18. References
    _add_heading(doc, "15. Daftar Pustaka", level=1)
    refs = [
        "Ioffe, S., & Szegedy, C. (2015). Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift. Proceedings of the 32nd International Conference on Machine Learning (ICML), PMLR 37, 448–456. https://proceedings.mlr.press/v37/ioffe15.html",
        "LeCun, Y., Bottou, L., Bengio, Y., & Haffner, P. (1998). Gradient-Based Learning Applied to Document Recognition. Proceedings of the IEEE, 86(11), 2278–2324. https://doi.org/10.1109/5.726791",
        "NVIDIA Corporation. (2018). NVIDIA Turing GPU Architecture Whitepaper (Tesla T4 & Tensor Cores). https://images.nvidia.com/aem-dam/en-zz/Solutions/design-visualization/technologies/turing-architecture/NVIDIA-Turing-Architecture-Whitepaper.pdf",
        "NVIDIA Corporation. (2025). CUDA C++ Programming Guide: Asynchronous Concurrent Execution and Best Practices. https://docs.nvidia.com/cuda/cuda-c-programming-guide/",
        "ONNX Contributors. (2025). Open Neural Network Exchange (ONNX) Specification and Documentation. Linux Foundation AI & Data. https://onnx.ai/onnx/",
        "ONNX Runtime Developers. (2025). ONNX Runtime Documentation: Execution Providers, CUDA EP, and IO Binding. Microsoft. https://onnxruntime.ai/docs/",
        "Paszke, A., Gross, S., Massa, F., Lerer, A., Bradbury, J., Chanan, G., Killeen, T., Lin, Z., Gimelshein, N., Antiga, L., Desmaison, A., Kopf, A., Yang, E., DeVito, Z., Raison, M., Tejani, A., Chilamkurthy, S., Steiner, B., Fang, L., Bai, J., & Chintala, S. (2019). PyTorch: An Imperative Style, High-Performance Deep Learning Library. Advances in Neural Information Processing Systems (NeurIPS 32), 8024–8035. https://papers.nips.cc/paper/2019/hash/bdbca288fee7f92f2bfa9f7012727740-Abstract.html",
        "PyTorch Contributors. (2025). PyTorch Documentation: CUDA Semantics, torch.onnx, and Performance Tuning Guide. Linux Foundation. https://pytorch.org/docs/stable/notes/cuda.html",
    ]
    for ref in refs:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.line_spacing = 1.5
        p.paragraph_format.left_indent = Cm(1.0)
        p.paragraph_format.first_line_indent = Cm(-1.0)
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(4)
        r = p.add_run(ref)
        _style_run(r, size_pt=12)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_path))


def build_experiment_summary(data: Dict[str, Any], out_path: Path) -> None:
    """Document 2: 02_ringkasan_eksperimen.docx (concise 3-4 pages covering CPU + GPU for class presentation)."""
    b = data["benchmark"]
    g = data["gpu"]
    gm = _gpu_derived_metrics(g)

    env = b["environment"]
    genv = g["environment"]
    corr = b["correctness"]
    gcorr_s = g["correctness"]["SmallLineCNN"]
    gcorr_m = g["correctness"]["MediumLineCNN"]
    si = b["single_image"]
    bi = b["batch_inference"]
    sm = g["benchmarks"]["SmallLineCNN"]
    md = g["benchmarks"]["MediumLineCNN"]

    doc = _create_academic_doc()

    _add_title(
        doc,
        "Ringkasan Eksperimen: Optimasi Inferensi CNN Menggunakan ONNX Runtime (CPU ARM64 & GPU NVIDIA Tesla T4)",
        "Ringkasan Presentasi Proyek Mata Kuliah GPU Computing",
    )

    _add_heading(doc, "1. Permasalahan dan Tujuan", level=1)
    _add_body(
        doc,
        "Proyek ini membandingkan performa inferensi dan kesetaraan hasil prediksi antara PyTorch Eager "
        "dan ONNX Runtime pada beban klasifikasi citra CNN di dua lingkungan nyata: (1) VM Linux ARM64 "
        "tanpa GPU (CPUExecutionProvider), dan (2) Google Colab dengan GPU NVIDIA Tesla T4 "
        "(CUDAExecutionProvider, IO Binding, serta perbandingan FP32 vs FP16 Tensor Core). Tujuannya adalah "
        "mengukur secara objektif kapan optimasi graf runtime, skalabilitas batch, pengurangan overhead PCIe, "
        "dan akselerasi presisi FP16 memberikan peningkatan performa terbesar tanpa mengorbankan kebenaran prediksi.",
    )

    _add_heading(doc, "2. Metodologi dan Lingkungan Sistem", level=1)
    _add_table(
        doc,
        headers=["Aspek", "Eksperimen 1: VM Lokal (CPU)", "Eksperimen 2: Google Colab (GPU)"],
        rows=[
            ["Perangkat Keras", f"ARM {env['cpu_model']} (4 vCPU), RAM {env['ram_total_gib']:.1f} GiB", f"NVIDIA {genv['gpu_name']} ({genv['gpu_vram_gib']:.2f} GiB VRAM, CC 7.5) + Xeon 2 vCPU"],
            ["Runtime & Versi", f"PyTorch {env['pytorch_version']}, ORT {env['onnxruntime_version']} (CPU)", f"PyTorch {genv['pytorch_version']} (CUDA 13.0), ORT {genv['onnxruntime_version']} (CUDA EP)"],
            ["Model & Input", "SmallLineCNN (25.587 param, 1x32x32)", "SmallLineCNN (1x32x32) & MediumLineCNN (404.963 param, 1x128x128)"],
            ["Protokol Timing", "5 ronde x 100/50 iter, isolasi thread pool", "5 ronde, torch.cuda.synchronize(), mode E2E vs Device / IO Binding"],
            [
                "Validasi Kebenaran",
                f"300/300 cocok (100%), max_diff={corr['max_abs_diff']:.2e}",
                f"300/300 cocok (100%), FP32 max_diff={gcorr_s['max_abs_diff_ort_vs_pt_cuda_fp32']:.2e} / {gcorr_m['max_abs_diff_ort_vs_pt_cuda_fp32']:.2e}",
            ],
        ],
        caption="Tabel 1. Ringkasan Lingkungan, Metodologi, dan Validasi Kebenaran",
        font_size=9.5,
    )

    _add_heading(doc, "3. Hasil Benchmark Utama (CPU ARM64 & GPU Tesla T4)", level=1)
    _add_table(
        doc,
        headers=["Platform & Skenario", "Baseline (PyTorch)", "Kandidat Teroptimasi", "Speedup / Perubahan"],
        rows=[
            [
                "VM ARM64: SmallLineCNN B=1",
                f"PT CPU: {si['pytorch_eager']['median_ms']:.4f} ms ({si['pytorch_eager']['derived_throughput_img_s']:,.0f} img/s*)",
                f"ORT CPU: {si['onnxruntime_cpu']['median_ms']:.4f} ms ({si['onnxruntime_cpu']['derived_throughput_img_s']:,.0f} img/s*)",
                f"{si['comparison']['speedup']:.2f}x (-{si['comparison']['latency_reduction_pct']:.1f}% latensi)",
            ],
            [
                "VM ARM64: SmallLineCNN B=32",
                f"PT CPU: {bi['pytorch_eager']['median_ms']:.4f} ms ({bi['pytorch_eager']['sustained_throughput_img_s']:,.0f} img/s)",
                f"ORT CPU: {bi['onnxruntime_cpu']['median_ms']:.4f} ms ({bi['onnxruntime_cpu']['sustained_throughput_img_s']:,.0f} img/s)",
                f"{bi['comparison']['speedup']:.2f}x (+{bi['comparison']['throughput_improvement_pct']:.1f}% tps)",
            ],
            [
                "Colab T4: SmallLineCNN B=1",
                f"PT CUDA Dev: {sm['batch_1']['pytorch_cuda_fp32_device']['median_ms']:.4f} ms",
                f"ORT CUDA IOB: {sm['batch_1']['ort_cuda_fp32_iobinding']['median_ms']:.4f} ms",
                f"{gm['sm_b1_ort_vs_pt_dev']:.2f}x (launch-overhead bound)",
            ],
            [
                "Colab T4: SmallLineCNN B=256",
                f"PT CPU Xeon: {sm['batch_256']['pytorch_cpu_fp32']['throughput_img_s']:,.0f} img/s",
                f"ORT IOB: {sm['batch_256']['ort_cuda_fp32_iobinding']['throughput_img_s']:,.0f} | PT FP16: {sm['batch_256']['pytorch_cuda_fp16_device']['throughput_img_s']:,.0f} img/s",
                f"{gm['sm_b256_fp16_vs_cpu_tps']:.1f}x vs CPU (FP16)",
            ],
            [
                "Colab T4: MediumLineCNN B=32",
                f"PT CPU Xeon: {md['batch_32']['pytorch_cpu_fp32']['median_ms']:.1f} ms ({md['batch_32']['pytorch_cpu_fp32']['throughput_img_s']:,.0f} img/s)",
                f"ORT IOB: {md['batch_32']['ort_cuda_fp32_iobinding']['median_ms']:.2f} ms | PT FP16: {md['batch_32']['pytorch_cuda_fp16_device']['median_ms']:.2f} ms",
                f"{gm['md_b32_ort_vs_cpu']:.1f}x (FP32) / {gm['md_b32_fp16_vs_cpu']:.1f}x (FP16)",
            ],
            [
                "Colab T4: MediumLineCNN B=128",
                f"PT CUDA FP32 Dev: {md['batch_128']['pytorch_cuda_fp32_device']['median_ms']:.2f} ms",
                f"ORT IOB: {md['batch_128']['ort_cuda_fp32_iobinding']['median_ms']:.2f} ms | PT FP16: {md['batch_128']['pytorch_cuda_fp16_device']['median_ms']:.2f} ms",
                f"FP32 konvergen ({gm['md_b128_ort_vs_pt_dev']:.2f}x); FP16 {gm['md_b128_fp16_vs_fp32_dev']:.2f}x",
            ],
        ],
        caption="Tabel 2. Ringkasan Perbandingan Performa Utama CPU ARM64 dan GPU NVIDIA Tesla T4 (*throughput turunan 1000/median_ms)",
        font_size=9.2,
    )

    _add_figure(
        doc,
        FIGURES_DIR / "gpu_medium_comparison.png",
        "Gambar 1. Performa MediumLineCNN (128x128) pada Google Colab Tesla T4: CPU vs GPU di batch = 32 dan konvergensi FP32 vs akselerasi FP16 Tensor Core di batch = 128.",
        width_inches=5.8,
    )

    _add_heading(doc, "4. Temuan Kunci, Batasan, dan Kesimpulan", level=1)
    _add_bullet(
        doc,
        "Pada CPU ARM64 dan beban GPU kecil (SmallLineCNN B=1), ONNX Runtime menang besar (6,05x di CPU; 2,30x di GPU IO Binding) karena fusi graf dan eliminasi overhead dispatch.",
        bold_prefix="Optimasi Runtime Graf: ",
    )
    _add_bullet(
        doc,
        "GPU baru unggul masif saat paralelisme mencukupi: pada SmallLineCNN B=1 GPU (0,63 ms E2E) kalah dari ORT CPU ARM64 (0,095 ms), namun pada MediumLineCNN B=32 GPU mencapai 78,8x (FP32) hingga 127,0x (FP16) lebih cepat daripada CPU Xeon.",
        bold_prefix="Skalabilitas GPU vs Overhead: ",
    )
    _add_bullet(
        doc,
        "Pada beban compute-bound penuh (MediumLineCNN B=128), PyTorch CUDA FP32 dan ORT CUDA FP32 berkonvergensi (~1,00x), dan akselerasi lanjutan datang dari FP16 Tensor Core (2,55x lebih cepat dari FP32).",
        bold_prefix="Konvergensi FP32 & Tensor Core: ",
    )
    _add_bullet(
        doc,
        "Dataset bersifat sintetis (akurasi 100% bukan bukti citra dunia nyata), TensorRT/INT8 belum diuji, dan hasil Tesla T4 cloud tidak otomatis berlaku untuk perangkat edge seperti NVIDIA Jetson.",
        bold_prefix="Batasan: ",
    )
    _add_body(
        doc,
        "Kesimpulannya, strategi optimasi inferensi harus menyesuaikan karakteristik beban dan perangkat "
        "keras: ONNX Runtime efektif memangkas overhead pada CPU dan inferensi GPU ber-batch kecil, "
        "sementara pada beban GPU besar yang compute-bound, optimasi batching dan presisi FP16 Tensor Core "
        "menjadi pendorong utama throughput tanpa mengorbankan kesetaraan prediksi.",
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_path))


def build_presentation_script(data: Dict[str, Any], out_path: Path) -> None:
    """Document 3: 03_naskah_presentasi.docx (natural Indonesian 2.5-3 min script covering CPU + GPU)."""
    b = data["benchmark"]
    g = data["gpu"]
    gm = _gpu_derived_metrics(g)

    si = b["single_image"]
    bi = b["batch_inference"]
    sm = g["benchmarks"]["SmallLineCNN"]
    md = g["benchmarks"]["MediumLineCNN"]

    doc = _create_academic_doc()

    _add_title(
        doc,
        "Naskah Presentasi (Durasi ~3 Menit)",
        "Optimasi Inferensi CNN Menggunakan ONNX Runtime: Studi CPU ARM64 dan GPU NVIDIA Tesla T4",
    )

    _add_body(
        doc,
        "Catatan penyampaian: Bacakan santai dan terstruktur (~135 kata/menit). Tampilkan Tabel 2 dan "
        "Gambar 1 dari Ringkasan Eksperimen saat menjelaskan hasil GPU Tesla T4.",
        indent=False,
        italic=True,
    )

    sections = [
        (
            "1. Pembukaan & Rumusan Masalah (0:00 – 0:30)",
            "Selamat pagi/siang Bapak/Ibu dosen dan teman-teman. Hari ini saya mempresentasikan proyek mata "
            "kuliah GPU Computing berjudul Optimasi Inferensi CNN untuk Klasifikasi Citra Menggunakan ONNX "
            "Runtime. Fokus penelitian saya adalah membandingkan performa latensi, throughput, dan kesetaraan "
            "prediksi antara PyTorch Eager sebagai baseline dan ONNX Runtime sebagai kandidat teroptimasi—tidak "
            "hanya di CPU, tetapi juga langsung di GPU NVIDIA nyata agar analisis komputasi GPU-nya terukur "
            "secara empiris.",
        ),
        (
            "2. Dua Lingkungan Eksperimen & Validasi Kebenaran (0:30 – 1:10)",
            "Eksperimen saya dibagi menjadi dua lingkungan terpisah yang diaudit dengan ketat. Pertama, "
            "optimasi runtime berbasis CPU pada VM Linux ARM64 4-core (ARM Neoverse-N1) menggunakan "
            "CPUExecutionProvider dengan model SmallLineCNN berukuran 32 kali 32 piksel (25.587 parameter). "
            "Kedua, eksperimen GPU pada Google Colab menggunakan NVIDIA Tesla T4 (VRAM 15 GB, CUDA 13.0) "
            "dengan ONNX Runtime CUDAExecutionProvider—termasuk teknik IO Binding untuk memisahkan overhead "
            "transfer PCIe—serta perbandingan FP32 dan FP16 Tensor Core. Di GPU saya menguji dua skala model: "
            "SmallLineCNN (32x32) dan MediumLineCNN (128x128, 405 ribu parameter). Sebelum mengukur kecepatan, "
            "seluruh konfigurasi divalidasi pada 300 citra uji: hasilnya kesepakatan prediksi mencapai 100 "
            "persen di semua runtime dengan selisih numerik FP32 hanya sekitar 10 pangkat minus 6.",
        ),
        (
            "3. Hasil CPU ARM64 & Metodologi Pengukuran Adil (1:10 – 1:45)",
            f"Pengukuran dijalankan 5 ronde independen dengan warm-up 20 iterasi dan sinkronisasi eksplisit "
            f"torch.cuda.synchronize() khusus di GPU agar tidak hanya mengukur waktu peluncuran kernel. Pada "
            f"VM CPU ARM64, ONNX Runtime memangkas latensi median citra tunggal dari {si['pytorch_eager']['median_ms']:.4f} "
            f"menjadi {si['onnxruntime_cpu']['median_ms']:.4f} milidetik—speedup {si['comparison']['speedup']:.2f} "
            f"kali—dan mempercepat batch 32 sebesar {bi['comparison']['speedup']:.2f} kali. Ini terjadi karena "
            f"ONNX Runtime menghapus overhead dispatch Python per lapisan dan menggabungkan operasi Conv serta BatchNorm.",
        ),
        (
            "4. Hasil Kunci GPU NVIDIA Tesla T4 & Analisis GPU Computing (1:45 – 2:35)",
            f"Yang paling menarik terlihat pada hasil GPU Tesla T4. Pertama, pada beban terlalu kecil "
            f"(SmallLineCNN batch 1), PyTorch CUDA end-to-end butuh {sm['batch_1']['pytorch_cuda_fp32_e2e']['median_ms']:.2f} "
            f"milidetik—bahkan lebih lambat dari ONNX Runtime CPU ARM64—karena overhead peluncuran kernel dan "
            f"transfer PCIe. Namun ONNX Runtime CUDA dengan IO Binding mampu memangkasnya jadi "
            f"{sm['batch_1']['ort_cuda_fp32_iobinding']['median_ms']:.2f} milidetik ({gm['sm_b1_ort_vs_pt_dev']:.2f} "
            f"kali lebih cepat dari PyTorch CUDA). Kedua, begitu batch diperbesar ke 256, throughput GPU "
            f"meledak hingga {sm['batch_256']['pytorch_cuda_fp16_device']['throughput_img_s']:,.0f} citra per "
            f"detik. Ketiga, pada MediumLineCNN 128x128 batch 32, Tesla T4 melaju {gm['md_b32_ort_vs_cpu']:.0f} "
            f"kali (FP32) hingga {gm['md_b32_fp16_vs_cpu']:.0f} kali (FP16) lebih cepat daripada CPU Xeon. "
            f"Keempat, pada batch 128 yang sepenuhnya compute-bound, PyTorch CUDA FP32 dan ONNX Runtime CUDA "
            f"FP32 berkonvergensi di sekitar 33 milidetik karena keduanya memakai kernel cuDNN yang sama; "
            f"dan pada titik itulah FP16 Tensor Core memberi lompatan performa {gm['md_b128_fp16_vs_fp32_dev']:.2f} "
            f"kali lipat menjadi hanya {md['batch_128']['pytorch_cuda_fp16_device']['median_ms']:.2f} milidetik.",
        ),
        (
            "5. Batasan & Penutup (2:35 – 3:00)",
            "Sebagai catatan batasan, dataset proyek ini bersifat sintetis sehingga akurasi 100 persen hanya "
            "validasi kewajaran model, TensorRT/INT8 belum diuji, dan hasil Tesla T4 cloud perlu diuji ulang "
            "jika diterapkan ke perangkat edge seperti NVIDIA Jetson. Kesimpulannya, optimasi inferensi yang "
            "efektif harus menyesuaikan rezim bebannya: ONNX Runtime sangat efektif memangkas overhead pada "
            "CPU dan batch GPU kecil, sedangkan pada beban GPU besar, batching dan FP16 Tensor Core menjadi "
            "kunci performa utama. Terima kasih, saya siap menjawab pertanyaan.",
        ),
    ]

    for heading, paragraph in sections:
        _add_heading(doc, heading, level=1)
        _add_body(doc, paragraph)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_path))


def build_qa_prep(data: Dict[str, Any], out_path: Path) -> None:
    """Document 4: 04_persiapan_tanya_jawab.docx (15 lecturer Q&As covering CPU ARM64 + Tesla T4 GPU)."""
    b = data["benchmark"]
    g = data["gpu"]
    gm = _gpu_derived_metrics(g)

    corr = b["correctness"]
    gcorr_s = g["correctness"]["SmallLineCNN"]
    gcorr_m = g["correctness"]["MediumLineCNN"]
    si = b["single_image"]
    bi = b["batch_inference"]
    sm = g["benchmarks"]["SmallLineCNN"]
    md = g["benchmarks"]["MediumLineCNN"]

    doc = _create_academic_doc()

    _add_title(
        doc,
        "Persiapan Tanya Jawab Presentasi (15 Q&A Dosen)",
        "Optimasi Inferensi CNN Menggunakan ONNX Runtime (CPU ARM64 & GPU NVIDIA Tesla T4)",
    )

    _add_body(
        doc,
        "Dokumen ini merangkum 15 pertanyaan paling mungkin diajukan dosen mata kuliah GPU Computing "
        "beserta jawaban ringkas yang seluruhnya berbasis kode implementasi dan angka terukur aktual.",
        indent=False,
    )

    qas = [
        (
            "1. Mengapa Anda menguji dua model (SmallLineCNN 32x32 dan MediumLineCNN 128x128) di dua platform?",
            "SmallLineCNN (25.587 parameter, 32x32) dipakai agar identik di VM CPU ARM64 dan GPU Tesla T4, "
            "sekaligus membuktikan bahwa beban terlalu kecil tidak optimal di GPU pada batch = 1. MediumLineCNN "
            "(404.963 parameter, 128x128) ditambahkan di GPU agar terlihat perilaku komputasi paralel GPU "
            "sesungguhnya (78,8x–127x atas CPU) serta transisi dari launch-overhead-bound ke compute-bound.",
        ),
        (
            "2. Apa perbedaan ONNX dengan ONNX Runtime, dan apa fungsi Execution Provider?",
            "ONNX adalah format representasi graf komputasi standar (berkas .onnx opset 18), sedangkan ONNX "
            "Runtime adalah mesin eksekusinya yang mengoptimasi graf (fusi Conv+BatchNorm, constant folding) "
            "dan mengeksekusinya melalui Execution Provider (EP). Pada VM ARM64 dipakai CPUExecutionProvider, "
            "sedangkan pada Google Colab Tesla T4 dipakai CUDAExecutionProvider.",
        ),
        (
            "3. Mengapa ONNX Runtime jauh lebih cepat dari PyTorch pada CPU ARM64 dan GPU batch kecil?",
            f"Pada VM ARM64 (speedup {si['comparison']['speedup']:.2f}x di B=1) dan GPU SmallLineCNN B=1 "
            f"(speedup {gm['sm_b1_ort_vs_pt_dev']:.2f}x di IO Binding), beban komputasi per lapisan sangat "
            "singkat sehingga PyTorch Eager didominasi overhead dispatch Python dan peluncuran kernel berulang. "
            "ONNX Runtime menjalankan graf statis terfusi langsung di C++ dalam satu panggilan runtime.",
        ),
        (
            "4. Bagaimana Anda memastikan pengukuran waktu di GPU akurat mengingat eksekusi CUDA bersifat asinkron?",
            "Di GPU, panggilan fungsi PyTorch CUDA hanya memasukkan kernel ke antrean stream lalu langsung "
            "kembali ke CPU. Jika tidak disinkronkan, timer hanya mengukur waktu launch, bukan waktu eksekusi. "
            "Karena itu, skrip benchmark memanggil torch.cuda.synchronize() sebelum memulai dan sebelum "
            "menghentikan time.perf_counter() pada setiap iterasi, serta io_binding.synchronize_outputs() "
            "pada ONNX Runtime IO Binding.",
        ),
        (
            "5. Apa perbedaan mode End-to-End (E2E) dan Device-Resident / IO Binding pada eksperimen GPU?",
            f"Mode E2E menyertakan waktu menyalin input NumPy dari RAM host ke VRAM GPU via PCIe (H2D), "
            f"eksekusi kernel, dan menyalin output kembali ke RAM host (D2H). Mode Device-Resident / IO Binding "
            f"mengikat tensor langsung di VRAM GPU. Pada SmallLineCNN batch = 256, transfer PCIe menambah "
            f"penalti {gm['sm_b256_pcie_pt_pct']:.1f}% pada PyTorch CUDA ({sm['batch_256']['pytorch_cuda_fp32_device']['median_ms']:.2f} "
            f"-> {sm['batch_256']['pytorch_cuda_fp32_e2e']['median_ms']:.2f} ms), sedangkan pada MediumLineCNN "
            f"batch = 128 penaltinya hanya {gm['md_b128_pcie_pt_pct']:.1f}% karena waktu komputasi jauh lebih dominan.",
        ),
        (
            "6. Mengapa pada SmallLineCNN batch=1, GPU Tesla T4 justru lebih lambat dari ONNX Runtime CPU ARM64?",
            f"Pada batch = 1 (32x32), GPU Tesla T4 membutuhkan {sm['batch_1']['pytorch_cuda_fp32_e2e']['median_ms']:.3f} ms "
            f"(PyTorch E2E) atau {sm['batch_1']['ort_cuda_fp32_iobinding']['median_ms']:.3f} ms (ORT IO Binding), "
            f"sedangkan ONNX Runtime CPU ARM64 hanya {si['onnxruntime_cpu']['median_ms']:.3f} ms. Penyebabnya "
            "adalah ukuran tensor terlalu kecil untuk mengisi ribuan CUDA core (low SM occupancy), sehingga "
            "latensi tetap peluncuran kernel CUDA (~0,2–0,5 ms) melebihi eksekusi langsung di cache L1/L2 CPU.",
        ),
        (
            "7. Mengapa pada MediumLineCNN batch=128, PyTorch CUDA FP32 dan ONNX Runtime CUDA FP32 kecepatannya sama (~33 ms)?",
            f"PyTorch CUDA FP32 device ({md['batch_128']['pytorch_cuda_fp32_device']['median_ms']:.2f} ms) dan "
            f"ORT CUDA FP32 IO Binding ({md['batch_128']['ort_cuda_fp32_iobinding']['median_ms']:.2f} ms) "
            "berkonvergensi karena pada ukuran 128x128 batch 128 beban sudah sepenuhnya compute-bound dan "
            "memory-bandwidth-bound di dalam GPU. Kedua runtime memanggil kernel konvolusi cuDNN FP32 yang "
            "sama sehingga overhead dispatch di sisi host sudah tidak signifikan lagi.",
        ),
        (
            "8. Mengapa FP16 lebih lambat dari FP32 pada batch=1, tetapi 2,55x lebih cepat pada MediumLineCNN batch=128?",
            f"Pada batch = 1, tensor terlalu kecil untuk memanfaatkan efisiensi tile Tensor Core Turing (Tesla T4), "
            f"sehingga overhead konversi/peluncuran kernel membuat FP16 sedikit lebih lambat ({sm['batch_1']['pytorch_cuda_fp16_device']['median_ms']:.3f} "
            f"vs {sm['batch_1']['pytorch_cuda_fp32_device']['median_ms']:.3f} ms). Sebaliknya, pada batch besar "
            f"(MediumLineCNN B=128), Tensor Core FP16 dan pengurangan trafik bandwidth memori VRAM menjadi penuh "
            f"sehingga latensi turun drastis dari {md['batch_128']['pytorch_cuda_fp32_device']['median_ms']:.2f} ms "
            f"menjadi {md['batch_128']['pytorch_cuda_fp16_device']['median_ms']:.2f} ms ({gm['md_b128_fp16_vs_fp32_dev']:.2f}x).",
        ),
        (
            "9. Bagaimana Anda menjaga keadilan benchmark (fairness) di CPU maupun GPU?",
            "Dengan bobot model dan data uji identik, 20 iterasi warm-up per ronde, 5 ronde independen dengan "
            "urutan eksekusi dibalik tiap ronde, batas pengukuran hanya pada forward pass steady-state, "
            "sinkronisasi CUDA di GPU, isolasi thread pool per ronde di VM CPU 4-core agar OpenMP PyTorch "
            "tidak bentrok dengan spinning pool ONNX Runtime, serta validasi kebenaran sebelum menerima angka performa.",
        ),
        (
            "10. Bagaimana verifikasi kesetaraan prediksi dilakukan, dan mengapa selisih FP16 lebih besar dari FP32?",
            f"Pada 300 citra uji, seluruh konfigurasi mencapai kesepakatan argmax 100% (300/300). Selisih "
            f"maksimum logit FP32 antar runtime hanya {corr['max_abs_diff']:.2e} (CPU) dan "
            f"{gcorr_s['max_abs_diff_ort_vs_pt_cuda_fp32']:.2e}–{gcorr_m['max_abs_diff_ort_vs_pt_cuda_fp32']:.2e} (GPU) "
            f"akibat urutan akumulasi paralel & fusi Conv+BN. Pada FP16, selisih maksimum logit adalah "
            f"{gcorr_s['max_abs_diff_fp16_vs_pt_cuda_fp32']:.3e}–{gcorr_m['max_abs_diff_fp16_vs_pt_cuda_fp32']:.3e} "
            "karena presisi mantisa FP16 hanya 10 bit (vs 23 bit pada FP32), namun tidak mengubah kelas prediksi.",
        ),
        (
            "11. Apa bedanya throughput turunan (batch=1) dengan throughput batch berkelanjutan?",
            "Throughput turunan (1000 / median_ms) adalah proyeksi teoritis dari kebalikan latensi satu citra "
            "berurutan. Throughput batch berkelanjutan diukur langsung sebagai total citra terproses dibagi total "
            "detik eksekusi pada batch besar (mis. batch = 32, 128, atau 256), yang jauh lebih tinggi karena "
            "paralelisme data dan amortisasi overhead.",
        ),
        (
            "12. Mengapa akurasi 100% pada dataset sintetis tidak boleh diklaim sebagai performa dunia nyata?",
            "Dataset pola garis sintetis memiliki fitur geometris sangat bersih dan terpisah. Akurasi 100% "
            "hanya berfungsi sebagai sanity check bahwa pelatihan dan konversi ONNX berjalan benar, bukan "
            "bukti kemampuan generalisasi pada citra alami yang penuh oklusi, latar kompleks, dan variasi cahaya.",
        ),
        (
            "13. Apakah eksperimen ini menggunakan CUDA dan TensorRT?",
            "Ya untuk CUDA: eksperimen kedua menggunakan NVIDIA Tesla T4 dengan CUDA 13.0, cuDNN 9.28.1, "
            "PyTorch CUDA, dan ONNX Runtime CUDAExecutionProvider. Tidak untuk TensorRT: meskipun "
            "TensorrtExecutionProvider terdeteksi tersedia pada wheel Colab, kompilasi engine TensorRT dan "
            "kuantisasi INT8 tidak dijalankan dalam cakupan proyek ini dan dicatat sebagai pengembangan lanjutan.",
        ),
        (
            "14. Apa yang perlu disesuaikan jika eksperimen ini dijalankan pada perangkat NVIDIA Jetson?",
            "Perlu penyesuaian wheel PyTorch dan onnxruntime-gpu sesuai versi JetPack (ARM64 + CUDA), "
            "penguncian mode daya (nvpmodel / jetson_clocks) untuk mencegah thermal throttling, pemanfaatan "
            "arsitektur unified memory (yang mengurangi penalti salinan PCIe dibanding GPU diskrit seperti T4), "
            "pengaktifan TensorrtExecutionProvider (FP16/INT8), serta pengukuran efisiensi energi (citra/watt).",
        ),
        (
            "15. Kesimpulan apa yang valid ditarik dari proyek ini, dan apa yang tidak boleh disimpulkan?",
            "Yang valid: ONNX Runtime menjaga kesetaraan prediksi 100% dan mempercepat inferensi secara nyata "
            "pada CPU ARM64 (6,05x di B=1; 2,46x di B=32) serta GPU Tesla T4 pada batch kecil (2,30x di "
            "SmallLineCNN B=1 IO Binding); GPU Tesla T4 mencapai speedup 78,8x–127x atas CPU Xeon pada "
            "MediumLineCNN B=32, sementara pada beban compute-bound penuh (B=128) FP16 Tensor Core memberi "
            "percepatan 2,55x atas FP32. Yang tidak boleh disimpulkan: bahwa GPU selalu lebih cepat untuk "
            "batch = 1 kecil, bahwa hasil ini membuktikan performa TensorRT/Jetson, atau bahwa akurasi 100% "
            "sintetis berlaku pada citra dunia nyata.",
        ),
    ]

    for q, a in qas:
        _add_heading(doc, q, level=2)
        _add_body(doc, a, bold_prefix="Jawaban: ")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_path))


def generate_all_reports() -> Dict[str, str]:
    data = _load_project_data()
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    outputs = {
        "laporan_teknis": REPORT_DIR / "01_laporan_teknis.docx",
        "ringkasan_eksperimen": REPORT_DIR / "02_ringkasan_eksperimen.docx",
        "naskah_presentasi": REPORT_DIR / "03_naskah_presentasi.docx",
        "persiapan_tanya_jawab": REPORT_DIR / "04_persiapan_tanya_jawab.docx",
    }

    build_technical_report(data, outputs["laporan_teknis"])
    build_experiment_summary(data, outputs["ringkasan_eksperimen"])
    build_presentation_script(data, outputs["naskah_presentasi"])
    build_qa_prep(data, outputs["persiapan_tanya_jawab"])

    return {k: str(v) for k, v in outputs.items()}


if __name__ == "__main__":
    generated = generate_all_reports()
    for key, path in generated.items():
        print(f"Generated {key}: {path}")
