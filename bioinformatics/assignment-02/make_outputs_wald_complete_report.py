import argparse
import os
import textwrap
from pathlib import Path

# Ensure matplotlib cache/config is writable in course environments
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".mplconfig"))
os.environ.setdefault("MPLBACKEND", "Agg")

import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.image import imread
from pypdf import PdfMerger
from typing import Optional


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Create one complete PDF from outputs_wald (CSVs, plots, PDFs) answering Tasks 1–4."
    )
    p.add_argument("--outdir", default="outputs_wald", help="Outputs folder. Default: outputs_wald")
    p.add_argument(
        "--pdf",
        default="assignment02_complete_outputs_wald_report.pdf",
        help="Final merged PDF filename. Default: assignment02_complete_outputs_wald_report.pdf",
    )
    p.add_argument(
        "--dataset",
        default="GSE183947",
        help="Dataset ID/name to print in report. Default: GSE183947",
    )
    return p.parse_args()


def _wrap(s: str, width: int = 100) -> str:
    return "\n".join(textwrap.wrap(s, width=width))


def _new_page(title: str, subtitle: Optional[str] = None):
    fig = plt.figure(figsize=(8.27, 11.69))  # A4 portrait
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    fig.text(0.5, 0.965, title, ha="center", va="top", fontsize=16, fontweight="bold")
    if subtitle:
        fig.text(0.5, 0.935, subtitle, ha="center", va="top", fontsize=11)
    return fig


def _add_paragraphs(fig, paragraphs: list[str], y_start: float = 0.90) -> None:
    y = y_start
    for para in paragraphs:
        if not para:
            y -= 0.02
            continue
        wrapped = _wrap(para, 100)
        fig.text(0.06, y, wrapped, ha="left", va="top", fontsize=11)
        y -= 0.028 * (wrapped.count("\n") + 1) + 0.015


def _add_image_page(pdf: PdfPages, title: str, img_path: Path, caption: str) -> None:
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.patch.set_facecolor("white")
    gs = fig.add_gridspec(3, 1, height_ratios=[0.08, 0.82, 0.10])

    ax_title = fig.add_subplot(gs[0, 0])
    ax_title.axis("off")
    ax_title.text(0.5, 0.5, title, ha="center", va="center", fontsize=16, fontweight="bold")

    ax_img = fig.add_subplot(gs[1, 0])
    ax_img.axis("off")
    ax_img.imshow(imread(str(img_path)))

    ax_cap = fig.add_subplot(gs[2, 0])
    ax_cap.axis("off")
    ax_cap.text(0.03, 0.95, _wrap(caption, 105), ha="left", va="top", fontsize=10)

    pdf.savefig(fig)
    plt.close(fig)


def _add_table_page(pdf: PdfPages, title: str, df: pd.DataFrame, caption: str, max_rows: int = 20) -> None:
    view = df.head(max_rows).copy()
    fig = _new_page(title)
    fig.text(0.06, 0.92, _wrap(caption, 100), ha="left", va="top", fontsize=10)

    ax = fig.add_axes([0.05, 0.10, 0.90, 0.78])
    ax.axis("off")
    tbl = ax.table(
        cellText=view.values,
        colLabels=view.columns,
        rowLabels=view.index.astype(str).tolist(),
        loc="center",
        cellLoc="center",
        colLoc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8)
    tbl.scale(1, 1.2)

    pdf.savefig(fig)
    plt.close(fig)


def _load_csv_preview(path: Path, max_cols: int = 8) -> pd.DataFrame:
    df = pd.read_csv(path)
    if df.shape[1] > max_cols:
        df = df.iloc[:, :max_cols]
    # if it looks like an enrichment table, prefer key columns
    preferred = ["Term", "Adjusted P-value", "P-value", "Combined Score", "Overlap"]
    if all(c in df.columns for c in ["Term"]) and any(c in df.columns for c in preferred):
        keep = [c for c in preferred if c in df.columns]
        df = df[keep + [c for c in df.columns if c not in keep]]
    return df


def main() -> None:
    args = parse_args()
    outdir = Path(args.outdir).resolve()
    if not outdir.exists():
        raise FileNotFoundError(f"Missing outputs folder: {outdir}")

    # Collect files
    csv_files = sorted([p for p in outdir.rglob("*.csv") if p.is_file()])
    png_files = sorted([p for p in outdir.rglob("*.png") if p.is_file()])
    pdf_files = sorted([p for p in outdir.rglob("*.pdf") if p.is_file()])

    # Identify core files (if present)
    res_csv = outdir / "differential_expression_results.csv"
    sig_csv = outdir / "significant_genes.csv"
    volcano_png = outdir / "volcano_plot.png"
    ma_png = outdir / "ma_plot.png"
    run_summary = outdir / "run_summary.txt"

    # Core stats if possible
    alpha = 0.05
    lfc_cut = 1.0
    method = ""
    if run_summary.exists():
        for line in run_summary.read_text().splitlines():
            if line.startswith("alpha,"):
                alpha = float(line.split(",", 1)[1].strip())
            if line.startswith("lfc,"):
                lfc_cut = float(line.split(",", 1)[1].strip())
            if line.startswith("method,"):
                method = line.split(",", 1)[1].strip()

    res = pd.read_csv(res_csv, index_col=0) if res_csv.exists() else None
    sig = pd.read_csv(sig_csv, index_col=0) if sig_csv.exists() else None

    up_sig = int((sig["log2FC"] > 0).sum()) if sig is not None and not sig.empty else None
    down_sig = int((sig["log2FC"] < 0).sum()) if sig is not None and not sig.empty else None
    not_sig = int(res.shape[0] - sig.shape[0]) if res is not None and sig is not None else None

    top10 = None
    if res is not None:
        cols = [c for c in ["log2FC", "padj", "pvalue", "stat"] if c in res.columns]
        top10 = res.sort_values(["padj", "pvalue"]).head(10)[cols].copy()

    # Step 1: create the main report PDF (without merging existing PDFs)
    main_pdf = outdir / "_main_report_tmp.pdf"
    with PdfPages(main_pdf) as pdf:
        # Cover + overview
        fig = _new_page(
            "Assignment-02 Complete Report (from outputs_wald)",
            f"Dataset: {args.dataset} | Outputs folder: {outdir.name}",
        )
        _add_paragraphs(
            fig,
            [
                "This report is generated automatically from all CSV files, plots, and PDF files found in the outputs folder.",
                "It is structured to answer Tasks 1–4 and then includes an appendix that previews all result files.",
                f"Counts found in folder: {len(csv_files)} CSV(s), {len(png_files)} plot image(s), {len(pdf_files)} PDF(s).",
            ],
        )
        pdf.savefig(fig)
        plt.close(fig)

        # Task 1
        fig = _new_page("Task 1 — Load the data (Python script)")
        _add_paragraphs(
            fig,
            [
                "The dataset was loaded using a Python script (`assignment02.py`). "
                "The expression matrix file used is the gzipped CSV in the assignment folder, "
                "and the processed results are stored in this outputs folder.",
                "Evidence of successful loading is shown by the generation of the differential results CSV and plots in outputs_wald.",
            ],
        )
        pdf.savefig(fig)
        plt.close(fig)

        # Task 2
        fig = _new_page("Task 2 — Differential gene expression analysis")
        lines = [
            f"Method: {method or 'See run_summary.txt in outputs folder.'}",
            f"Cutoffs: adjusted p-value < {alpha}, |log2FC| > {lfc_cut}",
        ]
        if res is not None and sig is not None and up_sig is not None:
            lines += [
                f"Genes tested: {res.shape[0]:,}",
                f"Significant genes: {sig.shape[0]:,}",
                f"Upregulated in tumor (significant): {up_sig:,}",
                f"Downregulated in tumor (significant): {down_sig:,}",
                f"Not significant: {not_sig:,}",
            ]
        _add_paragraphs(fig, ["\n".join(lines)])
        pdf.savefig(fig)
        plt.close(fig)

        if top10 is not None:
            _add_table_page(
                pdf,
                "Top 10 most significant genes",
                top10,
                "Top 10 genes sorted by smallest adjusted p-value (`padj`) then `pvalue`.",
                max_rows=10,
            )

        # Task 3
        if volcano_png.exists():
            _add_image_page(
                pdf,
                "Task 3 — Volcano plot",
                volcano_png,
                "Volcano plot generated from differential expression results.",
            )
        if ma_png.exists():
            _add_image_page(
                pdf,
                "Task 3 — MA plot",
                ma_png,
                "MA plot generated from differential expression results.",
            )

        # Task 4
        fig = _new_page("Task 4 — Downstream analysis (enrichment/pathway analysis)")
        enr_csvs = [p for p in csv_files if "enrichr_" in p.name.lower() or "gsea" in str(p).lower()]
        if enr_csvs:
            _add_paragraphs(
                fig,
                [
                    "Downstream analysis was performed using enrichment/pathway analysis outputs found in the folder "
                    "(e.g., Enrichr GO Biological Process and KEGG pathway results).",
                    f"Enrichment-related CSV files detected: {len(enr_csvs)}",
                ],
            )
        else:
            _add_paragraphs(
                fig,
                [
                    "No enrichment/pathway CSVs were detected in the outputs folder. "
                    "If needed, re-run the pipeline with enrichment enabled.",
                ],
            )
        pdf.savefig(fig)
        plt.close(fig)

        # Appendix: preview ALL CSVs
        fig = _new_page("Appendix — CSV files (previews)")
        _add_paragraphs(
            fig,
            [
                "The next pages show previews (first 20 rows) of every CSV file found under outputs_wald/.",
            ],
        )
        pdf.savefig(fig)
        plt.close(fig)

        for p in csv_files:
            try:
                df = _load_csv_preview(p)
            except Exception:
                df = pd.DataFrame({"error": [f"Could not read CSV: {p.name}"]})
            caption = f"File: {p.relative_to(outdir)} (showing first 20 rows; some columns may be truncated)."
            # If very wide, limit to first columns already in _load_csv_preview
            _add_table_page(pdf, f"CSV preview — {p.name}", df.head(20), caption, max_rows=20)

        # Appendix: show ALL PNG plots found
        fig = _new_page("Appendix — All plot images")
        _add_paragraphs(
            fig,
            [
                "The next pages include every PNG plot found under outputs_wald/ (including enrichment plots if any).",
            ],
        )
        pdf.savefig(fig)
        plt.close(fig)

        for p in png_files:
            _add_image_page(
                pdf,
                f"Plot — {p.name}",
                p,
                f"File: {p.relative_to(outdir)}",
            )

        # Note: existing PDFs will be merged afterwards
        fig = _new_page("Appendix — PDFs found in outputs_wald")
        if pdf_files:
            _add_paragraphs(
                fig,
                ["The following PDFs were found and are appended to the end of this report:"] +
                [f"- {p.relative_to(outdir)}" for p in pdf_files],
            )
        else:
            _add_paragraphs(fig, ["No PDF files were found under outputs_wald/."])
        pdf.savefig(fig)
        plt.close(fig)

    # Step 2: merge main report + every PDF inside outputs_wald
    final_pdf = Path(args.pdf).resolve()
    merger = PdfMerger()
    merger.append(str(main_pdf))
    for p in pdf_files:
        # Avoid self-append if user outputs into outdir with same name
        if p.resolve() == final_pdf.resolve():
            continue
        if p.resolve() == main_pdf.resolve():
            continue
        merger.append(str(p))
    with open(final_pdf, "wb") as f:
        merger.write(f)
    merger.close()

    # Cleanup temp
    try:
        main_pdf.unlink()
    except Exception:
        pass

    print(f"Complete report created: {final_pdf}")


if __name__ == "__main__":
    main()

