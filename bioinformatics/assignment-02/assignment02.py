import argparse
import math
import os
from pathlib import Path

# Ensure matplotlib cache/config is writable in course environments
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".mplconfig"))
os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt
from scipy import stats
from statsmodels.stats.multitest import multipletests


def _save_terminal_summary_pdf(outdir: Path, lines: list[str], filename: str = "terminal_pdf.pdf") -> Path:
    """
    Save a PDF containing the key terminal summary text.
    Uses matplotlib PDF backend (no external LaTeX/report tools required).
    """
    from matplotlib.backends.backend_pdf import PdfPages

    out_path = outdir / filename
    outdir.mkdir(parents=True, exist_ok=True)

    with PdfPages(out_path) as pdf:
        fig = plt.figure(figsize=(8.27, 11.69))  # A4 portrait
        fig.patch.set_facecolor("white")
        plt.axis("off")

        y = 0.97
        fig.text(
            0.5,
            y,
            "Terminal Summary (Differential Expression)",
            ha="center",
            va="top",
            fontsize=16,
            fontweight="bold",
        )
        y -= 0.05

        for line in lines:
            fig.text(0.06, y, line, ha="left", va="top", fontsize=11, family="monospace")
            y -= 0.028
            if y < 0.06:
                pdf.savefig(fig)
                plt.close(fig)
                fig = plt.figure(figsize=(8.27, 11.69))
                fig.patch.set_facecolor("white")
                plt.axis("off")
                y = 0.97

        pdf.savefig(fig)
        plt.close(fig)

    return out_path


def _print_paths(outdir: Path) -> None:
    print("\nSaved files:")
    print(f"- Results table: {outdir / 'differential_expression_results.csv'}")
    print(f"- Significant genes: {outdir / 'significant_genes.csv'}")
    print(f"- Volcano plot: {outdir / 'volcano_plot.png'}")
    print(f"- MA plot: {outdir / 'ma_plot.png'}")
    print(f"- Run summary: {outdir / 'run_summary.txt'}")
    print(f"- Terminal summary PDF: {outdir / 'terminal_pdf.pdf'}")


def _print_top_hits(sig: pd.DataFrame, n: int = 10) -> None:
    if sig.empty:
        print("\nNo significant genes at current cutoffs.")
        return

    cols = ["log2FC", "padj", "pvalue"]
    show = [c for c in cols if c in sig.columns]

    up = sig[sig["log2FC"] > 0].sort_values(["padj", "pvalue"]).head(n)
    down = sig[sig["log2FC"] < 0].sort_values(["padj", "pvalue"]).head(n)

    print(f"\nTop {min(n, len(up))} UP genes (Tumor > Normal):")
    print(up[show].to_string())

    print(f"\nTop {min(n, len(down))} DOWN genes (Tumor < Normal):")
    print(down[show].to_string())


def _print_top_overall(res: pd.DataFrame, n: int = 10) -> None:
    cols = ["log2FC", "padj", "pvalue", "stat"]
    show = [c for c in cols if c in res.columns]
    top = res.sort_values(["padj", "pvalue"]).head(n)
    print(f"\nTop {min(n, len(top))} most significant genes (overall):")
    print(top[show].to_string())


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Assignment-02 RNA-seq expression analysis pipeline: "
            "load matrix, differential expression, volcano+MA plots, enrichment."
        )
    )
    p.add_argument(
        "--expr",
        default="GSE183947_fpkm.csv.gz",
        help="Expression matrix (genes x samples). Default: GSE183947_fpkm.csv.gz",
    )
    p.add_argument(
        "--tumor-n",
        type=int,
        default=30,
        help="Number of tumor samples (first N columns). Default: 30",
    )
    p.add_argument(
        "--normal-n",
        type=int,
        default=30,
        help="Number of normal samples (next N columns). Default: 30",
    )
    p.add_argument(
        "--alpha",
        type=float,
        default=0.05,
        help="Adjusted p-value cutoff. Default: 0.05",
    )
    p.add_argument(
        "--lfc",
        type=float,
        default=1.0,
        help="Absolute log2 fold-change cutoff. Default: 1.0",
    )
    p.add_argument(
        "--outdir",
        default="outputs",
        help="Output directory. Default: outputs",
    )
    p.add_argument(
        "--no-enrich",
        action="store_true",
        help="Skip enrichment (useful if no network access).",
    )
    return p.parse_args()


def safe_makedirs(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def load_expression_matrix(expr_path: str) -> pd.DataFrame:
    df = pd.read_csv(expr_path, index_col=0)
    if df.empty:
        raise ValueError(f"Expression matrix is empty: {expr_path}")
    df = df.apply(pd.to_numeric, errors="coerce")
    df = df.fillna(0.0)
    return df


def build_design(df: pd.DataFrame, tumor_n: int, normal_n: int) -> pd.DataFrame:
    total = tumor_n + normal_n
    if df.shape[1] < total:
        raise ValueError(
            f"Not enough columns for tumor_n+normal_n={total}. "
            f"Matrix has {df.shape[1]} samples."
        )
    cols = list(df.columns[:total])
    cond = (["Tumor"] * tumor_n) + (["Normal"] * normal_n)
    pair_id = list(range(1, min(tumor_n, normal_n) + 1))
    pairs = pair_id + pair_id
    if len(pairs) != total:
        raise ValueError(
            "Paired design requires tumor_n == normal_n for pairing. "
            f"Got tumor_n={tumor_n}, normal_n={normal_n}."
        )
    design = pd.DataFrame({"sample": cols, "condition": cond, "pair": pairs})
    return design


def differential_expression_paired_log2fpkm(
    df: pd.DataFrame, design: pd.DataFrame
) -> pd.DataFrame:
    tumor_samples = design.loc[design["condition"] == "Tumor", "sample"].tolist()
    normal_samples = design.loc[design["condition"] == "Normal", "sample"].tolist()

    x = np.log2(df[tumor_samples].values + 1.0)
    y = np.log2(df[normal_samples].values + 1.0)

    diffs = x - y  # paired (tumor - normal) per pair
    log2fc = diffs.mean(axis=1)

    # Wald test on the mean paired difference (normal approximation).
    # This mirrors the "Wald test" idea used by DESeq2 (but note: DESeq2 requires raw counts).
    with np.errstate(invalid="ignore", divide="ignore"):
        n_pairs = diffs.shape[1]
        sd = np.nanstd(diffs, axis=1, ddof=1)
        se = sd / np.sqrt(n_pairs)
        wald_z = np.where(se > 0, log2fc / se, 0.0)
        p_val = 2.0 * stats.norm.sf(np.abs(wald_z))

    p_val = np.where(np.isfinite(p_val), p_val, 1.0)
    padj = multipletests(p_val, method="fdr_bh")[1]

    mean_expr = np.log2(df[tumor_samples + normal_samples].values + 1.0).mean(axis=1)

    res = pd.DataFrame(
        {
            "log2FC": log2fc,
            "stat": wald_z,
            "pvalue": p_val,
            "padj": padj,
            "baseMean_log2FPKM": mean_expr,
        },
        index=df.index.astype(str),
    )
    return res.sort_values("padj")


def volcano_plot(res: pd.DataFrame, alpha: float, lfc: float, out_png: Path) -> None:
    df = res.copy()
    df["neglog10_padj"] = -np.log10(np.clip(df["padj"].values, 1e-300, 1.0))
    df["sig"] = (df["padj"] < alpha) & (df["log2FC"].abs() >= lfc)

    plt.figure(figsize=(8, 6))
    sns.scatterplot(
        data=df,
        x="log2FC",
        y="neglog10_padj",
        hue="sig",
        palette={False: "#9aa0a6", True: "#d93025"},
        linewidth=0,
        s=12,
        alpha=0.8,
    )
    plt.axvline(lfc, color="black", linewidth=1, linestyle="--")
    plt.axvline(-lfc, color="black", linewidth=1, linestyle="--")
    plt.axhline(-math.log10(alpha), color="black", linewidth=1, linestyle="--")
    plt.title("Volcano plot (paired Wald test on log2(FPKM+1))")
    plt.xlabel("log2 fold change (Tumor - Normal)")
    plt.ylabel("-log10(adjusted p-value)")
    plt.legend(title="Significant", loc="upper right")
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()


def ma_plot(res: pd.DataFrame, alpha: float, lfc: float, out_png: Path) -> None:
    df = res.copy()
    df["sig"] = (df["padj"] < alpha) & (df["log2FC"].abs() >= lfc)

    plt.figure(figsize=(8, 6))
    sns.scatterplot(
        data=df,
        x="baseMean_log2FPKM",
        y="log2FC",
        hue="sig",
        palette={False: "#9aa0a6", True: "#188038"},
        linewidth=0,
        s=12,
        alpha=0.8,
    )
    plt.axhline(lfc, color="black", linewidth=1, linestyle="--")
    plt.axhline(-lfc, color="black", linewidth=1, linestyle="--")
    plt.title("MA plot (paired Wald test on log2(FPKM+1))")
    plt.xlabel("A = mean log2(FPKM+1)")
    plt.ylabel("M = log2 fold change (Tumor - Normal)")
    plt.legend(title="Significant", loc="upper right")
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()


def run_enrichr(gene_list: list[str], gene_sets: list[str], outdir: Path) -> None:
    import gseapy as gp

    for gs in gene_sets:
        enr = gp.enrichr(
            gene_list=gene_list,
            gene_sets=gs,
            organism="human",
            outdir=str(outdir / f"enrichr_{gs}"),
            cutoff=0.5,
            no_plot=True,
        )
        if enr is None or enr.results is None or enr.results.empty:
            continue
        enr.results.to_csv(outdir / f"enrichr_{gs}_results.csv", index=False)


def run_prerank_gsea(ranked: pd.Series, gene_sets: list[str], outdir: Path) -> None:
    import gseapy as gp

    rnk = ranked.reset_index()
    rnk.columns = ["gene", "score"]
    rnk_path = outdir / "gsea_ranked_list.rnk"
    rnk.to_csv(rnk_path, sep="\t", header=False, index=False)

    for gs in gene_sets:
        gp.prerank(
            rnk=str(rnk_path),
            gene_sets=gs,
            outdir=str(outdir / f"gsea_{gs}"),
            seed=7,
            min_size=10,
            max_size=500,
            permutation_num=100,
            no_plot=True,
        )


def main() -> None:
    args = parse_args()
    outdir = Path(args.outdir)
    safe_makedirs(outdir)

    df = load_expression_matrix(args.expr)
    design = build_design(df, tumor_n=args.tumor_n, normal_n=args.normal_n)

    res = differential_expression_paired_log2fpkm(df, design)
    res_path = outdir / "differential_expression_results.csv"
    res.to_csv(res_path)

    volcano_plot(
        res,
        alpha=args.alpha,
        lfc=args.lfc,
        out_png=outdir / "volcano_plot.png",
    )
    ma_plot(
        res,
        alpha=args.alpha,
        lfc=args.lfc,
        out_png=outdir / "ma_plot.png",
    )

    sig = res[(res["padj"] < args.alpha) & (res["log2FC"].abs() >= args.lfc)].copy()
    sig.to_csv(outdir / "significant_genes.csv")

    up_count = int((sig["log2FC"] > 0).sum()) if not sig.empty else 0
    down_count = int((sig["log2FC"] < 0).sum()) if not sig.empty else 0
    not_sig_count = int(res.shape[0] - sig.shape[0])

    print("\n=== Differential expression summary ===")
    summary_lines = [
        f"Expression file: {args.expr}",
        f"Genes: {res.shape[0]:,}",
        f"Samples used: tumor={args.tumor_n}, normal={args.normal_n} (paired)",
        f"Cutoffs: padj < {args.alpha}, |log2FC| > {args.lfc}",
        f"Significant genes: {sig.shape[0]:,}",
        f"Upregulated in tumor (significant): {up_count:,}",
        f"Downregulated in tumor (significant): {down_count:,}",
        f"Not significant: {not_sig_count:,}",
        "",
        "Top 10 most significant genes (overall):",
    ]

    for l in summary_lines[:8]:
        print(l)
    _print_top_overall(res, n=10)
    _print_top_hits(sig, n=10)

    # Save the terminal summary into a PDF in the same outdir
    top10 = res.sort_values(["padj", "pvalue"]).head(10)
    # Make a compact, monospace-friendly table
    header = f"{'Gene':<15} {'log2FC':>10} {'padj':>14} {'pvalue':>14} {'stat':>10}"
    rows = [header]
    for gene, r in top10.iterrows():
        rows.append(
            f"{str(gene)[:15]:<15} {r['log2FC']:>10.4f} {r['padj']:>14.3e} {r['pvalue']:>14.3e} {r['stat']:>10.2f}"
        )
    pdf_lines = summary_lines + rows
    _save_terminal_summary_pdf(outdir, pdf_lines, filename="terminal_pdf.pdf")

    _print_paths(outdir)

    summary = {
        "n_genes": int(res.shape[0]),
        "n_sig": int(sig.shape[0]),
        "n_up_sig": up_count,
        "n_down_sig": down_count,
        "n_not_sig": not_sig_count,
        "alpha": args.alpha,
        "lfc": args.lfc,
        "expr_file": os.path.basename(args.expr),
        "method": "paired Wald test on log2(FPKM+1) (FPKM provided; DESeq2 requires raw counts)",
    }
    pd.Series(summary).to_csv(outdir / "run_summary.txt", header=False)

    if not args.no_enrich:
        gene_sets_enrichr = ["GO_Biological_Process_2021", "KEGG_2021_Human"]
        gene_sets_gsea = ["KEGG_2021_Human", "GO_Biological_Process_2021"]

        up = sig[sig["log2FC"] > 0].index.astype(str).tolist()
        down = sig[sig["log2FC"] < 0].index.astype(str).tolist()

        safe_makedirs(outdir / "enrichment")
        try:
            if up:
                run_enrichr(up, gene_sets_enrichr, outdir / "enrichment" / "up")
            if down:
                run_enrichr(down, gene_sets_enrichr, outdir / "enrichment" / "down")
        except Exception as e:
            (outdir / "enrichment" / "enrichment_error.txt").write_text(
                "Enrichr enrichment failed (likely network/proxy restriction).\n"
                f"Error: {type(e).__name__}: {e}\n"
            )
            print("\nEnrichment (Enrichr): FAILED (see outputs/enrichment/enrichment_error.txt)")
        else:
            print("\nEnrichment (Enrichr): finished (see outputs/enrichment/)")

        try:
            ranked_score = np.sign(res["log2FC"]) * (
                -np.log10(np.clip(res["pvalue"], 1e-300, 1.0))
            )
            ranked_score = ranked_score.replace([np.inf, -np.inf], 0.0)
            ranked = ranked_score.sort_values(ascending=False)
            run_prerank_gsea(ranked, gene_sets_gsea, outdir / "enrichment" / "gsea")
        except Exception as e:
            (outdir / "enrichment" / "gsea_error.txt").write_text(
                "GSEA prerank failed (likely network/proxy restriction).\n"
                f"Error: {type(e).__name__}: {e}\n"
            )
            print("Enrichment (GSEA prerank): FAILED (see outputs/enrichment/gsea_error.txt)")
        else:
            print("Enrichment (GSEA prerank): finished (see outputs/enrichment/)")


if __name__ == "__main__":
    main()

