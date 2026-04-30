# ============================================================
# Step 6: Find Loadings of the Top Selected Principal Components
# ============================================================

"""
The PCA loadings (also called eigenvectors or components) tell us
how much each original gene contributes to each principal component.

pca_95.components_ has shape: (n_components_selected, n_genes)
- Each ROW is one principal component
- Each COLUMN value is the loading coefficient for one gene

A larger absolute value means that gene has a stronger influence
on that principal component.
"""

# Full loadings DataFrame for inspection (genes as rows, PCs as columns)
loadings_all = pd.DataFrame(
    pca_95.components_.T,                                        # shape: (n_genes, n_components)
    columns=[f'PC{i+1}' for i in range(n_components_95)],
    index=gene_names
)

print(f"Full loadings matrix shape: {loadings_all.shape}")
print("\nLoadings DataFrame (first 5 genes, first 5 PCs):")
print(loadings_all.iloc[:5, :5])

# ============================================================
# Step 6a–6c: Gene Selection Using TOP 5 PCs
# ============================================================

"""
## Gene Selection Algorithm — Top 5 PCs

For each gene, we compute a weighted score:

    score(gene) = Σ  |loading_coefficient(gene, PC_i)| × variance_explained(PC_i)
                 i=1 to 5

This gives more weight to genes that load heavily on PCs that
explain more variance — i.e., the most important directions of
variation in the data.
"""

n_top5 = 5

# Variance explained by each of the top 5 PCs
var_5 = pca_95.explained_variance_ratio_[:n_top5]
print(f"\nVariance explained by top {n_top5} PCs:")
for i, v in enumerate(var_5):
    print(f"  PC{i+1}: {v*100:.4f}%")
print(f"  Combined: {sum(var_5)*100:.4f}%")

# Loadings for top 5 PCs only — shape: (5, n_genes)
loadings_5 = pca_95.components_[:n_top5, :]

# Weighted score per gene:
# For each PC, multiply |loading| by variance explained, then sum across PCs
weighted_scores_5 = np.sum(
    np.abs(loadings_5) * var_5.reshape(-1, 1),   # broadcast: (5,1) × (5, n_genes)
    axis=0                                         # sum along PC axis → (n_genes,)
)

# Store as a Series with gene names as index
gene_scores_5 = pd.Series(weighted_scores_5, index=gene_names)
gene_scores_5_sorted = gene_scores_5.sort_values(ascending=False)

# ---- Output: Top 20 genes (5 PCs) ----
top20_5pc = gene_scores_5_sorted.head(20)

print("\n" + "="*55)
print("  TOP 20 GENES — USING TOP 5 PRINCIPAL COMPONENTS")
print("="*55)
print(f"{'Rank':<6} {'Gene Symbol':<20} {'Weighted Score'}")
print("-"*55)
for rank, (gene, score) in enumerate(top20_5pc.items(), 1):
    print(f"{rank:<6} {gene:<20} {score:.8f}")

# Bar chart — Top 20 genes, 5 PCs
plt.figure(figsize=(10, 7))
sb.barplot(x=top20_5pc.values, y=top20_5pc.index, palette='Blues_r')
plt.xlabel('Weighted Score  ( Σ |loading| × variance_explained )')
plt.ylabel('Gene Symbol')
plt.title('Top 20 Genes by Weighted PCA Loadings\n(Top 5 Principal Components)')
plt.tight_layout()
plt.show()

# ============================================================
# Step 7: Rerun Gene Selection Using TOP 10 PCs
# ============================================================

"""
## Gene Selection Algorithm — Top 10 PCs

Same algorithm, but now we sum over the top 10 principal components.
Including more PCs means we also account for more subtle patterns of
variation (smaller but still real biological signals).
"""

n_top10 = 10

var_10 = pca_95.explained_variance_ratio_[:n_top10]
print(f"\nVariance explained by top {n_top10} PCs:")
for i, v in enumerate(var_10):
    print(f"  PC{i+1}: {v*100:.4f}%")
print(f"  Combined: {sum(var_10)*100:.4f}%")

# Loadings for top 10 PCs — shape: (10, n_genes)
loadings_10 = pca_95.components_[:n_top10, :]

weighted_scores_10 = np.sum(
    np.abs(loadings_10) * var_10.reshape(-1, 1),
    axis=0
)

gene_scores_10 = pd.Series(weighted_scores_10, index=gene_names)
gene_scores_10_sorted = gene_scores_10.sort_values(ascending=False)

# ---- Output: Top 20 genes (10 PCs) ----
top20_10pc = gene_scores_10_sorted.head(20)

print("\n" + "="*55)
print("  TOP 20 GENES — USING TOP 10 PRINCIPAL COMPONENTS")
print("="*55)
print(f"{'Rank':<6} {'Gene Symbol':<20} {'Weighted Score'}")
print("-"*55)
for rank, (gene, score) in enumerate(top20_10pc.items(), 1):
    print(f"{rank:<6} {gene:<20} {score:.8f}")

# Bar chart — Top 20 genes, 10 PCs
plt.figure(figsize=(10, 7))
sb.barplot(x=top20_10pc.values, y=top20_10pc.index, palette='Greens_r')
plt.xlabel('Weighted Score  ( Σ |loading| × variance_explained )')
plt.ylabel('Gene Symbol')
plt.title('Top 20 Genes by Weighted PCA Loadings\n(Top 10 Principal Components)')
plt.tight_layout()
plt.show()

# ============================================================
# Step 8: Side-by-Side Comparison of Both Lists
# ============================================================

list_5  = list(top20_5pc.index)
list_10 = list(top20_10pc.index)

common      = set(list_5) & set(list_10)
only_in_5   = set(list_5) - set(list_10)
only_in_10  = set(list_10) - set(list_5)

comparison_df = pd.DataFrame({
    'Rank':       range(1, 21),
    'Top 5 PCs':  list_5,
    'Top 10 PCs': list_10,
    'Match':      ['✓ same' if list_5[i] == list_10[i] else '✗ diff' for i in range(20)]
})

print("\n" + "="*65)
print("       SIDE-BY-SIDE COMPARISON: 5 PCs vs 10 PCs")
print("="*65)
print(comparison_df.to_string(index=False))
print(f"\n  Genes in BOTH lists : {len(common)}  → {sorted(common)}")
print(f"  Only in 5-PC list  : {len(only_in_5)}  → {sorted(only_in_5)}")
print(f"  Only in 10-PC list : {len(only_in_10)}  → {sorted(only_in_10)}")

# Side-by-side bar chart
fig, axes = plt.subplots(1, 2, figsize=(16, 7))
sb.barplot(ax=axes[0], x=top20_5pc.values,  y=top20_5pc.index,  palette='Blues_r')
axes[0].set_title('Top 20 Genes — 5 PCs')
axes[0].set_xlabel('Weighted Score')
axes[0].set_ylabel('Gene Symbol')

sb.barplot(ax=axes[1], x=top20_10pc.values, y=top20_10pc.index, palette='Greens_r')
axes[1].set_title('Top 20 Genes — 10 PCs')
axes[1].set_xlabel('Weighted Score')
axes[1].set_ylabel('')

plt.suptitle('Gene Selection Comparison: Top 5 PCs vs Top 10 PCs',
             fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()

# ============================================================
# Step 9: Discussion — Markup answers for Colab Notebook
# ============================================================

"""
---

## Q: Is there any difference between the two gene lists?

Yes, the two lists are **partially different**. While a core set of genes
appears in both lists (the most dominant genes in the data), some genes
are unique to each list.

---

## Why does this happen?

**Using Top 5 PCs:**
The first 5 principal components capture the largest, most dominant
directions of variation in the gene expression data. Genes that load
heavily on these components — i.e., genes that drive the biggest
systematic differences across samples — receive the highest scores.
Only the strongest global signals are reflected here.

**Using Top 10 PCs:**
Adding PCs 6–10 introduces smaller but real biological signals that the
first 5 PCs did not fully capture. Some genes may not stand out in PCs
1–5 but have notably high loadings in PCs 6–10. Because those PCs are
weighted by their (smaller) variance explained, their contribution is
down-weighted but can still shift borderline genes in or out of the top 20.

**In short:** Genes that appear in *both* lists are the most robust
candidates — they dominate the data regardless of how many PCs we use.
Genes that appear in *only one* list are riding on weaker, secondary
signals that only emerge when we look at more PCs.

---

## Comment on the Suitability of this Approach for Gene Selection

### ✅ Strengths

| Strength | Explanation |
|---|---|
| Unsupervised | No class labels required — avoids overfitting to labels |
| Principled weighting | Variance-weighting rewards genes contributing to informative PCs |
| Scalable | PCA handles tens of thousands of genes efficiently |
| Data-driven | No prior biological knowledge needed |

### ⚠️ Limitations

| Limitation | Explanation |
|---|---|
| Linear only | PCA misses non-linear gene-gene interactions |
| Variance ≠ Relevance | High variance does not always mean disease relevance; batch effects or technical noise can dominate early PCs |
| Ignores class labels | A gene can vary a lot across samples but equally in PD and controls — not useful for classification |
| Probe aggregation | Taking mean across probes for the same gene can mask isoform-specific effects |

### 🔬 Conclusion

PCA-based gene selection is a **useful unsupervised pre-screening step**
to reduce the gene space from tens of thousands to a manageable shortlist.
However, it should **not be used in isolation** for final gene selection.
It is best combined with:
- **Supervised methods** (e.g., differential expression analysis using
  limma/DESeq2, LASSO, or Random Forest feature importance) that
  directly use disease labels.
- **Biological pathway enrichment** (e.g., KEGG, GO) to validate that
  selected genes are biologically meaningful in the context of
  Parkinson's disease.

---
"""

print("\n✅ All steps complete.")
print(f"  Top 20 genes (5 PCs):  {list_5}")
print(f"  Top 20 genes (10 PCs): {list_10}")
print(f"  Overlap: {len(common)}/20 genes in common")
