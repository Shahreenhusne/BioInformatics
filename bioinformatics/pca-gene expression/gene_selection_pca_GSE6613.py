# -*- coding: utf-8 -*-
"""gene_selection_pca_GSE6613.ipynb

# Gene Selection Using PCA on GEO Dataset GSE6613
# Dataset: Parkinson's Disease vs. Controls (Whole Blood Expression)
# GSE6613 contains:
#   - 50 patients with Parkinson's disease
#   - 33 with neurodegenerative diseases other than PD
#   - 23 healthy controls
"""

# ============================================================
# Step 1: Import libraries and set plot styles
# ============================================================

# %matplotlib inline
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sb
import seaborn as sns
plt.style.use('ggplot')

# ============================================================
# Step 2: Install and import GEOparse to load GEO data
# ============================================================

# Run the following pip install commands if not already installed:
# !pip install GEOparse

import GEOparse

"""
We load the GSE6613 dataset directly from the GEO database using the
GEOparse library. This ensures the instructor can run this notebook
without making any manual changes or downloading any files separately.
GEOparse will automatically download and cache the dataset.
"""

gse = GEOparse.get_GEO(geo="GSE6613", destdir="./")

# ============================================================
# Step 3: Prepare the gene expression matrix
# ============================================================

"""
Step 3a: Pivot the samples to get a gene expression matrix.
Rows = probes/genes, Columns = samples.
We then transpose so that Rows = samples, Columns = genes/probes.
"""

# Get expression data: rows = probes, columns = samples
samples = gse.pivot_samples('VALUE')
print("Raw expression matrix shape (probes x samples):", samples.shape)
samples.head()

# ============================================================
# Step 3b: Map probe IDs to gene symbols
# ============================================================

"""
Each row in the expression matrix corresponds to a probe ID.
We map probe IDs to Gene Symbols using the GPL platform annotation table.
"""

gpl = gse.gpls[list(gse.gpls.keys())[0]]  # First (and only) platform
print("GPL annotation columns:", gpl.table.columns.tolist())

# Build probe -> gene symbol mapping
probe_to_gene = dict(zip(gpl.table["ID"].astype(str),
                         gpl.table["Gene Symbol"].astype(str)))

# Map probe IDs to gene symbols on the expression matrix index
samples.index = samples.index.astype(str)
samples['Gene_Symbol'] = samples.index.map(probe_to_gene)

# Drop probes with missing or empty gene symbols
samples = samples[samples['Gene_Symbol'].notna()]
samples = samples[samples['Gene_Symbol'].str.strip() != '']
samples = samples[samples['Gene_Symbol'] != 'nan']

print("After gene symbol mapping, shape:", samples.shape)

# ============================================================
# Step 3c: Handle duplicate gene symbols
# ============================================================

"""
Multiple probes can map to the same gene. We aggregate by taking the
mean expression value across all probes for the same gene symbol.
"""

samples_grouped = samples.groupby('Gene_Symbol').mean()
print("After aggregating duplicates (genes x samples):", samples_grouped.shape)

# Transpose: rows = samples, columns = genes
df = samples_grouped.T
print("Final expression DataFrame shape (samples x genes):", df.shape)
df.head()

# ============================================================
# Step 3d: Visualize the raw expression data
# ============================================================

plt.figure(figsize=(12, 5))
sb.heatmap(df.iloc[:, :100], cmap='viridis')   # Show first 100 genes for clarity
plt.title("Heatmap of Raw Gene Expression (first 100 genes)")
plt.xlabel("Genes")
plt.ylabel("Samples")
plt.tight_layout()
plt.show()

# ============================================================
# Step 4: Standardize the features
# ============================================================

"""
Gene expression values are not equally scaled across genes.
We apply z-score standardization (StandardScaler) to bring all
gene expression values to the same scale before applying PCA.
"""

from sklearn.preprocessing import StandardScaler

X = df.values
gene_names = df.columns.tolist()

scaler = StandardScaler()
scaler.fit(X)
X_scaled = scaler.transform(X)

print("Scaled feature matrix shape:", X_scaled.shape)

# Visualize scaled data
plt.figure(figsize=(12, 5))
sb.heatmap(X_scaled[:, :100], cmap='coolwarm')   # Show first 100 genes
plt.title("Heatmap of Standardized Gene Expression (first 100 genes)")
plt.xlabel("Genes")
plt.ylabel("Samples")
plt.tight_layout()
plt.show()

# ============================================================
# Step 5: Apply PCA - Choose right number of dimensions
# ============================================================

"""
First, we run PCA with all components to understand how many components
are needed to explain 95% of the variance. Then we plot the cumulative
explained variance curve.
"""

from sklearn.decomposition import PCA

n_max = min(X_scaled.shape)  # max possible components
pca_full = PCA(n_components=n_max, random_state=2020)
pca_full.fit(X_scaled)

print("Total Variance explained by all components:",
      sum(pca_full.explained_variance_ratio_ * 100))

# Cumulative variance plot
plt.figure(figsize=(10, 6))
plt.plot(np.cumsum(pca_full.explained_variance_ratio_ * 100), color='steelblue', linewidth=2)
plt.axhline(y=95, color='red', linestyle='--', label='95% threshold')
plt.xlabel('Number of Components')
plt.ylabel('Cumulative Explained Variance (%)')
plt.title('Cumulative Explained Variance by PCA Components')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# ============================================================
# Step 5a: Apply PCA with n_components=0.95 (preserve 95% variance)
# ============================================================

"""
Setting n_components=0.95 tells scikit-learn to automatically select
the minimum number of principal components that together explain at
least 95% of the variance in the data.
"""

pca_95 = PCA(n_components=0.95, random_state=2020)
pca_95.fit(X_scaled)
X_pca_95 = pca_95.transform(X_scaled)

n_components_95 = pca_95.n_components_
print(f"Number of components selected (95% variance): {n_components_95}")
print(f"Shape of transformed data: {X_pca_95.shape}")
print(f"Total variance explained: {sum(pca_95.explained_variance_ratio_*100):.2f}%")

# Visualize the transformed data
plt.figure(figsize=(10, 7))
plt.plot(X_pca_95)
plt.xlabel('Observation (Sample Index)')
plt.ylabel('Transformed Data (Principal Components)')
plt.title('PCA-Transformed Gene Expression Data (95% Variance Threshold)')
plt.tight_layout()
plt.show()

# ============================================================
# Step 6: Gene Selection Using PCA Loadings — TOP 5 PCs
# ============================================================

"""
## Algorithm for Gene Selection:
1. Run PCA (variance = 0.95) — done above
2. Extract loadings (eigenvectors) of the top selected PCs
3. Each loading vector has one coefficient per gene
4. Weight absolute loading values by the variance explained by each PC
5. Sum the weighted absolute loadings across PCs → gene importance score
6. Sort genes by this score (descending) and pick top 20
"""

# --- Using Top 5 PCs ---
n_top = 5

# Variance explained by each of the top 5 PCs
variance_top5 = pca_95.explained_variance_ratio_[:n_top]
print(f"\nVariance explained by top {n_top} PCs:")
for i, v in enumerate(variance_top5):
    print(f"  PC{i+1}: {v*100:.2f}%")

# Loadings matrix: shape = (n_components, n_genes)
# pca_95.components_ has shape (n_components_95, n_genes)
# We take only the first n_top rows
loadings_5 = pca_95.components_[:n_top, :]   # shape: (5, n_genes)

# Build a readable loadings DataFrame (genes as rows, PCs as columns)
loadings_df_5 = pd.DataFrame(
    loadings_5.T,
    columns=[f'PC{i+1}' for i in range(n_top)],
    index=gene_names
)
print(f"\nLoadings DataFrame (top 5 PCs), shape: {loadings_df_5.shape}")
loadings_df_5.head()

# Compute weighted gene scores:
# For each gene: score = sum over PCs of (|loading_coefficient| * variance_explained_by_PC)
weighted_scores_5 = np.zeros(len(gene_names))
for i in range(n_top):
    weighted_scores_5 += np.abs(loadings_5[i, :]) * variance_top5[i]

# Store in a Series for easy sorting
gene_scores_5 = pd.Series(weighted_scores_5, index=gene_names)
gene_scores_5_sorted = gene_scores_5.sort_values(ascending=False)

# Top 20 genes using Top 5 PCs
top20_genes_5pc = gene_scores_5_sorted.head(20)
print("\n" + "="*60)
print("TOP 20 GENES SELECTED USING TOP 5 PRINCIPAL COMPONENTS")
print("="*60)
print(f"{'Rank':<6}{'Gene':<25}{'Weighted Score':<20}")
print("-"*51)
for rank, (gene, score) in enumerate(top20_genes_5pc.items(), 1):
    print(f"{rank:<6}{gene:<25}{score:.6f}")

# Bar plot of top 20 genes (Top 5 PCs)
plt.figure(figsize=(12, 6))
sb.barplot(x=top20_genes_5pc.values, y=top20_genes_5pc.index, palette='Blues_r')
plt.xlabel('Weighted PCA Score (|loading| × variance explained)')
plt.ylabel('Gene Symbol')
plt.title('Top 20 Genes by Weighted PCA Loadings (Top 5 PCs)')
plt.tight_layout()
plt.show()

# ============================================================
# Step 7: Gene Selection Using PCA Loadings — TOP 10 PCs
# ============================================================

"""
We repeat the same algorithm but now using the top 10 principal components
to see if including more PCs changes which genes are selected.
"""

n_top10 = 10

variance_top10 = pca_95.explained_variance_ratio_[:n_top10]
print(f"\nVariance explained by top {n_top10} PCs:")
for i, v in enumerate(variance_top10):
    print(f"  PC{i+1}: {v*100:.2f}%")

loadings_10 = pca_95.components_[:n_top10, :]  # shape: (10, n_genes)

loadings_df_10 = pd.DataFrame(
    loadings_10.T,
    columns=[f'PC{i+1}' for i in range(n_top10)],
    index=gene_names
)
print(f"\nLoadings DataFrame (top 10 PCs), shape: {loadings_df_10.shape}")
loadings_df_10.head()

# Compute weighted gene scores for top 10 PCs
weighted_scores_10 = np.zeros(len(gene_names))
for i in range(n_top10):
    weighted_scores_10 += np.abs(loadings_10[i, :]) * variance_top10[i]

gene_scores_10 = pd.Series(weighted_scores_10, index=gene_names)
gene_scores_10_sorted = gene_scores_10.sort_values(ascending=False)

top20_genes_10pc = gene_scores_10_sorted.head(20)
print("\n" + "="*60)
print("TOP 20 GENES SELECTED USING TOP 10 PRINCIPAL COMPONENTS")
print("="*60)
print(f"{'Rank':<6}{'Gene':<25}{'Weighted Score':<20}")
print("-"*51)
for rank, (gene, score) in enumerate(top20_genes_10pc.items(), 1):
    print(f"{rank:<6}{gene:<25}{score:.6f}")

# Bar plot of top 20 genes (Top 10 PCs)
plt.figure(figsize=(12, 6))
sb.barplot(x=top20_genes_10pc.values, y=top20_genes_10pc.index, palette='Greens_r')
plt.xlabel('Weighted PCA Score (|loading| × variance explained)')
plt.ylabel('Gene Symbol')
plt.title('Top 20 Genes by Weighted PCA Loadings (Top 10 PCs)')
plt.tight_layout()
plt.show()

# ============================================================
# Step 8: Compare the two gene lists side by side
# ============================================================

"""
We now compare the top 20 gene lists obtained using Top 5 PCs vs Top 10 PCs
to identify overlaps and differences.
"""

list_5pc  = list(top20_genes_5pc.index)
list_10pc = list(top20_genes_10pc.index)

common_genes = set(list_5pc) & set(list_10pc)
only_in_5pc  = set(list_5pc) - set(list_10pc)
only_in_10pc = set(list_10pc) - set(list_5pc)

comparison_df = pd.DataFrame({
    'Rank': range(1, 21),
    'Top 5 PCs':  list_5pc,
    'Top 10 PCs': list_10pc,
    'Same?': ['✓' if list_5pc[i] == list_10pc[i] else '✗' for i in range(20)]
})

print("\n" + "="*60)
print("SIDE-BY-SIDE COMPARISON OF THE TWO GENE LISTS")
print("="*60)
print(comparison_df.to_string(index=False))
print(f"\nGenes common to both lists ({len(common_genes)}): {sorted(common_genes)}")
print(f"\nGenes ONLY in Top-5-PC list  ({len(only_in_5pc)}):  {sorted(only_in_5pc)}")
print(f"Genes ONLY in Top-10-PC list ({len(only_in_10pc)}): {sorted(only_in_10pc)}")

# Venn-style comparison bar chart
plt.figure(figsize=(14, 7))
x = np.arange(20)
width = 0.4
scores_5  = [gene_scores_5_sorted[g]  for g in list_5pc]
scores_10 = [gene_scores_10_sorted[g] for g in list_10pc]

plt.subplot(1, 2, 1)
sb.barplot(x=scores_5,  y=list_5pc,  palette='Blues_r')
plt.title('Top 20 — Using 5 PCs')
plt.xlabel('Weighted Score')

plt.subplot(1, 2, 2)
sb.barplot(x=scores_10, y=list_10pc, palette='Greens_r')
plt.title('Top 20 — Using 10 PCs')
plt.xlabel('Weighted Score')

plt.suptitle('Gene Selection Comparison: 5 PCs vs 10 PCs', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()

# ============================================================
# Step 9: Discussion and Analysis
# ============================================================

"""
## Discussion

### Q7: Is there any difference between the two lists? Why is that happening?

The two gene lists (Top 5 PCs vs Top 10 PCs) may show both overlap and
differences. Here is why:

**Why differences occur:**
- When using only the top 5 PCs, we capture the most dominant directions
  of variance in the gene expression data (~the largest patterns). Genes
  that strongly contribute to these dominant components receive high scores.
- When we extend to top 10 PCs, we include additional components that
  capture more subtle but real biological signals — patterns that are
  real but smaller in magnitude. Some genes that were not prominent in the
  first 5 PCs may become important contributors in PCs 6–10, pushing them
  into the top 20 while displacing some genes from the 5-PC list.
- The weighting (by variance explained) down-weights the contribution of
  higher PCs (since they explain less variance), but their cumulative effect
  can still re-rank borderline genes.

**Biological interpretation:**
- Genes appearing in BOTH lists are highly robust candidates — they
  consistently dominate PCA loadings regardless of how many PCs are used.
  These are the strongest candidates for further biological investigation.
- Genes appearing only in the 10-PC list may capture more subtle, secondary
  biological signals in the data (e.g., disease subtypes, co-morbidities).

### Comment on Suitability of This Approach for Gene Selection

**Strengths:**
1. Unsupervised — no need for class labels during gene scoring, which
   avoids overfitting to labels.
2. Captures global variance structure — genes selected are those that
   vary the most systematically across all samples.
3. Fast and scalable — PCA is computationally efficient even for tens of
   thousands of genes.
4. Variance weighting is principled — it proportionally rewards genes
   that contribute to more informative components.

**Limitations:**
1. PCA is a linear method — it may miss non-linear gene relationships.
2. PCA finds directions of maximum variance, NOT directions of maximum
   class separation. A gene can have high variance without being
   biologically relevant to Parkinson's disease.
3. The approach does not directly use disease labels (PD vs. control),
   so selected genes might reflect batch effects or technical variation
   rather than true disease biology.
4. Aggregating probes to gene symbols by mean can mask isoform-specific
   expression differences.

**Conclusion:**
This PCA-based gene selection is a useful unsupervised pre-screening tool
to reduce the gene space from thousands to a manageable candidate list.
However, it should be followed by supervised methods (e.g., differential
expression analysis, LASSO, or Random Forest feature importance) or
biological pathway enrichment analysis to validate biological relevance.
"""

print("\n✅ Assignment Complete.")
print("="*60)
print("Summary:")
print(f"  Dataset: GSE6613 (Parkinson's Disease vs Controls)")
print(f"  Total genes after preprocessing: {len(gene_names)}")
print(f"  PCA components selected at 95% variance: {n_components_95}")
print(f"  Top 20 genes (5 PCs):  {list_5pc}")
print(f"  Top 20 genes (10 PCs): {list_10pc}")
print(f"  Genes in common: {len(common_genes)} / 20")
