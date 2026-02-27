# Section C
from Bio import SeqIO
from Bio.Align import PairwiseAligner, substitution_matrices
from Bio.Phylo.TreeConstruction import DistanceMatrix, DistanceTreeConstructor
from Bio import Phylo
import matplotlib.pyplot as plt

# Setup Aligner
aligner = PairwiseAligner()
aligner.substitution_matrix = substitution_matrices.load("BLOSUM62")
aligner.mode = 'global'
aligner.open_gap_score = -5
aligner.extend_gap_score = -1

# Parse Sequences
sequences = list(SeqIO.parse("HBA_sequences.fasta", "fasta"))
names = [s.id for s in sequences]
n = len(sequences)

# Create Distance Matrix, Initialize a lower triangular matrix as required by Biopython
matrix = []
for i in range(n):
    matrix.append([])
    for j in range(i + 1):
        if i == j:
            matrix[i].append(0.0)
        else:
            # Calculate similarity score
            score = aligner.score(sequences[i].seq, sequences[j].seq)
            # Convert similarity to distance (Self-score - pair-score)
            # We use the average of self-scores as a baseline
            self_i = aligner.score(sequences[i].seq, sequences[i].seq)
            self_j = aligner.score(sequences[j].seq, sequences[j].seq)
            max_possible = (self_i + self_j) / 2
            distance = max(0, max_possible - score)
            matrix[i].append(distance)

dm = DistanceMatrix(names, matrix)

# Build the Tree (UPGMA)
constructor = DistanceTreeConstructor()
upgma_tree = constructor.upgma(dm)

# Build the Tree (Neighbor Joining)
nj_tree = constructor.nj(dm)

#  Visualization
print("Phylogeny Construction Complete.")
Phylo.draw_ascii(nj_tree)

# Optional: Better visualization with Matplotlib
fig = plt.figure(figsize=(12, 8), dpi=100)
axes = fig.add_subplot(1, 1, 1)
Phylo.draw(nj_tree, axes=axes, do_show=False)
plt.title("Neighbor-Joining Tree of Hemoglobin Alpha (HBA)")
plt.show()