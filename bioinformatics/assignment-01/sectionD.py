import subprocess
from Bio import AlignIO, Phylo
from Bio.Phylo.TreeConstruction import DistanceCalculator, DistanceTreeConstructor
import matplotlib.pyplot as plt

# 1. Run MUSCLE via Command Line
# This command takes your FASTA and creates a Clustal-formatted alignment
input_fasta = "HBA_sequences.fasta"
output_aln = "HBA_aligned.aln"

print("Running MUSCLE alignment...")
# Adjust "muscle" to the full path if it's not in your System PATH
subprocess.run(["muscle", "-in", input_fasta, "-out", output_aln], check=True)

# 2. Load the Multiple Sequence Alignment (MSA)
alignment = AlignIO.read(output_aln, "fasta")

# 3. Calculate the Distance Matrix
# 'identity' is standard, but 'blosum62' is better for protein evolution
calculator = DistanceCalculator('blosum62')
dm = calculator.get_distance(alignment)

# 4. Construct the Phylogenetic Tree (Neighbor-Joining)
constructor = DistanceTreeConstructor()
nj_tree = constructor.nj(dm)

# 5. Visualization
print("\n===== MSA-BASED NEIGHBOR-JOINING TREE =====")
Phylo.draw_ascii(nj_tree)

# Save/Display a high-quality plot
fig = plt.figure(figsize=(13, 10))
axes = fig.add_subplot(1, 1, 1)
Phylo.draw(nj_tree, axes=axes, do_show=False)
plt.title("Phylogeny of HBA via MUSCLE Alignment")
plt.show()