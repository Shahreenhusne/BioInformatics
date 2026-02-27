# Section B: 

from Bio import SeqIO
from Bio.Align import PairwiseAligner
from Bio.Align import substitution_matrices

# Load sequences from FASTA
fasta_file = "HBA_sequences.fasta"
sequences = list(SeqIO.parse(fasta_file, "fasta"))

# Find Human_HBA1 and Chimpanzee_HBA
human_seq = None
chimp_seq = None
for seq_record in sequences:
    if seq_record.id.startswith("Human_HBA1"):
        human_seq = seq_record.seq
    elif seq_record.id.startswith("Chimpanzee_HBA"):
        chimp_seq = seq_record.seq

if human_seq is None or chimp_seq is None:
    raise ValueError("Sequences not found in FASTA file!")

# Load substitution matrix
blosum62 = substitution_matrices.load("BLOSUM62")

# GLOBAL ALIGNMENT
global_aligner = PairwiseAligner()
global_aligner.mode = 'global'
global_aligner.substitution_matrix = blosum62
global_aligner.open_gap_score = -5
global_aligner.extend_gap_score = -1

global_alignments = global_aligner.align(human_seq, chimp_seq)    #multiple aligements 

print("===== GLOBAL ALIGNMENT =====")
print(global_alignments[0])    #single aligment object
print("Global Alignment Score:", global_alignments.score)
print("Global Alignment Coordinates:", global_alignments[0].aligned)

best_global = global_alignments[0]

# LOCAL ALIGNMENT
local_aligner = PairwiseAligner()
local_aligner.mode = 'local'
local_aligner.substitution_matrix = blosum62
local_aligner.open_gap_score = -5
local_aligner.extend_gap_score = -1

local_alignments = local_aligner.align(human_seq, chimp_seq)

print("\n===== LOCAL ALIGNMENT =====")
print(local_alignments[0])
print("Local Alignment Score:", local_alignments.score)
print("Local Alignment Coordinates:", local_alignments[0].aligned)

best_local = local_alignments[0]


# STEP 5: FUNCTION TO CALCULATE IDENTITY


def calculate_identity(alignment):
    aligned_human = alignment.target
    aligned_chimp = alignment.query
    
    matches = sum(a == b for a, b in zip(aligned_human, aligned_chimp))
    identity = matches / len(aligned_human) * 100
    
    differences = []
    for i, (a, b) in enumerate(zip(aligned_human, aligned_chimp), start=1):
        if a != b:
            differences.append((i, a, b))
    
    return identity, differences

# STEP 6: ANALYZE GLOBAL ALIGNMENT
global_identity, global_differences = calculate_identity(best_global)

print("========== GLOBAL ALIGNMENT ==========")
print(best_global)
print("Global Alignment Score:", best_global.score)
print(f"Global Identity: {global_identity:.2f}%")

if len(global_differences) == 0:
    print("No differences found in global alignment.")
else:
    print("Differences (Position, Human, Chimp):")
    for diff in global_differences:
        print(diff)

# STEP 7: ANALYZE LOCAL ALIGNMENT
local_identity, local_differences = calculate_identity(best_local)
print("\n========== LOCAL ALIGNMENT ==========")
print(best_local)
print("Local Alignment Score:", best_local.score)
print(f"Local Identity: {local_identity:.2f}%")

if len(local_differences) == 0:
    print("No differences found in local alignment.")
else:
    print("Differences (Position, Human, Chimp):")
    for diff in local_differences:
        print(diff)