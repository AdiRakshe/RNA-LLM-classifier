'''
Do NOT re-run after upserting, as it overwrites same data and spends open Ai credits

Description: 
Detailed mechanicm of how hot encoding is created is described in:
hotencode_test.py file

>This file additionally loads the dataset for embedding of
9Families, 100 sequences 
>Encodes all sequenes and structure into a 1000dimentional Vector.
>Builds the Embedding and upserts(uploads) all the 900 embeddigns to pinecone.


References:
>bpRNA Database — https://bprna.cgrb.oregonstate.edu/
>NCBI RNA Overview — https://www.ncbi.nlm.nih.gov/books/NBK22339/
>Pinecone Documentation — https://docs.pinecone.io/docs/indexes
>Pinecone Python Client — https://github.com/pinecone-io/pinecone-python-client
>OpenAI Embeddings API — https://platform.openai.com/docs/guides/embeddings
>OpenAI Cookbook — https://github.com/openai/openai-cookbook/
>NumPy Documentation — https://numpy.org/doc/stable/
>ChatGpt-5 Troubleshooting, formating outputs. 
'''

import os
import json
import numpy as np
from pinecone import Pinecone, ServerlessSpec

# --- Setup Pinecone client ---
pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
INDEX_NAME = "rna-hotencode"

# Max RNA length (truncate or pad shorter ones)
MAX_LEN = 200

# Max Length: 200 for sequence and 200 for structure. (Each letter of sequence has 4 dimentions)
#   Max length  200 = 1000 Dimentional Vector:Seq(200*4)+200 Structure.
#   Ensures every for Pinecone is of same dimention. 
DIMENSION = (MAX_LEN * 4) + MAX_LEN  # 1000 = 800 + 200 if MAX_LEN=200

#Create Pinecone index if not exists 
# metric is cosine
if INDEX_NAME not in [idx["name"] for idx in pc.list_indexes()]:
    pc.create_index(
        name=INDEX_NAME,
        dimension=DIMENSION,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1")
    )
index = pc.Index(INDEX_NAME)

# Dictionary Vocab for Sequences. 
# One Hot mapping for Bases A U G C:
SEQ_VOCAB = {"A": [1, 0, 0, 0], "U": [0, 1, 0, 0], "G": [0, 0, 1, 0], "C": [0, 0, 0, 1]}

#Function to create a flattened array from Rna Sequence: 
#Uses the sequene vocab to Hot encode the Sequence
def one_hot_sequence(seq: str, max_len=MAX_LEN):
    """Convert RNA sequence into flattened one-hot vector."""
    arr = [SEQ_VOCAB.get(base, [0, 0, 0, 0]) for base in seq[:max_len]]
    arr += [[0, 0, 0, 0]] * (max_len - len(arr))
    return np.array(arr).flatten()

# Convert Structure to paring indices
def structure_to_pairs(struct: str):
    """
    Convert dot-bracket notation '((..))' → [5,4,-1,-1,1,0]
    where paired bases refer to indices of partners, and -1 = unpaired.
    """
    stack = []
    pairs = [-1] * len(struct)
    for i, ch in enumerate(struct):
        if ch == "(":
            stack.append(i)
        elif ch == ")":
            if stack:
                j = stack.pop()
                pairs[i] = j
                pairs[j] = i
    return pairs

#Ensure the Structure is of max length 200 by padding with -1
# Returns np.array 
def encode_structure(struct: str, max_len=MAX_LEN):
    """Pad/truncate the pairing index list to fixed length."""
    pairs = structure_to_pairs(struct)
    pairs = pairs[:max_len] + [-1] * (max_len - len(pairs))
    return np.array(pairs)

# Combine Sequene ans structure to create a sigular vector. 
def build_embedding(seq, struct):
    """Concatenate one-hot sequence vector and numeric structure vector."""
    seq_vec = one_hot_sequence(seq)
    struct_vec = encode_structure(struct)
    return np.concatenate([seq_vec, struct_vec])

# Load dataset 
DATA_FILE = "/Users/user/Documents/RMIT/RNA Classifier/AdiCode/Embeddings SetUp/Hot Encoding Embedding SetUp/rfam_9Families_100Seq.jsonl"
with open(DATA_FILE, "r") as f:
    records = [json.loads(line) for line in f if line.strip()]

print(f"Loaded {len(records)} RNA records for upsert.")

#Upsert in batches of 50 with metadata. 
#Builds embeddings, attaches rna_name with its corrospoinding sequene and structure embedding. 
BATCH_SIZE = 50
for i in range(0, len(records), BATCH_SIZE):
    batch = records[i:i+BATCH_SIZE]
    vectors = []
    for rec in batch:
        vec = build_embedding(rec["sequence"], rec["structure"]).astype(float)
        vectors.append((
            rec["rna_name"],
            vec.tolist(), #float values
            {
                "sequence": rec["sequence"],
                "structure": rec["structure"],
                "family": rec["family_name"],
                "accession": rec["family_accession"]
            }
        ))

    index.upsert(vectors=vectors)
    print(f"Upserted {len(vectors)} vectors ({i+len(vectors)}/{len(records)})")

print("Finished inserting all Hot-Encoding vectors into Pinecone.")
