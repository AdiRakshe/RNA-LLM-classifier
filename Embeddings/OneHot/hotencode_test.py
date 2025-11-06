'''
Description: 
HOT ENCODING TEST FULL VECTOR DISPLAY
THis code is to test and experiment the functionality of Hot Encoding and 
view how the Hot encoding Vectors. Test different dimentionality so
it can be stored inside the pince cone DB.

RNA sequences inside the databases are of different number of neuclotides (nc) lengts,
Pinecone requires all the vectors to be of the same dimention inorder to 
calculate the cosine similarity.This is why 200 length for Seqence and structure is made
standard. Note For sequence each Letter is represented by 4 values, when max value is 
200 the total dimentionality of the Hot-encoded Vector is 1000.

1000 because: 
Sequnce: 200x4 + Structure 200
=800+200
=1000

So a sequence and structure will be under 200 as max lengh, if this is changed data needs to be 
upserted inside pine cone as Pince cone must have the same Dimentions for all vectors. When a sequence is 
under 200 (which is most cases), its padded to standardize the values for optimal reterival. 

Results: 
This script demonstrates:
1>One-hot encoding of the RNA sequences AUGC... with 1000 Dimentional Vector
2>Pairing index encoding of RNA structure ((..)).
3>Concatenation of both vectors to form the final Hot-Encoded embedding.

CLI Prints Results:

Sequence length used: 200
Structure length used: 200
------------------------------------------------------------
One-hot sequence shape: (800,)
Structure vector shape: (200,)
Final concatenated embedding shape: (1000,)
------------------------------------------------------------
- Entire one-hot vector (sequence):
FULL ONE-HOT SEQUENCE VECTOR:
[0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 
0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0 ..... ETC 800 total]

- Entire structure vector
- Entire concatenated embedding vector (all values, no truncation)

FULL STRUCTURE PAIRING VECTOR:
[-1, -1, -1, -1, -1, -1, -1, -1, 71, 70, 69, -1....] ETC 200 total

 FINAL CONCATENATED EMBEDDING VECTOR (ALL VALUES):
[0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0..] 1000 values total. 


References and Documentation:

>bpRNA Database — https://bprna.cgrb.oregonstate.edu/
>NCBI RNA Overview — https://www.ncbi.nlm.nih.gov/books/NBK22339/
>Pinecone Documentation — https://docs.pinecone.io/docs/indexes
>Pinecone Python Client — https://github.com/pinecone-io/pinecone-python-client
>OpenAI Embeddings API — https://platform.openai.com/docs/guides/embeddings
>OpenAI Cookbook — https://github.com/openai/openai-cookbook/
>NumPy Documentation — https://numpy.org/doc/stable/
>ChatGpt-5 Troubleshooting, formating outputs in cli. 

'''

import numpy as np

# Max Length: 200 for sequence and 200 for structure. (Each letter of sequence has 4 dimentions)
#   Max length  200 = 1000 Dimentional Vector:Seq(200*4)+200 Structure.
#   Ensures every for Pinecone is of same dimention. 
MAX_LEN = 200  #

# Sample RNA input
seq = "UUUUAGCCCUGAUAGCAGUGGAAAUCCUUUUCUUUUUUCCUUUAAAAAAGAAAAGAUUGCAACGAAUAGCAGGAAUAGCU"
struct = "........(((.((...((...((((..(((((..(((.....)))..))))).))))...))...)).)))........"


# Dictionary Vocab for Sequences. 
# One Hot mapping for Bases A U G C: 
SEQ_VOCAB = {"A": [1,0,0,0], "U": [0,1,0,0], "G": [0,0,1,0], "C": [0,0,0,1]}

#Function to create a flattened array from Rna Sequence: 
#Uses the sequene vocab to Hot encode the Sequence
def one_hot_sequence(seq, max_len=MAX_LEN):
#(Convert RNA sequence to a flattened vector )
    arr = [SEQ_VOCAB.get(base, [0,0,0,0]) for base in seq[:max_len]]
    arr += [[0,0,0,0]] * (max_len - len(arr))
    return np.array(arr).flatten()


# Convert Structure ((...))) to pairing indices [5,4,-1,-1,1,0]
def structure_to_pairs(struct):
    stack = []
    pairs = [-1] * len(struct)
    for i, ch in enumerate(struct):
        if ch == "(":
            stack.append(i)
        elif ch == ")" and stack:
            j = stack.pop()
            pairs[i] = j
            pairs[j] = i
    return pairs

#Ensure the Structure is of max length 200 by padding with -1
# Returns np.array 
def encode_structure(struct, max_len=MAX_LEN):
    """Pading to max length to ensure all the vector lengths are the same."""
    pairs = structure_to_pairs(struct)
    pairs = pairs[:max_len] + [-1] * (max_len - len(pairs))
    return np.array(pairs)


# Combine Sequene ans structure to create a sigular vector. 
def build_embedding(seq, struct):
    seq_vec = one_hot_sequence(seq)
    struct_vec = encode_structure(struct)
    combined = np.concatenate([seq_vec, struct_vec])
    return seq_vec, struct_vec, combined


# Test Run In CLI.This will print the sequence and structure and embedding.
seq_vec, struct_vec, embedding = build_embedding(seq, struct)

print("\nHOT ENCODING TEST — FULL OUTPUT")
print(f"Sequence length used: {MAX_LEN}")
print(f"Structure length used: {MAX_LEN}")
print("------------------------------------------------------------")
print("One-hot sequence shape:", seq_vec.shape)
print("Structure vector shape:", struct_vec.shape)
print("Final concatenated embedding shape:", embedding.shape)
print("------------------------------------------------------------")

# Print full one-hot vector
print("\n FULL ONE-HOT SEQUENCE VECTOR:")
print(seq_vec.tolist())

#Print full structure vector
print("\n FULL STRUCTURE PAIRING VECTOR:")
print(struct_vec.tolist())

#Print full concatenated embedding
print("\n FINAL CONCATENATED EMBEDDING VECTOR (ALL VALUES):")
print(embedding.tolist())

print("\n Done — above is the complete vector (no truncation).")