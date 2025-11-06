'''
RNA Retrieval using Hot-Encoding and Pinecone Database

Description:
This script retrieves RNA embeddings that were encoded manually using the Hot-Encoding method.
It:
> Loads the one-hot encoded and structure-based vectors stored in Pinecone (1000-dimensional).
> Accepts RNA sequence and dot-bracket structure as input.
> Encodes the input locally using the same one-hot + structure encoding logic.
> Queries Pinecone to find the top-K similar RNA sequences using cosine similarity.
> Returns JSON-formatted results containing cosine scores, matched RNA families, and sequence similarity data.

Resources and Documentation:
> NumPy Documentation — https://numpy.org/doc/stable/
> Pinecone Python Client — https://github.com/pinecone-io/pinecone-python-client
> Pinecone Documentation — https://docs.pinecone.io/docs/indexes
> bpRNA Database — https://bprna.cgrb.oregonstate.edu/
> Rfam Database — https://rfam.xfam.org/
> ChatGPT-5 Troubleshooting and code documentation formatting
'''


from pathlib import Path
import os, json, random
import numpy as np
from pinecone import Pinecone

#Setup Clients
pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
INDEX_NAME = "rna-hotencode"          # dimension=1000, metric='cosine'
index = pc.Index(INDEX_NAME)

#Load Main + Test Datasets
BASE_DIR = Path(__file__).parent
TRAIN_FILE = BASE_DIR / "rfam_9Families_100Seq.jsonl"
TEST_FILE  = BASE_DIR / "rfam_9Families_testSet.jsonl"

def load_jsonl(path):
    if not path.exists(): return []
    with open(path, "r") as f:
        return [json.loads(line) for line in f if line.strip()]

train_records = load_jsonl(TRAIN_FILE)
test_records  = load_jsonl(TEST_FILE)

# Hot-encoding helpers (1000-D = 800 one-hot + 200 structure)
MAX_LEN = 200
SEQ_VOCAB = {"A":[1,0,0,0], "U":[0,1,0,0], "G":[0,0,1,0], "C":[0,0,0,1]}

# Canonicalise exactly like upsert/OpenAI
def canonical_seq(seq: str) -> str:
    return seq.upper().replace("T", "U").replace(" ", "").strip()

def canonical_struct(struct: str) -> str:
    return "".join(struct.split())

def one_hot_sequence(seq: str) -> np.ndarray:
    arr = [SEQ_VOCAB.get(b, [0,0,0,0]) for b in seq[:MAX_LEN]]
    if len(arr) < MAX_LEN:
        arr += [[0,0,0,0]] * (MAX_LEN - len(arr))
    return np.array(arr, dtype=np.float32).flatten()  # 800 dims

def structure_to_pairs(struct: str):
    stack, pairs = [], [-1]*len(struct)
    for i, ch in enumerate(struct):
        if ch == "(":
            stack.append(i)
        elif ch == ")" and stack:
            j = stack.pop()
            pairs[i] = j
            pairs[j] = i
    return pairs

def encode_structure(struct: str) -> np.ndarray:
    # indices 0..MAX_LEN-1 for paired positions; -1 for unpaired
    pairs = structure_to_pairs(struct)
    pairs = pairs[:MAX_LEN] + [-1]*(MAX_LEN - len(pairs))
    arr = np.array(pairs, dtype=np.float32)
    # scale to [-1, 1]-ish: keep -1 as -1; map 0..MAX_LEN-1 to 0..1
    pos = arr >= 0
    if MAX_LEN > 1:
        arr[pos] = arr[pos] / float(MAX_LEN - 1)
    return arr  # 200 dims in {-1} ∪ [0,1]

def build_embedding(seq: str, struct: str) -> np.ndarray:
    v = np.concatenate([one_hot_sequence(seq), encode_structure(struct)]).astype(np.float32)
    # L2-normalise so AUCG and structure channels contribute comparably
    n = np.linalg.norm(v)
    if n > 0:
        v /= n
    return v  # 1000 dims

def make_text_input(seq, struct):
    # Keeping identical to OpenAI construction of seqeunce and structure. 
    return f"Sequence: {seq} | Structure: {struct}"

def find_record(seq, struct, records):
    # Compare against canonicalised dataset values for robustness
    s = canonical_seq(seq)
    t = canonical_struct(struct)
    for r in records:
        if canonical_seq(r.get("sequence","")) == s and canonical_struct(r.get("structure","")) == t:
            return r
    return None

# Query Function (matches OpenAI output schema/logic) ---
def query_text(seq, struct, true_family=None, top_k=20):
    """Query Pinecone with hot-encoded vector and return formatted results + stats."""
    # Canonicalise inputs (must match upsert)
    seq_c = canonical_seq(seq)
    struct_c = canonical_struct(struct)

    q_text = make_text_input(seq_c, struct_c)
    q_vec  = build_embedding(seq_c, struct_c)

    # No filter self is allowed
    res = index.query(
        vector=q_vec.tolist(),
        top_k=top_k,
        include_metadata=True
    )

    formatted, cosine_vals = [], []
    for rank, m in enumerate(res.get("matches", []), start=1):
        raw = float(m.get("score", 0.0))
        score = max(-1.0, min(1.0, raw))  # clamp for reporting
        cosine_vals.append(score)
        meta = m.get("metadata", {}) or {}
        formatted.append({
            "rank": rank,
            "id": m.get("id", "N/A"),
            "family": meta.get("family", "N/A"),
            "cosine_score": round(score, 4),
            "cosine-similarity_percent": round(score * 100, 2),
            "sequence": meta.get("sequence", ""),
            "structure": meta.get("structure", "")
        })

    # Stats (identical logic) ---
    avg_cosine = float(np.mean(cosine_vals)) if cosine_vals else 0.0
    var_cosine = float(np.var(cosine_vals)) if cosine_vals else 0.0
    std_cosine = float(np.sqrt(var_cosine)) if cosine_vals else 0.0

    if var_cosine < 0.001:
        cluster_consistency = "Very Tight Cluster "
    elif var_cosine < 0.005:
        cluster_consistency = "Moderately Tight "
    elif var_cosine < 0.02:
        cluster_consistency = "Diverse Cluster "
    else:
        cluster_consistency = "Loose Cluster "

    # Dataset origin (identical logic)
    train_match = find_record(seq_c, struct_c, train_records)
    test_match  = find_record(seq_c, struct_c, test_records)
    if train_match:
        dataset_origin = "Training Dataset"
        true_family = train_match.get("family_name")
    elif test_match:
        dataset_origin = "Test Dataset"
        true_family = test_match.get("family_name")
    else:
        dataset_origin = "Not found in Train/Test datasets"
        true_family = None

    # Family comparison (identical logic)
    top1_family = formatted[0]["family"] if formatted else "N/A"
    if train_match or test_match:
        denom = max(1, min(top_k, len(formatted)))
        fam_match = sum(1 for r in formatted if r["family"] == true_family)
        family_match_summary = f"{fam_match}/{denom} ({(fam_match/denom)*100:.1f}%)"
        predicted_family = None
    else:
        family_match_summary = None
        predicted_family = top1_family

    return {
        "query_input": q_text,
        "dataset_origin": dataset_origin,
        "true_family": true_family,
        "predicted_family": predicted_family,
        "avg_cosine": round(avg_cosine, 5),
        "variance": round(var_cosine, 6),
        "std_dev": round(std_cosine, 6),
        "cluster_consistency": cluster_consistency,
        "family_match_summary": family_match_summary,
        "results": formatted
    }

#CLI Testing for Testing SCRIPT for Front END PREP (Not used in the frone END)
def main():
    print("\n. RNA Function Retrieval (Hot-Encoding) ")
    print("1: Random from Training | 2: Random from Test | 3: Custom Input")
    choice = input("Enter option: ").strip()

    try:
        top_k = int(input("Enter top-K (1–50): ").strip())
        if not 1 <= top_k <= 50:
            raise ValueError
    except ValueError:
        print("Invalid value. Using K=20.")
        top_k = 20

    if choice == "1":
        if not train_records:
            print("Training set is empty.")
            return
        rec = random.choice(train_records)
        print(f"\nRandom training record → {rec.get('family_name','?')} ({rec.get('rna_name')})")
        result = query_text(rec["sequence"], rec["structure"], true_family=rec.get("family_name"), top_k=top_k)
        print(json.dumps(result, indent=2))
    elif choice == "2":
        if not test_records:
            print("Test set is empty.")
            return
        rec = random.choice(test_records)
        print(f"\nRandom test record → {rec['family_name']}")
        result = query_text(rec["sequence"], rec["structure"], true_family=rec["family_name"], top_k=top_k)
        print(json.dumps(result, indent=2))
    elif choice == "3":
        seq = input("Enter RNA sequence: ").strip()
        struct = input("Enter RNA structure: ").strip()
        result = query_text(seq, struct, top_k=top_k)
        print(json.dumps(result, indent=2))
    else:
        print("Invalid option.")

if __name__ == "__main__":
    main()
