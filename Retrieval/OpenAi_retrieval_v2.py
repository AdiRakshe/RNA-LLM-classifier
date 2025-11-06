'''
RNA Retrieval using OpenAI Embeddings and Pinecone Database

Description:
This script retrieves RNA embeddings that were generated using OpenAI’s text-embedding-3-small model.
(Used by the front end inside Front end Pipeline to query Pinecone Databases)
It:
> Loads previously upserted 1536-dimensional OpenAI embeddings from Pinecone.
> Accepts RNA sequence and structure input, concatenates them into a single text string.
> Creates an OpenAI embedding for the input text using the same model.
> Queries the Pinecone index for the top-K cosine-similar RNA vectors.
> Returns results as JSON including cosine similarity scores, RNA family names, and related metadata.

Resources and Documentation:
> OpenAI API — https://platform.openai.com/docs/guides/embeddings
> Pinecone Documentation — https://docs.pinecone.io/docs/indexes
> Pinecone Python Client — https://github.com/pinecone-io/pinecone-python-client
> OpenAI Cookbook — https://github.com/openai/openai-cookbook/
> NumPy Documentation — https://numpy.org/doc/stable/
> bpRNA Database — https://bprna.cgrb.oregonstate.edu/
> Rfam Database — https://rfam.xfam.org/
> ChatGPT-5 ChatGPT-5 Troubleshooting and backend routing documentation, and formatting front end outputs
'''


from pathlib import Path
import os, json, random, numpy as np
from openai import OpenAI
from pinecone import Pinecone

#Setup Clients
pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
INDEX_NAME = "rna-openai-embed"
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

#Helpers 
def canonical_seq(s: str) -> str:
    # keep inputs consistent with upsert/query across modules
    return s.upper().replace("T", "U").replace(" ", "").strip()

def canonical_struct(s: str) -> str:
    return "".join(s.split())

def make_text_input(seq, struct):
    return f"Sequence: {seq} | Structure: {struct}"

def find_record(seq, struct, records):
    """Return matching record dict if seq+struct exists for family comparision"""
    s = canonical_seq(seq); t = canonical_struct(struct)
    for r in records:
        if canonical_seq(r["sequence"]) == s and canonical_struct(r["structure"]) == t:
            return r
    return None

#Query Function (core logic)
def query_text(seq, struct, true_family=None, top_k=20):
    """Query Pinecone with seq+struct and return formatted results + stats."""
    seq_c = canonical_seq(seq)
    struct_c = canonical_struct(struct)

    q_text = make_text_input(seq_c, struct_c)
    q_emb = client.embeddings.create(model="text-embedding-3-small", input=q_text).data[0].embedding

    # Query Pinecone
    res = index.query(vector=q_emb, top_k=top_k, include_metadata=True)

    formatted, cosine_vals = [], []
    for rank, m in enumerate(res["matches"], start=1):
        meta = m.get("metadata", {})
        fam = meta.get("family", "N/A")
        cosine_score = float(m.get("score", 0.0))
        cosine_vals.append(cosine_score)
        formatted.append({
            "rank": rank,
            "id": m.get("id", "N/A"),
            "family": fam,
            "cosine_score": round(cosine_score, 4),
            "cosine-similarity_percent": round(cosine_score * 100, 2),
            "sequence": meta.get("sequence", ""),
            "structure": meta.get("structure", "")
        })

    # Stats
    avg_cosine = np.mean(cosine_vals) if cosine_vals else 0.0
    var_cosine = np.var(cosine_vals) if cosine_vals else 0.0
    std_cosine = float(np.sqrt(var_cosine)) if cosine_vals else 0.0

    # Cluster Consistency Label 
    if var_cosine < 0.001:
        cluster_consistency = "Very Tight Cluster "
    elif var_cosine < 0.005:
        cluster_consistency = "Moderately Tight "
    elif var_cosine < 0.02:
        cluster_consistency = "Diverse Cluster "
    else:
        cluster_consistency = "Loose Cluster "

    # Dataset Origin Check 
    train_match = find_record(seq_c, struct_c, train_records)
    test_match  = find_record(seq_c, struct_c, test_records)

    if train_match:
        dataset_origin = "Training Dataset"
        true_family = train_match.get("family_name", None)
    elif test_match:
        dataset_origin = "Test Dataset"
        true_family = test_match.get("family_name", None)
    else:
        dataset_origin = "Not found in Train/Test datasets"
        true_family = None

    # Family Comparison Logic
    top1_family = formatted[0]["family"] if formatted else "N/A"

    if train_match or test_match:
        family_match = sum(1 for r in formatted if r["family"] == true_family)
        denom = max(1, min(top_k, len(formatted)))
        family_match_summary = f"{family_match}/{denom} ({(family_match/denom)*100:.1f}%)"
        predicted_family = None
    else:
        true_family = None
        family_match_summary = None
        predicted_family = top1_family

    return {
        "query_input": q_text,
        "dataset_origin": dataset_origin,
        "true_family": true_family,
        "predicted_family": predicted_family,
        "avg_cosine": round(float(avg_cosine), 5),
        "variance": round(float(var_cosine), 6),
        "std_dev": round(float(std_cosine), 6),
        "cluster_consistency": cluster_consistency,
        "family_match_summary": family_match_summary,
        "results": formatted
    }

#------------------------------------------------------------------------------------------------------------------#

#CLI Testing for Testing SCRIPT for Front END PREP (Not used in the frone END)
def main():
    print("\n RNA Function Retrieval ")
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
        rec = random.choice(train_records)
        result = query_text(rec["sequence"], rec["structure"], true_family=rec["family_name"], top_k=top_k)
        print(json.dumps(result, indent=2))
    elif choice == "2":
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
