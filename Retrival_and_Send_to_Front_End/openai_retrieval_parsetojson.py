from pathlib import Path
import os, json, random
from openai import OpenAI
from pinecone import Pinecone
'''
Description:
This Script:
1)Sets up clients for OpenAI (to make embeddings to query) and Pinecone (query vectors)

2)Loads your local JSONL dataset into memory.

3)Defines helpers to build a single string from sequence+structure and to fetch a record by ID.

4)Builds an embedding for the query, queries Pinecone for the top-k similar vectors; formats a clean JSON response:
[rank, id, family, cosine score, %, sequence, structure]

5)CLI mode so you can test methods this will not be called by front end. The function def query_text will be called by
front end API to query e.g FLASK recieves the Jason output and uses JS to render it in Table front end
'''

# 1. Setup clients and API keys locally
#     (API keys must be stored locally inorder to do API calls to Pinecone and Open AI)
pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

INDEX_NAME = "rna-openai-embed"
index = pc.Index(INDEX_NAME)

# 2. Load local dataset 
BASE_DIR = Path(__file__).parent
DATA_FILE = BASE_DIR / "rfam_9Families_100Seq.jsonl"

def load_jsonl(path):
    if not path.exists():
        return []
    with open(path, "r") as f:
        return [json.loads(line) for line in f if line.strip()]

records = load_jsonl(DATA_FILE)

# 3.Helper Function makes text input in format: 
#{"Sequence: UUGUGUGUAGGAGGAAUUGAUUUAUUUCAGU... | Structure: .............((((((..((...((((((..."}
'''The exact text pattern used when embeddings were created for the DB.
    IMPORTANT: The retrieval input must match the same format used during indexing the DB,
'''
def make_text_input(seq, struct):
    return f"Sequence: {seq} | Structure: {struct}"

def fetch_record_by_id(rna_id):
    return next((r for r in records if r["rna_name"] == rna_id), None)

# 4. Query Pinecone and format output core logic function front end
#       will call this function to get Python Dict(Jason-ready file of the results)

'''
>Builds a single input string (same patterns as used for Pinecone DB)
>Generates an embedding with OpenAI,
>Queries Pinecone for top-K 20 matches,
>Returns a clean Python dict (JSON-ready) of results.
'''

def query_text(seq, struct, true_family=None, top_k=20):
    #concatnate into exact format for your embeddings.
    
    q_text = make_text_input(seq, struct)
    # STEP 2: get the embedding vector from OpenAI for the query text
    #query format and embeding vector dimention must match the output dimention of model.
    #Model Used (text-embedding-3-small model is used which returns a 1536-dimensional vector.)
    q_emb = client.embeddings.create(
        model="text-embedding-3-small",
        input=q_text
    ).data[0].embedding

    #STEP 3: query Pinecone
    res = index.query(vector=q_emb, top_k=top_k, include_metadata=True)

    # Prepare a list of formatted results to send to the front end.
    formatted = []
    hits_same = 0

    for rank, m in enumerate(res["matches"], start=1):
        meta = m.get("metadata", {})
        cosine_score = m["score"]
        fam = meta.get("family", "N/A")

        if true_family and fam == true_family:
            hits_same += 1

        formatted.append({
            "rank": rank,
            "id": m.get("id", "N/A"),
            "family": fam,
            "cosine_score": round(cosine_score, 4),
            "cosine-similarity_percent": round(cosine_score * 100, 2),
            "sequence": meta.get("sequence", ""),
            "structure": meta.get("structure", "")
        })

    family_match_percent = round((hits_same / top_k) * 100, 2) if true_family else None
    family_match_summary = f"{hits_same}/{top_k} ({family_match_percent}%)" if true_family else None

    # Final JSON-friendly response for your front end
    return {
        "query_input": q_text,
        "true_family": true_family,
        "family_match_summary": family_match_summary,
        "results": formatted
    }

# 5. CLI Testing Flow (Not for front end)
'''
( not for front end just for cli testing do not call this function in front end)
'''
def main():
    print("\nRNA Retrieval Top 20 Matches")
    print("1: Use dataset ID | 2: Custom Input | 3: Random sample → ", end="")
    choice = input().strip()

    if choice == "1":
        rna_id = input("Enter RNA ID: ").strip()
        rec = fetch_record_by_id(rna_id)
        if rec:
            data = query_text(rec["sequence"], rec["structure"], true_family=rec["family_name"])
            print(json.dumps(data, indent=2))
        else:
            print("No record found.")
    elif choice == "2":
        seq = input("Enter RNA sequence: ").strip()
        struct = input("Enter RNA structure (dot-bracket): ").strip()
        data = query_text(seq, struct)
        print(json.dumps(data, indent=2))
    elif choice == "3":
        rec = random.choice(records)
        data = query_text(rec["sequence"], rec["structure"], true_family=rec["family_name"])
        print(json.dumps(data, indent=2))
    else:
        print("Invalid option")

if __name__ == "__main__":
    main()
