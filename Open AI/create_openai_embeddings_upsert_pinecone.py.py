#Do not run, as data is upserted already, 
#running this code will just overwrite same data and cost open AI credits#

'''
This script takes RNA Sequence + Structure from local parsed JASON dataset (900Families and 9Sequences);
turns them into Vector Embeddings using text-embedding-3-small 1536 Dimentional Vector,
and upserts the vectorized embeddings to store into Pinecone Vector Database.

References:
>Pinecone Python Client (Official GitHub)
https://github.com/pinecone-io/pinecone-python-client
>Pinecone Documentation — Metadata & Filters
https://docs.pinecone.io/docs/metadata
>OpenAI API Documentation — Embeddings Endpoint
https://platform.openai.com/docs/guides/embeddings
ChatGpt-5 Troubleshooting
'''
import os
import json
import random
from openai import OpenAI
from pinecone import Pinecone, ServerlessSpec

#1. Setup clients (OpenAI + Pinecone)
client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])

INDEX_NAME = "rna-openai-embed"

# 2. Create Pinecone index (if missing)
if INDEX_NAME not in [idx["name"] for idx in pc.list_indexes()]:
    pc.create_index(
        name=INDEX_NAME,
        dimension=1536,   # matches text-embedding-3-small
        metric="cosine",
        spec=ServerlessSpec(
            cloud="aws",
            region="us-east-1"
        )
    )

index = pc.Index(INDEX_NAME)

#3. Load dataset (JSON Lines format)
DATA_FILE = "/Users/user/Documents/RMIT/RNA Classifier/PineconeEmbeddings/rfam_9Families_100Seq.jsonl"

def load_jsonl(path):
    with open(path, "r") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)

records = list(load_jsonl(DATA_FILE))
print(f"Loaded {len(records)} RNA records")

# 4. Concatenation function
def make_text_input(rec):
    return f"Sequence: {rec['sequence']} | Structure: {rec['structure']}"

# Show a preview of concatenated inputs
print("\n Sample concatenated inputs:")
for rec in records[:5]:
    print(make_text_input(rec))

# 5. Insert all records into Pinecone
BATCH_SIZE = 50  # number of records per embedding request

for i in range(0, len(records), BATCH_SIZE):
    batch = records[i:i+BATCH_SIZE]
    texts = [make_text_input(r) for r in batch]

    # Create embeddings in batch of 50
    embs = client.embeddings.create(model="text-embedding-3-small", input=texts).data

    vectors = []
    for j, rec in enumerate(batch):
        vectors.append((
            rec["rna_name"],  # unique ID
            embs[j].embedding,  # 1536-dim embedding
            {
                "sequence": rec["sequence"],
                "structure": rec["structure"],
                "family": rec["family_name"],
                "accession": rec["family_accession"]
            }
        )) 

    index.upsert(vectors=vectors)
    print(f"Upserted {len(vectors)} vectors")

print("Finished inserting all records into PineCone")
