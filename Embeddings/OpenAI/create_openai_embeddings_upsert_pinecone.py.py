#Do not run, as data is upserted already, 
#running this code will just overwrite same data and cost open AI credits#

'''
Description: 
This script takes RNA Sequence + Structure from local parsed JASON dataset (900Families and 9Sequences);
turns them into Vector Embeddings using Open AIs' text-embedding-3-small 1536 Dimentional Vector,
and upserts the vectorized embeddings to store into Pinecone Vector Database. 
Open Ai creates embeddigns with API but does not store them. 

This scripts calls on Open Ai Api to create Vector embeddigns and uploads (upserts) them into Pinecone DB.
Embeddigns here are created by Open AI's embedding Model. 

References:
>Pinecone Python Client (Official GitHub)
https://github.com/pinecone-io/pinecone-python-client
>Pinecone Documentation — Metadata & Filters
https://docs.pinecone.io/docs/metadata
>OpenAI API Documentation — Embeddings Endpoint
https://platform.openai.com/docs/guides/embeddings
ChatGpt-5 Troubleshooting and formatting cli output. 


'''
import os
import json
import random
from openai import OpenAI
from pinecone import Pinecone, ServerlessSpec

#Setup clients (OpenAI + Pinecone)
client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])

#Name of the Pine cone Index.
INDEX_NAME = "rna-openai-embed"

# Create Pinecone index as per pinecone documentaion, if it does not exist. 
# Metric is defines as cosine. 
# Default region es-east-1
# Dimention set to match the Open AI's dimention.(Correct Dimention must match)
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

#Load dataset created in Data Parse and Alalysis. (9 Fam 100 seq each Jasonl)
DATA_FILE = "/Users/user/Documents/RMIT/RNA Classifier/PineconeEmbeddings/rfam_9Families_100Seq.jsonl"

def load_jsonl(path):
    with open(path, "r") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)

records = list(load_jsonl(DATA_FILE))
print(f"Loaded {len(records)} RNA records")

#Concatenation function
#   This same functin is used to query, its important 
#   Its important the querying vector is the same format as stored vector
#   for similarity to match properly. 

def make_text_input(rec):
    return f"Sequence: {rec['sequence']} | Structure: {rec['structure']}"

# Show a preview of concatenated inputs
print("\n Sample concatenated inputs:")
for rec in records[:5]:
    print(make_text_input(rec))

#Insert all records into Pinecone
#Processess Data in chunks of 50 for faster upserting than one by one. 
BATCH_SIZE = 50  

for i in range(0, len(records), BATCH_SIZE):
    #batch is created until total bactch size is met.
    batch = records[i:i+BATCH_SIZE]
    texts = [make_text_input(r) for r in batch]

    #Generate embeddings from Open AI
    embs = client.embeddings.create(model="text-embedding-3-small", input=texts).data

    vectors = []
    for j, rec in enumerate(batch):
        vectors.append((
            rec["rna_name"],    # rna_name is Unique ID
            embs[j].embedding,  # 1536-dim Open AI embedding
            {                   # metadata to test retrival accuracy/family match
                                
                "sequence": rec["sequence"],
                "structure": rec["structure"],
                "family": rec["family_name"],
                "accession": rec["family_accession"]
            }
        )) 
    #Upserts into Pinecone. 
    index.upsert(vectors=vectors)
    print(f"Upserted {len(vectors)} vectors")

print("Data is finished inserting all records into PineCone FB with Open Ai Embeddings")