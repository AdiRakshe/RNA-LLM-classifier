'''
Description: 
This script is a test for Pinecone + OpenAI integration. 
Connect to Open AI and Pine Cone API,

>Create PineCone Index(same dimention as open Ai embeddings)
Sets Metric to Cosing Similarity. 
>Create a sample embedding to query OpenAI embedding
>Upsert into Pinecone
>Sample query the Vecrtorized Database. 
Resut: 
Tests weather the Upser is working properly before running on enture database. 
Upsert complete
Query Results:
RF00001_example 1.0005 5S ribosomal RNA
bpRNA_RFAM_28917 0.9109 Cyano-1 RNA
bpRNA_RFAM_28866 0.8928 Cyano-1 RNA
bpRNA_RFAM_28937 0.8921 Cyano-1 RNA
bpRNA_RFAM_28918 0.8911 Cyano-1 RNA


References:
>Pinecone Python Client (Official GitHub)
https://github.com/pinecone-io/pinecone-python-client
>Pinecone Documentation — Metadata & Filters
https://docs.pinecone.io/docs/metadata
>OpenAI API Documentation — Embeddings Endpoint
https://platform.openai.com/docs/guides/embeddings
'''
import os
from openai import OpenAI
from pinecone import Pinecone, ServerlessSpec

# Initialize clients Open Ai and Pinecone Client 
client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])

index_name = "rna-openai-embed"

# Create an index if it doesn't exist
if index_name not in [idx["name"] for idx in pc.list_indexes()]:
    pc.create_index(
        name=index_name,
        dimension=1536,   # text-embedding-3-small
        metric="cosine",
        spec=ServerlessSpec(
            cloud="aws",
            region="us-east-1"
        )
    )

index = pc.Index(index_name)

# Example RNA record
rna_id = "RF00001_example"
text_input = "Sequence: AUGCUUAG | Structure: ((..))"

# Create embedding
embedding = client.embeddings.create(
    model="text-embedding-3-small",
    input=text_input
).data[0].embedding

# Upsert into Pinecone
index.upsert([
    (rna_id, embedding, {"sequence": "AUGCUUAG", "structure": "((..))", "family": "5S ribosomal RNA"})
])

print("Upsert complete")

# Query back
query_emb = client.embeddings.create(
    model="text-embedding-3-small",
    input="Sequence: AUGCUUAG | Structure: ((..))"
).data[0].embedding

results = index.query(vector=query_emb, top_k=5, include_metadata=True)

print("Query Results:")
for match in results["matches"]:
    print(match["id"], round(match["score"], 4), match["metadata"]["family"])
