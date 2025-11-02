'''
This Code is to test Open AI API key sucessfully works and creates and 
displayes sample Open AI embedding of text-embedding-3-small 1536 Dimentional Vector
------------------------------------------------------------------------------------------------
OpenAI embedding model text-embedding-3-small
>neural network which can convert (RNA sequence + structure) 

text-embedding-3-small is
OpenAI’s Text Embedding 3 family released in 2024
Model projects data into a lantent space with 1536 Features(1536 Dimentional Vector)
Runnig this code will show how the vector is stored and its length 1536.

Description: 
This script.... 

References:
>Pinecone Python Client (Official GitHub)
https://github.com/pinecone-io/pinecone-python-client
>Pinecone Documentation — Metadata & Filters
https://docs.pinecone.io/docs/metadata
>OpenAI API Documentation — Embeddings Endpoint
https://platform.openai.com/docs/guides/embeddings
ChatGpt-5 Troubleshooting and modifying code 

Description: 

Resources:

Resut: 

Libraries Documentation: 

'''

from openai import OpenAI
import os

#Setting Up Open Ai Client: 
client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

# Pre-entered sequence and structure
seq = "UUUUAGCCCUGAUAGCAGUGGAAAUCCUUUUCUUUUUUCCUUUAAAAAAGAAAAGAUUGCAACGAAUAGCAGGAAUAGCU"
struct = "........(((.((...((...((((..(((((..(((.....)))..))))).))))...))...)).)))........"

query = f"Sequence: {seq} | Structure: {struct}"

#text-embedding-3-small model is used which returns a 1536-dimensional vector..
resp = client.embeddings.create(
    model="text-embedding-3-small",
    input=query
)

vector = resp.data[0].embedding

print(f"\nInput: {query}")
print(f"Vector length: {len(vector)}")
print("Vector:\n", vector)
