import chromadb
import json
from dot_notation_transformer import vectorize_rna

# loading data from the file
file = open("rna_data.jsonl", "r")

# extracting and segregating data into categories
labels = [] # metadata containing names and classification of RNA molecules
embeddings = [] # vectors representing molecular structure
ids = [] # identifiers of valid records
bug_ids = [] # identifiers of invalid records: these are not stored in the DB
counter = 1 # used for ids in the vector DB, corresponds with the order in the jsonl file
for record in file:
    try:
        # deserialization of the current json record
        raw_dict_data = json.loads(record)
        # the respective embedding representing both the sequence and the structure of the current RNA molecule
        processed_embedding = vectorize_rna(
            raw_dict_data["sequence"],
            raw_dict_data["structure"]
        )
        # metadata containing RNA classification labels
        processed_dict_data = {
            "rna_name": raw_dict_data["rna_name"],
            "family_accession": raw_dict_data["family_accession"],
            "family_name": raw_dict_data["family_name"]
        }
        # saving processed data
        embeddings.append(processed_embedding)
        labels.append(processed_dict_data)
        ids.append(str(counter))
    except:
        bug_ids.append(str(counter))
    finally:
        counter += 1 # regardless of errors, all ids correspond with respective lines in the jsonl file
# vectorizing records in ChromaDB
to_vectorize = input("Do you wish to rewrite the DB (Y/N)? ")
if to_vectorize == "Y":
    client = chromadb.PersistentClient("./rna_vectorized_db")
    collection = client.get_or_create_collection("rna_data")
    collection.add(
        metadatas=labels,
        ids = ids,
        embeddings=embeddings
    )