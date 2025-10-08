import chromadb
import json
from dot_notation_transformer import vectorize_rna

while True:
    choice_1 = input(
        "Select a function:\n"+
        "1 -> search for similar sequences\n"+
        "2 -> quit\n"
    )
    if choice_1 == "1":
        while True:
            choice_2 = input(
                "Select the desired number of similar molecules: "
            )
            qty = -1
            try:
                qty = int(choice_2)
            except:
                print("You must enter a number!")
                continue
            if qty <= 0:
                print("You must enter a positive number!")
                continue

            # asking for data
            rna_seq = input("Enter the RNA sequence: ")
            rna_dot = input("Enter the respective dot-notation sequence: ")

            # computing the respective embedding
            embedding = None
            try:
                embedding = vectorize_rna(rna_seq, rna_dot)
            except:
                print("Your RNA data is invalid!")
                continue

            # dealing with the vector db
            #try:
                # retrieving the vectorized db
            client = chromadb.PersistentClient("./rna_vectorized_db")
            collection = client.get_collection("rna_data")

                # querying the db
            results = collection.query(
                    query_embeddings = embedding,
                    n_results = qty
                )
            """print(
                    "Results: ",
                    [
                        "Metadata: "+str(results["metadatas"][0][i])+"\nDistances: "+str(results["distances"][0][i]) for i in range(len(results[0]["ids"]))
                    ]
                )"""
            for i in results["metadatas"][0]:
                print(i)
            
            #except:
                #print("Vector DB error!")
                #break

    elif choice_1 == "2":
        print("Have a good day!")
        break
    else:
        print("Type correct input")