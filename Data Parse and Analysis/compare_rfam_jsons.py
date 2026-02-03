'''
Description:  
This script ensures both the Train and Test JSONs datasets have unique sequences but same families.
Train and Test Datasets are compared and how many unique sequences for each family are present in each
data set.

Pine Cone Embeddings are created from the Train set 9 Families x 100 Sequences each.
Test and Train Datasets both are used to conduct tests for Retrival (With True Family known in backend);
While Vectorized databases is queried only with Vector Embeddings. 

This is scalabe to larger datasets; when using larger test sets and train sets with more families.  

#--------------------------------#
RESULTS COMPARISION:
Train DataSet: 100 unique Sequences per Family and Test 50 Sequences per same family.

CLI OUTPUT of this scrpit: 
Shared families (9):
--------------------------------------------------
Family Name                                   | Train | Test
--------------------------------------------------
5S ribosomal RNA                              |   100 |   50
Antisense RNA which regulates isiA expression |   100 |   50
Bacterial RNase P class A                     |   100 |   50
C4 antisense RNA                              |   100 |   50
Cyano-1 RNA                                   |   100 |   50
Flavo-1 RNA                                   |   100 |   50
Glutamine-II riboswitch aptamer               |   100 |   50
U2 spliceosomal RNA                           |   100 |   50
tRNA                                          |   100 |   50
----------------------------------------------------

Resources: 
Resources:
- bpRNA Database: https://bprna.cgrb.oregonstate.edu/
- Rfam RNA Family Database: https://rfam.xfam.org/
- Python 3 Standard Library Documentation: https://docs.python.org/3/

Libraries Documentation: 
Python 3.10+ Documentation
  https://docs.python.org/3/

- pathlib — Object-oriented filesystem paths
  https://docs.python.org/3/library/pathlib.html

- json — Working with JSON and JSONL files
  https://docs.python.org/3/library/json.html

- collections.Counter — Counting elements efficiently
  https://docs.python.org/3/library/collections.html#collections.Counter

ChatGpt: 
- Used for Formatting ClI into a table and logical troubleshooting. 
'''

#Imports: 
from pathlib import Path
import json
from collections import Counter


#Jason Paths(###Change to absolute Paths:###)
#Structure of each Json file: 
#{"family_name": "RF00001_tRNA", "rna_name": "tRNA-Ala", "sequence": "GGCUAA...", "structure": "(((...)))"}
BASE_DIR = Path(__file__).resolve().parent
TRAIN_JSON = BASE_DIR / "rfam_9Families_100Seq.jsonl"
TEST_JSON  = BASE_DIR / "rfam_9Families_testSet.jsonl"


#Reads Json File to Return List of Python Dicts Records: 
def load_jsonl(path):
    records = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    return records


#Loads Test and Training Datasets and prints length into CLI:
def compare_json_files(train_path, test_path):
    train = load_jsonl(train_path)
    test = load_jsonl(test_path)

    print(f"Training set length is: {len(train)} records.")
    print(f"Test set length is:     {len(test)} records.\n")

    
    train_family_counts = Counter([r["family_name"] for r in train])
    test_family_counts  = Counter([r["family_name"] for r in test])

    train_families = set(train_family_counts.keys())
    test_families  = set(test_family_counts.keys())

    shared_families = sorted(train_families & test_families)
    only_in_train = sorted(train_families - test_families)
    only_in_test  = sorted(test_families - train_families)


    #Prints a structured Table Format. 
    print(f"Number of Shared families ({len(shared_families)}):")
    print("-" * 50)
    print(f"{'Family Name':45} | Train | Test")
    print("-" * 50)
    for fam in shared_families:
        print(f"{fam:45} | {train_family_counts[fam]:>5} | {test_family_counts[fam]:>4}")
    print("-" * 50)

    if only_in_train:
        print(f"Families only in TRAIN: {', '.join(only_in_train)}")
    if only_in_test:
        print(f"Families only in TEST: {', '.join(only_in_test)}")

    print()

    #Compare RNA names to make sure none of the exact sequences match
    train_names = {r["rna_name"] for r in train}
    test_names  = {r["rna_name"] for r in test}
    overlapping_names = train_names & test_names

    print(f"RNA name overlap: {len(overlapping_names)}")
    if overlapping_names:
        print("Overlapping RNA names (first 10):")
        for name in list(overlapping_names)[:10]:
            print(f"  - {name}")
    else:
        print("No overlapping RNA names found.")

    print()

    #sequence overlap check
    train_seq = {r["sequence"] for r in train}
    test_seq  = {r["sequence"] for r in test}
    overlapping_seq = train_seq & test_seq
    print(f"Overlapping sequences: {len(overlapping_seq)}")
    if overlapping_seq:
        print("Example duplicate sequences:")
        for seq in list(overlapping_seq)[:2]:
            print(seq[:60] + "...")
    else:
        print("No identical sequences across datasets.\n")

if __name__ == "__main__":
    compare_json_files(TRAIN_JSON, TEST_JSON)
