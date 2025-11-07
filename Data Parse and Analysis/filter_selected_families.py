'''
Description:  
This code takes in the entire RFAM data set 42,000 sequences Jason file and filters
9 Families and picks 100 sequences randomly from each chosen family 
to create the main training file. 
#----------------------------#
FAMILIES_TO_KEEP
    "5S ribosomal RNA",
    "U2 spliceosomal RNA",
    "tRNA",
    "Bacterial RNase P class A",
    "Antisense RNA",
    "C4 antisense RNA",
    "Cyano-1 RNA",
    "Glutamine-II riboswitch aptamer",
    "Flavo-1 RNA"

9 Familys Chosen from the (CSV file analysis )
#----------------------------#

RESULTS :
Train DataSet Json: 100 unique Sequences per Family (9 Families)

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

- ChatGpt: Formatting code into a table and logical troubleshooting. 
'''

from pathlib import Path
import json, random
from collections import defaultdict

#Paths
BASE = Path("/Users/user/Documents/RMIT/RNA Classifier/Data Parse and Analysis")
JSONL = BASE / "rfam_balanced.jsonl" # full dataset of 42,000 sequences. 
FILTERED_JSON = BASE / "rfam_selected.jsonl"

# Selected Families
FAMILIES_TO_KEEP = {
    "5S ribosomal RNA",
    "U2 spliceosomal RNA",
    "tRNA",
    "Bacterial RNase P class A",
    "Antisense RNA",
    "C4 antisense RNA",
    "Cyano-1 RNA",
    "Glutamine-II riboswitch aptamer",
    "Flavo-1 RNA"
}

#Number of sequences per family. 
PER_FAMILY = 100  

def main():
    grouped = defaultdict(list)

    # Step 1: Group sequences by family
    with JSONL.open(encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            fam = rec.get("family_name", "unknown")
            if fam in FAMILIES_TO_KEEP:
                grouped[fam].append(rec)

    # Step 2: Sample up to PER_FAMILY per group
    total_written = 0
    with FILTERED_JSON.open("w", encoding="utf-8") as out:
        for fam in FAMILIES_TO_KEEP:
            recs = grouped.get(fam, [])
            if not recs:
                print(f" No sequences found for {fam}")
                continue
            sample = recs if len(recs) <= PER_FAMILY else random.sample(recs, PER_FAMILY)
            for rec in sample:
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"{fam}: {len(sample)} written")
            total_written += len(sample)

    print(f"\n Done! Total written = {total_written}")
    print(f"Filtered JSONL {FILTERED_JSON}")

if __name__ == "__main__":
    main()
