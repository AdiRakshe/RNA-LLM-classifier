'''
Description: 
What this Script Does:

This script is used to create Test Dataset Json file (rfam_9Families_testSet.jsonl)
>This Script is used to Parse: 
    .st Files:(sequence and structure) with
    .fasta Files: (Seqence and accession number)
    Sequence is extracted from Both .st files and and .fasta files 
    This is to match the rigth accession number; which is used to match with the family.
    

> Once RF accesion code is matched, family sequence is matched with family.txt
    [Note:Accession is used to find family info from FTP Server derrived text file.]

> Only chosen 9 Families and Excludes any sequences present inside Primary/Training Dataset:
    "5S ribosomal RNA",
    "U2 spliceosomal RNA",
    "tRNA",
    "Bacterial RNase P class A",
    "Antisense RNA",
    "C4 antisense RNA",
    "Cyano-1 RNA",
    "Glutamine-II riboswitch aptamer",
    "Flavo-1 RNA"


RESULTS of the Script: 
A Json file for Testing with 9 Families  Excludes any sequences present inside Primary/Training Dataset:
(rfam_9Families_100Seq.jsonl)


Resources:
- bpRNA Database: https://bprna.cgrb.oregonstate.edu/
- Rfam RNA Family Database: https://rfam.xfam.org/
- Python 3 Standard Library Documentation: https://docs.python.org/3/

Libraries Documentation: 
Python 3.10+ Documentation
  https://docs.python.org/3/

- pathlib — Object-oriented filesystem paths
  https://docs.python.org/3/library/pathlib.html

- json — Working with JSON and JSONL files (Used to learn how to manipulate Json Files)
  https://docs.python.org/3/library/json.html

- collections.Counter — Counting elements efficiently
  https://docs.python.org/3/library/collections.html#collections.Counter

ChatGpt: Formatting and troubleshooting and logic.
'''
from pathlib import Path
import json, random
from collections import defaultdict

#Base Data Parse and Anylisis Folder. 
BASE = Path("/Users/user/Documents/RMIT/RNA Classifier/AdiCode/Data Parse and Analysis Test&Final Json")

#ST, Fasta and Family Files from the Base Directories.
ST_DIR = BASE / "bpRNA_RFAM_st"
FASTA_DIR = BASE / "bpRNA_RFAM_fasta"
FAMILY_FILE = BASE / "txt_TakenFrom_FTPServer" / "family.txt"

# Training JSON 9 families x 100 Sequences used to 
#   ensure Test files dont contain any Training Files.
TRAIN_JSON = BASE / "rfam_9Families_100Seq.jsonl"

# Output Test Files
TEST_JSON = BASE / "rfam_9Families_testSet.jsonl"


#List of Families Chosen (Refer to the CSV file for Family analysis)
FAMILIES_TO_KEEP = {
    "5S ribosomal RNA",
    "U2 spliceosomal RNA",
    "tRNA",
    "Bacterial RNase P class A",
    "Antisense RNA ",
    "C4 antisense RNA",
    "Cyano-1 RNA",
    "Glutamine-II riboswitch aptamer",
    "Flavo-1 RNA",
}

#Number of sequences to keep Perfamily for the Test Set 9Families x 50: 
#   Changing this value will change number of seq per family in the Jason Output. 
PER_FAMILY = 50 

# This function Mapps the Rfam accesion from Fasta files using
#   family.txt file accessed via ftp server of the Dataset.
#   family.txt has five-separated(len(parts)>=5) colums; 
#   RFnumber gets matched to family name (3rd entry)

def load_family_table(path):
    fam_map = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.startswith("rfam_acc"):  
                continue
            parts = line.strip().split("\t")
            if len(parts) >= 5:
                acc = parts[0]       # RF Accession Code
                desc = parts[3]      # description
                fam_map[acc] = desc
    return fam_map

# Extract RNA name, sequence and dot bracket structure from a .st file.
'''
Function [def parse_st_file] takes in St file strips index i==3(Sequence) and i==4(Structure) and Name from 1st line:

------------ST File Example-------------------------
0]Name: bpRNA_RFAM_2                       #RNA name         
1]Length:  119 
2]PageNumber: 1
3]GCUUACGGCCAUACCACCCUGAGCACGCCC ... etc.  #RNA seq       i==3 index 3   
4].((((((((....((.(((((...((..(( ... etc.  #RNA structure i==4 index 4
'''

def parse_st_file(st_path: Path):
    lines = [ln.strip() for ln in st_path.read_text().splitlines() if ln.strip()]
    rna_name, seq, struct = None, None, None
    for i, ln in enumerate(lines):
        #Extracts the name from first line at index [1]: 
        if ln.startswith("#Name:"):
            rna_name = ln.split(":", 1)[1].strip() 
        # i=3      
        if i == 3:
        #From a st file Code is Normalized, all letters are made uppercase and 
        #   if at all there are any T (thymine) its replaced to U (uracil) to normalize RNA
        #   Many bioinformatics datasets store DNA sequences A, T, G, C in casae there is T gets replaced by U;  
            seq = ln.strip().upper().replace("T", "U")
        if i == 4:
            struct = ln.strip()
    return rna_name, seq, struct

#This function reads FASTA files 
def parse_fasta_file(fasta_path: Path):
    lines = [ln.strip() for ln in fasta_path.read_text().splitlines() if ln.strip()]
    header = lines[0]
    seq = lines[1].upper().replace("T", "U")
    family_acc = header.split("_")[0].lstrip(">")
    return family_acc, seq

# Load training dataset to exclude used sequences
def load_training_pairs(path):
    if not path.exists():
        print(f"Training file not found: {path}")
        return set()
    with path.open(encoding="utf-8") as f:
        data = [json.loads(line) for line in f if line.strip()]
    return {(d["sequence"], d["structure"]) for d in data}

# Main Function: 
# Once the Sequences are cross checked, any sequences in training are skipped from 
# main dataset and randomly 50 sequences per chosen family are picked to crete the test file. 
def main():
    fam_map = load_family_table(FAMILY_FILE)
    used_pairs = load_training_pairs(TRAIN_JSON)

    st_files = sorted(ST_DIR.glob("*.st"))
    print(f"Found {len(st_files)} ST files")

    family_records = defaultdict(list)
    total, matched, mismatched = 0, 0, 0

    for st_file in st_files:
        total += 1
        rna_name, st_seq, struct = parse_st_file(st_file)
        try:
            st_num = int(st_file.stem.split("_")[-1])
        except ValueError:
            continue
        fasta_num = (st_num * 2) - 1
        fasta_file = FASTA_DIR / f"bpRNA_RFAM_{fasta_num}.fasta"
        if not fasta_file.exists():
            continue

        family_acc, fa_seq = parse_fasta_file(fasta_file)
        if st_seq != fa_seq:
            mismatched += 1
            continue
        matched += 1

        family_name = fam_map.get(family_acc, "unknown")
        if family_name not in FAMILIES_TO_KEEP:
            continue

        if (st_seq, struct) in used_pairs:
            continue  # skip sequences which already exist in training

        record = {
            "rna_name": rna_name,
            "family_accession": family_acc,
            "family_name": family_name,
            "sequence": st_seq,
            "structure": struct
        }
        family_records[family_name].append(record)

    # Writing the test File Json
    TEST_JSON.parent.mkdir(parents=True, exist_ok=True)
    total_written = 0

    with TEST_JSON.open("w", encoding="utf-8") as out:
        for fam in FAMILIES_TO_KEEP:
            recs = family_records.get(fam, [])
            if not recs:
                print(f"No unused sequences found for {fam}")
                continue

            sample_count = min(PER_FAMILY, len(recs))
            sample = random.sample(recs, sample_count)
            for r in sample:
                out.write(json.dumps(r, ensure_ascii=False) + "\n")

            print(f" {fam}: {sample_count}/{len(recs)} written")
            total_written += sample_count

    print(f"\n Done! {total_written} total sequences written.")
    print(f"Matched ST-FASTA pairs: {matched} | Mismatched: {mismatched}")
    print(f"Saved test file → {TEST_JSON}")

if __name__ == "__main__":
    main()
