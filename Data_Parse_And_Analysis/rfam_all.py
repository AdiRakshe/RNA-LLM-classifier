'''
Description:  

This code Builds the primary Json file with 42,000 sequences
Combining ST; Fata ; FTP family.txt file.

The Jason file written out by this is what is filtered with further code
    in (create_test_dataset.py and filter_selected_families.py)
    >Test
    >Train 
Testing text
Reads every .st file(sequence+structure) matches with .fasta(sequence+accesion)
    Once the same squence is confirmed, Family.txt is searched for corrosponding RFacession code 
    for family information. 

Note: Many databases such as Rfam and bpRna store RNA sequences; but sometimes they can contain 
    DNA style letter T do to formatting.Hence the code ensure all the sequences are 
    (captial and changes if there is letter T to U)

Many databases — including Rfam and bpRNA — store sequences as if they’re RNA, 
but sometimes they actually contain DNA-style letters (T) due to legacy formats or automated exports.

RESULTS:
Primary Json file with name, family-accesion, family name, sequence for all 42,000 records. 
{"rna_name": "bpRNA_RFAM_29851", "family_accession": "RF01705", "family_name": "Flavo-1 RNA", "sequence": "UUGUGUUAGGGAUUGAUGCGGCAUCCUU"}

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
import json

BASE = Path("/Users/user/Documents/RMIT/RNA Classifier/Data Parse and Analysis")
ST_DIR = BASE / "bpRNA_RFAM_st"
FASTA_DIR = BASE / "bpRNA_RFAM_fasta"
FAMILY_FILE = BASE / "family.txt"
OUT_FILE = BASE / "rfam_all.jsonl"

# Load family.txt 
def load_family_table(path):
    fam_map = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.startswith("rfam_acc"):  # skip header
                continue
            parts = line.strip().split("\t")
            if len(parts) >= 5:
                acc = parts[0]       # RFxxxxx
                desc = parts[3]      # description (family name)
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
# Parse ST files
def parse_st_file(st_path: Path):
    lines = [ln.strip() for ln in st_path.read_text().splitlines() if ln.strip()]
    rna_name, seq, struct = None, None, None
    for i, ln in enumerate(lines):
        if ln.startswith("#Name:"):
            rna_name = ln.split(":", 1)[1].strip()
        if i == 3:  # line 4
            #From a st file Code is Normalized, all letters are made uppercase and 
            #   if at all there are any T (thymine) its replaced to U (uracil) to normalize RNA
            #   Many bioinformatics datasets store DNA sequences A, T, G, C in case there is T gets replaced by U;
            seq = ln.strip().upper().replace("T", "U")
        if i == 4:  # line 5
            struct = ln.strip()
    return rna_name, seq, struct

#Parse FASTA file:
#Seq is ensured its in capital format and if there is a T is its replaced with U; incase of DNA sequence letter.
'''
0]>RF00001_AB001721.1_2735-2851
1]CCCGGUGACUAUAGAGAGAGGGCCACACCCGUUCCCAUCCCG
'''
def parse_fasta_file(fasta_path: Path):
    lines = [ln.strip() for ln in fasta_path.read_text().splitlines() if ln.strip()]
    header = lines[0]
    seq = lines[1].upper().replace("T", "U")
    family_acc = header.split("_")[0].lstrip(">")
    return family_acc, seq

# Main function to combine and write Json file. 
def main():
    fam_map = load_family_table(FAMILY_FILE)

    st_files = sorted(ST_DIR.glob("*.st"))
    total_files = len(st_files)
    print(f"Found {total_files} ST files in {ST_DIR}")

    total, matched, mismatched = 0, 0, 0
    with OUT_FILE.open("w", encoding="utf-8") as out:
        for idx, st_file in enumerate(st_files, start=1):
            total += 1
            print(f"[{idx}/{total_files}] Processing {st_file.name}")

            rna_name, st_seq, struct = parse_st_file(st_file)

            # (Map ST number with FASTA number)
            try:
                st_num = int(st_file.stem.split("_")[-1])
            except ValueError:
                print(f"Could not extract number from {st_file.name}")
                continue
            fasta_num = (st_num * 2) - 1
            fasta_file = FASTA_DIR / f"bpRNA_RFAM_{fasta_num}.fasta"

            if not fasta_file.exists():
                print(f"Missing FASTA for {st_file.name}")
                continue

            family_acc, fa_seq = parse_fasta_file(fasta_file)

            if st_seq == fa_seq:
                matched += 1
            else:
                mismatched += 1
                print(f"Sequence mismatch in {st_file.name}")
                continue

            family_name = fam_map.get(family_acc, "unknown")

            record = {
                "rna_name": rna_name,
                "family_accession": family_acc,
                "family_name": family_name,
                "sequence": st_seq,
                "structure": struct
            }
            out.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"Finished. Total ST: {total}, Matches: {matched}, Mismatches: {mismatched}")
    print(f"JSONL written → {OUT_FILE}")

if __name__ == "__main__":
    main()
