from pathlib import Path
import json

BASE = Path("/Users/user/Documents/RMIT/RNA Classifier/Data Parse and Analysis")
ST_DIR = BASE / "bpRNA_RFAM_st"
FASTA_DIR = BASE / "bpRNA_RFAM_fasta"
FAMILY_FILE = BASE / "family.txt"
OUT_FILE = BASE / "rfam_all.jsonl"

# === Load family.txt ===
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

# === Parse ST file ===
def parse_st_file(st_path: Path):
    lines = [ln.strip() for ln in st_path.read_text().splitlines() if ln.strip()]
    rna_name, seq, struct = None, None, None
    for i, ln in enumerate(lines):
        if ln.startswith("#Name:"):
            rna_name = ln.split(":", 1)[1].strip()
        if i == 3:  # line 4
            seq = ln.strip().upper().replace("T", "U")
        if i == 4:  # line 5
            struct = ln.strip()
    return rna_name, seq, struct

# === Parse FASTA file ===
def parse_fasta_file(fasta_path: Path):
    lines = [ln.strip() for ln in fasta_path.read_text().splitlines() if ln.strip()]
    header = lines[0]
    seq = lines[1].upper().replace("T", "U")
    family_acc = header.split("_")[0].lstrip(">")
    return family_acc, seq

# === Main ===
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

            # Map ST number → FASTA number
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
