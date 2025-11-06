'''
Description: 

This is a test file used to experiment with Hot encdoing;
since it used dotproduct this part of the logic is not 
used in the main program as sequence and structure is concatanated;
concatanation is primarily done to preserve the Sequence and Structure 
Data. 

Please refer to the main test file: (hotencode_test.py)

Note: Why use Concatanation not dot product?: 
these applications are conctanated theought
'''
import numpy as np
#dot_seq = input("Enter the sequence: ")
" ...(((((((..((((((.........))))))......).((((((.......))))))..))))))... "

def transform_dot_nt(dot_nt, descriptive_mode = False):
    rank_arr = []
    curr_rank = 0
    highest_rank = 0
    prev = ""
    # -------------------------------- descriptive mode BELOW --------------------------------
    if descriptive_mode:
        print("------------------------------------------")
        print("--- VISUAL RNA PAIRINGS REPRESENTATION ---")
        print("------------------------------------------")
        print("index | symbol")
    # -------------------------------- descriptive mode ABOVE --------------------------------
    for ind, i in enumerate(dot_nt):
        # -------------------------------- descriptive mode BELOW --------------------------------
        if descriptive_mode:
            print(f"{ind:05d}", end=" | ")
        # -------------------------------- descriptive mode ABOVE --------------------------------
        if i == ".":
            # -------------------------------- descriptive mode BELOW --------------------------------
            if descriptive_mode:
                print(".")
            # -------------------------------- descriptive mode ABOVE --------------------------------
            rank_arr.append(-1)
            continue
        if i == "(":
            if prev == i:
                curr_rank += 1
            prev = i
        if i == ")":
            if prev == i:
                curr_rank -= 1
            prev = i
        # -------------------------------- descriptive mode BELOW --------------------------------
        if descriptive_mode:
            print(str(curr_rank)+" "+curr_rank*"-"+i)
        # -------------------------------- descriptive mode ABOVE --------------------------------
        rank_arr.append(curr_rank)
        if curr_rank > highest_rank:
            highest_rank = curr_rank
    res_map = {}
    for i in range(len(rank_arr)):
        if i not in res_map and rank_arr[i] != -1:
            for j in range(i+1, len(rank_arr)):
                if rank_arr[i] == rank_arr[j]:
                    res_map[i] = j
                    res_map[j] = i
                    break
    # -------------------------------- descriptive mode BELOW --------------------------------
    if descriptive_mode:
        print("---------------------------")
        print("--- MAPPED RNA PAIRINGS ---")
        print("---------------------------")
        print("index -> index")
        for key in res_map.keys():
            print(key, " -> ", res_map[key])
    # -------------------------------- descriptive mode ABOVE --------------------------------
    res_arr = []
    for i in range(len(dot_nt)):
        if i in res_map:
            res_arr.append(res_map[i])
        else:
            res_arr.append(-1)
    # -------------------------------- descriptive mode BELOW --------------------------------
    if descriptive_mode:
        print("--------------------------------------")
        print("--- TRANSFORMED RNA PAIRINGS ARRAY ---")
        print("--------------------------------------")
        print(res_arr)
    # -------------------------------- descriptive mode ABOVE --------------------------------
    if not descriptive_mode:
        return res_arr
    else:
        return None

def one_hot_encode_rna(rna_seq, descriptive_mode = False):
    # -------------------------------- descriptive mode BELOW --------------------------------
    if descriptive_mode:
        print("---------------------------")
        print("--- RNA encoding schema ---")
        print("---------------------------")
        print(" "*5+"A G C U")
        print("A -> 1 0 0 0")
        print("G -> 0 1 0 0")
        print("C -> 0 0 1 0")
        print("U -> 0 0 0 1")
    # -------------------------------- descriptive mode ABOVE --------------------------------
    res = []
    for i in rna_seq:
        if i == "A":
            res.append([1, 0, 0, 0])
        if i == "G":
            res.append([0, 1, 0, 0])
        if i == "C":
            res.append([0, 0, 1, 0])
        if i == "U":
            res.append([0, 0, 0, 1])
    # -------------------------------- descriptive mode BELOW --------------------------------
    if descriptive_mode:
        print("----------------------------")
        print("--- Encoded RNA sequence ---")
        print("----------------------------")
        for ind, el in enumerate(res):
            print(rna_seq[ind], " -> ", el)
    # -------------------------------- descriptive mode ABOVE --------------------------------
    if not descriptive_mode:
        return res
    else:
        return None

def vectorize_rna(rna_seq, dot_nt_seq):
    encoded_rna_seq = one_hot_encode_rna(rna_seq)
    encoded_dot_seq = transform_dot_nt(dot_nt_seq)
    #print("RNA: ", encoded_rna_seq)
    m1 = np.array(encoded_rna_seq)
    m2 = np.array(encoded_dot_seq)
    return np.dot(m2, m1).tolist()

#transform_dot_nt(".((((((((....((.(((((...((..((((((.......))..))))..))....)))))..))(((.((..(.((....((....)).....)).).)).))).))))))))..", True)
#one_hot_encode_rna("CCCGGUGACUAUAGAGAGAGGGCCACACCCGUUCCCAUCCCGAACACGGAAGUUAAGCCUCUCAUCGCUGAUGGUACUAUGUGGUUCGCUGCAUGGGAGAGUAGGACGUUGCCGGGU", True)

print(
    vectorize_rna(
        "CCCGGUGACUAUAGAGAGAGGGCCACACCCGUUCCCAUCCCGAACACGGAAGUUAAGCCUCUCAUCGCUGAUGGUACUAUGUGGUUCGCUGCAUGGGAGAGUAGGACGUUGCCGGGU",
        ".((((((((....((.(((((...((..((((((.......))..))))..))....)))))..))(((.((..(.((....((....)).....)).).)).))).)))))))).."
    )
)



"""
      A  G  U  C
A -> [1, 0, 0, 0]
G -> [0, 1, 0, 0]
U -> [0, 0, 1, 0]
C -> [0, 0, 0, 1]

"ACUGU" -> 
"[
    [1, 0, 0, 0],
    [0, 0, 0, 1],
    [0, 0, 1, 0],
    [0, 1, 0, 0],
    [0, 0, 1, 0]
]"

"(())." -> [3, 2, 1, 0, -1]

"ACUGU" * "(())." = ?

                "[
                    [1, 0, 0, 0],
[3, 2, 1, 0, -1]  * [0, 0, 0, 1], =         [a, b, c, d]
                    [0, 0, 1, 0],
                    [0, 1, 0, 0],
                    [0, 0, 1, 0]
                ]

FINAL RESULT:
[
    [3, 0, 0, 0, 0], 
    [0, 0, 0, 0, 0], 
    [0, 0, 1, 0, -1], 
    [0, 2, 0, 0, 0]
]

WE TRANSFORM JSON:
{
    rna: "ACUGU",
    dotseq: "(())."
}
INTO 2D ARRAY:
[[3, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 1, 0, -1], [0, 2, 0, 0, 0]]
[3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, -1, 0, 2, 0, 0, 0]


"""