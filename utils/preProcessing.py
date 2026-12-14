import re
import string
import random
import numpy as np
import os
import matplotlib.pyplot as plt
from numpy.random import randint
from Bio import SeqIO, AlignIO
import utils.seqload as seqload
from utils.seqFilterTools import getWholeSeqIndexes

# STEP 1
# This function converts an interpro database file (Stockholm format) into a FASTA file
def makeFasta(FILEPATH, DATASET):
    print("Beginning preprocessing.\nBeginning step 1: makeFasta...")

    output_file = "./preprocessing/" + DATASET + "/interpro.fa"
    
    AlignIO.convert(FILEPATH, "stockholm", output_file, "fasta")

    print("FASTA file written to:", output_file)
    return output_file

# STEP 2
# This function condenses sequences from a FASTA file and outputs a new FASTA file (removes gaps)
def munge(FILEPATH, DATASET, gap_threshold = 20, sweep_fragments = False):
    print("\nBeginning step 2: munge...\n")
    # Read the MSA file using AlignIO
    fig, ax = plt.subplots()
    alignment = AlignIO.read(FILEPATH, 'fasta')
    mask_name = "preprocessing/" + DATASET +"/"+ DATASET + "_mask.npy"
    hist_name = "preprocessing/" + DATASET + "/"+ DATASET +"_AAFreqHist.png"
    out_name = "preprocessing/" + DATASET + "/"+ DATASET +"_nope10_short.fa"
    fig.set_figheight(10)
    fig.set_figwidth(200)
    
    # Convert the MSA to a numpy ndarray
    msa = np.array([list(record) for record in alignment])
    seq_ids = np.array([record.id for record in alignment])

    if(sweep_fragments):
        held_seqs = getWholeSeqIndexes(msa)
        print(f"Cutting {len(seq_ids) - len(held_seqs)} sequences as probable fragments. Keeping {len(held_seqs)}.")
        msa = msa[held_seqs,:]
        seq_ids = seq_ids[held_seqs]

    num_columns = msa.shape[1]
    num_rows = msa.shape[0]

    freqs = list(map(lambda i: np.unique(msa[:, i], return_counts=True), range(num_columns)))
    mask = []
    dels=[]
    insertions=[]
    freqDicts = []    
    for i, freq in enumerate(freqs):
        freqDict = dict(zip(freq[0],freq[1]))
        freqDicts.append(freqDict)
        try:
            gap_percent = (freqDict['-']/num_rows)*100
        except KeyError:
            gap_percent = 0

        if gap_percent >= gap_threshold:
            mask.append("_")
            dels.append(i)

        elif re.search('[a-z]', "".join([*freqDict])):
            mask.append("_")
            insertions.append(i)

        else:
            mask.append(1)
        print(f"Column {i}: Gap Percent: {round(gap_percent,2)}%")

    mask = np.asarray(mask)
    msa = np.delete(msa,dels + insertions,axis=1)
    print(mask)
    print(f"The mask covers {len(dels)+len(insertions)} masked positions and is {len(mask)} positions long.")
    if len(mask) != num_columns:
        print(f"WARNING! The final MSA has a length of {num_columns} and the mask has a length of {len(mask)}")
        print("You messed up. Don't use this!")
        
    np.save(mask_name, mask)

    symbols = ['G','A','V','P','M','L','I','F','W','C','S','T','Y','H','R','K','Q','N','D','E','-']
    a_color = { 
        "A" : "#7600A8",
        "C" : "#382903",
        "D" : "#D24D57",
        "E" : "#FF0000",
        "F" : "#806C00",
        "G" : "#58007E",
        "H" : "#3455DB",
        "I" : "#9D8319",
        "K" : "#00008B",
        "L" : "#AA8F00",
        "M" : "#B8860B",
        "N" : "#D35400",
        "P" : "#FF00FF",
        "Q" : "#D46A43",
        "R" : "#0000E0",
        "S" : "#1BA39C",
        "T" : "#00AA00",
        "V" : "#BF6EE0",
        "W" : "#5A440D",
        "Y" : "#005500",
        "-" : "lightgrey"
    }
    plotDict = dict((k, []) for k in symbols)
    for d in freqDicts:
        for s in symbols:
            try:
                plotDict[s].append((d[s]/num_rows)*100)
            except KeyError:
                plotDict[s].append(0)

    xLabels = range(1,num_columns+1)
    bot = np.zeros(num_columns)
    for s in symbols:
        ax.bar(xLabels, plotDict[s], width=0.75, bottom = bot, color=a_color[s])
        bot += np.array(plotDict[s])
        print(f"plotted columns for symbol \'{s}\'")
    #Fill in grey for all of the lowercase or other weird characters, for visual niceness.
    ax.bar(xLabels, 100 - bot, width=0.75, bottom = bot, color="lightgrey")
    ax.hlines(y=100-gap_threshold, color='r', linestyle='-', xmin=0, xmax = num_columns)

    plt.legend(symbols)
    plt.savefig(hist_name)
    print(f"Masked {len(dels)} positions with more gaps than the {gap_threshold}% gap threshold")
    print(f"Masked {len(insertions)} positions with gaps under threshold that were insertions")
    print(f"{num_columns - len(dels) - len(insertions)} positions unmasked")

    munged_gaps = []
    passed_gaps = []
    with open(out_name, "w") as fp:
        for i in range(0,msa.shape[0]):
            out_str="".join(msa[i])
            seq_gap_pct = str.count(out_str,'-')/len(out_str)
            if seq_gap_pct > 0.3 or "X" in out_str or "Z" in out_str or "B" in out_str:
                munged_gaps.append(out_str.count("-")/len(out_str))
                continue
            passed_gaps.append(out_str.count("-")/len(out_str))
            fp.write(">"+seq_ids[i]+"\n")
            fp.write(out_str)
            fp.write('\n')

    
    print(f"Sequences removed: {len(munged_gaps)}")
    print(f"sequences remaining: {len(passed_gaps)}" )
    print("Munge complete. Saved to:", out_name)
    return out_name

# STEP 3
# This function excludes sequences that are too similar
def filterMSA(FILEPATH, DATASET, deg_similarity):
    print("\nBeginning step 3: filterMSA...\n")

    in_name = FILEPATH
    output_file = f"preprocessing/{DATASET}/{DATASET}_nope10_short_seqs_filter{deg_similarity}"
    
    input_alignment = AlignIO.read(in_name, "fasta-2line")
    # load seqs
    cutoff = round(1-deg_similarity, 2)
    alignment_length = input_alignment.get_alignment_length()
    print(f"length of each sequence: {alignment_length} amino acids")

    sampling_array = np.array([list(str(record.seq)) for record in input_alignment])
    in_seq_n = sampling_array.shape[0]
    out_seqs = []
    while sampling_array.shape[0] != 0:
        ind = randint(sampling_array.shape[0])
        out_seqs.append(str.join('',sampling_array[ind,:]))
        sampling_array = sampling_array[np.sum(sampling_array == sampling_array[ind,:], axis=1)
                                        /float(alignment_length) < cutoff,:]
    with open(output_file, 'w') as fp:
        for line in out_seqs:
            fp.write(line + "\n")
    print(f"{len(out_seqs)} sequences kept with < {100 - round(deg_similarity * 100)}% identity to each other sequence.")
    print(f"{in_seq_n - len(out_seqs)} sequences filtered out for similarity")
    print("Filtering complete. saved to:", output_file)
    return output_file

# STEP 4
# This function divides sequences into 3 groups: training data, testing data, and validation data
def ttv(FILEPATH, DATASET, TRAINRATIO, TESTRATIO, VAL_RATIO):
    print("\nBeginning step 4: TTV...")

    print(f"Using the following split: \nTrain: {TRAINRATIO} | Test: {TESTRATIO} | Val: {VAL_RATIO}")
    #initialize output file names
    output_file_train = "preprocessing/"+DATASET+ "/train_" + DATASET + "_split" + str(TRAINRATIO)
    output_file_val = "preprocessing/"+DATASET+ "/val_" + DATASET + "_split" + str(VAL_RATIO)
    output_file_test = "preprocessing/"+DATASET+ "/test_" + DATASET + "_split" + str(TESTRATIO)
    
    in_name = FILEPATH
    
    #read seqs
    with open(in_name, 'r') as f:
        seqs = f.read().splitlines()
    random.shuffle(seqs)
    seqs = np.asarray(seqs)
    train, test, val = np.split(seqs, [int(len(seqs)*TRAINRATIO), int(len(seqs)*(TRAINRATIO+TESTRATIO))])
    
    print("\n--Results--")
    print(f"Train: \t{len(train)} ({((len(train)/len(seqs))*100):.1f}%)")
    print(f"Test: \t{len(test)} ({((len(test)/len(seqs))*100):.1f}%)")
    print(f"Val: \t{len(val)} ({((len(val)/len(seqs))*100):.1f}%)")
    print(f"Seqs: \t{len(seqs)} | {len(train)+len(test)+len(val)} = Sum")
    with open(output_file_train,"w") as fp:
        for seq in train:
            fp.write(seq+'\n')
    with open(output_file_val,"w") as fp:
        for seq in val:
            fp.write(seq+'\n')
    with open(output_file_test,"w") as fp:
        for seq in test:
            fp.write(seq+'\n')
    print("\nSplit complete.")
