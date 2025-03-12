import re
import string
import random
import argparse
import numpy as np
import os
import matplotlib.pyplot as plt
from numpy.random import randint
from Bio import AlignIO
import utils.seqload as seqload

#''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''
# This program preprocesses sequence data from InterPro database through a 4 step process. 

#TO RUN:
#ARGUMENTS: 1. Dataset Name  
#           2. Absolute file path to working directory 
#           3. Filter value  
#           4. Train Split Ratio  
#           5. Test Split Ratio

'''(example): python PreProcessing.py PF00018 /home/tul60699/work/Laura/ 0.2 0.7 0.2'''
#'''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''

#Initialize argparse
# parser = argparse.ArgumentParser()
# parser.add_argument('DATASET_NAME', help= 'Enter the name of the dataset (ex. PF00018)')
# parser.add_argument('-c','--convert', type=str, help="Converts given file from interpro to fasta file")
# parser.add_argument('-m','--munge', type=str, help="Preprocesses given fasta file")
# parser.add_argument('-f','--filter', nargs ='*', help="Filters given fasta file by given filter ratio")
# parser.add_argument('-s','--split', nargs ='*', help="Splits given fasta file by given train/test/val ratios. These values should sum to 1.0")
# parser.add_argument('-a','--all', nargs ='*', help="Takes given fasta file, munges, filers and splits it. Must input filter and ttv split ratios as arguments in that order!")

# args = parser.parse_args()

# -- -- -- -- -- funcs -- -- -- -- -- 
# STEP 1
# This function converts an interpro database file into a FASTA file
def makeFasta(FILEPATH, DATASET):
    print("Beginning preprocessing.\nBeginning step 1: makeFasta...")
    #file names
    input_file = FILEPATH

    output_dir = "./preprocessing/" + DATASET
    os.makedirs(output_dir, exist_ok=True)
    output_file = output_dir + "/" + DATASET + "_interpro.fa"
    
    table = str.maketrans('', '', string.ascii_lowercase)
    fp = open(input_file,"r")
    with open(output_file,"w") as out:
        for line in fp:
            if line.startswith(("#","\n","//")):
                continue
            else:
                line = line.strip().split()
                #print(">" + line[0]+ '\n')
                out.write(">"+ line[0]+'\n')
                out.write(line[1].upper().replace(".","-")+'\n')
                #print(line[1].upper().replace(".","-")+'\n')
    fp.close()
    print("FASTA file written to:", output_file)
    return output_file

# STEP 2
# This function condenses sequences from a FASTA file and outputs a new FASTA file (removes gaps)
def munge(FILEPATH, DATASET):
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
    msa = np.array([list(rec) for rec in alignment])

    # Get the number of columns in the MSA
    num_columns = msa.shape[1]
    num_rows = msa.shape[0]

    freqs = list(map(lambda i: np.unique(msa[:, i], return_counts=True), range(num_columns)))
    mask = []
    dels=[]
    freqDicts = []    
    for i, freq in enumerate(freqs):
        freqDict = dict(zip(freq[0],freq[1]))
        freqDicts.append(freqDict)
        try:
            gap_percent = (freqDict['-']/num_rows)*100
        except KeyError:
            gap_percent = 0

        if gap_percent >= 20:
            mask.append("_")
            dels.append(i)
        else:
            mask.append(1)
        print(f"Column {i}: Gap Percent: {gap_percent}%")

    mask = np.asarray(mask)
    msa = np.delete(msa,dels,axis=1)
    print(mask)
    open(mask_name, 'w')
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

    plt.legend(symbols)
    plt.savefig(hist_name)

    count = 0
    with open(out_name, "w") as fp:
        for i, record in enumerate(alignment):
            out_str=""
            for char in msa[i]:
                out_str += char
            if "----------" in out_str or "X" in out_str or "Z" in out_str or "B" in out_str:
                count+=1
                continue
            fp.write(">"+record.id+"\n")
            fp.write(out_str)
            fp.write('\n')
        
    print("Sequences removed:", count)
    print("Munge complete. Saved to:", out_name)
    return out_name
    fp.close()

# STEP 3
# This function excludes sequences that are too similar
def filterMSA(FILEPATH, DATASET, deg_similarity):
    print("\nBeginning step 3: filterMSA...\n")
    # initialize file names
    in_name = FILEPATH
    out_name = f"preprocessing/{DATASET}/{DATASET}_nope10_short_seqs"
    output_file = f"preprocessing/{DATASET}/{DATASET}_nope10_short_seqs_filter{deg_similarity}"
    
    # remove FASTA names --> want sequences only
    out = open(out_name, 'w')
    pattern = r'^>.*\n' 
    for line in open(in_name, 'r'):
        line = re.sub(pattern, '', line, flags=re.MULTILINE) 
        out.write(line)
    
    # load seqs
    s = seqload.loadSeqs(out_name)[0] #file name
    cutoff = 1-deg_similarity #standard = 0.2
    L = s.shape[1]
    print(f"length of each sequence: {L} amino acids")
    inds = []
    out_seq = []
    while s.shape[0] != 0:
        ind = randint(s.shape[0])
        out_seq.append(s[ind].copy()) # no ref to s
        s = s[np.sum(s == s[ind,:], axis=1)/float(L) < cutoff,:]
        # print(s.shape)

    #with os.fdopen(sys.stdout.fileno(), 'wb', closefd=False) as fp:
    with open(output_file, 'wb') as fp:
        seqload.writeSeqs(fp, np.array(out_seq))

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
    f = open(in_name, 'r')
    seqs = f.read().split("\n")[:-1]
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

# -- -- -- -- -- -- -- -- -- -- -- -- -- -- -- -- -- -- -- -- -- -- -- -- --

# if not os.path.isdir("output/"+args.DATASET_NAME):
#     os.mkdir("output/"+args.DATASET_NAME)

# # if args.all is not None:
#     munge_out = munge(args.all[0], args.DATASET_NAME)
#     filter_out = filterMSA(munge_out, args.DATASET_NAME, float(args.all[1]))
#     ttv(filter_out, args.DATASET_NAME, float(args.all[2]), float(args.all[3]), float(args.all[4]))


# if args.convert is not None:
#     makeFasta(args.convert, args.DATASET_NAME)
# if args.munge is not None:
#     munge(args.munge, args.DATASET_NAME)
# if args.filter is not None:
#     filterMSA(args.filter[0], args.DATASET_NAME, float(args.filter[1]))
# if args.split is not None:
#     ttv(args.split[0], args.DATASET_NAME, float(args.split[1]), float(args.split[2]), float(args.split[3]))

