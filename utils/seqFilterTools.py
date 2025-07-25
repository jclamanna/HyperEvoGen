import re
import string
import numpy as np
import os
import matplotlib.pyplot as plt
from numpy.random import randint
from Bio import SeqIO, AlignIO

def getWholeSeqIndexes(msa):
	ROW_GAP_LIMIT = .75 

	insertion_mask = np.any(np.char.islower(msa), axis=0)
	insertion_free_msa = msa[:,~insertion_mask]

	gap_ratio = np.sum(insertion_free_msa == '-', axis=1) / insertion_free_msa.shape[1]
	intact_seq_mask = np.where(gap_ratio < ROW_GAP_LIMIT)[0]

	return intact_seq_mask




