# ProGenAT Command Line Interface
A command line tool for custom training of the ProGenAT model. 

## Getting Started
You can train a model using ```-t``` by providing either a path to a multiple sequence alignment file or a valid InterPro accession name. In the later case, the msa will be downloaded automatically from InterPro. This file will then be split into training, testing, and validation sets. The ratios for this split can be specified using -tr for training and -vr for validation.

ex.: ```progen.py -t path_to_msa_file -tr train_ratio -vr vaidation_ratio```

Various hyperparameters for training like epochs (```-e```), learning rate (```-lr```), and others can be specified using flags listed in the **Command Line Arguments** section.

A model trained previously can be loaded with ```-l``` given a path to a pytorch model checkpoint.

ex.: ```progen.py -l path_to_model_checkpoint```

## Output 
By default, running model training will save metrics and visualization results in a directory named ```/results``` in the same directory as the main. Unique model training outputs will be output here in folders, whose names will be formatted with training set name as well as all the hyperparameters used for that model as follows: 

```ProGenAT-DATASET-{DATASET NAME}-E{EPOCHS}-TR{TRAIN RATIO}-VR{VALIDATION RATIO}-Curv{CURVATURE}-LD{LATENT DIMENSION}-LR{LEARNING RATE}_BS-{BATCH SIZE}_CLW{COVARIANCE LOSS WEIGHT}_v{VERSION NUMBER}```

Within ```/results``` is a folder ```/checkpoints``` that will store all the checkpoints of different training runs. 

By using ```-o```, you can specify a path to a custom output folder instead of ```/results```.

ex.: ```progen.py -t -o path_to_output_folder -t path_to_msa_file```

## Metrics Calculations
Various metrics calculations will be performed (Covariance, r20, and Hamming) comparing model generated sequences to the testing set and independently generated sequences. These run by default when training or loading a model, running with the ```--no_test``` flag will skip all of these. The results and visualizations of these calculations will be saved in the ```/plots``` folder in the model's output directory. 

## Neighbor Joining
You can provide a file of tip sequences that you wish to perform a neighbor joining algorithm on using ```-s```. Two newick tree files will then be created, one using pariwise hamming distance and another using hyperbolic distance. Accompanying images of these trees will also be generated. These results will be saved in the ```/NeighborJoining``` folder in the output directory.

## Command Line Arguments

```-t```, ```--train```: Specify a path to a sequence alignment file to train a new model on.

```-l```, ```--load```: Loads a trained model checkpoint at specified path.

```-s```, ```--sequences```: Specify path to a file of sequences to pass to model training

```-v```, ```--version```: Choose between model version 4.8 or 4.96.

```-o```, ```--output```: Specify a path to a folder in which the outputs of model training will go. Creates folder /results in current dir by default. 

```--no_preproc```: Disable preprocessing.

```--no_test```: Skip testing step.

```-tr```, ```--train_ratio```: Specify the ratio of how much of the data will be used for training.
    
```-vr```, ```--val_ratio```: Specify the ratio of how much of the data will be used for validation.

```-ds```, ```--deg_similarity```: Specify the degree of similarity for filtering

```-e```, ```--epochs```: Specify the number of training epochs.

```--prior```: Specify the prior distribution.
 
```--post```: Specify the posterior distribution.

```-c```, ```--curvature```: Specify the curvature.

```-lr```, ```--learning_rate```: Specify the learning rate.
    
```-ld```, ```--latent_dim```: Specify the dimension of the latent space.

```-bs```, ```--batch_size```: Specify the batch size.

```-s```, ```--sequences```: Specify path to sequence file for testing and metrics.

```-pd```, ```--pat_dist```: Calculate patristic distances.
    
```-ed```, ```--embed_dist```: Calculate embedding distances.

```-hd```, ```--ham_dist```: Calculate hamming distances.

```-bl```, ```--branch_length```: Specify the branch length for metrics calculation.
    
```-td```, ```--tree_depth```: Specify the tree depth for metrics calculation.

