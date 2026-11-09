import subprocess
import matplotlib.pyplot as plt
import pylab
import numpy as np


def make_r20(paths, labels, seqConfig, metricsConfig, visConfig):
    makeDB(paths,metricsConfig)
    compute(labels,paths,metricsConfig)
    plotr20(labels,paths,seqConfig,metricsConfig,visConfig)
    
def makeDB(paths, metricsConfig):
    command=("python ./metrics/utils/HOM_r20.py make_db " +
        paths["r20_path"] + 
        metricsConfig["name"] +
        " " + metricsConfig["r20_pss"] +
        " " + paths["test_path"] +
        " --npos " + metricsConfig['r20_start'] +
        "-" + metricsConfig['r20_end'] 
    )
    subprocess.run(command, shell=True)

def compute(labels, paths, metricsConfig):
    command=(
        "python ./metrics/utils/HOM_r20.py count " +
        paths["r20_path"] + metricsConfig["name"] +
        " " + paths["r20_path"] + "r20_mi " +
        # self.paths["data_path"] + "test_" + self.metricsConfig["sequences_name_pattern"] +
        # paths["data_path"] + "train_" + metricsConfig["sequences_name_pattern"] +
        #paths["test_path"] +
        paths["train_path"] + 
        " " + paths["gen_path"] + 
        " " + paths['data_path'] + "/indep"
        # " " + self.paths["data_path"] + "Indep_" + self.metricsConfig["sequences_name_pattern"] + 
        # " " + self.paths["data_path"] +  "sVAE_" + self.metricsConfig["sequences_name_pattern"] +
        # " " + self.paths["data_path"] +  "Mi3_" + self.metricsConfig["sequences_name_pattern"]
    )
    print(command)
    # for label in labels:
    #     if label == "Target" or label == "HyperEvoGen":
    #         continue
    #     else:
    #         command += f" {paths['data_path']}/{label.lower()}"

    subprocess.run(command, shell=True)

def plotr20(labels, paths, seqConfig, metricsConfig, visConfig):
    fig, ax = pylab.subplots(figsize=(3,3))
    box_font = 1.5
    #xt = np.arange(2,8,1)

    r20_output = np.load(paths["r20_path"] + "r20_mi.npy") 
    print("r20_output shape:", r20_output.shape)
    print("r20_output contents:", r20_output)

    print("before nanmean")
    r20 = np.nanmean(r20_output, axis=1)
    #r20 = np.nanmean(np.where(np.isnan(r20_output), 0, r20_output), axis=1)
    print("after nanmean")
    print(r20)
   
    for i, label in enumerate(labels):
        ax.plot(range(1,11), r20[:,i], linestyle='solid', linewidth=2, alpha=1.0, color=seqConfig[label]['color_set'], marker = 'o', label=label, zorder=seqConfig[label]['z_order'])
  
    pylab.ylabel('r20', fontsize=11)
    pylab.xlabel('High Order Marginals', fontsize=11)
    pylab.tick_params(direction='in',axis='both', which='major', labelsize=9, length=4, width=0.6)
    ax.set_xticks(np.arange(1, 11, 1))
    pylab.tight_layout()
    pylab.legend(fontsize=visConfig['tick_size']-2, loc="lower left")
    if visConfig["show_hp"]:
        ax.set_title(metricsConfig['name'], fontsize = 10)
    pylab.savefig(paths["vis_path"] + "/HOMr20_" + metricsConfig['name'] + ".pdf", dpi=500, format='pdf', bbox_inches='tight')
    pylab.close()
