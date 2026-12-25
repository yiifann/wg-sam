# Fair Generalization in Medical Imaging: Controlling Worst-Group Risk



## Overview

This repository contains the supplementary code for the accompanying paper submission and is provided to reproduce the reported experimental results. We propose **WG-SAM**, a bias mitigation method that goes beyond equalizing group-wise loss values by controlling worst-group risk at the level of loss geometry. WG-SAM combines a worst-group multi-objective formulation with sharpness-aware minimization and uses a Frank–Wolfe step to dynamically identify and reweight the worst-performing group during training.



## Quick Start

### 1. Environment Setup

The code was developed and tested with Python 3.11. We recommend creating a dedicated Conda environment and installing the required dependencies from `requirements.txt`:

```bash
conda create -n wgsam python=3.11 -y
conda activate wgsam
pip install -r requirements.txt
```





### 2. Dataset Download

Due to the applicable data use agreements, we cannot redistribute the datasets directly. Please register with the corresponding data providers and download each dataset from the official sources listed in the table below.

| **Dataset** | **Access**                                                   |
| ----------- | ------------------------------------------------------------ |
| CheXpert    | https://stanfordmlgroup.github.io/competitions/chexpert/     |
| PAPILA      | https://www.nature.com/articles/s41597-022-01388-1#Sec6      |
| HAM10000    | https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/DBW86T |





### 3. Dataset Preprocessing

We provide example preprocessing notebooks for **HAM10000** and **PAPILA** at:

- `notebooks/HAM10000.ipynb`
- `notebooks/PAPILA.ipynb`

These notebooks demonstrate how to transform the original datasets into the input format expected by our experiments. The preprocessing pipeline consists of three main steps:

1. Process the dataset metadata.
2. Split the samples into training, validation, and test sets.
3. Save the processed images as pickle files.

After preprocessing, specify the paths to the generated metadata and pickle files in `configs/datasets.json`.

We do not provide a preprocessing notebook for **CheXpert** because the dataset is subject to strict restrictions on unauthorized redistribution, and saved notebook content may indirectly expose dataset information. Nevertheless, CheXpert follows the same preprocessing procedure and random-seed settings used for HAM10000 and PAPILA.

Because the original CheXpert dataset is large, we use a subset containing 223,414 images. The relative paths of the selected images are provided in `Experiments_Datasets/CheXpert/train.csv`, which identifies the exact samples used without redistributing the image files.





### 4. Reproducing the Results

We provide three shell scripts corresponding to the three experiments described in the paper:

- `first_experiments.sh`
- `second_experiments.sh`
- `third_experiments.sh`

Each script automatically executes the required commands and prints the current experiment name and execution progress.

After activating the configured environment, run the scripts from the project root directory:

```bash
./first_experiments.sh
./second_experiments.sh
./third_experiments.sh
```





### 5. Hardware and Reproducibility

All reported results, except for the **HAM10000 experiment using Age as the sensitive attribute** in the third experiment, were obtained using the Apple Silicon MPS backend. The HAM10000 Age experiment was conducted on an NVIDIA Tesla T4 GPU with CUDA.

We observed that changing the hardware or computational backend can introduce numerical differences in the results. Therefore, exact reproduced values may vary when using a different device.





### 6. Additional Experiments

To run additional experiments, modify the command-line arguments in the corresponding shell script. The experiment method, dataset, sensitive attribute and training hyperparameters can be adjusted through the available command-line options.





## Acknowledgements

This codebase is built upon the publicly available **MEDFAIR** framework by Zong et al., (https://github.com/ys-zong/MEDFAIR.git). We thank the original authors for releasing their implementation. 