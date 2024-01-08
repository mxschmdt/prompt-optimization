#!/bin/bash
#SBATCH --partition gpu
#SBATCH --gpus 1
#SBATCH --mail-type=ALL

enroot start --rw --mount .:$HOME/evoprompt vscode-server /opt/miniconda3/bin/conda run -n evoprompt python $HOME/evoprompt/main.py
