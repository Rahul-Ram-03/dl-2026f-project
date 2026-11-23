#!/bin/bash
#BSUB -J dpr_train
#BSUB -q gpuv100
#BSUB -R "select[gpu32gb]"
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=2GB]"
#BSUB -W 4:00
#BSUB -N
#BSUB -o logs/train_%J.out
#BSUB -e logs/train_%J.err

export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1

RUN=${RUN:-fiqa-bert-lr2e-5}
python train.py run_name=$RUN hyperparams_local_path=hp/$RUN.json