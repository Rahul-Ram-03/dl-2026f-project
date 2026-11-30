#!/bin/bash
#BSUB -J dpr_eval
#BSUB -q gpuv100
#BSUB -R "select[gpu32gb]"
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=2GB]"
#BSUB -W 1:00
#BSUB -o logs/eval_%J.out
#BSUB -e logs/eval_%J.err

export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1

RUN=${RUN:-fiqa-bert-lr2e-5-seed42}
DATASET=${DATASET:-fiqa}
INDEX=${INDEX:-flat}
python main.py dataset=$DATASET retriever=dpr retriever.checkpoint_path=checkpoints/$RUN/encoders.pt retriever.index_type=$INDEX