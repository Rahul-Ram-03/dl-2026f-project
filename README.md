# 02456 Retrieval Project

Code for the information retrieval project in the 02456 Deep Learning course (Fall 2026).

## Setup

Requires Python 3.12+.

```bash
pip install -r requirements.txt
```

## Usage

```bash
python main.py            # Run TF-IDF on FIQA
python main.py top_k=20   # Override a config value
```

This prints Recall@k, Precision@k and MRR@k for the validation and test splits (add `eval_train=true` to include train). Settings are managed with Hydra in `config/`.

## Structure

```
config/           Experiment, dataset, retriever, and model settings.
main.py           Runs retrieval (TF-IDF, BM25 or DPR) and evaluation.
train.py          Trains DPR.
src/
├── data_utils/   Dataset loading, corpus, document and query classes.
├── retrievers/   Retriever base class, TF-IDF, BM25, DPR and the Transformer encoder.
├── training/     DPR loss, data, trainer and validation.
└── evaluation/   Precision@k, Recall@k and MRR.
```
## Repo structure

```
.
+-- checkpoints
|
+-- data
|
+-- models
|
+-- utils
|
+-- .gitignore
|
+-- hyperparams.json
|
+-- README.md
|
+-- requirements.txt
```
Please run the command `sh setup.sh` (on linux/mac) or `.\setup.ps1` (on windows) as your first step.<br><br>
Please use relative paths (<code>./checkpoints/model1/checkpoint1...</code>) instead of fixed paths.<br><br>
Use `hyperparams-local.json` for local testing. Modify `hyperparams.json` if and only if the (changes to the) param values have been agreed upon.<br><br>
Similarly, modify `requirements-local.txt` for your local changes and modify the "shared" file only if the new/updated packages don't break the code.<br><br>
