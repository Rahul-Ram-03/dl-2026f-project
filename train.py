"""DPR training entry point.

    python train.py                     # FiQA, HF BERT encoder
    python train.py dataset=squad
    python train.py model.pooling_type=mean

Hyperparameters: hyperparams.json (shared), overridden by hyperparams-local.json if it exists.
"""
import json
import os
import random

import hydra
import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from src.data_utils.corpus import Corpus
from src.retrievers.models.encoder import build_encoder
from src.training.data import DPRCollator, DPRPairDataset, UniqueDocumentBatchSampler, build_examples
from src.training.trainer import Trainer
from src.training.validation import build_val_set, evaluate_retrieval


def load_hyperparams(general_path: str, local_path: str = None) -> dict:
    """Shared values first, then local values on top (team rule: on Colab only the local file changes)."""
    with open(general_path) as f:
        hp = json.load(f)

    if local_path and os.path.exists(local_path):
        with open(local_path) as f:
            local_hp = json.load(f)
        hp.update(local_hp)
        print(f"Loaded hyperparameters from general '{general_path}' and local '{local_path}'")
    else:
        print(f"Loaded hyperparameters from general '{general_path}' (no local file found)")
    return hp


def set_seed(seed: int):
    # Fix every random generator we use: Python, numpy, torch on CPU and on all GPUs.
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def check_hyperparams(hp: dict):
    """Fail early with a clear message instead of a strange error later."""
    for key in ("lr", "batch_size", "epochs", "seed"):
        if key not in hp or hp[key] is None or hp[key] == -1:
            raise ValueError(f"Set '{key}' in hyperparams.json or hyperparams-local.json (got {hp.get(key)})")


@hydra.main(config_path="config", config_name="train.yaml", version_base=None)
def main(cfg):
    hp = load_hyperparams(cfg.hyperparams_path, cfg.hyperparams_local_path)
    check_hyperparams(hp)
    set_seed(hp["seed"])

    # Device: use the GPU if asked and available, otherwise CPU
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Run name: config name + seed (+ "-shared"), so runs never overwrite each other
    run_name = f"{cfg.run_name}-seed{hp['seed']}" + ("-shared" if hp.get("shared_encoder") else "")

    # Data. Train split for training, validation split for early stopping. Never test.
    corpus = Corpus(dataset_name=cfg.dataset.name, base_dir=f"{cfg.base_path}/retrieval_data")
    train_examples = build_examples(corpus.train, max_queries=hp.get("max_train_queries"))
    val_set = build_val_set(corpus.val, max_queries=hp.get("max_val_queries"))
    print(f"{len(train_examples)} training queries, {len(val_set['queries'])} validation queries, "
          f"{len(val_set['documents'])} validation passages")

    # Encoders: two separate encoders, or the SAME object twice
    query_encoder = build_encoder(cfg.model).to(device)
    document_encoder = query_encoder if hp.get("shared_encoder") else build_encoder(cfg.model).to(device)
    tokenizer = AutoTokenizer.from_pretrained(query_encoder.tokenizer_name)

    q_len = hp.get("query_max_length", 64)       # same lengths as indexing
    d_len = hp.get("doc_max_length", 256)

    # DataLoader: sampler (which pairs), dataset (index -> texts), collator (texts -> tensors)
    # drop_last only if there is more than one batch: with 8 queries and batch 8 we keep the batch
    sampler = UniqueDocumentBatchSampler(train_examples, batch_size=hp["batch_size"], seed=hp["seed"],
                                         drop_last=len(train_examples) > hp["batch_size"])
    loader = DataLoader(
        dataset=DPRPairDataset(train_examples),
        batch_sampler=sampler,
        collate_fn=DPRCollator(tokenizer, q_len, d_len),
        num_workers=hp.get("num_workers", 0),
        pin_memory=device.type == "cuda"
    )

    # Validation function for early stopping: the trainer calls it at the end of each epoch
    def val_fn(q_enc, d_enc):
        return evaluate_retrieval(q_enc, d_enc, tokenizer, val_set, device, q_len, d_len,
                                  batch_size=hp.get("eval_batch_size", 128), k=cfg.top_k)

    # Train
    trainer = Trainer(query_encoder, document_encoder, cfg.model, hp, device, run_name)
    val_to_pass = None if hp.get("skip_validation") else val_fn
    best = trainer.train(loader, val_fn=val_to_pass)
    print(f"[{run_name}] best: {best}")


if __name__ == "__main__":
    main()