"""Validation for early stopping, using the metrics defined in src/evaluation/metrics.py

The passage pool here is only the unique passages of the validation split, so the numbers are higher than the final evaluation on
all_documents. We use them to compare epochs and runs, not in the report.
"""
import torch

from src.training.data import _as_list, doc_key
from src.data_utils.query import Query
from src.evaluation.metrics import Evaluate

def build_val_set(split, max_queries: int = None) -> dict:
    """Returns {"queries": [str], "documents": [str], "relevant": [list of document indices]}.
    Identical passages become one document, so a duplicate cannot hide the right answer."""
    documents, index_of = [], {}
    queries, relevant = [], []
    for row in split:
        rel = []
        for text in _as_list(row["text"]):
            if not (text and text.strip()):
                continue
            key = doc_key(text)
            if key not in index_of:
                index_of[key] = len(documents)
                documents.append(text)
            rel.append(index_of[key])
        if rel:
            queries.append(row["question"])
            relevant.append(sorted(set(rel)))
        if max_queries is not None and len(queries) >= max_queries:
            break
    return {"queries": queries, "documents": documents, "relevant": relevant}


@torch.no_grad()
def encode_texts(encoder, tokenizer, texts, max_length, batch_size, device) -> torch.Tensor:
    """Encodes texts in batches, in eval mode. Returns N x emb_dim on CPU."""
    was_training = encoder.training
    encoder.eval()                                         # dropout off
    out = []
    for start in range(0, len(texts), batch_size):
        enc = tokenizer(texts[start:start + batch_size], padding=True, truncation=True,
                        max_length=max_length, return_tensors="pt")
        vectors = encoder(enc["input_ids"].to(device), enc["attention_mask"].to(device))
        out.append(vectors.float().cpu())
    encoder.train(was_training)                            # give the encoder back as we found it
    return torch.cat(out)


def topk_relevancies(scores: torch.Tensor, relevant: list[list[int]], k: int) -> list[list[bool]]:
    """For each query, the top-k documents by score marked True if relevant, best first.
    This is the input format of Evaluate()."""
    k = min(k, scores.size(1))                        # cannot retrieve more documents than exist
    top = scores.topk(k, dim=1).indices               # n_queries x k, sorted best first
    result = []
    for i, rel in enumerate(relevant):
        rel_set = set(rel)
        result.append([idx in rel_set for idx in top[i].tolist()])
    return result


def evaluate_retrieval(query_encoder, document_encoder, tokenizer, val_set, device,
                       query_max_length=64, doc_max_length=256, batch_size=128, k=10) -> dict:
    """Returns the metrics at k: {"recall": ..., "precision": ..., "mrr": ...}.
    Keep k fixed across runs: MRR@k and Recall@k depend on it."""
    # Same tokenizer and lengths as training.
    q = encode_texts(query_encoder, tokenizer, val_set["queries"], query_max_length, batch_size, device)
    d = encode_texts(document_encoder, tokenizer, val_set["documents"], doc_max_length, batch_size, device)
    scores = q @ d.T  # inner product, as in training (no normalization)

    relevancies = topk_relevancies(scores, val_set["relevant"], k)
    # Evaluate() only uses the number of relevant documents of each Query.
    queries = [Query(text, id=str(i), relevant_document_ids=[str(r) for r in rel])
               for i, (text, rel) in enumerate(zip(val_set["queries"], val_set["relevant"]))]
    return Evaluate(relevancies, queries)