"""Quick validation for early stopping: MRR and standard Recall@k on the validation split.

Stand-in until Person D's metrics are ready (C6). The passage pool here is only the unique
passages of the validation split, so the numbers are higher than the final evaluation on
all_documents. Use them to compare epochs and runs, not in the report.
"""
import torch

from src.training.data import _as_list, doc_key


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
    """Encodes texts in batches, in eval mode (rule 6). Returns N x emb_dim on CPU."""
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


def compute_metrics(scores: torch.Tensor, relevant: list[list[int]], ks=(1, 5, 10, 20)) -> dict:
    """scores: n_queries x n_documents. relevant[i]: indices of the relevant documents of query i."""
    max_k = min(max(ks), scores.size(1))
    top = scores.topk(max_k, dim=1).indices                # retrieve once at the largest k, then slice

    mrr, recall = 0.0, {k: 0.0 for k in ks}
    for i, rel in enumerate(relevant):
        rel_set = set(rel)
        # Rank of the best relevant document over the full ranking (1 = first).
        best = scores[i, rel].max()
        mrr += 1.0 / (1 + (scores[i] > best).sum().item())
        hits = [idx in rel_set for idx in top[i].tolist()]
        for k in ks:
            recall[k] += sum(hits[:k]) / len(rel_set)      # standard Recall@k: divide by n_relevant

    n = len(relevant)
    result = {"mrr": mrr / n}
    result.update({f"recall@{k}": v / n for k, v in recall.items()})
    return result


def evaluate_retrieval(query_encoder, document_encoder, tokenizer, val_set, device,
                       query_max_length=64, doc_max_length=256, batch_size=128, ks=(1, 5, 10, 20)) -> dict:
    # Same tokenizer and lengths as training (rule 7).
    q = encode_texts(query_encoder, tokenizer, val_set["queries"], query_max_length, batch_size, device)
    d = encode_texts(document_encoder, tokenizer, val_set["documents"], doc_max_length, batch_size, device)
    scores = q @ d.T                                       # inner product, as in training (no normalization)
    return compute_metrics(scores, val_set["relevant"], ks)