"""Training data for DPR: (query, positive passage) pairs and a batch sampler that keeps
passages unique inside a batch. The collator is added in the next step."""
import random
from collections import deque

import torch
from torch.utils.data import Dataset, Sampler

def _as_list(texts):
    # FiQA stores a list of passages per query. SQuAD stores one string until Person A's fix (A1).
    return [texts] if isinstance(texts, str) else list(texts)

def doc_key(text: str) -> str:
    # Identical passages are the same document, even if the corpus gave them different ids.
    # Collapsing whitespace also catches copies that differ only in spaces or line breaks.
    return " ".join(text.split())

def build_examples(split, max_queries: int = None) -> list[dict]:
    """Turn one corpus split (train only!) into a list of examples:
    {"query": str, "positives": [str, ...], "keys": set of doc_key of all positives}."""
    examples = []
    for row in split:
        unique = {}
        for text in _as_list(row["text"]):
            if text and text.strip():
                unique.setdefault(doc_key(text), text)      # keep the first copy of each passage
        if not unique:
            continue                                         # a query without a passage cannot be trained on
        examples.append({"query": row["question"],
                         "positives": list(unique.values()),
                         "keys": set(unique)})
        if max_queries is not None and len(examples) >= max_queries:
            break                                            # used for the 32-pair overfit test (C7)
    return examples

class DPRPairDataset(Dataset):
    """Indexed by (example_idx, positive_idx). The batch sampler chooses both."""

    def __init__(self, examples: list[dict]):
        self.examples = examples

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        ex_idx, pos_idx = idx
        ex = self.examples[ex_idx]
        document = ex["positives"][pos_idx]
        return {"query": ex["query"], "document": document,
                "doc_key": doc_key(document), "query_keys": ex["keys"]}


class UniqueDocumentBatchSampler(Sampler):
    """Each epoch: shuffle the queries, sample ONE positive per query (C3), and build batches
    in which no passage appears twice (C4). Colliding items are deferred to a later batch,
    not dropped. Call set_epoch(epoch) before each epoch to get a new shuffle and new positives.
    """

    def __init__(self, examples: list[dict], batch_size: int, seed: int = 0, drop_last: bool = True):
        self.examples = examples
        self.batch_size = batch_size
        self.seed = seed
        self.drop_last = drop_last
        self.epoch = 0
        self._cache = None                      # (epoch, batches), so __len__ and __iter__ agree

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def _key(self, item):
        ex_idx, pos_idx = item
        return doc_key(self.examples[ex_idx]["positives"][pos_idx])

    def _make_batches(self):
        if self._cache is not None and self._cache[0] == self.epoch:
            return self._cache[1]

        # Same seed + same epoch = same batches: runs are reproducible (C11).
        rng = random.Random(self.seed + self.epoch)
        order = list(range(len(self.examples)))
        rng.shuffle(order)
        items = [(i, rng.randrange(len(self.examples[i]["positives"]))) for i in order]

        batches, current, used, deferred = [], [], set(), deque()

        def close_batch():
            nonlocal current, used
            batches.append(current)
            current, used = [], set()
            # Give the deferred items the first chance in the new batch, each tried once.
            for _ in range(len(deferred)):
                item = deferred.popleft()
                if len(current) < self.batch_size and self._key(item) not in used:
                    current.append(item)
                    used.add(self._key(item))
                else:
                    deferred.append(item)
            if len(current) == self.batch_size:
                close_batch()

        for item in items:
            k = self._key(item)
            if k in used:
                deferred.append(item)            # same passage already in this batch: try later
                continue
            current.append(item)
            used.add(k)
            if len(current) == self.batch_size:
                close_batch()

        # Whatever is still deferred goes into extra batches, still with unique passages.
        while deferred:
            item = deferred.popleft()
            if self._key(item) in used or len(current) == self.batch_size:
                batches.append(current)
                current, used = [], set()
            current.append(item)
            used.add(self._key(item))

        if current:
            batches.append(current)
        if self.drop_last:
            batches = [b for b in batches if len(b) == self.batch_size]

        self._cache = (self.epoch, batches)
        return batches

    def __iter__(self):
        return iter(self._make_batches())

    def __len__(self):
        return len(self._make_batches())


class DPRCollator:
    """Turns a list of (query, document) items into tensors, following ENCODER_HANDOFF:
    - the tokenizer is passed in, built from encoder.tokenizer_name (rule 2), never hardcoded,
    - add_special_tokens stays on, its default (rule 3), needed for [CLS] pooling,
    - 64 tokens for queries and 256 for documents (rule 4), the same as indexing (rule 7),
    - only input_ids and attention_mask are kept (rule 1), token_type_ids is dropped.
    """

    def __init__(self, tokenizer, query_max_length: int = 64, doc_max_length: int = 256):
        self.tokenizer = tokenizer
        self.query_max_length = query_max_length
        self.doc_max_length = doc_max_length

    def _tokenize(self, texts: list[str], max_length: int):
        # padding=True pads to the longest text IN THIS BATCH, not always to max_length.
        # truncation=True cuts texts longer than max_length.
        enc = self.tokenizer(texts, padding=True, truncation=True,
                             max_length=max_length, return_tensors="pt")
        return enc["input_ids"], enc["attention_mask"]

    def __call__(self, batch: list[dict]) -> dict:
        q_ids, q_mask = self._tokenize([b["query"] for b in batch], self.query_max_length)
        d_ids, d_mask = self._tokenize([b["document"] for b in batch], self.doc_max_length)

        # false_negative_mask[i, j] is True when document j (the positive of query j)
        # is ALSO relevant to query i. Then it must not count as a negative for query i.
        doc_keys = [b["doc_key"] for b in batch]
        false_negative_mask = torch.tensor(
            [[key in b["query_keys"] for key in doc_keys] for b in batch], dtype=torch.bool)
        false_negative_mask.fill_diagonal_(False)       # the diagonal is the true positive

        return {"q_input_ids": q_ids, "q_attention_mask": q_mask,
                "d_input_ids": d_ids, "d_attention_mask": d_mask,
                "false_negative_mask": false_negative_mask}