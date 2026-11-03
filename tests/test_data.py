import torch
from src.training.data import UniqueDocumentBatchSampler, build_examples, doc_key, DPRCollator, DPRPairDataset 

def squad_like_rows(n_paragraphs=20, questions_per_paragraph=5):
    # Many questions share one paragraph, and SQuAD 'text' is a plain string (before fix A1).
    return [{"question": f"question {p} {i}", "text": f"paragraph number {p}"}
            for p in range(n_paragraphs) for i in range(questions_per_paragraph)]


def test_build_examples_accepts_strings_and_lists():
    rows = [{"question": "a", "text": "one passage"},
            {"question": "b", "text": ["x y", "x  y", "z"]}]   # "x y" and "x  y" are the same passage
    ex = build_examples(rows)
    assert ex[0]["positives"] == ["one passage"]
    assert len(ex[1]["positives"]) == 2
    assert ex[1]["keys"] == {"x y", "z"}


def test_no_duplicate_passage_in_a_batch_and_nothing_lost():
    examples = build_examples(squad_like_rows())
    sampler = UniqueDocumentBatchSampler(examples, batch_size=8, seed=0, drop_last=False)
    seen = []
    for batch in sampler:
        keys = [doc_key(examples[i]["positives"][p]) for i, p in batch]
        assert len(keys) == len(set(keys))                    # no passage twice in a batch
        seen += [i for i, _ in batch]
    assert sorted(seen) == list(range(len(examples)))         # every query used exactly once


def test_drop_last_gives_only_full_batches_and_epochs_differ():
    examples = build_examples(squad_like_rows())
    sampler = UniqueDocumentBatchSampler(examples, batch_size=8, seed=0)
    first = list(sampler)
    assert all(len(b) == 8 for b in first) and len(sampler) == len(first)
    sampler.set_epoch(1)
    assert list(sampler) != first                             # new epoch, new batches



class FakeTokenizer:
    """Word-level stand-in with the same call signature as a Hugging Face tokenizer."""

    def __call__(self, texts, padding=True, truncation=True, max_length=64, return_tensors="pt"):
        # 1 plays the role of [CLS]; each word gets an id from its length (good enough for a test).
        ids = [[1] + [2 + len(word) for word in text.split()] for text in texts]
        if truncation:
            ids = [x[:max_length] for x in ids]
        width = max(len(x) for x in ids)                       # dynamic padding: longest in batch
        input_ids = torch.zeros(len(ids), width, dtype=torch.long)
        attention_mask = torch.zeros(len(ids), width, dtype=torch.long)
        for i, x in enumerate(ids):
            input_ids[i, :len(x)] = torch.tensor(x)
            attention_mask[i, :len(x)] = 1
        return {"input_ids": input_ids, "attention_mask": attention_mask,
                "token_type_ids": torch.zeros_like(input_ids)}


def test_collator_keeps_only_ids_and_mask_and_respects_lengths():
    rows = [{"question": "w " * 100, "text": ["d " * 400, "other doc"]},
            {"question": "short", "text": "short doc"}]
    ds = DPRPairDataset(build_examples(rows))
    out = DPRCollator(FakeTokenizer(), 64, 256)([ds[(0, 0)], ds[(1, 0)]])

    assert set(out) == {"q_input_ids", "q_attention_mask", "d_input_ids", "d_attention_mask",
                        "false_negative_mask"}                 # no token_type_ids
    assert out["q_input_ids"].shape == (2, 64)                  # 101 tokens cut to 64
    assert out["d_input_ids"].shape == (2, 256)                 # 401 tokens cut to 256
    assert out["q_attention_mask"][1].tolist() == [1, 1] + [0] * 62   # "short" + padding


def test_false_negative_mask_marks_other_relevant_passages():
    rows = [{"question": "q0", "text": ["A", "B"]},
            {"question": "q1", "text": ["B"]},
            {"question": "q2", "text": ["C"]}]
    ds = DPRPairDataset(build_examples(rows))
    out = DPRCollator(FakeTokenizer())([ds[(0, 0)], ds[(1, 0)], ds[(2, 0)]])   # q0-A, q1-B, q2-C
    # B (column 1) is also relevant to q0 (row 0): masked. Everything else is a real negative.
    assert out["false_negative_mask"].tolist() == [[False, True, False],
                                                   [False, False, False],
                                                   [False, False, False]]