import torch
from torch.utils.data import DataLoader

from src.training.data import DPRCollator, DPRPairDataset, UniqueDocumentBatchSampler, build_examples
from src.training.trainer import Trainer
from tests.fakes import FakeEncoder, FakeTokenizer

from src.data_utils.query import Query
from src.evaluation.metrics import Evaluate
from src.training.validation import build_val_set, topk_relevancies

SCORES = torch.tensor([[0.9, 0.1, 0.5],     # q0, relevant {0}
                       [0.2, 0.3, 0.8],     # q1, relevant {1}
                       [0.7, 0.6, 0.1]])    # q2, relevant {1, 2}
RELEVANT = [[0], [1], [1, 2]]


def make_queries(relevant):
    return [Query(f"q{i}", id=str(i), relevant_document_ids=[str(r) for r in rel])
            for i, rel in enumerate(relevant)]

def test_topk_relevancies_by_hand():
    assert topk_relevancies(SCORES, RELEVANT, k=2) == [[True, False],
                                                       [False, True],
                                                       [False, True]]

def test_team_metrics_by_hand():
    m = Evaluate(topk_relevancies(SCORES, RELEVANT, k=2), make_queries(RELEVANT))
    assert abs(m["mrr"] - (1 + 1 / 2 + 1 / 2) / 3) < 1e-6           # 0.667
    assert abs(m["recall"] - (1 + 1 + 1 / 2) / 3) < 1e-6            # 0.833
    assert abs(m["precision"] - (1 / 2 + 1 / 2 + 1 / 2) / 3) < 1e-6  # 0.5

def test_team_recall_is_not_standard_recall():
    # One query with 2 relevant documents and k = 1: the top document is relevant.
    scores = torch.tensor([[0.1, 0.9, 0.8]])
    m = Evaluate(topk_relevancies(scores, [[1, 2]], k=1), make_queries([[1, 2]]))
    assert m["recall"] == 1.0          # team recall: 1 / min(k=1, 2 relevant)
    # Standard Recall@1 would be 1 / 2 = 0.5: only half of the relevant documents were found.


def test_build_val_set_merges_identical_passages():
    rows = [{"question": "a", "text": "same paragraph"},
            {"question": "b", "text": "same  paragraph"},           # same text, extra space
            {"question": "c", "text": ["other", "same paragraph"]}]
    v = build_val_set(rows)
    assert v["documents"] == ["same paragraph", "other"]
    assert v["relevant"] == [[0], [0], [0, 1]]


def test_early_stopping_keeps_best_epoch(tmp_path):
    rows = [{"question": f"q {i}", "text": [f"p {i}"]} for i in range(8)]
    examples = build_examples(rows)
    loader = DataLoader(DPRPairDataset(examples),
                        batch_sampler=UniqueDocumentBatchSampler(examples, 8, drop_last=False),
                        collate_fn=DPRCollator(FakeTokenizer()))
    fake_mrr = iter([0.1, 0.3, 0.2, 0.25, 0.9])    # best at epoch 1, then two worse epochs
    hp = {"epochs": 5, "lr": 1e-3, "amp": False, "patience": 2, "log_every": 10_000}
    trainer = Trainer(FakeEncoder(), FakeEncoder(), {}, hp, "cpu", "es", checkpoint_dir=str(tmp_path))

    best = trainer.train(loader, val_fn=lambda q, d: {"mrr": next(fake_mrr)})
    assert best == {"epoch": 1, "mrr": 0.3}
    assert len(trainer.history["val"]) == 4          # stopped after epoch 3, never saw the 0.9
    assert (tmp_path / "es" / "encoders.pt").exists()