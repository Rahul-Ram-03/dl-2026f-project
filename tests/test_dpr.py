"""Tests for dpr.py. Run: pytest -q tests/test_dpr.py"""
import numpy as np
import torch

from src.data_utils.query import Query
from src.evaluation.metrics import Evaluate
from src.retrievers import dpr
from src.retrievers.utils import retrieveQueryAndGetRelevancies
from tests.fakes import FakeEncoder, FakeTokenizer

TEXTS = ["the cat sat on the mat", "stocks fell today", "a dog",
         "interest rates and inflation", "cat food prices"]
DOCS = [{"text": [t], "document_id": [f"doc{i}"]} for i, t in enumerate(TEXTS)]
QUERIES = ["cat", "stocks", "inflation"]

def make_retriever():
    torch.manual_seed(0)
    return dpr.DPR(FakeEncoder(), FakeEncoder(), FakeTokenizer(), DOCS)

def test_faiss_finds_same_top_k_as_brute_force():
    r = make_retriever()
    # Best 3 per query
    brute = np.argsort(-r.CalculateScores(QUERIES), axis=1)[:, :3]
    found = [[TEXTS.index(d.GetText()) for d in row] for row in r.Lookup(QUERIES, k=3)]
    assert found == brute.tolist()

def test_lookup_works_with_evaluation():
    r = make_retriever()
    queries = [Query("cat", id="q0", relevant_document_ids=["doc0", "doc4"])]
    scores = Evaluate(retrieveQueryAndGetRelevancies(r, queries, k=3), queries)
    assert set(scores) == {"recall", "precision", "mrr"}

def test_checkpoint_gives_each_encoder_its_own_weights(tmp_path, monkeypatch):
    q, d = FakeEncoder(), FakeEncoder()
    path = tmp_path / "encoders.pt"
    torch.save({"query_encoder": q.state_dict(), "document_encoder": d.state_dict(), "cfg": {}}, path)
    monkeypatch.setattr(dpr, "build_encoder", lambda cfg: FakeEncoder())
    q2, d2 = dpr.load_encoders(path)
    assert torch.equal(q2.proj.weight, q.proj.weight)
    assert torch.equal(d2.proj.weight, d.proj.weight)

def test_hnsw_finds_same_top_k_as_exact():
    # Needs FAISS without torch clashing. Skipped on macOS, HPC works
    import platform, pytest
    if platform.system() == "Darwin":
        pytest.skip("faiss and torch crash together on macOS")
    torch.manual_seed(0)
    exact = make_retriever()
    torch.manual_seed(0)
    approx = dpr.DPR(FakeEncoder(), FakeEncoder(), FakeTokenizer(), DOCS, index_type="hnsw")
    assert [[d.GetId() for d in row] for row in approx.Lookup(QUERIES, k=3)] == [[d.GetId() for d in row] for row in exact.Lookup(QUERIES, k=3)]
