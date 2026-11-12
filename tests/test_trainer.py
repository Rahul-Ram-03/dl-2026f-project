import torch
from torch.utils.data import DataLoader

from src.training.data import DPRCollator, DPRPairDataset, UniqueDocumentBatchSampler, build_examples
from src.training.trainer import Trainer
from tests.fakes import FakeEncoder, FakeTokenizer

HP = {"epochs": 300, "lr": 5e-2, "weight_decay": 0.0, "warmup_ratio": 0.0, "max_grad_norm": 1.0,
      "amp": False, "log_every": 10_000}


def make_loader(n=32, batch_size=32):
    rows = [{"question": f"question about topic{i} please", "text": [f"passage on subject{i} here"]}
            for i in range(n)]
    examples = build_examples(rows)
    return DataLoader(DPRPairDataset(examples),
                      batch_sampler=UniqueDocumentBatchSampler(examples, batch_size, drop_last=False),
                      collate_fn=DPRCollator(FakeTokenizer()))


def test_overfit_32_pairs(tmp_path):
    # Mini C7: on 32 pairs the loss must go close to 0, otherwise the loop has a bug.
    torch.manual_seed(0)
    trainer = Trainer(FakeEncoder(), FakeEncoder(), {"source": "fake"}, HP, "cpu", "overfit",
                      checkpoint_dir=str(tmp_path))
    trainer.train(make_loader())
    losses = [h["loss"] for h in trainer.history["train"]]
    assert losses[0] > 2.5                     # starts near ln(32) = 3.47
    assert losses[-1] < 0.1                    # and reaches almost 0


def test_checkpoint_format_matches_handoff(tmp_path):
    trainer = Trainer(FakeEncoder(), FakeEncoder(), {"source": "fake", "emb_dim": 32},
                      {**HP, "epochs": 1}, "cpu", "fmt", checkpoint_dir=str(tmp_path))
    trainer.train(make_loader(8, 8))
    ckpt = torch.load(tmp_path / "fmt" / "encoders.pt")
    assert set(ckpt) == {"query_encoder", "document_encoder", "cfg"}
    assert ckpt["cfg"] == {"source": "fake", "emb_dim": 32}
    FakeEncoder().load_state_dict(ckpt["query_encoder"])      # weights load back without errors


def test_shared_encoder_counts_parameters_once(tmp_path):
    encoder = FakeEncoder()
    trainer = Trainer(encoder, encoder, {}, HP, "cpu", "shared", checkpoint_dir=str(tmp_path))
    assert trainer.shared
    assert len(trainer.params) == len(list(encoder.parameters()))

def test_logged_lr_is_the_one_used(tmp_path):
    # 8 queries, batch 8 -> 1 step per epoch, 2 steps in total, no warmup, linear decay.
    hp = {**HP, "epochs": 2, "lr": 1e-3, "warmup_ratio": 0.0}
    trainer = Trainer(FakeEncoder(), FakeEncoder(), {}, hp, "cpu", "lr", checkpoint_dir=str(tmp_path))
    trainer.train(make_loader(8, 8))
    lrs = [h["lr"] for h in trainer.history["train"]]
    assert lrs == [1e-3, 5e-4]       # step 0: full lr; step 1: decay factor (2 - 1) / 2