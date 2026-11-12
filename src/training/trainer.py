import json
import os
import time

import torch
import torch.nn as nn
from omegaconf import OmegaConf

from src.training.loss import DPRLoss

def unique_parameters(*modules) -> list:
    """Parameters of all modules, each counted once.
    With a shared encoder both modules are the same object, and AdamW
    must not receive the same parameter twice."""
    seen, params = set(), []
    for module in modules:
        for p in module.parameters():
            if p.requires_grad and id(p) not in seen:
                seen.add(id(p))
                params.append(p)
    return params

def to_plain_dict(cfg) -> dict:
    # The checkpoint stores the encoder config as a plain dict,
    # so we can rebuild the encoder with build_encoder(ckpt["cfg"]).
    return OmegaConf.to_container(cfg, resolve=True) if OmegaConf.is_config(cfg) else dict(cfg)


class Trainer:
    """Trains a query encoder and a document encoder with the in-batch DPR loss.

    hparams comes from hyperparams.json. Keys used here:
        lr, epochs                                    (agreed with the team)
        weight_decay, warmup_ratio, max_grad_norm,
        amp, log_every                                (optional, defaults below)
    """

    def __init__(self, query_encoder: nn.Module, document_encoder: nn.Module, model_cfg, hparams: dict,
                 device, run_name: str, checkpoint_dir: str = "./checkpoints"):
        self.query_encoder = query_encoder
        self.document_encoder = document_encoder
        self.shared = query_encoder is document_encoder           # same object passed twice
        self.model_cfg = model_cfg
        self.hp = hparams
        self.device = torch.device(device)
        self.run_name = run_name
        self.run_dir = os.path.join(checkpoint_dir, run_name)    # relative path, as agreed
        self.criterion = DPRLoss()

        # AdamW. No weight decay on biases and LayerNorm weights (the 1-d parameters).
        self.params = unique_parameters(query_encoder, document_encoder)
        self.optimizer = torch.optim.AdamW(
            [{"params": [p for p in self.params if p.ndim >= 2],
              "weight_decay": hparams.get("weight_decay", 0.01)},
             {"params": [p for p in self.params if p.ndim < 2], "weight_decay": 0.0}],
            lr=hparams["lr"])

        # Mixed precision, only on GPU: bf16 if the GPU supports it (no scaler needed),
        # otherwise fp16 with a GradScaler. On CPU everything stays in fp32.
        self.amp_dtype = None
        if hparams.get("amp", True) and self.device.type == "cuda":
            self.amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp_dtype == torch.float16)

        self.history = {"train": [], "val": []}
        self.global_step = 0


    # training
    def train(self, train_loader, val_fn=None) -> dict:
        """
        @param train_loader: DataLoader yielding the dicts built by DPRCollator
        @param val_fn: optional callable(query_encoder, document_encoder) -> dict of metrics.
            With it, only the best epoch is saved and training stops early.
        Returns the metrics of the best epoch.
        """
        epochs = self.hp["epochs"]
        total_steps = epochs * len(train_loader)
        warmup_steps = int(self.hp.get("warmup_ratio", 0.1) * total_steps)
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, lambda step: self.lr_factor(step, warmup_steps, total_steps))

        metric = self.hp.get("early_stopping_metric", "mrr")
        patience = self.hp.get("patience", 2)
        best_value, best_metrics, bad_epochs = float("-inf"), None, 0

        for epoch in range(epochs):
            sampler = getattr(train_loader, "batch_sampler", None)
            if hasattr(sampler, "set_epoch"):
                sampler.set_epoch(epoch)              # new shuffle and new positives each epoch

            self.query_encoder.train()                # dropout on (validation switched it off)
            self.document_encoder.train()
            running, n, start = 0.0, 0, time.time()

            for batch in train_loader:
                loss, lr = self.step(batch, scheduler)
                running += loss
                n += 1
                self.history["train"].append({"step": self.global_step, "epoch": epoch, "loss": loss, "lr": lr})
                if self.global_step % self.hp.get("log_every", 50) == 0:
                    print(f"[{self.run_name}] epoch {epoch} step {self.global_step} "
                          f"loss {running / n:.4f} lr {lr:.2e}")

            mean_loss = running / max(n, 1)
            print(f"[{self.run_name}] epoch {epoch}: mean loss {mean_loss:.4f} ({time.time() - start:.0f}s)")

            if val_fn is None:                        # no validation: keep the last epoch
                self.save_checkpoint()
                best_metrics = {"epoch": epoch, "train_loss": mean_loss}
                continue

            metrics = val_fn(self.query_encoder, self.document_encoder)
            self.history["val"].append({"epoch": epoch, "train_loss": mean_loss, **metrics})
            print(f"[{self.run_name}] epoch {epoch} val: " + ", ".join(f"{k} {v:.4f}" for k, v in metrics.items()))

            if metrics[metric] > best_value:          # new best: save it, reset the counter
                best_value, bad_epochs = metrics[metric], 0
                best_metrics = {"epoch": epoch, **metrics}
                self.save_checkpoint()
            else:
                bad_epochs += 1
                if bad_epochs >= patience:
                    print(f"[{self.run_name}] early stopping after epoch {epoch}, best epoch {best_metrics['epoch']}")
                    break

        self.history["best"] = best_metrics
        self.save_history()
        return best_metrics

    def step(self, batch, scheduler) -> tuple[float, float]:
        """Runs one training step. Returns (loss, learning rate used for this step)."""
        d = self.device

        # Pass ONLY input_ids and attention_mask, never encoder(**batch).
        with torch.autocast(device_type=d.type, dtype=self.amp_dtype, enabled=self.amp_dtype is not None):
            q = self.query_encoder(batch["q_input_ids"].to(d), batch["q_attention_mask"].to(d))
            p = self.document_encoder(batch["d_input_ids"].to(d), batch["d_attention_mask"].to(d))
        # No normalization. The loss switches autocast off and works in fp32.
        loss = self.criterion(q, p, batch["false_negative_mask"].to(d))

        self.optimizer.zero_grad(set_to_none=True)
        self.scaler.scale(loss).backward()
        self.scaler.unscale_(self.optimizer)          # clip the real gradients, not the scaled ones
        torch.nn.utils.clip_grad_norm_(self.params, self.hp.get("max_grad_norm", 1.0))
        lr = self.optimizer.param_groups[0]["lr"]
        self.scaler.step(self.optimizer)
        self.scaler.update()
        scheduler.step()
        self.global_step += 1
        return loss.item(), lr

    @staticmethod
    def lr_factor(step: int, warmup_steps: int, total_steps: int) -> float:
        # Linear warmup from ~0 to lr, then linear decay back to 0.
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        return max(0.0, (total_steps - step) / max(1, total_steps - warmup_steps))


    # saving
    def save_checkpoint(self):
        """Exactly the format agreed in ENCODER_HANDOFF."""
        os.makedirs(self.run_dir, exist_ok=True)
        path = os.path.join(self.run_dir, "encoders.pt")
        torch.save({
            "query_encoder": self.query_encoder.state_dict(),
            "document_encoder": self.document_encoder.state_dict(),
            "cfg": to_plain_dict(self.model_cfg),
        }, path)
        print(f"[{self.run_name}] saved checkpoint to {path}")

    def save_history(self):
        # Loss curves and hyperparameters of the run (C11).
        os.makedirs(self.run_dir, exist_ok=True)
        with open(os.path.join(self.run_dir, "history.json"), "w") as f:
            json.dump({"hparams": self.hp, "shared_encoder": self.shared, **self.history}, f, indent=2)