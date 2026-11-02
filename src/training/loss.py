import torch
import torch.nn as nn
import torch.nn.functional as F


class DPRLoss(nn.Module):
    """In-batch negative loss from the project brief.
    For a batch of B (query, document) pairs, query i should score highest with
    document i. With scores[i, j] = <g(Q_i), f(D_j)>, the loss is the cross entropy
    of each row against label i: the other B - 1 documents are the negatives.
    """
    
    def __init__(self):
        super().__init__()
    
    def forward(self, queries: torch.tensor, documents: torch.tensor,
                    false_negative_mask: torch.Tensor = None) -> torch.Tensor:
        """
        @param queries: batch_size x emb_dim, NOT normalized (plain inner product, as in the brief)
        @param documents: batch_size x emb_dim, NOT normalized
        @param false_negative_mask: optional bool batch_size x batch_size. True at [i, j] (i != j)
            when document j is ALSO relevant to query i, so it must not count as a negative.

        Returns: a scalar tensor, the mean loss over the batch.
        """
        if queries.shape != documents.shape:
            raise ValueError(f"queries {tuple(queries.shape)} and documents {tuple(documents.shape)} must match")

        # Autocast off: under mixed precision the B x B scores can overflow in fp16,
        # and .float() alone is not enough, because autocast would cast the matmul back.
        with torch.autocast(device_type=queries.device.type, enabled=False):
            scores = queries.float() @ documents.float().T          # B x B

            if false_negative_mask is not None:
                mask = false_negative_mask.to(device=scores.device, dtype=torch.bool).clone()
                mask.fill_diagonal_(False)                          # never hide the true positive
                scores = scores.masked_fill(mask, float("-inf"))

            labels = torch.arange(scores.size(0), device=scores.device)
            return F.cross_entropy(scores, labels)