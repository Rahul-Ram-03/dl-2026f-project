import os
import torch

from src.retrievers.base_retriever import Retriever
from src.retrievers.models.encoder import build_encoder
from src.training.validation import encode_texts

def load_encoders(checkpoint_path):
    """Rebuild both encoders from checkpoint."""
    # Cpu works even if trained on a GPU
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    # Build the empty architecture from cfg, then fill it with the trained weights.
    query_encoder = build_encoder(ckpt["cfg"])
    query_encoder.load_state_dict(ckpt["query_encoder"])
    document_encoder = build_encoder(ckpt["cfg"])
    document_encoder.load_state_dict(ckpt["document_encoder"])
    return query_encoder, document_encoder

class DPR(Retriever):
    def __init__(self, query_encoder, document_encoder, tokenizer, documents, device="cpu",
                 query_max_length=64, doc_max_length=256, batch_size=64,
                 embeddings_path=None, index_type="flat"):
        
        # Sets self.index, the Documents, in a fixed order
        super().__init__(documents)
        self.query_encoder = query_encoder.to(device)
        self.tokenizer = tokenizer
        self.device = device
        self.query_max_length = query_max_length
        self.batch_size = batch_size
        
        # The document encoder is used once below and not kept: queries are all that's encoded later.
        # Encode all passages once -> N x d tensor, row i = passage i.
        if embeddings_path and os.path.exists(embeddings_path):
            self.doc_embeddings = torch.load(embeddings_path)
        else:
            texts = [doc.GetText() for doc in self.index.GetDocuments()]
            self.doc_embeddings = encode_texts(document_encoder.to(device), tokenizer, texts, doc_max_length, batch_size, device)
            
            if embeddings_path:
                torch.save(self.doc_embeddings, embeddings_path)

        # Vector database. Inner product, because that is what the loss trained.
        # "flat": exact search in PyTorch (the same as faiss.IndexFlatIP, just without FAISS).
        # "hnsw": approximate FAISS graph search. FAISS is imported only here, because on macOS faiss and torch crash in the same process, run HNSW on HPC.
        self.faiss_index = None
        if index_type == "hnsw":
            import faiss
            # The metric must be given, HNSW defaults to L2 distance.
            self.faiss_index = faiss.IndexHNSWFlat(self.doc_embeddings.shape[1], 32, faiss.METRIC_INNER_PRODUCT)
            self.faiss_index.add(self.doc_embeddings.numpy())

    def encode_queries(self, queries):
        return encode_texts(self.query_encoder, self.tokenizer, list(queries), self.query_max_length, self.batch_size, self.device)

    def CalculateScores(self, queries):
        """Exact scores against every passage (n_queries x N). Required by the base class, and the ground truth to test Lookup against."""
        return (self.encode_queries(queries) @ self.doc_embeddings.T).numpy()

    def Lookup(self, queries, k, batch_size=1024):
        """Top-k Documents per query, best first."""
        documents = self.index.GetDocuments()
        k = min(k, len(documents))
        results = []

        # In batches
        for start in range(0, len(queries), batch_size):
            q = self.encode_queries(queries[start:start + batch_size])
            if self.faiss_index is None:
                positions = torch.topk(q @ self.doc_embeddings.T, k, dim=1).indices.tolist()
            else:
                _, positions = self.faiss_index.search(q.numpy(), k)
            # Positions are row numbers and the order rule maps them back to Documents.
            # -1 = FAISS found fewer than k
            results += [[documents[i] for i in row if i >= 0] for row in positions]
        
        return results
