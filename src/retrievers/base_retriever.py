import os
import pickle
from abc import ABC, abstractmethod
from src.data_utils.dataset import DocumentDataset
import numpy as np

class Retriever(ABC):
    def __init__(self, documents: list[dict] = None, index_path: str = None) -> None:
        if not index_path is None:
            self.index = self.__LoadIndex(index_path)
        else:
            self.index = self.__BuildIndex(documents)
    
    def __BuildIndex(self, documents: list[dict]):
        """
        @param dataset: The dataset for which an index containing embeddings should be built.
        """
        index = DocumentDataset(documents)
        return index
    
    def __LoadIndex(self, index_path: str):
        """
        @param index_path: The path to the pre-computed index.
        """
        file = open(index_path, 'rb')
        index = pickle.load(file)
        file.close()
        return index
    
    def SaveIndex(self, index_path: str):
        """
        @param index_path: The path to save the pre-computed index.
        """
        if not os.path.exists(os.path.dirname(index_path)):
            os.makedirs(os.path.dirname(index_path))
        file = open(index_path, 'wb')
        pickle.dump(self.index, file)
        file.close()

    ### Must return a nparray
    @abstractmethod
    def CalculateScores(self, queries: list[str]):
        raise NotImplementedError("Must overwrite")
    
    def Lookup(self, queries: list[str], k: int, batch_size: int = 64) -> list:
        """
        @param queries: The input text(s) to which relevant passages should be found.
        @param k: The number of relevant passages to retrieve for each input query.
        """
        documents = self.index.GetDocuments()

        results = []

        # Compute batch-wise to save on memory
        for start in range(0, len(queries), batch_size):
            batch = queries[start:start + batch_size]
            scores = np.asarray(self.CalculateScores(batch))

            # Positions of the k best scores per row, in no particular order
            top = np.argpartition(scores, -k, axis=1)[:, -k:]

            # Sort only those k by score, best first
            top_scores = np.take_along_axis(scores, top, axis=1)
            order = np.argsort(-top_scores, axis=1)

            # Reorder top-k positions by score, best first
            top = np.take_along_axis(top, order, axis=1)

            # Map positions to documents, one list per query
            for row in top:
                results.append([documents[i] for i in row])

        return results

    def oldLookup(self, queries: list[str], k: int) -> list:
        """
        @param queries: The input text(s) to which relevant passages should be found.
        @param k: The number of relevant passages to retrieve for each input query.
        """
        scores = self.CalculateScores(queries)
        ranked_documents = [[d for _, d in sorted(zip(query_scores, self.index.GetDocuments()), key=lambda pair: pair[0], reverse=True)] for query_scores in scores]
        return [ranked_document[:min(k, len(ranked_documents[0]))] for ranked_document in ranked_documents]