from scipy.sparse import lil_matrix
from src.retrievers.tf_idf import TFIDF
from src.data_utils.document import Document
import numpy as np

class BM25(TFIDF):
    def __init__(self, documents: list[dict] = None, index_path: str = None, k1: float = 1.5, b: float = 0.75) -> None:
        super(BM25, self).__init__(documents, index_path)
        self.k1 = k1
        self.b = b

        if type(self) == BM25:
            self.bm25_matrix = self.CalculateBM25Score()
    
    def GetDocumentLengths(self):
        document_lengths = {}
        average_document_length = 0
        for document in self.index.GetDocuments():
            length = len(self.PreprocessText(document.GetText()))
            document_lengths[document] = length
            average_document_length += length
        return document_lengths, average_document_length/len(self.index.GetDocuments())
    
    # TODO: Parallelise using openCL
    def CalculateBM25Score(self):
        """
        """
        doc_lens, avg_doc_len = self.GetDocumentLengths()
        n_documents = len(doc_lens)
        n_terms = len(self.corpus_vocabulary)
        self.bm25_matrix = lil_matrix((n_documents, n_terms), dtype=np.float32)

        for i, doc in enumerate(self.index.GetDocuments()):
            doc_tf = self.GetDocumentTermCounts(doc)

            for term in doc_tf.keys():
                tf = (doc_tf[term] * (self.k1 + 1))/(doc_tf[term] 
                                                     + self.k1 * (1 - self.b 
                                                                  + (self.b * doc_lens[doc] / avg_doc_len)))
                idf = np.log((n_documents + 1)/(0.5 + self.GetDocumentFrequencies(term)[term]))
                self.bm25_matrix[i, self.term_to_index[term]] = tf * idf

        return self.bm25_matrix.tocsr()


    
    def CalculateScores(self, queries: list[str]):
        """Calculate scores for a query
        
        Args:
            query (str): The query to calculate scores for
        
        Returns:
            np.array: An array of scores for each document
        """
        query_vector = self.QueryToVector(queries)
        scores = query_vector.dot(self.bm25_matrix.T).toarray()
        return scores