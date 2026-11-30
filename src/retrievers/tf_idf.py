from src.data_utils.document import Document
from src.retrievers.base_retriever import Retriever
import numpy as np
from scipy.sparse import lil_matrix
from collections import Counter
import re

# TODO: Change/Optimise the order of ops here; why are we getting unique words from all documents to build a vocabulary
# AND later get term frequencies for all terms across all documents?

class TFIDF(Retriever):
    def __init__(self, documents: list[dict] = None, index_path: str = None) -> None: # type: ignore
        super(TFIDF, self).__init__(documents, index_path)
        self.corpus_vocabulary = self.GetCorpusVocabulary()
        self.doc_freq = Counter()
        
        for doc in self.index.GetDocuments():
            self.doc_freq.update(set(self.PreprocessText(doc.GetText())))

        self.idf = self.GetInverseDocumentFrequencies()
        
        # Create a mapping from terms to indices
        self.term_to_index = {term: idx for idx, term in enumerate(self.corpus_vocabulary)}
        
        # Only run if we are in TFIDF class
        if type(self) == TFIDF:
            self.tfidf_matrix = self.GetDocumentsTFIDFVectors()

    def PreprocessText(self, text: str) -> list[str]:
        """
        Remove unwanted charatcters from text and lowercase
        """
        return re.findall(r'[a-zA-Z]+', text.lower())
        
    def GetQueryVocabulary(self, query: str) -> list[str]:
        """
        Returns all unique words in a query
        """
        return list(set(query.split()))

    def GetDocumentVocabulary(self, document: Document) -> list[str]:
        """
        Returns all unique words in a document
        """
        return list(set(document.text.split()))
    
    def GetCorpusVocabulary(self) -> set[str]:
        """
        Returns all unique words in ALL documents.
        """
        # Use map function for more efficient processing
        processed_texts = map(lambda doc: set(self.PreprocessText(doc.GetText())), self.index.GetDocuments())
        corpus_vocabulary = set().union(*processed_texts)
        return corpus_vocabulary

    def GetDocumentFrequencies(self, term: str) -> dict[str, int]:
        """
        Returns a dict with terms and counts of how many documents the term occurs in (counted once per document).
        """
        return {term: self.doc_freq[term]}
       
    
    def GetInverseDocumentFrequencies(self) -> dict[str, float]:
        """
        Returns a dict with terms and their corresponding inverse document frequencies.
        """
        idf: dict[str, float] = {}
        N = len(self.index.documents)
        for term in self.corpus_vocabulary:
            if self.GetDocumentFrequencies(term)[term] != 0:
                idf[term] = np.log(N/self.GetDocumentFrequencies(term)[term])

        return idf
    
    
    def GetDocumentTermCounts(self, document: Document) -> dict[str, int]:
        """
        Returns a dict on the form {term: num_occurences} for an input Document.
        """
        return dict(Counter(self.PreprocessText(document.text)))

    def GetDocumentsTFIDFVectors(self):
        """
        Returns a n_documents x n_terms matrix whose element (i, j) is the td-idf score of the j'th term in the i'th document.
        """
        # Initialize a sparse matrix
        n_documents = len(self.index.GetDocuments())
        n_terms = len(self.corpus_vocabulary)
        tfidf_matrix = lil_matrix((n_documents, n_terms), dtype=np.float32)

        # TODO: Use openCL later to parallelise getting term frequencies for all docs (maybe spawn n_docs workers?)
        for i in range(n_documents):
            # step 1: get the frequencies of all terms in a document
            doc_tf = self.GetDocumentTermCounts(self.index.documents[i])

            if not doc_tf:
                continue

            max_freq = max(doc_tf.values()) # max frequency across all terms in a doc
            
            # step 2: get index of each term from self.term_to_index and populate tfidf_matrix with term index
            # TODO: This can also be parallelised using openCL (maybe spawn n_term workers?)
            for term in doc_tf.keys():
                tf = doc_tf[term]/max_freq
                tfidf_matrix[i, self.term_to_index[term]] = tf * self.idf[term]
    
        return tfidf_matrix.tocsr()   # Convert to CSR format for efficient row slicing
    
    def QueryToVector(self, queries: list[str]):
        """ Converts a query or batch of queries into a sparse vector matching the vocab size with counts of how many times the term occurs.
        
        Args:
            query (str): The query to convert
        
        Returns:
            csr_matrix: A sparse vector representation of the query
        """
        query_vector = lil_matrix((len(queries), len(self.corpus_vocabulary)), dtype=np.float32)

        # TODO: parallelise this with openCL as well
        for i, query in enumerate(queries):
            term_query_freq = dict(Counter(self.PreprocessText(query)))
            for term in term_query_freq.keys():
                if term not in self.term_to_index:
                    continue
                query_vector[i, self.term_to_index[term]] = term_query_freq[term]

        return query_vector.tocsr()

    #@time_func
    def CalculateScores(self, queries: list[str]):
        """Calculate scores for a query
        
        Args:
            queries (list[str]): The query to calculate scores for
        
        Returns:
            np.array: An array of scores for each document

            num_queries x num_documents where (i, j) = ∑_i TF-IDF(q_i, D_j; D) 
        
        """
        # Convert the queries to a vector
        query_vectors = self.QueryToVector(queries) # n_queries x vocab size
        scores = query_vectors.dot(self.tfidf_matrix.T).toarray() # n_queries x n_documents
        return scores
    