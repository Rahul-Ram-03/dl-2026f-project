from src.data_utils.query import Query



def calculateRecall(relevancies: list[bool], query: Query):
    """
    Calculates Recall@k, but selects the minimum of the length of relevancies and the number of relevant documents. This enables the classifer to not be punished when there are more relevant documents than the top_k retrieves. 
    """
    return sum(relevancies) / min(len(relevancies), query.getNumberOfRelevantDocuments())


def calculatePrecision(relevancies: list[bool]):
    """
    Calculates Precision@k. The classifier gets punished when the query has fewer actual relevant documents than top_k. For the SQuAD dataset where it is 1 actual relevant document for each query, it gets punished with a k larger than 1.
    """
    if relevancies:
        return sum(relevancies) / len(relevancies)
    return 0.0


def calculateReciprocalRank(relevancies: list[bool]):
    """
    Reciprocal rank for one query. 1 / (position of the first relevant document in the top k). Returns 0 if no relevant document is in the top k. Evaluate averages this over all queries to get MRR@k.
    """
    for rank in range(1, len(relevancies) + 1):
        if relevancies[rank - 1]:
            return 1.0 / rank
    return 0.0

def Evaluate(relevancies: list[list[bool]], queries: list[Query]):
    assert len(relevancies) == len(queries), 'The number of relevant passages must match the number of queries'
    scores = {'recall': None, 'precision': None, 'mrr': None}
    n_queries = len(queries)
    total_recall, total_precision, total_rr = 0.0, 0.0, 0.0

    for i in range(n_queries):
        total_recall += calculateRecall(relevancies[i], queries[i])
        total_precision += calculatePrecision(relevancies[i])
        total_rr += calculateReciprocalRank(relevancies[i])
    
    scores['recall'] = total_recall / n_queries
    scores['precision'] = total_precision / n_queries
    scores['mrr'] = total_rr / n_queries

    return scores
