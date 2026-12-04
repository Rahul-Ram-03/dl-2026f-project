import hydra
import torch
import time
from transformers import AutoTokenizer

from src.data_utils.corpus import Corpus
from src.retrievers.tf_idf import TFIDF
from src.retrievers.bm25 import BM25
from src.retrievers.dpr import DPR, load_encoders
from src.data_utils.query import Query
from src.retrievers.utils import retrieveQueryAndGetRelevancies
from src.evaluation.metrics import Evaluate

import time

def make_queries(corpus, split):
    questions = list(split['question'])
    query_ids = list(split['query_id'])

    queries = []
    for i in range(split.num_rows):
        query_id = query_ids[i]
        query = Query(questions[i], id=query_id, relevant_document_ids=corpus.relevant_ids[query_id])
        queries.append(query)
    return queries

@hydra.main(config_path='config', config_name='fiqa_experiment.yaml', version_base=None)
def main(cfg):
    ### Extract config variables for simplicity
    retriever_method = cfg.retriever.method
    dataset_name = cfg.dataset.name
    base_path = cfg.base_path
    top_k = cfg.top_k
    
    ### Load a dataset
    corpus = Corpus(dataset_name=dataset_name, base_dir=f'{base_path}/retrieval_data')

    ### Retriever classes
    RETRIEVERS = {"tf_idf": TFIDF, "bm25": BM25}

    ### Selected retriever method (timed, for DPR this is encoding all passages + building the index)
    start = time.perf_counter()
    if retriever_method == "dpr":
        rc = cfg.retriever
        if torch.cuda.is_available():
            device = "cuda"
        else:
            device = "cpu"

        query_encoder, document_encoder = load_encoders(rc.checkpoint_path)
        tokenizer = AutoTokenizer.from_pretrained(query_encoder.tokenizer_name)
        retriever = DPR(query_encoder, document_encoder, tokenizer, corpus.all_documents, device=device,
            query_max_length=rc.query_max_length, doc_max_length=rc.doc_max_length,
            batch_size = rc.batch_size, index_type = rc.index_type)
    elif retriever_method == "bm25":
        retriever = BM25(documents=corpus.all_documents, k1=cfg.retriever.k1, b=cfg.retriever.b)
    else:
        retriever = RETRIEVERS[retriever_method](documents=corpus.all_documents)
    print(f'Index built in {time.perf_counter() - start:.1f}s ({len(corpus.all_documents)} passages)')

    ### Retrieve top-k relevant queries
    splits = {"val": corpus.val, "test": corpus.test}
    if cfg.eval_train:
        splits = {"train": corpus.train, **splits}

    for name, split in splits.items():
        if split is None:
            continue 
        queries = make_queries(corpus, split)
        start = time.perf_counter()
        relevancies = retrieveQueryAndGetRelevancies(retriever, queries, k=20)
        print(f'{name} search time: {time.perf_counter() - start:.1f} s')

        for k in [1, 5, 10, 20]:
            relevancies_at_k = []
            for r in relevancies:
                relevancies_at_k.append(r[:k])
            print(f'{name} k={k}: {Evaluate(relevancies_at_k, queries)}')
            
if __name__ == '__main__':
    main()