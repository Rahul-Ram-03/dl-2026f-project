import hydra
import torch
from transformers import AutoTokenizer

from src.data_utils.corpus import Corpus
from src.retrievers.tf_idf import TFIDF
from src.retrievers.bm25 import BM25
from src.retrievers.dpr import DPR, load_encoders
from src.data_utils.query import Query
from src.retrievers.utils import retrieveQueryAndGetRelevancies
from src.evaluation.metrics import Evaluate

@hydra.main(config_path='config', config_name='fiqa_experiment.yaml', version_base=None)
def main(cfg):
    ### Extract config variables for simplicity
    retriever_method = cfg.retriever.method
    dataset_name = cfg.dataset.name
    base_path = cfg.base_path
    top_k = cfg.top_k
    
    ### Load a dataset
    corpus = Corpus(dataset_name=dataset_name, base_dir=f'{base_path}/retrieval_data')

    ### Prepare queries
    train_queries = [Query(corpus.train['question'][idx], 
                           id=corpus.train['query_id'][idx], 
                           relevant_document_ids=corpus.relevant_ids[corpus.train['query_id'][idx]]
                           ) 
                        for idx in range(corpus.train.num_rows)
                    ]

    val_queries =   [Query(corpus.val['question'][idx], 
                         id=corpus.val['query_id'][idx], 
                         relevant_document_ids=corpus.relevant_ids[corpus.val['query_id'][idx]]
                           )
                        for idx in range(corpus.val.num_rows)
                    ]
    if dataset_name == "fiqa":
        test_queries =  [Query(corpus.test['question'][idx], 
                            id=corpus.test['query_id'][idx], 
                            relevant_document_ids=corpus.relevant_ids[corpus.test['query_id'][idx]]
                            ) 
                            for idx in range(corpus.test.num_rows)
                        ]

    ### Retriever classes
    RETRIEVERS = {"tf_idf": TFIDF, "bm25": BM25}

    ### Selected retriever method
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
    else:
        retriever = RETRIEVERS[retriever_method](documents=corpus.all_documents)

    ### Retrieve top-k relevant queries
    train_relevancies = retrieveQueryAndGetRelevancies(retriever, train_queries, k=top_k)
    val_relevancies = retrieveQueryAndGetRelevancies(retriever, val_queries, k=top_k)
    
    ### Only fiqa dataset has a test split
    if dataset_name == "fiqa":
        test_relevancies = retrieveQueryAndGetRelevancies(retriever, test_queries, k=top_k)


    ### Evaluate
    train_scores = Evaluate(train_relevancies, train_queries)
    val_scores = Evaluate(val_relevancies, val_queries)

    if dataset_name == "fiqa":
        test_scores = Evaluate(test_relevancies, test_queries)

    print(f'Train results: {train_scores}')
    print(f'Val results: {val_scores}')

    if dataset_name == "fiqa":
        print(f'Test results: {test_scores}')

if __name__ == '__main__':
    main()