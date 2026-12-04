import os
import shutil
import json
from datasets import Dataset, DatasetDict, load_from_disk
from src.data_utils.download_retrieval_datasets import get_fiqa_dataset, get_squad_dataset
import random

def split_by_article(train, val_fraction=0.1, seed=42):
    """Split SQuAD training dataset into training and validation sets by Wikipedia article, so that no article appears in both sets."""
    titles = sorted(set(train['title']))
    random.Random(seed).shuffle(titles)
    val_titles = set(titles[:int(len(titles) * val_fraction)])

    val_rows = [i for i, t in enumerate(train['title']) if t in val_titles]
    train_rows = [i for i, t in enumerate(train['title']) if t not in val_titles]
    return train.select(train_rows), train.select(val_rows)

class Corpus:
    def __init__(self, dataset_name: str, base_dir: str):
        self.dataset_name = dataset_name
        if not os.path.exists(f'{base_dir}/{self.dataset_name}'):
            raw_data_dir = f'{base_dir}/raw'
            os.makedirs(raw_data_dir, exist_ok=True)
            # load and process data
            self.ds = self.__load_data(base_dir=raw_data_dir)
            self.__rename_columns()
            self.relevant_ids = self.__assign_ids()
            os.makedirs(f'{base_dir}/{self.dataset_name}', exist_ok=True)
            DatasetDict(self.ds).save_to_disk(f'{base_dir}/{self.dataset_name}')
            with open(f'{base_dir}/{self.dataset_name}/relevant_ids.json', 'w') as f:
                json.dump(self.relevant_ids, f)
            
            print(f'Saved {self.dataset_name} dataset to path {base_dir}/{self.dataset_name}.')
            shutil.rmtree(f'{base_dir}/raw')
        else:
            self.ds = load_from_disk(f'{base_dir}/{self.dataset_name}')
            with open(f'{base_dir}/{self.dataset_name}/relevant_ids.json', 'r') as f:
                self.relevant_ids = json.load(f)


    @property
    def train(self):
        return self.ds.get('train', None)
    
    @property
    def val(self):
        return self.ds.get('validation', None)

    @property
    def test(self):
        return self.ds.get('test', None)

    @property
    def all_documents(self):
        text_of_id = {}
        for split in (self.train, self.val, self.test):
            if split is None:
                continue
            for texts, ids in zip(split['text'], split['document_id']):
                for text, doc_id in zip(texts, ids):
                    text_of_id.setdefault(doc_id, text)

        return Dataset.from_dict({'text': [[t] for t in text_of_id.values()],
                                  'document_id': [[i] for i in text_of_id]})


    def __load_data(self, base_dir) -> dict[str, Dataset]:
        assert self.dataset_name in ['squad', 'fiqa'], f'Dataset {self.dataset_name} not supported. Options are ["squad", "fiqa"]'
        
        if self.dataset_name == 'fiqa':
            ds = get_fiqa_dataset(base_dir)

        elif self.dataset_name == 'squad':
            ds = get_squad_dataset(base_dir)
            train, val = split_by_article(ds['train'])
            return {'train': train, 'validation': val, 'test': ds['validation']}

        return {key: ds[key] for key in ds.keys()}

    def __rename_columns(self) -> dict[str, Dataset]:
        column_mapping = {'fiqa':  'ground_truths',
                          'squad': 'context'
                         }
        
        for key in self.ds:
            self.ds[key] = self.ds[key].rename_column(column_mapping[self.dataset_name], 'text')
        return self.ds

    def __assign_ids(self):
        q_id_counter = 0
        id_of_text = {}               # identical passage text -> one document id, across all splits
        relevant_document_ids = {}

        for key in self.ds:
            query_ids, document_ids, texts = [], [], []
            for documents in self.ds[key]['text']:
                if isinstance(documents, str):        # SQuAD: one context string per question
                    documents = [documents]

                doc_ids = [id_of_text.setdefault(" ".join(doc.split()), f'doc{len(id_of_text)}')
                           for doc in documents]

                query_ids.append(f'q{q_id_counter}')
                document_ids.append(doc_ids)
                texts.append(documents)
                relevant_document_ids[f'q{q_id_counter}'] = list(dict.fromkeys(doc_ids))
                q_id_counter += 1

            self.ds[key] = self.ds[key].remove_columns('text').add_column('text', texts)
            self.ds[key] = self.ds[key].add_column('query_id', query_ids)
            self.ds[key] = self.ds[key].add_column('document_id', document_ids)

        return relevant_document_ids
            