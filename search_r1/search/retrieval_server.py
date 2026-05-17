import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

import json
import os
import warnings
from typing import List, Dict, Optional
import argparse

# faiss：向量检索库
# 如果 index 很大会占用大量内存 / 显存
import faiss

import torch
import numpy as np

# transformers 会在这里自动下载模型
# 默认缓存位置：
# ~/.cache/huggingface/
# 或 HF_HOME 指定的位置
from transformers import AutoConfig, AutoTokenizer, AutoModel

from tqdm import tqdm

# datasets.load_dataset 会自动解压数据
# 解压缓存默认也在 ~/.cache/huggingface/
# 大数据集容易爆盘
import datasets

import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel


def load_corpus(corpus_path: str):
    """
    加载 json/jsonl 格式语料库

    这里 datasets 会：
    1. 读取 corpus_path
    2. 自动解压
    3. 建立 Arrow 缓存

    风险：
    - 会额外占用大量磁盘
    - 大语料库容易爆盘
    - 默认缓存路径：
      ~/.cache/huggingface/datasets/

    如果 autodl 系统盘小：
    建议设置：
    export HF_DATASETS_CACHE=/root/autodl-fs/hf_datasets
    """

    corpus = datasets.load_dataset(
        'json',
        data_files=corpus_path,
        split="train",
        num_proc=4 # 默认 4 个进程并行加载训练集
    )

    return corpus


def read_jsonl(file_path):
    """
    逐行读取 jsonl 文件
    """

    data = []

    with open(file_path, "r") as f:
        for line in f:
            data.append(json.loads(line))

    return data


def load_docs(corpus, doc_idxs):
    """
    根据文档 id 加载文档内容
    """

    results = [corpus[int(idx)] for idx in doc_idxs]

    return results


def load_model(model_path: str, use_fp16: bool = False):
    """
    加载 embedding 检索模型

    这里会自动下载：
    1. model config
    2. tokenizer
    3. model weights

    下载来源：
    HuggingFace Hub

    默认缓存目录：
    ~/.cache/huggingface/

    如果模型很大：
    - 会占很多磁盘
    - 会占 GPU 显存

    model.cuda()：
    会把模型加载到 GPU

    use_fp16=True：
    使用半精度
    可以减少显存占用
    """

    model_config = AutoConfig.from_pretrained(
        model_path,
        trust_remote_code=True
    )

    model = AutoModel.from_pretrained(
        model_path,
        trust_remote_code=True
    )

    model.eval()

    # 模型放到 GPU
    # 显存不足会 OOM
    model.cuda()

    if use_fp16:
        model = model.half()

    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        use_fast=True,
        trust_remote_code=True
    )

    return model, tokenizer


def pooling(
    pooler_output,
    last_hidden_state,
    attention_mask=None,
    pooling_method="mean"
):
    """
    embedding pooling

    mean：
    对 token embedding 求平均

    cls：
    取 CLS token

    pooler：
    使用 transformer pooler_output
    """

    if pooling_method == "mean":

        last_hidden = last_hidden_state.masked_fill(
            ~attention_mask[..., None].bool(),
            0.0
        )

        return last_hidden.sum(dim=1) / attention_mask.sum(dim=1)[..., None]

    elif pooling_method == "cls":

        return last_hidden_state[:, 0]

    elif pooling_method == "pooler":

        return pooler_output

    else:
        raise NotImplementedError("Pooling method not implemented!")


class Encoder:

    def __init__(
        self,
        model_name,
        model_path,
        pooling_method,
        max_length,
        use_fp16
    ):

        self.model_name = model_name
        self.model_path = model_path
        self.pooling_method = pooling_method
        self.max_length = max_length
        self.use_fp16 = use_fp16

        # 加载 embedding 模型
        self.model, self.tokenizer = load_model(
            model_path=model_path,
            use_fp16=use_fp16
        )

        self.model.eval()

    @torch.no_grad()
    def encode(self, query_list: List[str], is_query=True) -> np.ndarray:
        """
        文本 -> embedding
        """

        if isinstance(query_list, str):
            query_list = [query_list]

        # E5 模型要求特殊前缀
        if "e5" in self.model_name.lower():

            if is_query:
                query_list = [
                    f"query: {query}"
                    for query in query_list
                ]

            else:
                query_list = [
                    f"passage: {query}"
                    for query in query_list
                ]

        # BGE 模型要求 instruction
        if "bge" in self.model_name.lower():

            if is_query:
                query_list = [
                    f"Represent this sentence for searching relevant passages: {query}"
                    for query in query_list
                ]

        # tokenizer 编码
        inputs = self.tokenizer(
            query_list,
            max_length=self.max_length,
            padding=True,
            truncation=True,
            return_tensors="pt"
        )

        # tensor 放 GPU
        # batch 太大容易爆显存
        inputs = {k: v.cuda() for k, v in inputs.items()}

        # T5 系列特殊处理
        if "T5" in type(self.model).__name__:

            decoder_input_ids = torch.zeros(
                (inputs['input_ids'].shape[0], 1),
                dtype=torch.long
            ).to(inputs['input_ids'].device)

            output = self.model(
                **inputs,
                decoder_input_ids=decoder_input_ids,
                return_dict=True
            )

            query_emb = output.last_hidden_state[:, 0, :]

        else:

            output = self.model(
                **inputs,
                return_dict=True
            )

            query_emb = pooling(
                output.pooler_output,
                output.last_hidden_state,
                inputs['attention_mask'],
                self.pooling_method
            )

            # DPR 不做 normalize
            if "dpr" not in self.model_name.lower():
                query_emb = torch.nn.functional.normalize(
                    query_emb,
                    dim=-1
                )

        query_emb = query_emb.detach().cpu().numpy()

        query_emb = query_emb.astype(
            np.float32,
            order="C"
        )

        # 清理显存
        del inputs, output
        torch.cuda.empty_cache()

        return query_emb


class BaseRetriever:

    def __init__(self, config):

        self.config = config

        self.retrieval_method = config.retrieval_method

        self.topk = config.retrieval_topk

        # 检索 index 路径
        # 这里路径可能需要改
        self.index_path = config.index_path

        # corpus 路径
        # 这里路径可能需要改
        self.corpus_path = config.corpus_path

    def _search(self, query: str, num: int, return_score: bool):
        raise NotImplementedError

    def _batch_search(
        self,
        query_list: List[str],
        num: int,
        return_score: bool
    ):
        raise NotImplementedError

    def search(
        self,
        query: str,
        num: int = None,
        return_score: bool = False
    ):

        return self._search(query, num, return_score)

    def batch_search(
        self,
        query_list: List[str],
        num: int = None,
        return_score: bool = False
    ):

        return self._batch_search(query_list, num, return_score)


class BM25Retriever(BaseRetriever):

    def __init__(self, config):

        super().__init__(config)

        # pyserini 依赖 java
        # 需要安装 javac
        from pyserini.search.lucene import LuceneSearcher

        # 加载 bm25 index
        self.searcher = LuceneSearcher(self.index_path)

        self.contain_doc = self._check_contain_doc()

        # 如果 index 不含原文
        # 需要额外加载 corpus
        if not self.contain_doc:
            self.corpus = load_corpus(self.corpus_path)

        self.max_process_num = 8

    def _check_contain_doc(self):

        return self.searcher.doc(0).raw() is not None

    def _search(
        self,
        query: str,
        num: int = None,
        return_score: bool = False
    ):

        if num is None:
            num = self.topk

        hits = self.searcher.search(query, num)

        if len(hits) < 1:

            if return_score:
                return [], []

            else:
                return []

        scores = [hit.score for hit in hits]

        if len(hits) < num:

            warnings.warn('Not enough documents retrieved!')

        else:
            hits = hits[:num]

        if self.contain_doc:

            all_contents = [
                json.loads(
                    self.searcher.doc(hit.docid).raw()
                )['contents']
                for hit in hits
            ]

            results = [
                {
                    'title': content.split("\n")[0].strip("\""),
                    'text': "\n".join(content.split("\n")[1:]),
                    'contents': content
                }
                for content in all_contents
            ]

        else:

            results = load_docs(
                self.corpus,
                [hit.docid for hit in hits]
            )

        if return_score:
            return results, scores

        else:
            return results

    def _batch_search(
        self,
        query_list: List[str],
        num: int = None,
        return_score: bool = False
    ):

        results = []
        scores = []

        for query in query_list:

            item_result, item_score = self._search(
                query,
                num,
                True
            )

            results.append(item_result)
            scores.append(item_score)

        if return_score:
            return results, scores

        else:
            return results


class DenseRetriever(BaseRetriever):

    def __init__(self, config):

        super().__init__(config)

        # 加载 faiss index
        # index 很大时会占大量内存
        self.index = faiss.read_index(self.index_path)

        # 使用 GPU faiss
        # 会占用显存
        if config.faiss_gpu:

            co = faiss.GpuMultipleClonerOptions()

            co.useFloat16 = True
            co.shard = True

            self.index = faiss.index_cpu_to_all_gpus(
                self.index,
                co=co
            )

        # 加载 corpus
        self.corpus = load_corpus(self.corpus_path)

        # 加载 embedding 模型
        self.encoder = Encoder(
            model_name=self.retrieval_method,
            model_path=config.retrieval_model_path,
            pooling_method=config.retrieval_pooling_method,
            max_length=config.retrieval_query_max_length,
            use_fp16=config.retrieval_use_fp16
        )

        self.topk = config.retrieval_topk

        # batch 太大容易爆显存
        self.batch_size = config.retrieval_batch_size

    def _search(
        self,
        query: str,
        num: int = None,
        return_score: bool = False
    ):

        if num is None:
            num = self.topk

        query_emb = self.encoder.encode(query)

        scores, idxs = self.index.search(
            query_emb,
            k=num
        )

        idxs = idxs[0]
        scores = scores[0]

        results = load_docs(self.corpus, idxs)

        if return_score:
            return results, scores.tolist()

        else:
            return results

    def _batch_search(
        self,
        query_list: List[str],
        num: int = None,
        return_score: bool = False
    ):

        if isinstance(query_list, str):
            query_list = [query_list]

        if num is None:
            num = self.topk

        results = []
        scores = []

        for start_idx in tqdm(
            range(0, len(query_list), self.batch_size),
            desc='Retrieval process: '
        ):

            query_batch = query_list[
                start_idx:start_idx + self.batch_size
            ]

            batch_emb = self.encoder.encode(query_batch)

            batch_scores, batch_idxs = self.index.search(
                batch_emb,
                k=num
            )

            batch_scores = batch_scores.tolist()
            batch_idxs = batch_idxs.tolist()

            flat_idxs = sum(batch_idxs, [])

            batch_results = load_docs(
                self.corpus,
                flat_idxs
            )

            batch_results = [
                batch_results[i*num:(i+1)*num]
                for i in range(len(batch_idxs))
            ]

            results.extend(batch_results)
            scores.extend(batch_scores)

            del (
                batch_emb,
                batch_scores,
                batch_idxs,
                query_batch,
                flat_idxs,
                batch_results
            )

            torch.cuda.empty_cache()

        if return_score:
            return results, scores

        else:
            return results


def get_retriever(config):

    if config.retrieval_method == "bm25":
        return BM25Retriever(config)

    else:
        return DenseRetriever(config)


#####################################
# FastAPI 服务
#####################################


class Config:

    """
    检索配置类
    """

    def __init__(
        self,
        retrieval_method: str = "bm25",
        retrieval_topk: int = 10,
        index_path: str = "./index/bm25", # 索引路径
        corpus_path: str = "./data/corpus.jsonl",   # 这能找到吗(后面会覆盖默认)
        dataset_path: str = "./data",
        data_split: str = "train",
        faiss_gpu: bool = True,
        retrieval_model_path: str = "./model",
        retrieval_pooling_method: str = "mean",
        retrieval_query_max_length: int = 256,
        retrieval_use_fp16: bool = False,
        retrieval_batch_size: int = 128
    ):

        self.retrieval_method = retrieval_method
        self.retrieval_topk = retrieval_topk
        self.index_path = index_path
        self.corpus_path = corpus_path
        self.dataset_path = dataset_path
        self.data_split = data_split
        self.faiss_gpu = faiss_gpu
        self.retrieval_model_path = retrieval_model_path
        self.retrieval_pooling_method = retrieval_pooling_method
        self.retrieval_query_max_length = retrieval_query_max_length
        self.retrieval_use_fp16 = retrieval_use_fp16
        self.retrieval_batch_size = retrieval_batch_size


class QueryRequest(BaseModel):

    queries: List[str]

    topk: Optional[int] = None

    return_scores: bool = False


app = FastAPI()


@app.post("/retrieve")
def retrieve_endpoint(request: QueryRequest):

    """
    检索接口

    POST:
    /retrieve

    输入：
    {
      "queries": ["xxx"],
      "topk": 3,
      "return_scores": true
    }
    """

    if not request.topk:
        request.topk = config.retrieval_topk

    results, scores = retriever.batch_search(
        query_list=request.queries,
        num=request.topk,
        return_score=request.return_scores
    )

    resp = []

    for i, single_result in enumerate(results):

        if request.return_scores:

            combined = []

            for doc, score in zip(single_result, scores[i]):

                combined.append({
                    "document": doc,
                    "score": score
                })

            resp.append(combined)

        else:
            resp.append(single_result)

    return {"result": resp}


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Launch the local faiss retriever."
    )

    # faiss index 路径
    # 这里通常需要改成你自己的路径
    parser.add_argument(
        "--index_path",
        type=str,
        default="data/bm25",
        help="Corpus indexing file."
    )

    # corpus 文件路径
    # 这里通常需要改
    parser.add_argument(
        "--corpus_path",
        type=str,
        default="data/wiki-18.jsonl",
        help="Local corpus file."
    )

    parser.add_argument(
        "--topk",
        type=int,
        default=3,
        help="Number of retrieved passages for one query."
    )

    parser.add_argument(
        "--retriever_name",
        type=str,
        default="e5",
        help="Name of the retriever model."
    )

    # embedding 模型
    # 第一次运行会自动下载
    parser.add_argument(
        "--retriever_model",
        type=str,
        default="intfloat/e5-base-v2",
        help="Path of the retriever model."
    )

    parser.add_argument(
        '--faiss_gpu',
        action='store_true',
        help='Use GPU for computation'
    )

    args = parser.parse_args()

    config = Config(
        retrieval_method=args.retriever_name,
        index_path=args.index_path,
        corpus_path=args.corpus_path,
        retrieval_topk=args.topk,
        faiss_gpu=args.faiss_gpu,
        retrieval_model_path=args.retriever_model,
        retrieval_pooling_method="mean",
        retrieval_query_max_length=256,
        retrieval_use_fp16=True,
        retrieval_batch_size=512,
    )

    # 全局加载 retriever
    # 避免每次请求重新加载模型
    retriever = get_retriever(config)

    # 启动 FastAPI 服务
    # 监听 8000 端口
    uvicorn.run(app,host="0.0.0.0",port=8000)