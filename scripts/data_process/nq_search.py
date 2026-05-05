import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'  # 添加国内镜像方便下载
"""
Preprocess the nq dataset to parquet format
"""

import re
import os
import datasets

from verl.utils.hdfs_io import copy, makedirs
import argparse

# 构造带 Agent 行为约束的 prompt 模版 
# 把普通问题 → Agent任务指令（推理 + 搜索）

# 大致格式：
# You must conduct reasoning inside <think>...</think>
# 可以调用 <search>...</search>
# 最终输出 <answer>...</answer>
# Question: xxx
def make_prefix(dp, template_type):
    question = dp['question']

    # NOTE: also need to change reward_score/countdown.py
    if template_type == 'base':
        """This works for any base model"""
        prefix = f"""Answer the given question. \
You must conduct reasoning inside <think> and </think> first every time you get new information. \
After reasoning, if you find you lack some knowledge, you can call a search engine by <search> query </search> and it will return the top searched results between <information> and </information>. \
You can search as many times as your want. \
If you find no further external knowledge needed, you can directly provide the answer inside <answer> and </answer>, without detailed illustrations. For example, <answer> Beijing </answer>. Question: {question}\n"""
    else:
        raise NotImplementedError
    return prefix


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--local_dir', default='./data/nq_search')
    parser.add_argument('--hdfs_dir', default=None)
    parser.add_argument('--template_type', type=str, default='base')

    args = parser.parse_args()

    data_source = 'nq'

    dataset = datasets.load_dataset('RUC-NLPIR/FlashRAG_datasets', 'nq')  # 下载FlashRAG_datasets数据集

    train_dataset = dataset['train']
    test_dataset = dataset['test']

    # NQ 数据集原始数据格式
    # {
    #     "question": "who invented the telephone",
    #     "golden_answers": ["Alexander Graham Bell"]
    # }
    # 处理后数据格式
    # {
    #     "data_source": "nq",

    #     "prompt": [
    #         {
    #         "role": "user",
    #         "content": "Answer the given question...\nQuestion: who invented the telephone?"
    #         }
    #     ],

    #     "ability": "fact-reasoning",

    #     "reward_model": {
    #         "style": "rule",
    #         "ground_truth": {
    #         "target": ["Alexander Graham Bell"]
    #         }
    #     },

    #     "extra_info": {
    #         "split": "train",
    #         "index": 123
    #     }
    # }
    def make_map_fn(split):

        def process_fn(example, idx):
            example['question'] = example['question'].strip()
            if example['question'][-1] != '?':
                example['question'] += '?'
            question = make_prefix(example, template_type=args.template_type)
            solution = {
                "target": example['golden_answers'],
            }

            data = {
                "data_source": data_source,
                "prompt": [{
                    "role": "user",
                    "content": question,  # 包装后的 prompt
                }],
                "ability": "fact-reasoning",
                "reward_model": {
                    "style": "rule",
                    "ground_truth": solution
                },
                "extra_info": {
                    'split': split,
                    'index': idx,
                }
            }
            return data

        return process_fn

    train_dataset = train_dataset.map(function=make_map_fn('train'), with_indices=True)
    test_dataset = test_dataset.map(function=make_map_fn('test'), with_indices=True)

    local_dir = args.local_dir
    hdfs_dir = args.hdfs_dir

    train_dataset.to_parquet(os.path.join(local_dir, 'train.parquet'))
    test_dataset.to_parquet(os.path.join(local_dir, 'test.parquet'))

    if hdfs_dir is not None:
        makedirs(hdfs_dir)

        copy(src=local_dir, dst=hdfs_dir)
