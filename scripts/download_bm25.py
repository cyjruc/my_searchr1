import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'  # 添加国内镜像方便下载

import argparse
from huggingface_hub import hf_hub_download

parser = argparse.ArgumentParser(description="Download files from a Hugging Face dataset repository.")
parser.add_argument("--repo_id", type=str, default="PeterJinGo/wiki-18-corpus", help="Hugging Face repository ID") # 没用
parser.add_argument("--save_path", type=str, required=True, help="Local directory to save files")
    


args = parser.parse_args()
# 下wiki-18-corpus
repo_id = "PeterJinGo/wiki-18-corpus" # 这里写死了，命令行传来的不管用
hf_hub_download(
        repo_id=repo_id,
        filename="wiki-18.jsonl.gz",
        repo_type="dataset",
        local_dir=args.save_path,
)
