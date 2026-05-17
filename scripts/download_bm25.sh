export HF_ENDPOINT=https://hf-mirror.com
save_path=data
# 下wiki-18-bm25-index
hf download PeterJinGo/wiki-18-bm25-index --repo-type dataset --local-dir $save_path

# 下wiki-18.jsonl.gz
# python example/download_bm25.py --save_path $save_path
# gzip -d $save_path/wiki-18.jsonl.gz