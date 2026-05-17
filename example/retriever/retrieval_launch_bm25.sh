# conda activate retriever


export OPENAI_API_KEY=dummy # pyserini 导入时要求 OpenAI key,设置一个假key

python search_r1/search/retrieval_server.py \
  --retriever_name bm25 \
  --index_path data/bm25 \
  --corpus_path data/wiki-18.jsonl

