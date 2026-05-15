save_path=data
python scripts/download.py --save_path $save_path
cat $save_path/part_* > $save_path/e5_Flat.index # 拼接得到index    
gzip -d $save_path/wiki-18.jsonl.gz