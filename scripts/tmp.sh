cd /mnt/share/l00850654/test
python3 gen_gsm8k_hitrate_dataset.py \
  --model-path /mnt/share/l00850654/weights/dsv4.1-1017 \
  --source-path /mnt/share/l00850654/test/GSM8K.jsonl \
  --num-prompts 256 \
  --input-len 16384 \
  --output-len 4096 \
  --repeat-rate 0.99 \
  --num-groups 1 \
  --output-file gsm8k_r100.json \
  --seed 1
