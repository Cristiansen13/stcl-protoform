# Round-0 WikiHan GRU (results/wikihan/gru_s0, CPU: test 54.40, 2,572 s) re-run on one A100:
# same configuration and seed; checks that the device changes nothing but speed.
python -X utf8 -m protorec.train --dataset wikihan --model gru --seed 0 --d_model 128 --hidden 128 \
    --layers 1 --dropout 0.2 --lr 0.002 --batch 64 --epochs 40 --warmup_epochs 2 --patience 8 --beam 5 \
    --device cuda --out results/wikihan/gru_s0_gpu
