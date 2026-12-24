# Round 13 on the five List families, first stage chosen by dev words; one process per family
# (each family has its own decode cache: never two runs of one family at the same time).
mkdir -p results/round13_logs
for f in purus karen bai lalo burmish; do
    python -X utf8 scripts/slot_chain.py --family $f --select words --threads 3 \
        > results/round13_logs/r13_words_$f.txt 2>&1 &
done
wait
grep -h "^== .*first stages" results/round13_logs/r13_words_*.txt
