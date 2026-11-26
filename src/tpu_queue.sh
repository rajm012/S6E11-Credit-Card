#!/usr/bin/env bash
# Push each GPT-2 seed kernel when a TPU slot is free, wait for it, download outputs. Runs unattended.
cd "$(dirname "$0")/.."
for seed in "$@"; do
  d=kaggle_jobs/gpt2-seed$seed; slug=oppenheimer6th/s6e11-gpt2-tpu-seed$seed
  until kaggle kernels push -p $d --accelerator TpuV5E8 2>&1 | tee -a notes/tpu_queue.log | grep -qiE "successfully|pushed|version"; do
    echo "$(date) seed $seed: TPU busy, retry in 10 min" >> notes/tpu_queue.log; sleep 600; done
  echo "$(date) seed $seed: pushed" >> notes/tpu_queue.log
  sleep 300
  while true; do
    st=$(kaggle kernels status $slug 2>&1); echo "$(date) $st" >> notes/tpu_queue.log
    echo "$st" | grep -qiE "complete|error|cancel" && break; sleep 900; done
  mkdir -p data/banks/kout_gpt2_seed$seed
  for i in 1 2 3; do kaggle kernels output $slug -p data/banks/kout_gpt2_seed$seed -q && break; sleep 60; done
  rm -f data/banks/kout_gpt2_seed$seed/*params.npz; rm -rf data/banks/kout_gpt2_seed$seed/hf
  echo "$(date) seed $seed: DONE ($st)" >> notes/tpu_queue.log
done
