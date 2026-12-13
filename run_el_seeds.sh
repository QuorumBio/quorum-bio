#!/bin/bash
# Entity linking seeds 1 and 2 (pre-registered 2026-12-12 ~20:30): same settings as run 1; test eval once each into its own file.
cd /c/QuorumBio/el/scripts
echo "START $(date)" > ../../logs/el_seeds.txt
for s in 1 2; do
  ../../venv/Scripts/python.exe train_el.py --out el/models/run1_s$s --epochs 3 --seed $s >> ../../logs/el_seeds.txt 2>&1
  echo "TRAIN_DONE seed $s EXIT $? $(date)" >> ../../logs/el_seeds.txt
done
for s in 1 2; do ../../venv/Scripts/python.exe final_eval.py --model el/models/run1_s$s/best --tag _s$s >> ../../logs/el_seeds.txt 2>&1; done
echo "ALL_DONE $(date)" >> ../../logs/el_seeds.txt
