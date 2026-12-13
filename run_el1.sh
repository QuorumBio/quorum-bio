#!/bin/bash
# Entity linking run 1 (pre-registered in COMPANY_STATE.md "Entity linking plan"): BiomedBERT bi-encoder, 3 epochs, seed 13.
cd /c/QuorumBio/el/scripts
echo "START $(date)" > ../../logs/el1.txt
../../venv/Scripts/python.exe train_el.py --out el/models/run1 --epochs 3 --seed 13 >> ../../logs/el1.txt 2>&1
echo "EXIT $? $(date)" >> ../../logs/el1.txt
echo "ALL_DONE $(date)" >> ../../logs/el1.txt
