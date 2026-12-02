"""Write loc/release650/README.md and SHA256SUMS for the ESM-2 650M localization model.
Every number comes from JSON written by train_loc.py (train_results_650m.json), release_loc650.py (onnx_results.json)
and bootstrap_loc.py (bootstrap_ci.json, with the paired difference vs the 150M release). Run after those three."""
import json, hashlib
from pathlib import Path
root = Path(__file__).resolve().parents[1]; rel = root / "release650"
REPO = "quorumbio/esm2-650m-protein-subcellular-localization-signal-peptide"; SMALL = "quorumbio/esm2-protein-subcellular-localization-signal-peptide"
DS = "quorumbio/swissprot-subcellular-localization-signal-peptide"
R = json.load(open(rel / "train_results_650m.json")); R150 = json.load(open(rel / "train_results_150m.json"))
B = json.load(open(rel / "bootstrap_ci.json")); O = json.load(open(rel / "onnx_results.json"))
T, T150 = R["test"], R150["test"]; A = R["args"]; H = R["val_history"]
best = max(H, key=lambda m: m["select"]); best150 = max(R150["val_history"], key=lambda m: m["select"])
assert best["select"] > best150["select"], "650M is not better than 150M on validation; record a negative result instead of releasing"
pk = [k for k in B if k.startswith("paired_difference_vs_")]; PD = B[pk[0]] if pk else None
f3 = lambda x: f"{x:.3f}"
SEED150 = json.load(open(root / "release" / "seed_results.json"))

# Pre-registered second 650M seed (2026-11-23): reported next to the released seed 13 once rel/train_results_650m_seed1.json exists.
S1P = rel / "train_results_650m_seed1.json"; S1 = json.load(open(S1P)) if S1P.exists() else None
RARE = ("Golgi apparatus", "Lysosome/Vacuole", "Peroxisome")
def summ(t):
    pc = t["per_class"]; sp_ = t["signal_peptide"]
    d = {"macro_auroc": t["macro_auroc_loc"], "macro_ap": sum(v["avg_precision"] for v in pc.values()) / len(pc), "macro_f1": t["macro_f1_loc"],
         "rare_ap": sum(pc[c]["avg_precision"] for c in RARE) / len(RARE), "sp_auroc": sp_["auroc"], "sp_mcc": sp_["mcc_at_dev_threshold"]}
    d.update({f"ap {c}": pc[c]["avg_precision"] for c in RARE}); d.update({f"f1 {c}": pc[c]["f1_at_dev_threshold"] for c in RARE}); return d
def seed_section():
    if not S1: return ""
    import statistics as st
    n = len(SEED150["seeds"]); pca, pcf = SEED150["per_class_ap"], SEED150["per_class_f1"]
    s150 = {"macro_auroc": SEED150["macro_auroc_loc"]["values"], "macro_f1": SEED150["macro_f1_loc"]["values"], "sp_auroc": SEED150["sp_auroc"]["values"], "sp_mcc": SEED150["sp_mcc"]["values"],
            "macro_ap": [sum(pca[c]["values"][i] for c in pca) / len(pca) for i in range(n)], "rare_ap": [sum(pca[c]["values"][i] for c in RARE) / len(RARE) for i in range(n)]}
    s150.update({f"ap {c}": pca[c]["values"] for c in RARE}); s150.update({f"f1 {c}": pcf[c]["values"] for c in RARE})
    a, b = summ(T), summ(S1["test"]); s1a = S1["args"]
    KEYS = ("base", "epochs", "bs", "accum", "lr", "freeze_layers", "pool", "loss", "pw_clip")
    assert {k: s1a[k] for k in KEYS} == {k: A[k] for k in KEYS}, "seed-1 recipe differs from the released run"
    lab = [("macro_auroc", "Location macro AUROC"), ("macro_ap", "Location macro AP"), ("macro_f1", "Location macro F1"), ("rare_ap", "Mean AP, Golgi / Lysosome / Peroxisome")]
    lab += [(f"ap {c}", f"AP, {c}") for c in RARE] + [(f"f1 {c}", f"F1, {c}") for c in RARE] + [("sp_auroc", "Signal peptide AUROC"), ("sp_mcc", "Signal peptide MCC")]
    rows_ = "\n".join(f"| {nm} | {a[k]:.3f} | {b[k]:.3f} | {st.mean(s150[k]):.3f} ± {st.stdev(s150[k]):.3f} | {min(s150[k]):.3f} to {max(s150[k]):.3f} |" for k, nm in lab)
    lo, hi = min(s150["macro_auroc"]), max(s150["macro_auroc"]); x, y = a["macro_auroc"], b["macro_auroc"]
    if min(x, y) > hi: verdict = f"Both 650M runs are above every 150M run on location macro AUROC ({x:.3f} and {y:.3f}, against {lo:.3f} to {hi:.3f}), so the ranking gain is not just the luck of one seed. Two seeds is still a small sample."
    elif y <= hi: verdict = f"Seed {s1a['seed']} does not reproduce the location AUROC gain: {y:.3f}, inside or below the 150M range ({lo:.3f} to {hi:.3f}), against {x:.3f} for the released seed {A['seed']}. Part of the gain reported above may be the luck of one seed."
    else: verdict = f"Location macro AUROC: seed {A['seed']} {x:.3f}, seed {s1a['seed']} {y:.3f}; 150M seeds {lo:.3f} to {hi:.3f}."
    nm_ = dict(lab); up = [k for k in ("macro_ap", "rare_ap") if min(a[k], b[k]) > max(s150[k])]
    if up: verdict += " " + " and ".join(nm_[k] for k in up).replace(" and Mean AP, Golgi / Lysosome / Peroxisome", " and mean rare-class AP (Golgi, Lysosome/Vacuole, Peroxisome)").replace("Mean AP, Golgi / Lysosome / Peroxisome", "Mean rare-class AP (Golgi, Lysosome/Vacuole, Peroxisome)") + (" are" if len(up) > 1 else " is") + " also above the 150M range for both seeds, but the test-set intervals above include 0 for " + ("these" if len(up) > 1 else "it") + ", so we do not claim a gain there."
    sp_side = [("above" if v > max(s150["sp_mcc"]) else "below" if v < min(s150["sp_mcc"]) else "inside") for v in (a["sp_mcc"], b["sp_mcc"])]
    if sp_side[0] != sp_side[1]: verdict += f" Signal peptide MCC is {sp_side[0]} the 150M range for seed {A['seed']} and {sp_side[1]} it for seed {s1a['seed']}: no consistent difference."
    hb = max(S1["val_history"], key=lambda m: m["select"]); note = (" " + S1["note"]) if S1.get("note") else ""
    return f"""

### Seed variation
Before training it (2026-11-23), we fixed a second 650M run: seed {s1a['seed']}, identical recipe, reported next to the released seed {A['seed']} whatever the outcome, with the released checkpoint unchanged even if seed {s1a['seed']} scored higher. As before, its epoch and thresholds were chosen on validation (best: epoch {hb['epoch']}, selection score {hb['select']:.4f}) and its test set was scored once.{note}

| Metric (test) | Seed {A['seed']} (released) | Seed {s1a['seed']} | 150M, 3 seeds: mean ± SD | 150M range |
|---|---|---|---|---|
{rows_}

{verdict} Rare-class F1 depends on a threshold picked on few validation positives and moves a lot between seeds; AP is steadier. Per-run values: `train_results_650m.json` (seed {A['seed']}) and `train_results_650m_seed1.json` (seed {s1a['seed']})."""
SEED_SEC = seed_section()
ONE_RUN = (f"This 650M model is a single training run (seed {A['seed']})." if not S1 else
           f"The released 650M checkpoint is one training run (seed {A['seed']}); a second run (seed {S1['args']['seed']}) is reported under Seed variation.")
SPREAD = ("this 650M model has one seed, so a difference smaller than that spread may not hold up for another run." if not S1 else
          "for the 650M, compare the two seeds under Seed variation below.")
LIM_SEED = ("- One training seed. The 150M model's per-class rare F1 varied a lot across seeds, so expect the same here." if not S1 else
            f"- Only two training seeds for the 650M (released: seed {A['seed']}); see Seed variation. Rare-class F1 varies a lot between seeds.")
def iv(k): v = PD[k]; return f"{v['point']:+.3f} [{v['lo']:+.3f}, {v['hi']:+.3f}]"
better = [k for k in PD if PD[k]["lo"] > 0]; worse = [k for k in PD if PD[k]["hi"] < 0]
short = (f"Compared with the 150M model on the same test proteins, location macro AUROC is {iv('macro_auroc')} higher (95% interval from a paired cluster bootstrap), "
         f"larger than the 150M's seed-to-seed SD of {SEED150['macro_auroc_loc']['std']:.3f}. "
         f"Location macro AP ({iv('macro_ap')}), rare-class AP ({iv('rare_ap')}) and macro F1 ({iv('macro_f1')}) are not clearly different. "
         f"Signal peptide prediction is not better: AUROC {iv('sp_auroc')}, MCC {iv('sp_mcc')}. Golgi, lysosome/vacuole and peroxisome remain weak (AP under 0.5).")
assert better == ["macro_auroc"] and not worse, (better, worse)  # the sentence above is written for this outcome
def ci(k): c = B["ci"][k]; return f"{c['lo']:.3f} to {c['hi']:.3f}"
sp, sp150 = T["signal_peptide"], T150["signal_peptide"]
rows = "\n".join(f"| {c} | {v['n_pos']} | {f3(v['auroc'])} | {f3(v['avg_precision'])} | {f3(v['f1_at_dev_threshold'])} | {f3(T150['per_class'][c]['avg_precision'])} | {f3(T150['per_class'][c]['f1_at_dev_threshold'])} |" for c, v in T["per_class"].items())
hist = "\n".join(f"| {m['epoch']} | {f3(m['dev_macro_auroc_loc'])} | {f3(m['dev_sp_auroc'])} | {f3(m['dev_macro_ap_loc'])} | {f3(m['dev_rare_ap'])} | {m['select']:.4f}{' (kept)' if m is best else ''} |" for m in H)
names = {"macro_auroc": "Location macro AUROC", "macro_ap": "Location macro AP", "macro_f1": "Location macro F1", "rare_ap": "Mean AP, Golgi / Lysosome / Peroxisome", "sp_auroc": "Signal peptide AUROC", "sp_mcc": "Signal peptide MCC"}
pd_rows = "\n".join(f"| {names[k]} | {v['point']:+.3f} | {v['lo']:+.3f} to {v['hi']:+.3f} | {100 * v['share_this_better']:.0f}% |" for k, v in PD.items()) if PD else ""
ci_rows = "\n".join(f"| {names[k]} | {f3(B['ci'][k]['point'])} | {ci(k)} |" for k in names if k in B["ci"])
minutes = R["train_minutes"]; fz = A.get("freeze_layers", 0); eff = A["bs"] * A.get("accum", 1)
onnx_txt = (f"ONNX files (`onnx/model.onnx` with its weights in `onnx/model.onnx_data`, fp32 {O['files_mb']['fp32']} MB in total; `onnx/model_quantized.onnx` int8 {O['files_mb']['int8']} MB) take `input_ids` and `attention_mask` and return `loc_logits` (10, apply sigmoid) and `sp_logit` (apply sigmoid). "
            f"Keep `model.onnx` and `model.onnx_data` in the same folder: the fp32 graph is over the 2 GB protobuf limit, so its weights are stored externally. "
            f"Checked against PyTorch on {O['sequences_checked']} test sequences up to 500 residues: max absolute probability difference {O['max_abs_probability_diff_vs_torch']['fp32']:.1e} (fp32) and {O['max_abs_probability_diff_vs_torch']['int8']:.3f} (int8); "
            f"decisions agree with PyTorch on {100 * O['decision_agreement_vs_torch']['fp32']:.1f}% (fp32) and {100 * O['decision_agreement_vs_torch']['int8']:.1f}% (int8) of class decisions. The int8 file was only checked on this small sample, not the full test set.") if O.get("status") == "ok" else "ONNX export failed for this model, so only PyTorch weights are provided."
card = f"""---
license: apache-2.0
base_model: {R['base'].replace('facebook/', 'biohub/')}
base_model_relation: finetune
pipeline_tag: text-classification
tags: [biology, bioinformatics, protein, protein-language-model, subcellular-localization, signal-peptide, esm2, uniprot, onnx]
datasets: [{DS}]
model-index:
- name: esm2-650m-protein-subcellular-localization-signal-peptide
  results:
  - task:
      type: subcellular-localization
      name: Protein subcellular localization (10 classes, multi-label)
    dataset:
      name: Swiss-Prot homology-partitioned split (test)
      type: {DS}
      split: test
    metrics:
    - type: roc_auc
      value: {T['macro_auroc_loc']:.3f}
      name: Macro AUROC
    - type: f1
      value: {T['macro_f1_loc']:.3f}
      name: Macro F1 (validation-chosen thresholds)
  - task:
      type: signal-peptide-prediction
      name: Signal peptide presence
    dataset:
      name: Swiss-Prot homology-partitioned split (test)
      type: {DS}
      split: test
    metrics:
    - type: roc_auc
      value: {sp['auroc']:.3f}
      name: AUROC
    - type: matthews_correlation
      value: {sp['mcc_at_dev_threshold']:.3f}
      name: MCC (validation-chosen threshold)
---
# Protein subcellular localization and signal peptide prediction (ESM-2 650M)

The larger version of [{SMALL}](https://huggingface.co/{SMALL}): same data, same split, same heads, fine-tuned from `{R['base']}` (650M parameters) instead of the 150M ESM-2. It takes a protein sequence and returns probabilities for 10 subcellular locations (multi-label) and the probability of an N-terminal signal peptide.

**Short version.** {short}

**Which one to use.** For most uses, the 150M model: it has about 4x fewer parameters, a browser demo, and was checked over 3 seeds. {ONE_RUN} Use it if you want the somewhat better location ranking and can afford the size.

## Use
```python
from huggingface_hub import snapshot_download
import sys; folder = snapshot_download("{REPO}"); sys.path.insert(0, folder)
from quorum_loc import load, predict
m = load(folder)
predict(m, "MKWVTFISLLLLFSSAYSRGVFRRDTHKSEIAHRFKDLGEEHFKGLVLIAFSQYLQQCPFDEHVKLVNELTEFAKTCVADESHAGCEKSLHTLFGDELCKVASLRETYGDMADCCEKQEPERNECFLSHKDDSPDLPKLKPDPNTLCDEFKADEKKFWGKYLYEIARRHPYFYAPELLYYANKYNGVFQECCQAEDKGACLLPKIETMREKVLASSARQRLRCASIQKFGERALKAWSVARLSQKFPKAEFVEVTKLVTDLTKVHKECCHGDLLECADDRADLAKYICDNQDTISSKLKECCDKPLLEKSHCIAEVEKDAIPENLPPLTADFAEDKDVCKNYQEAKDAFLGSFLYEYSRRHPEYAVSVLLRLAKEYEATLEECCAKDDPHACYSTVFDKLKHLVDEPQNLIKQNCDQFEKLGEYGFQNALIVRYTRKVPQVSTPTLVEVSRSLGKVGTRCCTKPESERMPCTEDYLSLILNRLCVLHEKTPVSEKVTKCCTESLVNRRPCFSALTPDETYVPKAFDEKLFTFHADICTLPDTEKQIKKQTALVELLKHKPKATEEQLKTVMENFVAFVDKCCAADDKEACFAVEGPKLVVSTQTALA")
```
The example is a serum albumin-like sequence used as input only, not a verified UniProt entry. Each location result has a probability and a yes/no using a per-class threshold picked on the validation set. `predict` handles sequences over 1000 residues by keeping the first 600 and last 400. We have not benchmarked its speed; expect it to be slower than the 150M model.

{onnx_txt}

## Results (test set, scored once)
Test set: {T['n']} proteins from Swiss-Prot, split by sequence similarity (see Data). Checkpoint and thresholds were chosen on the validation set only.

**Signal peptide** ({sp['n_pos']} positives): AUROC {sp['auroc']:.3f}, MCC {sp['mcc_at_dev_threshold']:.3f} at threshold {sp['threshold']:.2g} (150M: AUROC {sp150['auroc']:.3f}, MCC {sp150['mcc_at_dev_threshold']:.3f}).

**Locations**: macro AUROC {T['macro_auroc_loc']:.3f}, macro F1 {T['macro_f1_loc']:.3f} (150M: {T150['macro_auroc_loc']:.3f}, {T150['macro_f1_loc']:.3f}). AUROC looks flattering for rare classes, so average precision (AP) and F1 are the numbers to trust. The last two columns are the released 150M model.

| Class | Test positives | AUROC | AP | F1 | AP (150M) | F1 (150M) |
|---|---|---|---|---|---|---|
{rows}

### 650M vs 150M on the same test proteins
We bootstrapped both models' test predictions together: {B['n_clusters']} MMseqs2 test clusters resampled 2000 times, with each model's validation-chosen thresholds fixed. "Share" is the fraction of resamples in which the 650M model is better.

| Metric (650M minus 150M) | Difference | 95% interval | Share |
|---|---|---|---|
{pd_rows}

An interval that includes 0 means this test set cannot tell the two models apart on that metric. These intervals cover test-set sampling only. The 150M seed spread (3 seeds, reported on its card) is a rough guide to training randomness; {SPREAD}

### Test-set uncertainty (650M alone)
| Metric | Point | 95% interval |
|---|---|---|
{ci_rows}

All classes: `bootstrap_ci.json`; script: `training/bootstrap_loc.py`. These numbers are not directly comparable to published tools such as SignalP or DeepLoc, which use different datasets, splits and label definitions. We have not run those tools on this test set.{SEED_SEC}

## Data
Identical to the 150M model: UniProtKB/Swiss-Prot reviewed entries (CC BY 4.0), retrieved 2026-11-17, with locations backed by experimental evidence mapped to 10 classes, and a signal peptide label from UniProt SIGNAL features (often predicted rather than experimental; see the [150M card](https://huggingface.co/{SMALL}) for the evidence breakdown). Split by MMseqs2 clustering at 30% identity with leakage filtering. The exact split is the dataset [{DS}](https://huggingface.co/datasets/{DS}).

## Training
Same heads and loss as the 150M model: mean-pooled ESM-2 features into a 10-way location head, a signal peptide head that also sees the mean of the first 30 residues, binary cross-entropy with class weights (max 10), bf16, AdamW with warmup and linear decay, lr {A['lr']:g}.

What differs, and why: full fine-tuning of 650M parameters does not fit in the 12 GB of our single RTX 3060. We froze the embeddings and the bottom {fz} of 33 encoder layers and trained the top {33 - fz} layers plus the heads, with gradient checkpointing, batch size {A['bs']} and gradient accumulation {A.get('accum', 1)} (effective batch {eff}; the 150M used batch 8 without accumulation), for {A['epochs']} epochs (the 150M used 2). These choices were fixed before training from memory tests, not tuned on validation. The epoch with the best validation score (mean of location macro AUROC and signal peptide AUROC) was kept. Training took about {minutes / 60:.1f} hours.

| Epoch | Dev macro AUROC | Dev SP AUROC | Dev macro AP | Dev rare AP | Selection score |
|---|---|---|---|---|---|
{hist}

The 150M model's best selection score was {best150['select']:.4f}. `training/` has the scripts and `provenance.json`.

## Limitations
{LIM_SEED}
- Still weak on Golgi, lysosome/vacuole and peroxisome; check their AP above before relying on them.
- Labels come from curated annotations, which are incomplete and sometimes inconsistent; only 10 coarse locations; isoform-specific locations are merged; no signal peptide cleavage site.
- Mostly well-studied proteins, so expect lower accuracy on proteins unlike Swiss-Prot.
- Research use only.

## Files
`SHA256SUMS` lists checksums for every file.
"""
CITATION_MD = r'''
## Citation
If you use this model in published work, please cite it. Author: Misha Golubev ([ORCID 0009-0008-8339-248X](https://orcid.org/0009-0008-8339-248X)), Quorum Bio.

```bibtex
@misc{quorumbio2026loc_esm2_650m,
  author       = {Golubev, Misha},
  title        = {Protein subcellular localization and signal peptide prediction (ESM-2 650M)},
  year         = {2026},
  publisher    = {Hugging Face},
  howpublished = {\url{https://huggingface.co/quorumbio/esm2-650m-protein-subcellular-localization-signal-peptide}},
  note         = {Technical report: \url{https://github.com/QuorumBio/quorum-bio/blob/main/docs/report.md}}
}
```

Please also cite the work it builds on:
- Lin Z, et al. Evolutionary-scale prediction of atomic-level protein structure with a language model. Science 379:1123-1130 (2023).
- The UniProt Consortium. UniProt: the Universal Protein Knowledgebase in 2025. Nucleic Acids Res 53(D1):D609-D617 (2025).
- Steinegger M, Söding J. MMseqs2 enables sensitive protein sequence searching for the analysis of massive data sets. Nat Biotechnol 35:1026-1028 (2017).
'''  # added by docs/add_citations.py
card = card.rstrip("\n") + "\n" + CITATION_MD
(rel / "README.md").write_text(card, encoding="utf-8", newline="\n")
files = sorted(p.relative_to(rel).as_posix() for p in rel.rglob("*") if p.is_file() and p.name != "SHA256SUMS" and "__pycache__" not in p.parts)
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 24), b""): h.update(b)
    return h.hexdigest()
(rel / "SHA256SUMS").write_text("".join(f"{sha(rel / f)}  {f}\n" for f in files), newline="\n")
print("CARD650_DONE", len(files), "files")
