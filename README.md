<picture>
  <source media="(prefers-color-scheme: dark)" srcset="brand/wordmark-dark.png">
  <img alt="Quorum Bio" src="brand/wordmark.png" width="480">
</picture>

Small open biology models on [Hugging Face](https://huggingface.co/quorumbio), with reproducible training and honest model cards.

## Models
- [quorumbio/biomedical-ner-chemical-disease](https://huggingface.co/quorumbio/biomedical-ner-chemical-disease): Chemical and Disease NER (BiomedBERT-base fine-tuned on BC5CDR and NCBI-disease), PyTorch and ONNX (fp32, int8). Apache-2.0. [Browser demo](https://huggingface.co/spaces/quorumbio/biomed-ner-demo).
- [quorumbio/esm2-protein-subcellular-localization-signal-peptide](https://huggingface.co/quorumbio/esm2-protein-subcellular-localization-signal-peptide): protein subcellular localization (10 classes) and signal peptide presence (ESM-2 150M), PyTorch and ONNX. Apache-2.0. [Browser demo](https://huggingface.co/spaces/quorumbio/protein-localization-demo).
- [quorumbio/esm2-650m-protein-subcellular-localization-signal-peptide](https://huggingface.co/quorumbio/esm2-650m-protein-subcellular-localization-signal-peptide): the same task on ESM-2 650M. Slightly better location ranking (macro AUROC +0.010; two seeds, both above all 150M seeds), not clearly better on signal peptides or rare classes; about 4x larger. Apache-2.0.

- [quorumbio/biomedical-ner-gene-chemical-disease-species](https://huggingface.co/quorumbio/biomedical-ner-gene-chemical-disease-species): one model for six entity types (Gene, Chemical, Disease, Species, Variant, CellLine), trained with a partial-label loss on BC5CDR, NCBI-disease, NLM-Gene and BioRED. PyTorch and ONNX (fp32, int8). Apache-2.0. [Browser demo](https://huggingface.co/spaces/quorumbio/biomedical-ner-6-types-demo).

- [quorumbio/biomedical-ner-gene-chemical-disease-species-small](https://huggingface.co/quorumbio/biomedical-ner-gene-chemical-disease-species-small): 6-layer distilled version of the six-type model (66.8 MB int8, about 2x faster, about 0.01 to 0.02 F1 lower). Apache-2.0.

## Dataset
- [quorumbio/swissprot-subcellular-localization-signal-peptide](https://huggingface.co/datasets/quorumbio/swissprot-subcellular-localization-signal-peptide): the homology-partitioned (30% identity) Swiss-Prot split used for the localization model. CC BY 4.0.

All of the above: [collection](https://huggingface.co/collections/quorumbio/quorum-bio-open-biology-models-6b03617169bc86a3fd82656b). Technical report draft: `docs/report.md`.

## Reproduce (Windows, NVIDIA GPU)
`setup_env.bat` builds a venv with CUDA PyTorch. `run_ner1.bat` downloads BC5CDR/NCBI-disease from the official sources, trains, and writes results to `ner/models/run1`. `run_eval.bat` runs the baseline comparison and ONNX export. See `ner/scripts/` and the model card for details and limitations.

`COMPANY_STATE.md` is the running log (hypotheses, dataset licenses, evals, costs). `DAILY.md` is the daily routine.

## Citing
Each model and the dataset has a BibTeX entry in its Hugging Face card ("Citation" section); please also cite the upstream work listed there. For this code, use GitHub's "Cite this repository" button (from `CITATION.cff`). Author: Misha Golubev ([ORCID 0009-0008-8339-248X](https://orcid.org/0009-0008-8339-248X)), Quorum Bio.

## License
Apache-2.0 (see `LICENSE` and `NOTICE`). Training data licenses are recorded in `COMPANY_STATE.md` and the model card.
