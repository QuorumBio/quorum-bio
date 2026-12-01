"""Add a "## Citation" section (BibTeX for our repo + the upstream works it builds on) to every card and to the card
generators, so a rebuild keeps it. Refreshes SHA256SUMS lines for the files it touches (README.md and generator copies
under training/ or scripts/); other lines are left as they are. Keeps each file's line endings.
Usage: python docs/add_citations.py  (idempotent: skips files that already have the section)"""
import hashlib
from pathlib import Path
root = Path(__file__).resolve().parents[1]
REPORT = "https://github.com/QuorumBio/quorum-bio/blob/main/docs/report.md"
REF = {  # same wording as docs/report.md References
    "esm2": "Lin Z, et al. Evolutionary-scale prediction of atomic-level protein structure with a language model. Science 379:1123-1130 (2023).",
    "uniprot": "The UniProt Consortium. UniProt: the Universal Protein Knowledgebase in 2025. Nucleic Acids Res 53(D1):D609-D617 (2025).",
    "mmseqs2": "Steinegger M, Söding J. MMseqs2 enables sensitive protein sequence searching for the analysis of massive data sets. Nat Biotechnol 35:1026-1028 (2017).",
    "biomedbert": "Gu Y, et al. Domain-specific language model pretraining for biomedical natural language processing. ACM Trans Comput Healthcare 3(1):2 (2021).",
    "bc5cdr": "Li J, et al. BioCreative V CDR task corpus: a resource for chemical disease relation extraction. Database baw068 (2016).",
    "ncbi": "Doğan RI, Leaman R, Lu Z. NCBI disease corpus: a resource for disease name recognition and concept normalization. J Biomed Inform 47:1-10 (2014).",
    "nlmgene": "Islamaj R, et al. NLM-Gene, a richly annotated gold standard dataset for gene entities that addresses ambiguity and multi-species gene recognition. J Biomed Inform 118:103779 (2021).",
    "biored": "Luo L, et al. BioRED: a rich biomedical relation extraction dataset. Brief Bioinform 23(5):bbac282 (2022).",
}
NER6 = ["biomedbert", "bc5cdr", "ncbi", "nlmgene", "biored"]
CARDS = [  # folder, repo, bibtex key, title, kind, upstream refs, generator copies (relative to root)
    ("ner/release", "quorumbio/biomedical-ner-chemical-disease", "quorumbio2026ner_chemdis", "Biomedical NER: Chemical and Disease (BiomedBERT-base)", "model",
     ["biomedbert", "bc5cdr", "ncbi"], ["ner/scripts/release_pack2.py"]),
    ("ner/release3", "quorumbio/biomedical-ner-gene-chemical-disease-species", "quorumbio2026ner_6types", "Biomedical NER: Gene, Chemical, Disease, Species, Variant, Cell line (BiomedBERT-base)", "model",
     NER6, ["ner/scripts/release_pack3.py", "ner/release3/training/release_pack3.py"]),
    ("ner/release3s", "quorumbio/biomedical-ner-gene-chemical-disease-species-small", "quorumbio2026ner_6types_small", "Biomedical NER, small: Gene, Chemical, Disease, Species, Variant, Cell line (6 layers)", "model",
     NER6, ["ner/scripts/release_pack3s.py", "ner/release3s/training/release_pack3s.py"]),
    ("loc/release", "quorumbio/esm2-protein-subcellular-localization-signal-peptide", "quorumbio2026loc_esm2_150m", "Protein subcellular localization and signal peptide prediction (ESM-2 150M)", "model",
     ["esm2", "uniprot", "mmseqs2"], ["loc/scripts/release_loc.py", "loc/release/training/release_loc.py"]),
    ("loc/release650", "quorumbio/esm2-650m-protein-subcellular-localization-signal-peptide", "quorumbio2026loc_esm2_650m", "Protein subcellular localization and signal peptide prediction (ESM-2 650M)", "model",
     ["esm2", "uniprot", "mmseqs2"], ["loc/scripts/card_loc650.py", "loc/release650/training/card_loc650.py"]),
    ("loc/dataset", "quorumbio/swissprot-subcellular-localization-signal-peptide", "quorumbio2026swissprot_loc_split", "Swiss-Prot subcellular localization and signal peptide (homology-partitioned split)", "dataset",
     ["uniprot", "mmseqs2"], ["loc/scripts/build_dataset.py", "loc/dataset/scripts/build_dataset.py"]),
]
def section(repo, key, title, kind, refs):
    url = f"https://huggingface.co/{'datasets/' if kind == 'dataset' else ''}{repo}"
    extra = ("\n\nIt is distilled from [quorumbio/biomedical-ner-gene-chemical-disease-species](https://huggingface.co/quorumbio/biomedical-ner-gene-chemical-disease-species); "
             "citing that model as well is welcome." if key.endswith("_small") else "")
    return f"""
## Citation
If you use this {kind} in published work, please cite it. Author: Misha Golubev ([ORCID 0009-0008-8339-248X](https://orcid.org/0009-0008-8339-248X)), Quorum Bio.

```bibtex
@misc{{{key},
  author       = {{Golubev, Misha}},
  title        = {{{title}}},
  year         = {{2026}},
  publisher    = {{Hugging Face}},
  howpublished = {{\\url{{{url}}}}},
  note         = {{Technical report: \\url{{{REPORT}}}}}
}}
```{extra}

Please also cite the work it builds on:
""" + "\n".join(f"- {REF[r]}" for r in refs) + "\n"
MARK = "\n## Citation\n"
def nl(s): return "\r\n" if "\r\n" in s else "\n"
def touch_sums(folder, rels):
    p = root / folder / "SHA256SUMS"; raw = p.read_text(encoding="utf-8"); e = nl(raw); lines = raw.replace("\r\n", "\n").rstrip("\n").split("\n")
    for rel in rels:
        h = hashlib.sha256((root / folder / rel).read_bytes()).hexdigest(); hit = [i for i, l in enumerate(lines) if l.endswith("  " + rel)]
        if hit: lines[hit[0]] = f"{h}  {rel}"
        else: print("   (not listed in SHA256SUMS, left out:", rel, ")")
    p.write_bytes((e.join(lines) + e).encode("utf-8"))
for folder, repo, key, title, kind, refs, gens in CARDS:
    sec = section(repo, key, title, kind, refs)
    card = root / folder / "README.md"; s = card.read_text(encoding="utf-8"); e = nl(s)
    if MARK in s.replace("\r\n", "\n"): print("skip (already has a citation section):", folder); continue
    if kind == "dataset":  # replace the one-line pointer in Attribution with the BibTeX
        old = "The split itself may be cited as this dataset (quorumbio/swissprot-subcellular-localization-signal-peptide)."
        assert s.count(old) == 1; s = s.replace(old, "The split itself: see Citation below.")
    s = s.rstrip("\r\n") + e + sec.replace("\n", e); card.write_bytes(s.encode("utf-8"))
    for g in gens:  # generator: append the same section right before the README is written (plain string, no f-string escaping)
        p = root / g; t = p.read_text(encoding="utf-8"); ge = nl(t)
        w = [l for l in t.replace("\r\n", "\n").split("\n") if 'README.md").write_text(card' in l]; assert len(w) == 1, (g, w)
        ins = ""
        if kind == "dataset": ins += f'card = card.replace("The split itself may be cited as this dataset ({repo}).", "The split itself: see Citation below.")\n'
        ins += f"CITATION_MD = r'''{sec}'''  # added by docs/add_citations.py\ncard = card.rstrip(\"\\n\") + \"\\n\" + CITATION_MD\n"
        t = t.replace(w[0].replace("\n", ge), ins.replace("\n", ge) + w[0], 1); p.write_bytes(t.encode("utf-8"))
    rels = ["README.md"] + [str(Path(g).relative_to(folder).as_posix()) for g in gens if g.startswith(folder + "/")]
    touch_sums(folder, rels); print("ok", folder, rels)
