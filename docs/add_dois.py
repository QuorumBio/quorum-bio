"""After DOIs are generated in each HF repo's Settings ("Generate DOI"), put them into the citations.
Reads each repo's DOI from its HF tags (doi:10.57967/hf/...), adds/updates `doi = {...}` in that repo's BibTeX block
(card README + every generator that carries the block), refreshes SHA256SUMS lines, uploads the changed files, and adds
the DOIs to CITATION.cff as identifiers. Repos without a DOI are skipped.
Usage: python docs/add_dois.py            # dry run: shows which repos have DOIs
       python docs/add_dois.py --apply    # edit files and upload to HF (then commit + push to GitHub)"""
import hashlib, re, sys
from pathlib import Path
from huggingface_hub import HfApi, CommitOperationAdd
root = Path(__file__).resolve().parents[1]; api = HfApi(); APPLY = "--apply" in sys.argv
REPOS = [  # folder, repo, type, bibtex key, files uploaded besides README/SHA256SUMS
    ("ner/release", "quorumbio/biomedical-ner-chemical-disease", "model", "quorumbio2026ner_chemdis", []),
    ("ner/release3", "quorumbio/biomedical-ner-gene-chemical-disease-species", "model", "quorumbio2026ner_6types", ["training/release_pack3.py"]),
    ("ner/release3s", "quorumbio/biomedical-ner-gene-chemical-disease-species-small", "model", "quorumbio2026ner_6types_small", ["training/release_pack3s.py"]),
    ("loc/release", "quorumbio/esm2-protein-subcellular-localization-signal-peptide", "model", "quorumbio2026loc_esm2_150m", ["training/release_loc.py"]),
    ("loc/release650", "quorumbio/esm2-650m-protein-subcellular-localization-signal-peptide", "model", "quorumbio2026loc_esm2_650m", ["training/card_loc650.py"]),
    ("loc/dataset", "quorumbio/swissprot-subcellular-localization-signal-peptide", "dataset", "quorumbio2026swissprot_loc_split", ["scripts/build_dataset.py"]),
]
DIRS = ["ner/scripts", "loc/scripts"] + [r[0] for r in REPOS] + [r[0] + "/training" for r in REPOS] + [r[0] + "/scripts" for r in REPOS]
SEARCH = sorted({p for d in DIRS if (root / d).is_dir() for p in (root / d).glob("*") if p.suffix in (".md", ".py") and p.is_file()})
def set_doi(text, key, doi):
    m = re.search(r"@misc\{" + re.escape(key) + r",.*?\n\}", text, flags=re.S)
    if not m: return text
    block = m.group(0); e = "\r\n" if "\r\n" in block else "\n"
    if re.search(r"\n\s*doi\s*=", block): new = re.sub(r"(\n\s*doi\s*=\s*)\{[^}]*\}", lambda x: x.group(1) + "{" + doi + "}", block)
    else: new = re.sub(r"(\n(\s*)publisher\s*=\s*\{Hugging Face\},\r?)", lambda x: x.group(1) + "\n" + x.group(2) + "doi          = {" + doi + "}," + ("\r" if e == "\r\n" else ""), block, count=1)
    return text[:m.start()] + new + text[m.end():]
found = []
for folder, repo, rt, key, extra in REPOS:
    info = api.repo_info(repo, repo_type=rt); dois = [t[4:] for t in (info.tags or []) if t.startswith("doi:")]
    print(f"{repo}: {dois[-1] if dois else 'no DOI yet'}")
    if dois: found.append((folder, repo, rt, key, extra, dois[-1], info.sha))
if not APPLY or not found: raise SystemExit(0)
for folder, repo, rt, key, extra, doi, sha in found:
    touched = []
    for p in SEARCH:
        s = p.read_bytes().decode("utf-8"); t = set_doi(s, key, doi)
        if t != s: p.write_bytes(t.encode("utf-8")); touched.append(p)
    sp = root / folder / "SHA256SUMS"; raw = sp.read_text(encoding="utf-8"); e = "\r\n" if "\r\n" in raw else "\n"
    lines = raw.replace("\r\n", "\n").rstrip("\n").split("\n")
    for i, l in enumerate(lines):
        rel = l.split("  ", 1)[1]
        if (root / folder / rel) in touched: lines[i] = hashlib.sha256((root / folder / rel).read_bytes()).hexdigest() + "  " + rel
    sp.write_bytes((e.join(lines) + e).encode("utf-8"))
    files = ["README.md", "SHA256SUMS"] + extra
    c = api.create_commit(repo_id=repo, repo_type=rt, parent_commit=sha, commit_message=f"Citation: add DOI {doi}",
                          operations=[CommitOperationAdd(path_in_repo=f, path_or_fileobj=str(root / folder / f)) for f in files])
    print(f"  {repo}: {len(touched)} files edited, HF commit {c.oid[:10]}")
cff = root / "CITATION.cff"; s = cff.read_text(encoding="utf-8").split("identifiers:")[0].rstrip("\n") + "\nidentifiers:\n"
for folder, repo, rt, key, extra, doi, sha in found:
    s += f'  - type: doi\n    value: "{doi}"\n    description: "{repo} on Hugging Face"\n'
cff.write_text(s, encoding="utf-8", newline="\n"); print("CITATION.cff identifiers:", len(found))
rep = root / "docs" / "report.md"; r = rep.read_text(encoding="utf-8")  # "Released artifacts" list in section 6
for folder, repo, rt, key, extra, doi, sha in found:
    r = re.sub(r"(\n- (?:Dataset )?`" + re.escape(repo) + r"`)(?:, DOI \[[^\]]*\]\([^)]*\))?(?=\r?\n)", lambda x: f"{x.group(1)}, DOI [{doi}](https://doi.org/{doi})", r)
rep.write_text(r, encoding="utf-8", newline=""); print("report.md artifact list updated")
