"""Shared pieces for entity linking (phase 1: Chemical/Disease -> MeSH 2027): target index per type, name normalization,
mention loading, scoring. Every method (string match, SapBERT reference, our model) uses the same index and scoring."""
import json, re, unicodedata
from collections import defaultdict
from pathlib import Path
root = Path(__file__).resolve().parents[2]; data = root / "el/data"
EVAL_SETS = [("bc5cdr", "Chemical"), ("bc5cdr", "Disease"), ("ncbi_disease", "Disease"), ("biored", "Chemical"), ("biored", "Disease")]

def load_mesh():
    return {r["id"]: r for r in map(json.loads, open(data / "mesh.jsonl", encoding="utf-8"))}

def in_scope(r, etype):
    """Chemical: descriptors in tree D + SCR class 1 (chemical). Disease: descriptors in trees C or F + SCR class 3 (rare disease).
    Chosen from where train/dev gold IDs fall (2026-12-12): covers ~99.7% / ~99.9% of them; gold outside scope counts as wrong."""
    if r["kind"] == "scr": return r["scr_class"] == ("1" if etype == "Chemical" else "3")
    heads = {t[0] for t in r["tree"]}
    return "D" in heads if etype == "Chemical" else bool(heads & {"C", "F"})

def build_index(mesh, etype, augment=False):
    """Returns (names, rec_ids): parallel lists, one entry per (unique name, record). augment=True also adds the strings of
    training-split mentions (ok status, leak rule applied) as extra names of their gold record (BioSyn-style dictionary)."""
    names, ids, seen = [], [], set()
    def add(n, i):
        if (n, i) not in seen: seen.add((n, i)); names.append(n); ids.append(i)
    for r in mesh.values():
        if in_scope(r, etype):
            for n in r["names"]: add(n, r["id"])
    if augment:
        for m in load_mentions("train", abbr=False):
            if m["type"] == etype:
                for i in m["ids"]:
                    if in_scope(mesh[i], etype): add(m["text"], i)
    return names, ids

def norm(s):
    s = unicodedata.normalize("NFKC", s).lower()
    s = re.sub(r"[‐-―−]", "-", s)
    return " ".join(re.sub(r"[^0-9a-z]+", " ", s).split())

def load_mentions(split, abbr=True):
    """ok-status mentions of one split; query = long form if the mention is an abbreviation defined in the document."""
    out = []
    for m in map(json.loads, open(data / "mentions.jsonl", encoding="utf-8")):
        if m["split"] == split and m["status"] == "ok":
            m["query"] = m["abbr_long"] if (abbr and m["abbr_long"]) else m["text"]; out.append(m)
    return out

def score(mentions, preds):
    """preds: list of ranked record-id lists (parallel to mentions). Returns {set: {n, acc1, acc5}} plus mean over EVAL_SETS."""
    res = {}
    for corpus, etype in EVAL_SETS:
        idx = [i for i, m in enumerate(mentions) if m["corpus"] == corpus and m["type"] == etype]
        if not idx: continue
        a1 = sum(bool(preds[i][:1]) and preds[i][0] in mentions[i]["ids"] for i in idx) / len(idx)
        a5 = sum(any(p in mentions[i]["ids"] for p in preds[i][:5]) for i in idx) / len(idx)
        res[f"{corpus}/{etype}"] = {"n": len(idx), "acc1": round(a1, 4), "acc5": round(a5, 4)}
    res["mean_acc1"] = round(sum(v["acc1"] for v in res.values()) / len(res), 4)
    return res

class StringMatch:
    """Exact match after normalization; also tries a naive singular (drop final 's'). Ties: descriptor first, then the
    record whose preferred name matches, then lowest UI (deterministic)."""
    def __init__(self, mesh, etype, augment=False):
        self.mesh = mesh; self.d = defaultdict(set)
        for n, i in zip(*build_index(mesh, etype, augment)): self.d[norm(n)].add(i)
    def rank(self, q):
        k = norm(q); hits = self.d.get(k) or (self.d.get(k[:-1]) if k.endswith("s") else None) or set()
        return sorted(hits, key=lambda i: (self.mesh[i]["kind"] != "desc", norm(self.mesh[i]["name"]) != k, i))
