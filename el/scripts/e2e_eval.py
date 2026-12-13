"""End-to-end check: our six-type NER (ner/release3 = quorumbio/biomedical-ner-gene-chemical-disease-species) finds
Chemical/Disease spans in raw abstracts, then a linker maps each span to MeSH 2027 (same index variant as final_eval).
Metrics per corpus and type: document-level concept F1 (set of (pmid, type, MeSH ID), as in the BioCreative V CDR DNER
task) and mention-level strict F1 (exact span + type + ID). Gold = ok-status mentions (composite/no-ID/OMIM-only excluded,
and predicted spans exactly matching an excluded gold span are ignored). Linkers compared: ours vs SapBERT (reference).
Usage: python el/scripts/e2e_eval.py --model el/models/run1/best --split dev|test   (test refuses to run twice)"""
import argparse, json, re, sys, time
from collections import defaultdict
import torch
from transformers import AutoTokenizer, AutoModel, pipeline
from el_common import load_mesh, build_index, EVAL_SETS, root
from baselines import embed, dense_rank
sys.path.insert(0, str(root / "el/scripts")); import prepare_el as P

def docs_for(split):
    keep = {}
    for corpus, sp, text in P.corpora():
        if sp != split: continue
        for pmid, doc, anns in P.pubtator_docs(text): keep[(corpus, pmid)] = doc
    return keep

def sentences(doc):
    for m in re.finditer(r"[^.!?]+(?:[.!?]+(?=\s|$)|$)", doc):
        if m.group().strip(): yield m.start(), m.group()

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--split", default="dev"); ap.add_argument("--force", action="store_true")
    a = ap.parse_args(); out_p = root / f"el/results/e2e_{a.split}.json"
    if a.split == "test" and out_p.exists() and not a.force: raise SystemExit("test e2e already run")
    sel = json.loads((root / a.model / "selected.json").read_text()); augment = sel["dev_aug"]["mean_acc1"] >= sel["dev_plain"]["mean_acc1"]
    mesh = load_mesh(); docs = docs_for(a.split)
    gold = defaultdict(set); excluded = set()
    for m in map(json.loads, open(root / "el/data/mentions.jsonl", encoding="utf-8")):
        if m["split"] != a.split: continue
        if m["status"] == "ok": gold[(m["corpus"], m["type"])].update((m["pmid"], m["start"], m["end"], i) for i in m["ids"])
        else: excluded.add((m["corpus"], m["pmid"], m["start"], m["end"]))
    ner = pipeline("token-classification", model=str(root / "ner/release3"), aggregation_strategy="simple", device=0)
    spans = []; t0 = time.time()
    for (corpus, pmid), doc in docs.items():
        ab = P.abbreviations(doc); types = {"Chemical", "Disease"} & {t for c, t in EVAL_SETS if c == corpus}
        for off, sent in sentences(doc):
            for e in ner(sent):
                if e["entity_group"] in types:
                    s, t = off + e["start"], off + e["end"]; txt = doc[s:t]
                    if (corpus, pmid, s, t) in excluded: continue
                    spans.append({"corpus": corpus, "pmid": pmid, "start": s, "end": t, "text": txt, "type": e["entity_group"], "query": ab.get(txt, txt)})
    print(f"NER: {len(spans)} Chemical/Disease spans in {len(docs)} docs, {time.time() - t0:.0f}s", flush=True)
    del ner; torch.cuda.empty_cache(); res = {"split": a.split, "index_augmented": augment, "n_docs": len(docs), "n_spans": len(spans)}
    for name, path in [("ours", str(root / a.model)), ("sapbert", "cambridgeltl/SapBERT-from-PubMedBERT-fulltext")]:
        tok = AutoTokenizer.from_pretrained(path); model = AutoModel.from_pretrained(path).cuda().eval(); pred = defaultdict(set)
        for et in ("Chemical", "Disease"):
            names, ids = build_index(mesh, et, augment=augment); ne = embed(tok, model, names, bs=512)
            qi = [i for i, s in enumerate(spans) if s["type"] == et]; qe = embed(tok, model, [spans[i]["query"] for i in qi], bs=512)
            for i, r in zip(qi, dense_rank(ne, ids, qe, k=1)):
                s = spans[i]; pred[(s["corpus"], et)].add((s["pmid"], s["start"], s["end"], r[0]))
            del ne; torch.cuda.empty_cache()
        del model; torch.cuda.empty_cache(); r = {}
        for key in [(c, t) for c, t in EVAL_SETS]:
            g, p = gold[key], pred[key]
            for level, f in [("mention", lambda x: x), ("doc_concept", lambda x: {(y[0], y[3]) for y in x})]:
                gg, pp = f(g), f(p); tp = len(gg & pp); pr = tp / len(pp) if pp else 0; rc = tp / len(gg) if gg else 0
                r.setdefault(f"{key[0]}/{key[1]}", {})[level] = {"P": round(pr, 4), "R": round(rc, 4), "F1": round(2 * pr * rc / (pr + rc), 4) if tp else 0.0}
        res[name] = r; print(name, json.dumps({k: (v["mention"]["F1"], v["doc_concept"]["F1"]) for k, v in r.items()}), flush=True)
    out_p.write_text(json.dumps(res, indent=1)); print("->", out_p)

if __name__ == "__main__": main()
