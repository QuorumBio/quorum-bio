"""ONE-TIME test evaluation (pre-registered, COMPANY_STATE.md "Entity linking plan"): string match, SapBERT off the shelf,
and our selected checkpoint, all on the SAME index variant (the one our checkpoint scored best with on dev).
Paired bootstrap over documents (PMIDs) within each eval set, 2000 resamples, for ours - SapBERT and ours - string match;
the mean-over-sets difference is bootstrapped jointly. Checks the pre-registered bar and writes el/results/test_final.json
(+ per-mention predictions). Refuses to run twice unless --force (then the rerun is logged in the output).
Usage: python el/scripts/final_eval.py --model el/models/run1/best"""
import argparse, json, random, time
from collections import defaultdict
import numpy as np, torch
from transformers import AutoTokenizer, AutoModel
from el_common import load_mesh, build_index, load_mentions, score, StringMatch, EVAL_SETS, root
from baselines import embed, dense_rank

def dense_preds(tok, model, mesh, ments, augment):
    preds = [None] * len(ments)
    for et in ("Chemical", "Disease"):
        names, ids = build_index(mesh, et, augment=augment); ne = embed(tok, model, names, bs=512)
        qi = [i for i, m in enumerate(ments) if m["type"] == et]; qe = embed(tok, model, [ments[i]["query"] for i in qi], bs=512)
        for i, r in zip(qi, dense_rank(ne, ids, qe)): preds[i] = r
        del ne; torch.cuda.empty_cache()
    return preds

def bootstrap(ments, correct, B=2000, seed=13):
    """correct: {system: np.array of 0/1 per mention}. Returns CIs for ours-sapbert and ours-string per set and for the mean."""
    rng = np.random.default_rng(seed); sets = {}
    for corpus, et in EVAL_SETS:
        idx = [i for i, m in enumerate(ments) if m["corpus"] == corpus and m["type"] == et]
        by_doc = defaultdict(list)
        for i in idx: by_doc[ments[i]["pmid"]].append(i)
        sets[f"{corpus}/{et}"] = [np.array(v) for v in by_doc.values()]
    out = {}; diffs = {k: defaultdict(list) for k in ("ours-sapbert", "ours-string")}
    for b in range(B):
        means = {s: [] for s in ("ours", "sapbert", "string")}
        for name, docs in sets.items():
            pick = rng.integers(0, len(docs), len(docs)); idx = np.concatenate([docs[j] for j in pick])
            acc = {s: correct[s][idx].mean() for s in means}
            for s in means: means[s].append(acc[s])
            diffs["ours-sapbert"][name].append(acc["ours"] - acc["sapbert"]); diffs["ours-string"][name].append(acc["ours"] - acc["string"])
        diffs["ours-sapbert"]["mean"].append(np.mean(means["ours"]) - np.mean(means["sapbert"]))
        diffs["ours-string"]["mean"].append(np.mean(means["ours"]) - np.mean(means["string"]))
    for k, d in diffs.items():
        out[k] = {n: [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)] for n, v in d.items()}
    return out

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--force", action="store_true")
    ap.add_argument("--tag", default="", help="suffix for output files, e.g. _s1 for the pre-registered seed runs")
    a = ap.parse_args(); res_p = root / f"el/results/test_final{a.tag}.json"
    if res_p.exists() and not a.force: raise SystemExit(f"{res_p} exists: the test set was already used. Use --force only with a logged reason.")
    sel = json.loads((root / a.model / "selected.json").read_text())
    augment = sel["dev_aug"]["mean_acc1"] >= sel["dev_plain"]["mean_acc1"]
    print(f"selected step {sel['step']}; index variant chosen on dev: {'augmented' if augment else 'plain'} "
          f"(dev plain {sel['dev_plain']['mean_acc1']}, aug {sel['dev_aug']['mean_acc1']})", flush=True)
    mesh = load_mesh(); ments = load_mentions("test", abbr=True); preds = {}
    preds["string"] = [None] * len(ments)
    for et in ("Chemical", "Disease"):
        sm = StringMatch(mesh, et, augment=augment)
        for i, m in enumerate(ments):
            if m["type"] == et: preds["string"][i] = sm.rank(m["query"])[:5]
    for name, path in [("sapbert", "cambridgeltl/SapBERT-from-PubMedBERT-fulltext"), ("ours", str(root / a.model))]:
        t0 = time.time(); tok = AutoTokenizer.from_pretrained(path); model = AutoModel.from_pretrained(path).cuda().eval()
        preds[name] = dense_preds(tok, model, mesh, ments, augment); del model; torch.cuda.empty_cache()
        print(f"{name} done in {time.time() - t0:.0f}s", flush=True)
    scores = {s: score(ments, p) for s, p in preds.items()}
    correct = {s: np.array([bool(p[i][:1]) and p[i][0] in ments[i]["ids"] for i in range(len(ments))], dtype=float) for s, p in preds.items()}
    ci = bootstrap(ments, correct)
    sets = [f"{c}/{t}" for c, t in EVAL_SETS]
    bar = {"mean_vs_sapbert": scores["ours"]["mean_acc1"] >= scores["sapbert"]["mean_acc1"] - 0.015,
           "each_vs_string": all(scores["ours"][s]["acc1"] >= scores["string"][s]["acc1"] + 0.05 for s in sets)}
    bar["passes"] = all(bar.values())
    out = {"model": a.model, "selected": {"step": sel["step"], "dev_plain": sel["dev_plain"]["mean_acc1"], "dev_aug": sel["dev_aug"]["mean_acc1"]},
           "index": "MeSH 2027 + training-split mention strings" if augment else "MeSH 2027", "scores": scores, "paired_bootstrap_95ci": ci,
           "bar": bar, "rerun_forced": a.force, "date": time.strftime("%Y-%m-%d %H:%M")}
    res_p.write_text(json.dumps(out, indent=1))
    with open(root / f"el/results/test_predictions{a.tag}.jsonl", "w", encoding="utf-8") as f:
        for i, m in enumerate(ments):
            f.write(json.dumps({k: m[k] for k in ("corpus", "pmid", "start", "end", "text", "query", "type", "ids")} | {s: preds[s][i] for s in preds}, ensure_ascii=False) + "\n")
    print(json.dumps({s: scores[s]["mean_acc1"] for s in scores}), json.dumps(bar)); print("->", res_p)

if __name__ == "__main__": main()
