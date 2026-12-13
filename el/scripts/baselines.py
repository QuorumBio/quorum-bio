"""Baselines on the shared MeSH 2027 index: (a) normalized exact string match, (b) SapBERT off the shelf
(cambridgeltl/SapBERT-from-PubMedBERT-fulltext, reference only, never shipped; [CLS] embedding, cosine, max over a record's names).
Usage: python el/scripts/baselines.py --split dev [--no_abbr]   -> el/results/baselines_<split>[_noabbr].json"""
import argparse, json, time
import torch
from transformers import AutoTokenizer, AutoModel
from el_common import load_mesh, build_index, load_mentions, score, StringMatch, root

@torch.no_grad()
def embed(tok, model, texts, bs=1024, maxlen=25):
    out = []
    for i in range(0, len(texts), bs):
        b = tok(texts[i:i + bs], padding=True, truncation=True, max_length=maxlen, return_tensors="pt").to("cuda")
        with torch.autocast("cuda", dtype=torch.float16):
            e = model(**b).last_hidden_state[:, 0]
        out.append(torch.nn.functional.normalize(e.float(), dim=-1).half())
    return torch.cat(out)

@torch.no_grad()
def dense_rank(name_emb, name_ids, q_emb, k=5, chunk=256):
    """Top-k distinct records per query (max over names). name_ids: list of record ids parallel to name_emb rows."""
    res = []
    for i in range(0, len(q_emb), chunk):
        s = q_emb[i:i + chunk] @ name_emb.T
        top = s.topk(min(200, s.shape[1]), dim=1).indices.cpu().tolist()
        for row in top:
            seen = []
            for j in row:
                if name_ids[j] not in seen: seen.append(name_ids[j])
                if len(seen) == k: break
            res.append(seen)
    return res

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--split", default="dev"); ap.add_argument("--no_abbr", action="store_true"); ap.add_argument("--augment", action="store_true")
    a = ap.parse_args(); mesh = load_mesh(); ments = load_mentions(a.split, abbr=not a.no_abbr)
    out = {"split": a.split, "abbr_expansion": not a.no_abbr, "mesh": "2027", "index_augmented_with_train_mentions": a.augment}
    preds = [None] * len(ments)
    for et in ("Chemical", "Disease"):
        sm = StringMatch(mesh, et, augment=a.augment)
        for i, m in enumerate(ments):
            if m["type"] == et: preds[i] = sm.rank(m["query"])[:5]
    out["string_match"] = score(ments, preds); print("string match", json.dumps(out["string_match"]))
    name = "cambridgeltl/SapBERT-from-PubMedBERT-fulltext"
    tok = AutoTokenizer.from_pretrained(name); model = AutoModel.from_pretrained(name).cuda().eval()
    for et in ("Chemical", "Disease"):
        t0 = time.time(); names, ids = build_index(mesh, et, augment=a.augment); ne = embed(tok, model, names)
        qi = [i for i, m in enumerate(ments) if m["type"] == et]
        qe = embed(tok, model, [ments[i]["query"] for i in qi])
        for i, r in zip(qi, dense_rank(ne, ids, qe)): preds[i] = r
        print(f"{et}: {len(names)} names embedded+searched in {time.time() - t0:.0f}s")
        del ne; torch.cuda.empty_cache()
    out["sapbert"] = score(ments, preds); print("sapbert", json.dumps(out["sapbert"]))
    (root / "el/results").mkdir(exist_ok=True)
    p = root / f"el/results/baselines_{a.split}{'_noabbr' if a.no_abbr else ''}{'_aug' if a.augment else ''}.json"; p.write_text(json.dumps(out, indent=1)); print("->", p)

if __name__ == "__main__": main()
