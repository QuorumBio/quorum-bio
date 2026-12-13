"""Train our MeSH linker: bi-encoder from BiomedBERT-base (MIT), [CLS] + cosine, supervised-contrastive loss over
(anchor, positive) pairs that share a MeSH record. Pairs: synonym pairs from in-scope MeSH records (Chemical + Disease
scopes) and training-split mentions paired with a name of their gold record (upsampled). Checkpoint chosen on mean dev
acc@1 over the 5 eval sets (plain and augmented index both logged; pre-registered in COMPANY_STATE.md).
Usage: python el/scripts/train_el.py --out el/models/run1 [--epochs 3 --bs 512 --lr 2e-5 --tau 0.05 --ment_up 8 --seed 13]"""
import argparse, json, math, random, time
import torch, torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup
from el_common import load_mesh, build_index, load_mentions, score, in_scope, root
from baselines import embed, dense_rank
BASE = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"

def make_pairs(mesh, ment_up, rng, max_names=16):
    pairs = []
    for r in mesh.values():
        if not (in_scope(r, "Chemical") or in_scope(r, "Disease")): continue
        ns = r["names"] if len(r["names"]) <= max_names else rng.sample(r["names"], max_names)
        if len(ns) < 2: continue
        for n in ns: pairs.append((n, rng.choice([x for x in ns if x != n]), r["id"]))
    n_mesh = len(pairs); mp = []
    for m in load_mentions("train", abbr=True):
        gid = m["ids"][0]; r = mesh[gid]
        for q in {m["text"], m["query"]}: mp.append((q, gid))
    for _ in range(ment_up):
        for q, gid in mp: pairs.append((q, rng.choice(mesh[gid]["names"]), gid))
    return pairs, n_mesh, len(mp)

def supcon(a, b, labels, tau):
    """a, b: (B, d) normalized; labels: list of B record ids. Each of the 2B vectors' positives = all others with same label."""
    z = torch.cat([a, b]); lab = labels + labels
    ids = {l: i for i, l in enumerate(dict.fromkeys(lab))}; t = torch.tensor([ids[l] for l in lab], device=z.device)
    sim = (z @ z.T).float() / tau; eye = torch.eye(len(z), device=z.device, dtype=torch.bool)
    sim = sim.masked_fill(eye, -1e4); pos = (t[:, None] == t[None, :]) & ~eye
    logp = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    return -(logp * pos).sum(1).div(pos.sum(1)).mean()

def evaluate(tok, model, mesh, ments):
    """One embedding pass over the augmented index; the plain MeSH index is its prefix (build_index adds MeSH names
    first), so both variants are scored from the same embeddings. Returns (plain, augmented) scores."""
    model.eval(); torch.cuda.empty_cache(); t0 = time.time()
    pp, pa = [None] * len(ments), [None] * len(ments)
    for et in ("Chemical", "Disease"):
        names, ids = build_index(mesh, et, augment=True); n_plain = len(build_index(mesh, et, augment=False)[0])
        ne = embed(tok, model, names, bs=512)
        qi = [i for i, m in enumerate(ments) if m["type"] == et]; qe = embed(tok, model, [ments[i]["query"] for i in qi], bs=512)
        for i, r in zip(qi, dense_rank(ne[:n_plain], ids[:n_plain], qe)): pp[i] = r
        for i, r in zip(qi, dense_rank(ne, ids, qe)): pa[i] = r
        del ne, qe; torch.cuda.empty_cache()
    print(f"eval {time.time() - t0:.0f}s", flush=True); model.train()
    return score(ments, pp), score(ments, pa)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--epochs", type=int, default=3); ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--lr", type=float, default=2e-5); ap.add_argument("--tau", type=float, default=0.05); ap.add_argument("--ment_up", type=int, default=8)
    ap.add_argument("--seed", type=int, default=13); ap.add_argument("--evals_per_epoch", type=int, default=2); ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--no_grad_ckpt", action="store_true")  # checkpointing on by default: bs 512 without it needs 12.3 GB (spills on a 12 GB card)
    a = ap.parse_args(); out = root / a.out; out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(a.seed); torch.manual_seed(a.seed)
    mesh = load_mesh(); pairs, n_mesh, n_ment = make_pairs(mesh, a.ment_up, rng)
    print(f"pairs {len(pairs)} (MeSH synonym {n_mesh}, mention queries {n_ment} x{a.ment_up})", flush=True)
    dev = load_mentions("dev", abbr=True)
    tok = AutoTokenizer.from_pretrained(BASE); model = AutoModel.from_pretrained(BASE).cuda().train()
    if not a.no_grad_ckpt: model.gradient_checkpointing_enable()
    steps_ep = len(pairs) // a.bs; total = a.max_steps or steps_ep * a.epochs
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    sch = get_linear_schedule_with_warmup(opt, int(0.05 * total), total); scaler = torch.amp.GradScaler()
    eval_every = max(1, steps_ep // a.evals_per_epoch); best = -1; log = []; step = 0; t0 = time.time()
    def enc(texts):
        b = tok(texts, padding=True, truncation=True, max_length=25, return_tensors="pt").to("cuda")
        return F.normalize(model(**b).last_hidden_state[:, 0].float(), dim=-1)
    for ep in range(a.epochs):
        rng.shuffle(pairs)
        for k in range(steps_ep):
            batch = pairs[k * a.bs:(k + 1) * a.bs]
            with torch.autocast("cuda", dtype=torch.float16):
                za = enc([x[0] for x in batch]); zb = enc([x[1] for x in batch])
            loss = supcon(za, zb, [x[2] for x in batch], a.tau)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update(); sch.step(); step += 1
            if step % 100 == 0: print(f"ep {ep} step {step}/{total} loss {loss.item():.4f} {time.time() - t0:.0f}s", flush=True)
            if step % eval_every == 0 or step == total:
                r, ra = evaluate(tok, model, mesh, dev)
                rec = {"step": step, "epoch": ep, "dev_plain": r, "dev_aug": ra, "time_s": round(time.time() - t0)}; log.append(rec)
                print(json.dumps({"step": step, "plain": r["mean_acc1"], "aug": ra["mean_acc1"]}), flush=True)
                cur = max(r["mean_acc1"], ra["mean_acc1"])
                if cur > best:
                    best = cur; model.save_pretrained(out / "best"); tok.save_pretrained(out / "best")
                    (out / "best" / "selected.json").write_text(json.dumps(rec, indent=1))
                (out / "log.json").write_text(json.dumps({"args": vars(a), "base": BASE, "n_pairs": len(pairs), "evals": log}, indent=1))
            if step == total: break
        if step == total: break
    print("best mean dev acc@1", best, flush=True)

if __name__ == "__main__": main()
