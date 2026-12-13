"""Entity linking data prep (phase 1: Chemical, Disease -> MeSH).
Inputs (el/data/raw, gitignored; sha256 recorded in el/data/provenance.json):
  desc2027.xml, supp2027.xml  MeSH 2027 from nlmpubs.nlm.nih.gov/projects/mesh/MESH_FILES/xmlmesh/ (NLM terms: credit NLM,
                              state the MeSH version, no endorsement implied)
  CDR_Data.zip                BC5CDR (same file and sha256 as ner/data/provenance.json)
  NCBI{train,develop,test}set_corpus.zip  NCBI-disease
  ../../ner/data/raw3/biored/BIORED.zip   BioRED
Outputs (el/data):
  mesh.jsonl      one line per MeSH record: id, name, names (all entry terms), kind (desc|scr), tree (desc), scr_class (scr)
  mentions.jsonl  one line per gold mention: corpus, split, pmid, start, end, text, type, ids, status, abbr_long
                  status: ok | composite | no_id | not_in_mesh | omim_only ; ok mentions are the eval/training set.
                  abbr_long: long form if `text` is an abbreviation defined in the same document (Schwartz-Hearst), else null.
  provenance.json counts and hashes. retired_ui_map.json: old UI -> [current UI, how] (gold IDs from older MeSH years
                  are remapped to MeSH 2027 through desc/supp 2016 and 2022, also in raw/).
Cross-corpus leakage: a PMID that is in any test set is removed from every train/dev split; a PMID in any dev set is removed
from every train split (same rule as NER v3). Test sets are never changed."""
import hashlib, io, json, re, sys, zipfile
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path
root = Path(__file__).resolve().parents[2]; raw = root / "el/data/raw"; out = root / "el/data"

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()

def terms(rec):
    return [t.text for t in rec.iterfind("ConceptList/Concept/TermList/Term/String")]

def concept_uis(rec):
    return [c.text for c in rec.iterfind("ConceptList/Concept/ConceptUI")]

def old_records(year):
    """(ui, preferred name, preferred concept UI) for every record of an older MeSH year."""
    for fn, tag, uit, nmt in [(f"desc{year}.xml", "DescriptorRecord", "DescriptorUI", "DescriptorName/String"),
                              (f"supp{year}.xml", "SupplementalRecord", "SupplementalRecordUI", "SupplementalRecordName/String")]:
        for ev, el in ET.iterparse(raw / fn):
            if el.tag == tag:
                pc = el.find("ConceptList/Concept[@PreferredConceptYN='Y']/ConceptUI")
                yield el.findtext(uit), el.findtext(nmt), (pc.text if pc is not None else None)
                el.clear()

def old_id_map(mesh, years=("2016", "2022")):
    """Map UIs that no longer exist in MeSH 2027 to their current record: first through the preferred concept UI
    (concepts keep their M-number when an SCR is promoted to a descriptor or records merge), else through an exact
    case-insensitive name match that is unique in 2027. Returns {old_ui: (new_ui, how)}."""
    by_concept = {}; by_name = defaultdict(set)
    for r in mesh.values():
        for c in r["concepts"]: by_concept.setdefault(c, r["id"])
        for n in r["names"]: by_name[n.lower()].add(r["id"])
    m = {}
    for y in years:
        for ui, name, pc in old_records(y):
            if ui in mesh or ui in m: continue
            if pc and pc in by_concept: m[ui] = (by_concept[pc], f"concept@{y}")
            elif name and len(by_name.get(name.lower(), ())) == 1: m[ui] = (next(iter(by_name[name.lower()])), f"name@{y}")
    return m

def parse_mesh():
    recs = {}
    for ev, el in ET.iterparse(raw / "desc2027.xml"):
        if el.tag == "DescriptorRecord":
            ui = el.findtext("DescriptorUI"); name = el.findtext("DescriptorName/String")
            recs[ui] = {"id": ui, "name": name, "names": sorted(set([name] + terms(el))), "kind": "desc",
                        "tree": [t.text for t in el.iterfind("TreeNumberList/TreeNumber")], "concepts": concept_uis(el)}
            el.clear()
    for ev, el in ET.iterparse(raw / "supp2027.xml"):
        if el.tag == "SupplementalRecord":
            ui = el.findtext("SupplementalRecordUI"); name = el.findtext("SupplementalRecordName/String")
            recs[ui] = {"id": ui, "name": name, "names": sorted(set([name] + terms(el))), "kind": "scr",
                        "scr_class": el.get("SCRClass"),
                        "mapped_to": [d.text.lstrip("*") for d in el.iterfind("HeadingMappedToList/HeadingMappedTo/DescriptorReferredTo/DescriptorUI")],
                        "concepts": concept_uis(el)}
            el.clear()
    return recs

def pubtator_docs(text):
    """Yield (pmid, doc_text, [(start, end, mention, type, idfield, extra...)]) from PubTator format."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    for block in re.split(r"\n\s*\n", text.strip()):
        lines = block.strip().split("\n"); title = abstract = ""; anns = []; pmid = None
        for l in lines:
            if "|t|" in l[:20]: pmid, title = l.split("|t|", 1)
            elif "|a|" in l[:20]: pmid, abstract = l.split("|a|", 1)
            else:
                p = l.split("\t")
                if len(p) >= 5 and p[1].isdigit(): anns.append(p)
        if pmid: yield pmid.strip(), title + " " + abstract, anns

# Schwartz & Hearst (2003) abbreviation definitions: "long form (SF)"
def abbreviations(doc):
    found = {}
    for m in re.finditer(r"\(([^()]{1,10})\)", doc):
        sf = m.group(1).strip()
        if not (2 <= len(sf) <= 10) or not re.search(r"[A-Za-z]", sf) or not sf[0].isalnum() or len(sf.split()) > 2: continue
        words = doc[:m.start()].rstrip().split()[-min(len(sf) + 5, len(sf) * 2):]
        if not words: continue
        lf = " ".join(words); s = len(sf) - 1; l = len(lf) - 1
        while s >= 0:
            c = sf[s].lower()
            if not c.isalnum(): s -= 1; continue
            while (l >= 0 and lf[l].lower() != c) or (s == 0 and l > 0 and lf[l - 1].isalnum()): l -= 1
            if l < 0: break
            s -= 1; l -= 1
        if s >= 0: continue
        lf = lf[lf.rfind(" ", 0, l + 1) + 1:].strip()
        if lf and len(lf) > len(sf) and sf.lower() not in lf.lower().split(): found.setdefault(sf, lf)
    return found

TYPE = {"Chemical": "Chemical", "Disease": "Disease", "SpecificDisease": "Disease", "DiseaseClass": "Disease",
        "Modifier": "Disease", "CompositeMention": "Disease", "ChemicalEntity": "Chemical", "DiseaseOrPhenotypicFeature": "Disease"}

def corpora():
    z = zipfile.ZipFile(raw / "CDR_Data.zip"); base = "CDR_Data/CDR.Corpus.v010516/CDR_{}Set.PubTator.txt"
    for split, name in [("train", "Training"), ("dev", "Development"), ("test", "Test")]:
        yield "bc5cdr", split, z.read(base.format(name)).decode("utf-8")
    for split, name in [("train", "NCBItrainset"), ("dev", "NCBIdevelopset"), ("test", "NCBItestset")]:
        zz = zipfile.ZipFile(raw / f"{name}_corpus.zip"); f = [n for n in zz.namelist() if n.endswith(".txt")][0]
        yield "ncbi_disease", split, zz.read(f).decode("utf-8")
    z = zipfile.ZipFile(root / "ner/data/raw3/biored/BIORED.zip")
    for split, name in [("train", "Train"), ("dev", "Dev"), ("test", "Test")]:
        yield "biored", split, z.read(f"BioRED/{name}.PubTator").decode("utf-8")

def main():
    out.mkdir(parents=True, exist_ok=True)
    print("parsing MeSH ..."); mesh = parse_mesh()
    with open(out / "mesh.jsonl", "w", encoding="utf-8") as f:
        for r in mesh.values(): f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"MeSH records {len(mesh)} (desc {sum(r['kind']=='desc' for r in mesh.values())}), names {sum(len(r['names']) for r in mesh.values())}")
    print("mapping retired UIs via MeSH 2016/2022 ..."); idmap = old_id_map(mesh); n_remap = Counter()
    print(f"retired UIs mapped: {len(idmap)}")
    docs = []
    for corpus, split, text in corpora():
        for pmid, doc, anns in pubtator_docs(text): docs.append((corpus, split, pmid, doc, anns))
    test_p = {d[2] for d in docs if d[1] == "test"}; dev_p = {d[2] for d in docs if d[1] == "dev"}
    rows = []; dropped = Counter()
    for corpus, split, pmid, doc, anns in docs:
        if (split != "test" and pmid in test_p) or (split == "train" and pmid in dev_p): dropped[(corpus, split)] += 1; continue
        ab = abbreviations(doc)
        for p in anns:
            t = TYPE.get(p[4])
            if t is None: continue
            s, e, mtext = int(p[1]), int(p[2]), p[3]; idf = p[5].strip() if len(p) > 5 else ""
            if doc[s:e] != mtext: dropped["offset_mismatch"] += 1
            if p[4] == "CompositeMention" or "|" in idf or "+" in idf or (corpus == "bc5cdr" and len(p) > 6): status, ids = "composite", []
            elif idf in ("", "-", "-1"): status, ids = "no_id", []
            else:
                ids = sorted({i.strip().replace("MESH:", "") for i in re.split(r"[,;]", idf) if i.strip()})
                mids = [i for i in ids if re.fullmatch(r"[CD]\d{6,9}", i)]
                remapped = [i for i in mids if i not in mesh and i in idmap]
                if remapped: n_remap[idmap[remapped[0]][1].split("@")[0]] += 1
                mids = sorted({idmap[i][0] if (i not in mesh and i in idmap) else i for i in mids})
                if not mids: status = "omim_only" if any("OMIM" in i for i in ids) else "not_in_mesh"
                elif not any(i in mesh for i in mids): status = "not_in_mesh"
                else: status = "ok"; ids = [i for i in mids if i in mesh]
            rows.append({"corpus": corpus, "split": split, "pmid": pmid, "start": s, "end": e, "text": mtext, "type": t,
                         "ids": ids, "status": status, "abbr_long": ab.get(mtext)})
    print("mentions with a remapped gold ID:", dict(n_remap))
    with open(out / "mentions.jsonl", "w", encoding="utf-8") as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    stats = defaultdict(Counter)
    for r in rows: stats[f"{r['corpus']}/{r['split']}/{r['type']}"][r["status"]] += 1
    for k in sorted(stats): print(k, dict(stats[k]))
    print("dropped docs (leak rule) and offset mismatches:", dict((str(k), v) for k, v in dropped.items()))
    prov = {"mesh_version": "MeSH 2027 (desc2027.xml, supp2027.xml; DTD 20270101)", "downloaded": "2026-12-12",
            "files": {p.name: sha(p) for p in sorted(raw.iterdir()) if p.is_file()},
            "biored_zip_sha256": sha(root / "ner/data/raw3/biored/BIORED.zip"),
            "mesh_records": len(mesh), "mention_status": {k: dict(v) for k, v in stats.items()},
            "dropped": {str(k): v for k, v in dropped.items()},
            "retired_ui_map": {"size": len(idmap), "mentions_remapped": dict(n_remap), "via": "MeSH 2016 and 2022 (concept UI, else unique exact name)"}}
    (out / "retired_ui_map.json").write_text(json.dumps(idmap, indent=0), encoding="utf-8")
    (out / "provenance.json").write_text(json.dumps(prov, indent=1), encoding="utf-8")

if __name__ == "__main__": main()
