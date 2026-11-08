"""Web demo of the complete reconstruction pipeline (FastAPI).

    python -m uvicorn --app-dir src protorec.web:app --port 8765     # then open http://localhost:8765

GET  /                  the form (reflexes of one cognate set) and the result view
GET  /api/families      available language families, their languages, examples and loaded systems
POST /api/reconstruct   {"family": "romance", "reflexes": {"IT": "testa", "FR": "tête"}, "llm": null}

For a cognate set the service returns the reconstruction of every system (alignment majority, CRF
ensemble, Transformer, decoding ensemble of the three augmented GRU seeds and the Transformer with
test-time augmentation), the re-ranking
table that explains the final answer (sequence-to-sequence score, per-language CRF-consistency score,
lexicon membership) and the source characters the GRU attended to for every output character.
"""
from __future__ import annotations

import json
import pickle
import random
from collections import defaultdict
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

import time

from .align import center_star_msa, msa_majority
from .app import explain_attention, load_neural
from .data import ROOT, CognateSet, DATASETS, tokenize_ipa, tokenize_orth
from .metrics import ned
from .nn import EnsembleModel, beam_search, collate, encode_set
from .soundlaws import RuleBook

RES = ROOT / "results"

FAMILIES = {
    "romance": {
        "label": "Latin from Romance reflexes (ProtoRom)", "dataset": "protorom_raw", "classic": "protorom_raw",
        # the final pipeline: decoding ensemble of the three augmented GRU seeds and the augmented Transformer
        "gru": ["protorom_raw/gru_all_s0", "protorom_raw/gru_all_s1", "protorom_raw/gru_all_s2",
                "protorom_raw/transformer_all_s0"],
        "transformer": "protorom_raw/transformer_all_s0", "lexicon": "data/latin_lexicon.json",
        "tuning": "protorom_raw/gru_tr_ens4/rerank_lex_tta.json",
        # round 4: reflex prediction (proto -> daughter) for the round trip and the forward form, and the
        # sound-correspondence rule book mined by scripts/soundlaws.py
        "p2d": "protorom_raw/p2d_gru_s0", "rulebook": "protorom_raw/soundlaws.json",
        "examples": [{"IT": "testa", "FR": "tête", "RO": "țeastă", "ES": "testa", "PT": "testa"},
                     {"IT": "lupo", "ES": "lobo", "PT": "lobo"},
                     {"IT": "gengiva", "FR": "gencive", "RO": "gingie", "ES": "encía", "PT": "gengiva"},
                     {"FR": "nuit", "RO": "noapte", "ES": "noche", "PT": "noite"}],
    },
    "sinitic": {
        "label": "Middle Chinese from Sinitic varieties (WikiHan)", "dataset": "wikihan", "classic": "wikihan",
        "gru": ["wikihan/gru_s0"], "transformer": "wikihan/transformer_s0", "lexicon": None, "tuning": None,
        "p2d": None, "rulebook": "wikihan/soundlaws.json",
        "examples": [{"Cantonese": "hyːn˧˥", "Mandarin": "t͡ɕʰy̯ɛn˨˩", "Hakka": "kʰi̯en˧˩"}],
    },
}

_cache: dict[str, dict] = {}


def load_family(name: str) -> dict:
    """Load (once) every system available for a family."""
    if name in _cache:
        return _cache[name]
    spec = FAMILIES[name]
    info = DATASETS[spec["dataset"]]
    sys_ = {"langs": info["langs"], "phonetic": info["phonetic"], "spec": spec}
    crf_path = RES / spec["classic"] / "classic" / "crf.pkl"
    if crf_path.exists():
        with open(crf_path, "rb") as f:
            sys_["crf"] = pickle.load(f)
    members = []
    for run in spec["gru"]:
        if (RES / run / "model.pt").exists():
            cfg, vocab, langs, model = load_neural(RES / run)
            members.append(model)
            sys_["vocab"], sys_["gru_langs"] = vocab, langs
    if members:
        sys_["gru"] = EnsembleModel(members) if len(members) > 1 else members[0]
        sys_["gru_first"] = members[0]
        sys_["n_members"] = len(members)
    if spec["transformer"] and (RES / spec["transformer"] / "model.pt").exists():
        cfg, vocab, langs, model = load_neural(RES / spec["transformer"])
        sys_["transformer"] = (model, vocab, langs)
    sys_["lexicon"] = None
    if spec["lexicon"] and (ROOT / spec["lexicon"]).exists():
        sys_["lexicon"] = set(json.loads((ROOT / spec["lexicon"]).read_text(encoding="utf-8"))["forms"])
    if spec.get("p2d") and (RES / spec["p2d"] / "model.pt").exists():
        cfg, vocab, langs, model = load_neural(RES / spec["p2d"])
        sys_["p2d"] = (model, vocab, langs)
    if spec.get("rulebook") and (RES / spec["rulebook"]).exists():
        sys_["rulebook"] = RuleBook.load(RES / spec["rulebook"])
    lam, mu = 0.0, 0.0
    if spec["tuning"] and (RES / spec["tuning"]).exists():
        t = json.loads((RES / spec["tuning"]).read_text(encoding="utf-8"))
        lam, mu = float(t.get("best_lambda", 0.0)), float(t.get("best_mu", 0.0))
    sys_["lambda"], sys_["mu"] = lam, mu
    _cache[name] = sys_
    return sys_


def fused_beams(model, vocab, langs, s: CognateSet, n_orders: int = 5, beam: int = 5, seed: int = 0):
    """Beam search under the canonical and n random reflex orders; fused by summed length-normalised
    log-probabilities (test-time augmentation).  Returns [(tokens, score)], best first."""
    rng = random.Random(seed)
    present = [l for l in langs if l in s.daughters]
    orders = [list(langs)] + [rng.sample(present, len(present)) for _ in range(n_orders)]
    beams = []
    for order in orders:
        hyps = beam_search(model, collate([encode_set(s, vocab, order)], vocab.pad), beam=beam)
        beams.append({tuple(vocab.decode(h)): sc / max(1, len(h) + 1) for h, sc in hyps})
    union = set().union(*beams)
    fused = defaultdict(float)
    for b in beams:
        worst = min(b.values()) - 1.0 if b else -50.0
        for c in union:
            fused[c] += b.get(c, worst)
    return sorted(((list(c), sc) for c, sc in fused.items()), key=lambda x: -x[1])[:10]


def reconstruct(family: str, reflexes: dict[str, str], llm: str | None = None, beam: int = 5) -> dict:
    sys_ = load_family(family)
    langs = sys_["langs"]
    tok = tokenize_ipa if sys_["phonetic"] else tokenize_orth
    daughters = {l: tok(f) for l, f in reflexes.items() if l in langs and f.strip()}
    if not daughters:
        return {"error": f"give at least one reflex in {', '.join(langs)}"}
    s = CognateSet(id="query", target=[], daughters=daughters)
    out = {"family": family, "reflexes": reflexes, "tokens": {l: d for l, d in daughters.items()}, "systems": {}}
    rows = center_star_msa(list(daughters.values()))
    out["systems"]["msa_majority"] = {"pred": "".join(msa_majority(rows))}
    out["alignment"] = {l: "".join(t if t != "\x00" else "-" for t in r) for l, r in zip(daughters, rows)}
    crf = sys_.get("crf")
    if crf is not None:
        pred, cands = crf.predict_one(s)
        out["systems"]["crf"] = {"pred": "".join(pred), "candidates": [["".join(c), round(sc, 3)] for c, sc in cands]}
    if "transformer" in sys_:
        model, vocab, mlangs = sys_["transformer"]
        hyps = beam_search(model, collate([encode_set(s, vocab, mlangs)], vocab.pad), beam=beam)
        cands = [["".join(vocab.decode(h)), round(float(sc), 3)] for h, sc in hyps]
        out["systems"]["transformer"] = {"pred": cands[0][0] if cands else "", "candidates": cands}
    final = out["systems"].get("crf", out["systems"]["msa_majority"])["pred"]
    final_tokens = tok(final) if final else []
    if "gru" in sys_:
        vocab, mlangs = sys_["vocab"], sys_["gru_langs"]
        fused = fused_beams(sys_["gru"], vocab, mlangs, s, beam=beam)
        label = f"decoding ensemble ({sys_['n_members']} models, test-time augmentation)" if sys_["n_members"] > 1 else "GRU"
        out["systems"]["gru"] = {"label": label, "pred": "".join(fused[0][0]) if fused else "",
                                 "candidates": [["".join(c), round(sc, 3)] for c, sc in fused]}
        if fused:
            out["attention"] = explain_attention(sys_["gru_first"], vocab, mlangs, s, fused[0][0])
        # re-ranking table: seq2seq + lambda * CRF consistency + mu * lexicon
        lam, mu, lex = sys_["lambda"], sys_["mu"], sys_["lexicon"]
        table = []
        for cand, sc in fused:
            per_lang = {}
            if crf is not None:
                for l, d in daughters.items():
                    if l in crf.models and d:
                        per_lang[l] = round(crf.logprob(l, d, cand), 2)
            in_lex = bool(lex is not None and "".join(cand) in lex)
            total = sc + lam * sum(per_lang.values()) + mu * float(in_lex)
            table.append({"cand": "".join(cand), "tokens": list(cand), "seq2seq": round(sc, 3), "crf": per_lang,
                          "crf_total": round(sum(per_lang.values()), 2), "in_lexicon": in_lex if lex is not None else None,
                          "total": round(total, 3)})
        table.sort(key=lambda r: -r["total"])
        out["reranking"] = {"lambda": lam, "mu": mu, "rows": table}
        final = table[0]["cand"] if table else out["systems"]["gru"]["pred"]
        final_tokens = table[0]["tokens"] if table else (list(fused[0][0]) if fused else [])
        out["systems"]["reranked"] = {"pred": final}
    # round trip: regenerate every given reflex from the final answer with the reflex-prediction model
    if "p2d" in sys_ and final_tokens:
        rt = {}
        for l, d in daughters.items():
            cands = reflexes_for(sys_, l, final_tokens, beam=3)
            if cands:
                rt[l] = {"given": "".join(d), "pred": "".join(cands[0][0]), "match": list(cands[0][0]) == list(d),
                         "in_nbest": any(list(c) == list(d) for c, _ in cands), "ned": round(ned(cands[0][0], d), 2)}
        out["round_trip"] = rt
    # sound laws: every correspondence between a given reflex and the final answer, with its reliability
    rb = sys_.get("rulebook")
    if rb is not None and final_tokens:
        reg = {}
        for l, d in daughters.items():
            if l in rb.counts:
                rows_l = rb.explain(l, d, final_tokens)
                if not sys_["phonetic"]:
                    for r in rows_l:
                        r["outcome"], r["expected"] = r["outcome"].replace(" ", ""), r["expected"].replace(" ", "")
                reg[l] = rows_l
        out["regularity"] = reg
    if llm:
        from .data import read_split
        from .llm import LLMReconstructor
        train = sys_.get("train") or read_split(sys_["spec"]["dataset"], "train")
        sys_["train"] = train
        rec = LLMReconstructor(train, DATASETS[sys_["spec"]["dataset"]]["family"], model=llm, k=8, mode="retrieval")
        r = rec.reconstruct(s)
        out["systems"]["llm"] = {"pred": r.pred, "raw": r.raw.strip(), "model": llm}
    out["final"] = final
    return out


def reflexes_for(sys_: dict, lang: str, proto_tokens: list[str], beam: int = 5) -> list[tuple[list[str], float]]:
    """n-best reflexes of a proto-form in one language from the reflex-prediction model
    (source = <lang> proto <sep>, exactly as in training)."""
    model, vocab, langs = sys_["p2d"]
    if lang not in vocab.lang2id:
        return []
    s = CognateSet(id="q", target=[], daughters={lang: list(proto_tokens)})
    hyps = beam_search(model, collate([encode_set(s, vocab, [lang])], vocab.pad), beam=beam)
    return [(vocab.decode(h), float(sc)) for h, sc in hyps]


def predict_reflexes(family: str, proto: str, beam: int = 5) -> dict:
    """The second direction of the comparative method: what would this etymon look like in every language?"""
    sys_ = load_family(family)
    if "p2d" not in sys_:
        return {"error": f"no reflex-prediction model is trained for {family}"}
    tok = tokenize_ipa if sys_["phonetic"] else tokenize_orth
    toks = tok(proto)
    if not toks:
        return {"error": "give an etymon"}
    model, vocab, langs = sys_["p2d"]
    out = {l: [["".join(c), round(sc, 3)] for c, sc in reflexes_for(sys_, l, toks, beam)] for l in langs}
    return {"family": family, "proto": proto, "tokens": toks, "reflexes": out}


# --------------------------------------------------------------------------- #
# FastAPI application
# --------------------------------------------------------------------------- #
app = FastAPI(title="protorec: proto-word reconstruction")


class Query(BaseModel):
    family: str = "romance"
    reflexes: dict[str, str]
    llm: str | None = None
    beam: int = 5


class ReflexQuery(BaseModel):
    family: str = "romance"
    proto: str
    beam: int = 5


class Feedback(BaseModel):
    family: str = "romance"
    reflexes: dict[str, str]
    proposed: str
    correct: str
    ok: bool


@app.post("/api/reflexes")
def api_reflexes(q: ReflexQuery):
    if q.family not in FAMILIES:
        return {"error": f"unknown family {q.family}"}
    return predict_reflexes(q.family, q.proto, q.beam)


@app.get("/api/soundlaws")
def api_soundlaws(family: str = "romance", lang: str | None = None, top: int = 40):
    """The mined rule book of a language: default outcome of every proto token and its conditioned outcomes."""
    if family not in FAMILIES:
        return {"error": f"unknown family {family}"}
    rb = load_family(family).get("rulebook")
    if rb is None:
        return {"error": f"no rule book for {family} (run scripts/soundlaws.py)"}
    langs = [lang] if lang else rb.langs
    return {l: rb.rules(l)[:top] for l in langs if l in rb.counts}


@app.post("/api/feedback")
def api_feedback(fb: Feedback):
    """Store a user's judgement of a reconstruction (active learning: the file is extra training data)."""
    d = ROOT / "data" / "feedback"
    d.mkdir(parents=True, exist_ok=True)
    row = (fb.model_dump() if hasattr(fb, "model_dump") else fb.dict()) | {"time": time.strftime("%Y-%m-%dT%H:%M:%S")}
    path = d / f"{fb.family}.jsonl"
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    n = sum(1 for _ in open(path, encoding="utf-8"))
    return {"stored": True, "n_feedback": n}


@app.get("/api/families")
def families():
    out = {}
    for name, spec in FAMILIES.items():
        info = DATASETS[spec["dataset"]]
        out[name] = {"label": spec["label"], "langs": info["langs"], "examples": spec["examples"]}
    return out


@app.post("/api/reconstruct")
def api_reconstruct(q: Query):
    if q.family not in FAMILIES:
        return {"error": f"unknown family {q.family}"}
    return reconstruct(q.family, q.reflexes, q.llm, q.beam)


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Proto-word reconstruction</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
:root{--bg:#fbfaf7;--fg:#222;--muted:#666;--line:#ddd;--acc:#8b1e3f;--ok:#2a7;--card:#fff}
body{font-family:Georgia,'DejaVu Serif',serif;background:var(--bg);color:var(--fg);margin:0;padding:24px 16px;max-width:980px;margin:auto}
h1{font-size:1.5rem;margin:0 0 4px}p.sub{color:var(--muted);margin:0 0 18px;font-size:.95rem}
fieldset{border:1px solid var(--line);border-radius:8px;padding:12px 16px;margin:0 0 12px;background:var(--card)}
legend{padding:0 6px;color:var(--muted)}label{display:inline-block;margin:4px 12px 4px 0}
input[type=text]{font:inherit;padding:5px 8px;border:1px solid #bbb;border-radius:6px;width:150px}
button{font:inherit;padding:7px 16px;border:0;border-radius:6px;background:var(--acc);color:#fff;cursor:pointer}
button.alt{background:#eee;color:#333;margin-left:6px}
table{border-collapse:collapse;width:100%;margin:8px 0;font-size:.93rem;background:var(--card)}
th,td{border-bottom:1px solid var(--line);padding:5px 8px;text-align:left;vertical-align:top}th{color:var(--muted);font-weight:normal}
.final{font-size:1.6rem;color:var(--acc);margin:8px 0}.mono{font-family:'DejaVu Sans Mono',Consolas,monospace}
.ok{color:var(--ok)}.muted{color:var(--muted)}#status,#gstatus,#fbs{color:var(--muted);margin-left:10px}
.irr{color:#c0392b;text-decoration:underline dotted}h2{font-size:1.1rem;margin:28px 0 4px}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}@media(max-width:700px){.grid{grid-template-columns:1fr}}
</style></head><body>
<h1>From reflexes to etymons</h1>
<p class="sub">Enter the reflexes of one cognate set; every system of the project reconstructs the proto-form and the re-ranking table explains the final answer.</p>
<form id="f">
<fieldset><legend>Language family</legend><span id="fam"></span></fieldset>
<fieldset><legend>Reflexes</legend><span id="langs"></span></fieldset>
<fieldset><legend>Options</legend>
<label><input type="checkbox" id="llm"> ask the local LLM too (Ollama qwen2.5:7b, slow)</label>
<button type="submit">Reconstruct</button><span id="ex"></span><span id="status"></span></fieldset>
</form>
<div id="out"></div>
<h2>From an etymon to its reflexes</h2>
<p class="sub">The reflex-prediction model (proto → daughter, the second direction of the comparative method) predicts what an etymon would look like in every language of the family.</p>
<form id="g"><fieldset><legend>Etymon</legend><input type="text" id="proto" placeholder="e.g. noctem" autocomplete="off"> <button type="submit">Predict reflexes</button><span id="gstatus"></span></fieldset></form>
<div id="gout"></div>
<script>
let FAM={};const $=s=>document.querySelector(s);
async function init(){FAM=await (await fetch('api/families')).json();
 $('#fam').innerHTML=Object.entries(FAM).map(([k,v],i)=>`<label><input type="radio" name="family" value="${k}" ${i==0?'checked':''}> ${v.label}</label>`).join('');
 document.querySelectorAll('input[name=family]').forEach(r=>r.onchange=render);
 const q=new URLSearchParams(location.search);if(q.get('family')&&FAM[q.get('family')])document.querySelector(`input[value=${q.get('family')}]`).checked=true;
 render();if(q.get('go')){const e={};for(const [k,v] of q)if(FAM[fam()].langs.includes(k))e[k]=v;fill(e);$('#f').requestSubmit();}
 if(q.get('proto')){$('#proto').value=q.get('proto');$('#g').requestSubmit();}}
function fam(){return document.querySelector('input[name=family]:checked').value}
function render(){const v=FAM[fam()];$('#langs').innerHTML=v.langs.map(l=>`<label>${l} <input type="text" name="${l}" autocomplete="off"></label>`).join('');
 $('#ex').innerHTML=v.examples.map((e,i)=>`<button type="button" class="alt" onclick='fill(${JSON.stringify(e)})'>example ${i+1}</button>`).join('');$('#out').innerHTML='';}
function fill(e){for(const i of $('#langs').querySelectorAll('input'))i.value=e[i.name]||'';}
function esc(s){return String(s).replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]))}
$('#f').onsubmit=async ev=>{ev.preventDefault();const reflexes={};for(const i of $('#langs').querySelectorAll('input'))if(i.value.trim())reflexes[i.name]=i.value.trim();
 $('#status').textContent='reconstructing…';$('#out').innerHTML='';
 const r=await fetch('api/reconstruct',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({family:fam(),reflexes,llm:$('#llm').checked?'qwen2.5:7b':null})});
 const d=await r.json();$('#status').textContent='';show(d);};
function show(d){if(d.error){$('#out').innerHTML=`<p class="muted">${esc(d.error)}</p>`;return;}
 let h=`<div class="final">*${esc(d.final)}</div>`;
 h+='<div class="grid"><div><table><tr><th>system</th><th>reconstruction</th><th>n-best</th></tr>';
 const names={msa_majority:'alignment majority',crf:'CRF ensemble',transformer:'Transformer',gru:'GRU',reranked:'re-ranked (final)',llm:'LLM (retrieval few-shot)'};
 for(const [k,v] of Object.entries(d.systems)){const nb=(v.candidates||[]).slice(0,5).map(c=>`${esc(c[0])} <span class="muted">${c[1]}</span>`).join(', ');
  h+=`<tr><td>${esc(v.label||names[k]||k)}</td><td class="mono"><b>${esc(v.pred)}</b></td><td>${nb}</td></tr>`;}
 h+='</table>';
 if(d.alignment){h+='<table><tr><th colspan=2>alignment (centre star)</th></tr>'+Object.entries(d.alignment).map(([l,a])=>`<tr><td>${l}</td><td class="mono">${esc(a)}</td></tr>`).join('')+'</table>';}
 if(d.attention){h+=`<p class="muted">GRU attention: ${d.attention.map(esc).join('; ')}</p>`;}
 if(d.round_trip){h+=`<table><tr><th>round trip</th><th>given</th><th>regenerated from *${esc(d.final)}</th><th></th></tr>`+Object.entries(d.round_trip).map(([l,r])=>`<tr><td>${l}</td><td class="mono">${esc(r.given)}</td><td class="mono">${esc(r.pred)}</td><td>${r.match?'<span class="ok">✓</span>':(r.in_nbest?'<span class="muted">in 3-best</span>':'<span class="muted">NED '+r.ned+'</span>')}</td></tr>`).join('')+'</table>';}
 if(d.regularity){h+='<table><tr><th>sound laws</th><th>correspondences with the final answer (hover for the rule)</th></tr>';
  for(const [l,rows] of Object.entries(d.regularity)){const irr=rows.filter(r=>!r.regular).length;
   h+=`<tr><td>${l}</td><td>${rows.map(r=>`<span class="mono${r.regular?'':' irr'}" title="${esc(r.left)} _ ${esc(r.right)}: p=${r.p}, expected ${esc(r.expected)} (${r.level||'default'}, n=${r.n})">${esc(r.proto)}→${esc(r.outcome)}</span>`).join(' ')}${irr?` <span class="muted">(${irr} irregular)</span>`:''}</td></tr>`;}
  h+='</table>';}
 h+='</div><div>';
 if(d.reranking){const R=d.reranking;h+=`<table><tr><th>candidate</th><th>seq2seq</th><th>CRF consistency (λ=${R.lambda})</th><th>lexicon (μ=${R.mu})</th><th>total</th></tr>`;
  for(const r of R.rows){const per=Object.entries(r.crf).map(([l,v])=>`${l} ${v}`).join(', ');
   h+=`<tr><td class="mono">${esc(r.cand)}</td><td>${r.seq2seq}</td><td>${r.crf_total} <span class="muted">(${per})</span></td><td>${r.in_lexicon===null?'–':(r.in_lexicon?'<span class="ok">yes</span>':'no')}</td><td><b>${r.total}</b></td></tr>`;}
  h+='</table>';}
 if(d.systems.llm){h+=`<p class="muted">LLM answer: ${esc(d.systems.llm.raw)}</p>`;}
 h+='</div></div>';
 h+=`<p class="muted">Is *${esc(d.final)} right? <button type="button" class="alt" onclick="fb(true)">yes</button> <input type="text" id="corr" placeholder="the correct etymon"> <button type="button" class="alt" onclick="fb(false)">send correction</button><span id="fbs"></span></p>`;
 LAST=d;$('#out').innerHTML=h;}
let LAST=null;
async function fb(ok){if(!LAST)return;const correct=ok?LAST.final:$('#corr').value.trim();if(!correct){$('#fbs').textContent='type the correct etymon';return;}
 const r=await fetch('api/feedback',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({family:LAST.family,reflexes:LAST.reflexes,proposed:LAST.final,correct,ok})});
 const d=await r.json();$('#fbs').textContent=d.stored?`thanks – stored (${d.n_feedback} judgements so far)`:'not stored';}
$('#g').onsubmit=async ev=>{ev.preventDefault();$('#gstatus').textContent='predicting…';
 const r=await fetch('api/reflexes',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({family:fam(),proto:$('#proto').value.trim()})});
 const d=await r.json();$('#gstatus').textContent='';
 if(d.error){$('#gout').innerHTML=`<p class="muted">${esc(d.error)}</p>`;return;}
 $('#gout').innerHTML=`<div class="final">*${esc(d.proto)}</div><table><tr><th>language</th><th>predicted reflex</th><th>3-best</th></tr>`+Object.entries(d.reflexes).map(([l,c])=>`<tr><td>${l}</td><td class="mono"><b>${c.length?esc(c[0][0]):''}</b></td><td>${c.slice(0,3).map(x=>`${esc(x[0])} <span class="muted">${x[1]}</span>`).join(', ')}</td></tr>`).join('')+'</table>';};
init();
</script></body></html>"""


@app.get("/", response_class=HTMLResponse)
def index():
    return PAGE


def main(argv=None):
    """Console entry point (protorec-web): serve the demo with uvicorn."""
    import argparse

    import uvicorn
    ap = argparse.ArgumentParser(description="protorec web demo")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args(argv)
    uvicorn.run(app, host=a.host, port=a.port)


if __name__ == "__main__":
    main()
