"""Tables and summary of round 4 (beyond the reconstruction pipeline): cognate detection / set assembly
and the end-to-end test (results/protorom/cognates.json), the sound-law rule books and their link to
the errors of the final systems (results/<dataset>/soundlaws_analysis.json), the reflex-prediction
model per language (results/protorom_raw/p2d_gru_s0/predictions_test.jsonl).

    python scripts/analyze_round4.py   -> paper/tables/cognates.tex, soundlaws_regularity.tex, p2d.tex,
                                          results/protorom/round4_summary.json
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
RES = ROOT / "results"
TAB = ROOT / "paper" / "tables"
TAB.mkdir(parents=True, exist_ok=True)

FS_LABEL = {"surface": "surface similarity", "nocrf": "+ PMI sound correspondences",
            "all": "+ CRF reconstruction agreement"}
DS_LABEL = {"protorom_raw": "ProtoRom", "wikihan": "WikiHan"}


def load(p):
    p = Path(p)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def cognates_table(summary):
    c = load(RES / "protorom" / "cognates.json")
    if not c:
        return
    lines = [r"\begin{tabular}{lrrrrrrrr}", r"\toprule",
             r"features & \multicolumn{4}{c}{pairwise (test)} & \multicolumn{4}{c}{set assembly (test)} \\",
             r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
             r" & P & R & F$_1$ & cand.\ R & B$^3$P & B$^3$R & B$^3$F & exact sets \\", r"\midrule"]
    for fs in ("surface", "nocrf", "all"):
        d = c["detectors"].get(fs)
        if not d:
            continue
        pw, cl = d["test"]["pairwise"], d["test"]["clustering"]
        lines.append(f"{FS_LABEL[fs]} & {pw['precision']:.1f} & {pw['recall']:.1f} & {pw['f1']:.1f} & {pw['candidate_recall']:.1f}"
                     f" & {cl['p']:.1f} & {cl['r']:.1f} & {cl['f']:.1f} & {cl['exact_sets']:.1f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "cognates.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    summary["cognates"] = {fs: {"pairwise_f1": d["test"]["pairwise"]["f1"], "bcubed_f": d["test"]["clustering"]["f"],
                                "exact_sets": d["test"]["clustering"]["exact_sets"], "n_clusters": d["test"]["clustering"]["n_clusters"],
                                "threshold_cluster": d["threshold_cluster"]} for fs, d in c["detectors"].items()}
    if "end_to_end" in c:
        summary["end_to_end"] = c["end_to_end"]
        e = c["end_to_end"]
        lines = [r"\begin{tabular}{lr}", r"\toprule", r"sets given to the final system & word acc. \\", r"\midrule",
                 f"gold sets & {e['word_acc_gold_sets']:.1f} \\\\", f"assembled sets & {e['word_acc_auto_sets']:.1f} \\\\"]
        for k, v in e["word_acc_auto_by_purity"].items():
            lines.append(f"\\quad words in {'pure' if k == 'True' else 'mixed'} sets ($n$ = {v['n']:,}) & {v['acc']:.1f} \\\\")
        lines += [r"\bottomrule", r"\end{tabular}"]
        (TAB / "end_to_end.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def regularity_table(summary):
    lines = [r"\begin{tabular}{llrrrr}", r"\toprule",
             r"dataset & language & rule-book acc. & unconditioned & irregular & test corr. \\", r"\midrule"]
    for ds in ("protorom_raw", "wikihan"):
        a = load(RES / ds / "soundlaws_analysis.json")
        if not a:
            continue
        first = True
        for l, v in a["languages"].items():
            lines.append(f"{DS_LABEL[ds] if first else ''} & {l} & {v['rulebook_acc']:.1f} & {v['unconditioned_acc']:.1f} & "
                         f"{v['irregular_pct']:.1f} & {v['n_correspondences_test']:,} \\\\")
            first = False
        f = a.get("final_system")
        if f:
            by = f["acc_by_irregular_correspondences"]
            lines.append(r"\multicolumn{2}{l}{\quad final system, 0 / 1 / 2+ irregular:} & \multicolumn{4}{l}{"
                         + " / ".join(f"{by[k]['acc']:.1f}" for k in ("0", "1", "2+") if k in by)
                         + f"\\% ($n$ = " + " / ".join(str(by[k]["n"]) for k in ("0", "1", "2+") if k in by)
                         + f"); over-regularised errors {f['errors_more_regular_than_gold_pct']:.0f}\\%}} \\\\")
            summary.setdefault("soundlaws", {})[ds] = {
                "rulebook_acc": {l: v["rulebook_acc"] for l, v in a["languages"].items()},
                "acc_by_irregular": {k: v["acc"] for k, v in by.items()},
                "over_regularisation_pct": f["errors_more_regular_than_gold_pct"], "n_rules": a["n_rules"]}
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines.append(r"\end{tabular}")
    (TAB / "soundlaws_regularity.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def p2d_table(summary):
    p = RES / "protorom_raw" / "p2d_gru_s0" / "predictions_test.jsonl"
    if not p.exists():
        return
    by = defaultdict(lambda: [0, 0, 0.0])
    for line in open(p, encoding="utf-8"):
        r = json.loads(line)
        l = r["id"].split(":")[-1]
        by[l][0] += r["pred"] == r["gold"]
        by[l][1] += 1
        import editdistance
        by[l][2] += editdistance.eval(r["pred"], r["gold"]) / max(1, len(r["gold"]))
    lines = [r"\begin{tabular}{l" + "r" * len(by) + "}", r"\toprule", " & " + " & ".join(by) + r" \\", r"\midrule",
             "accuracy (\\%) & " + " & ".join(f"{100 * v[0] / v[1]:.1f}" for v in by.values()) + r" \\",
             "NED & " + " & ".join(f"{v[2] / v[1]:.3f}" for v in by.values()) + r" \\",
             "$n$ & " + " & ".join(str(v[1]) for v in by.values()) + r" \\", r"\bottomrule", r"\end{tabular}"]
    (TAB / "p2d.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    summary["p2d_per_language_acc"] = {l: round(100 * v[0] / v[1], 2) for l, v in by.items()}


def iteration_table(summary):
    """Round 5: the iterated assembly-and-reconstruction loop on the test word list (and the dev grid)."""
    t = load(RES / "protorom_iter" / "iterate_test.json")
    if not t:
        return
    d = load(RES / "protorom_iter" / "iterate_dev.json") or {}

    def acc(bk, k):
        return f"{bk[k]['acc']:.1f}" if k in bk else "--"

    def moves(n, right):
        return f"{n} ({100 * right / n:.0f}\\%)" if n and right is not None else str(n)
    lines = [r"\begin{tabular}{lrrrrrrrrrrr}", r"\toprule",
             r"it. & sets & words out & merged & B$^3$P & B$^3$R & B$^3$F & exact & mixed & set acc. & word acc. & mixed / part. / compl. \\",
             r"\midrule"]
    blocks = [("split by CRF derivability (\\S\\ref{sec:crf})", t)]
    t2 = load(RES / "protorom_iter" / "iterate_test_p2d.json")
    if t2:
        blocks.append(("split by reflex prediction (\\S\\ref{sec:p2d})", t2))
    for name, tt in blocks:
        cfg = tt["config"]
        merge_label = {"exact": "exact agreement", "top3": "mutual top-3", "ned0.2": "NED $\\le 0.2$"}.get(cfg["merge"], cfg["merge"])
        lines.append(f"\\multicolumn{{12}}{{l}}{{\\emph{{{name}: threshold ${cfg['tau']:g}$, merge {merge_label}}}}} \\\\")
        for h in tt["loop"]:
            bk = h["by_kind"]
            lines.append(f"{h['iteration']} & {h['n_sets']:,} & {moves(h['n_out'], h.get('n_out_right'))} & "
                         f"{moves(h['n_merge'], h.get('n_merge_right'))} & {h['bcubed_p']:.1f} & "
                         f"{h['bcubed_r']:.1f} & {h['bcubed_f']:.1f} & {h['exact_sets']:.1f} & {h['mixed_sets_pct']:.1f} & "
                         f"{h['set_acc']:.1f} & {h['word_acc']:.1f} & {acc(bk, 'mixed')} / {acc(bk, 'partial')} / {acc(bk, 'complete')} \\\\")
        if tt is not blocks[-1][1]:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "iteration.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    d2 = load(RES / "protorom_iter" / "iterate_dev_p2d.json") or {}
    summary["iteration"] = {"config": t["config"], "test": t["loop"], "dev": d.get("loop"),
                            "dev_split_grid": {k: round(v[-1]["word_acc"], 2) for k, v in d.get("split", {}).items()},
                            "dev_merge_grid": {k: round(v[-1]["word_acc"], 2) for k, v in d.get("merge", {}).items()},
                            "decoded_sets_test": t.get("decoded_sets"),
                            "p2d": {"config": t2["config"], "test": t2["loop"], "dev": d2.get("loop"),
                                    "dev_split_grid": {k: round(v[-1]["word_acc"], 2) for k, v in d2.get("split", {}).items()},
                                    "dev_merge_grid": {k: round(v[-1]["word_acc"], 2) for k, v in d2.get("merge", {}).items()}} if t2 else None}


def iteration_figure(summary):
    it = summary.get("iteration")
    if not it or not it.get("dev"):
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.5))
    for ax, (name, loop) in zip(axes, [("dev", it["dev"]), ("test", it["test"])]):
        x = [h["iteration"] for h in loop]
        ax.plot(x, [h["bcubed_f"] for h in loop], "o-", label="B$^3$F of the sets")
        ax.plot(x, [h["word_acc"] for h in loop], "s-", label="word accuracy (%)")
        ax.plot(x, [h["exact_sets"] for h in loop], "^-", label="exact sets (%)")
        ax.plot(x, [h["mixed_sets_pct"] for h in loop], "v-", label="mixed sets (%)")
        ax.set_title(f"{name} word list", fontsize=9)
        ax.set_xlabel("iteration")
        ax.set_xticks(x)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    (ROOT / "paper" / "figures").mkdir(exist_ok=True)
    fig.savefig(ROOT / "paper" / "figures" / "iteration.pdf")
    plt.close(fig)


def reassembly_table(summary):
    """Round 6: the second-stage detector with set-level reconstruction features, on the test word list
    (paper/tables/reassembly.tex) and its feature ablation on dev (paper/tables/reassembly_ablation.tex)."""
    t = load(RES / "protorom_iter" / "reassemble_test.json")
    if not t:
        return
    d = load(RES / "protorom_iter" / "reassemble_dev.json") or {}
    t5 = load(RES / "protorom_iter" / "reassemble_test_round5.json")
    loop5 = load(RES / "protorom_iter" / "iterate_test.json")

    def acc(bk, k):
        return f"{bk[k]['acc']:.1f}" if k in bk else "--"

    def row(name, h, pw=None):
        bk = h["by_kind"]
        pw = f"{pw:.1f}" if pw is not None else "--"
        return (f"{name} & {h['n_sets']:,} & {pw} & {h['bcubed_p']:.1f} & {h['bcubed_r']:.1f} & {h['bcubed_f']:.1f} & "
                f"{h['exact_sets']:.1f} & {h['mixed_sets_pct']:.1f} & {h['word_acc']:.1f} & "
                f"{acc(bk, 'mixed')} / {acc(bk, 'partial')} / {acc(bk, 'complete')} \\\\")
    its = t["iterations"]
    lines = [r"\begin{tabular}{lrrrrrrrrr}", r"\toprule",
             r"assembly & sets & pair F$_1$ & B$^3$P & B$^3$R & B$^3$F & exact & mixed & word acc. & mixed / part. / compl. \\",
             r"\midrule", row("round four", its[0], its[0]["pairwise"]["f1"])]
    if loop5:
        lines.append(row("round five (the loop)", loop5["loop"][-1]))
    for h in its[1:]:
        lines.append(row(f"round six, iteration {h['iteration']} (threshold {h['threshold']:g})", h, h["pairwise"]["f1"]))
    if t.get("loop"):
        lines.append(row("round six $+$ the round-five loop", t["loop"][-1]))
    if t5:
        lines.append(row("round five $+$ round six", t5["iterations"][-1], t5["iterations"][-1]["pairwise"]["f1"]))
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "reassembly.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    ab = d.get("ablation")
    if ab:
        short = {"round-4 probability": "round-four probability",
                 "+ agreement of the set reconstructions": "+ agreement of the reconstructions",
                 "+ derivability of each reflex from the other set": "+ derivability from the other set",
                 "+ the current sets (all features)": "+ shape of the current sets (all)"}
        lines = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
                 r"features of the second stage & thr. & pair F$_1$ & B$^3$P & B$^3$R & B$^3$F & exact \\", r"\midrule"]
        for name, v in ab.items():
            lines.append(f"{short.get(name, name)} & {v['threshold']:g} & {v['pairwise']['f1']:.1f} & {v['p']:.1f} & "
                         f"{v['r']:.1f} & {v['f']:.1f} & {v['exact_sets']:.1f} \\\\")
        lines += [r"\bottomrule", r"\end{tabular}"]
        (TAB / "reassembly_ablation.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    summary["reassembly"] = {"test": its, "test_loop": t.get("loop"), "dev": d.get("iterations"), "dev_loop": d.get("loop"),
                             "best_iter": d.get("best_iter"), "thresholds": t.get("thresholds"), "ablation": ab,
                             "decoded_sets_test": t.get("decoded_sets"), "decoded_sets_dev": d.get("decoded_sets"),
                             "from_round5": {"test": t5["iterations"], "dev": (load(RES / "protorom_iter" / "reassemble_dev_round5.json") or {}).get("iterations")} if t5 else None}


def one_per_language_ceiling(sp: str) -> dict | None:
    """The best assembly of the word list that keeps one word per language: the gold groups, with every
    further word of a language as a set of its own (B-cubed and exact groups against the gold groups)."""
    from collections import Counter
    from protorec.cognates import Word, bcubed
    p = ROOT / "data" / "protorom_iter" / f"{sp}.jsonl"
    if not p.exists():
        return None
    words = sorted({w for line in open(p, encoding="utf-8") for w in json.loads(line)["meta"]["members"]})
    W = [Word(w, w.rsplit(":", 2)[0], w.rsplit(":", 2)[1], list(w.rsplit(":", 2)[2]), []) for w in words]
    by_g = defaultdict(list)
    for i, w in enumerate(W):
        by_g[w.set_id].append(i)
    clusters, extra = [], 0
    for ids in by_g.values():
        seen, core = set(), []
        for i in ids:
            if W[i].lang in seen:
                clusters.append([i])
                extra += 1
            else:
                seen.add(W[i].lang)
                core.append(i)
        clusters.append(core)
    b = bcubed(W, clusters)
    c = Counter((w.set_id, w.lang) for w in W)
    return {"n_words": len(W), "n_groups": len(by_g), "extra_same_language_words": extra,
            "groups_with_doublet": len({g for (g, l), v in c.items() if v > 1}), "n_sets": len(clusters),
            "bcubed_p": b["p"], "bcubed_r": b["r"], "bcubed_f": b["f"], "exact_sets": b["exact_sets"]}


def round7_tables(summary):
    """Round 7: the candidate sweep on dev (paper/tables/candidates.tex) and the test word list under the
    n-best candidates and the doublet-aware clustering (paper/tables/round7.tex)."""
    sweep = (load(RES / "protorom_iter" / "reassemble_dev_sweep.json") or {}).get("sweep")
    if sweep:
        lines = [r"\begin{tabular}{lrrrrrrrrrr}", r"\toprule",
                 r"candidates & pairs & \multicolumn{3}{c}{candidate recall} & thr. & pair F$_1$ & B$^3$P & B$^3$R & B$^3$F & exact \\",
                 r"\cmidrule(lr){3-5}", r" & & cross & same & all & & & & & & \\", r"\midrule"]
        for name, v in sweep.items():
            cr = v["candidates"]
            label = (f"$n = {v['nbest']}$" + (", doublets" if v["doublets"] else ""))
            if v["nbest"] == 1 and not v["doublets"]:
                label = "round six ($n = 1$, one word per language)"
            thr = f"{v['threshold']:g}" + (f" / {v['doublet_threshold']:g}" if v.get("doublet_threshold") is not None else "")
            lines.append(f"{label} & {cr['n_candidates']:,} & {cr['recall_cross']:.1f} & {cr['recall_same']:.1f} & {cr['recall_all']:.1f} & "
                         f"{thr} & {v['pairwise']['f1']:.1f} & {v['p']:.1f} & {v['r']:.1f} & {v['f']:.1f} & {v['exact_sets']:.1f} \\\\")
        lines += [r"\bottomrule", r"\end{tabular}"]
        (TAB / "candidates.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    t6 = load(RES / "protorom_iter" / "reassemble_test.json")
    runs = {}
    for p in sorted((RES / "protorom_iter").glob("reassemble_test_*.json")):
        tag = p.stem[len("reassemble_test_"):]
        if tag.startswith(("round5", "limit", "sweep")) or tag.endswith("limit"):
            continue
        d = load(p)
        if d and (d.get("nbest", 1) > 1 or d.get("doublets")):
            runs[tag] = d
    if not t6 or not runs:
        return
    loop5 = load(RES / "protorom_iter" / "iterate_test.json")
    ceiling = one_per_language_ceiling("test")

    def acc(bk, k):
        return f"{bk[k]['acc']:.1f}" if k in bk else "--"

    def row(name, h, pw=None):
        bk = h["by_kind"]
        pw = f"{pw['f1']:.1f} ({pw['precision']:.0f} / {pw['recall']:.0f})" if pw else "--"
        cr = f"{h['pairwise']['candidate_recall']:.1f}" if h.get("pairwise") else "--"
        return (f"{name} & {h['n_sets']:,} & {cr} & {pw} & {h['bcubed_p']:.1f} & {h['bcubed_r']:.1f} & {h['bcubed_f']:.1f} & "
                f"{h['exact_sets']:.1f} & {h['mixed_sets_pct']:.1f} & {h['word_acc']:.1f} & "
                f"{acc(bk, 'mixed')} / {acc(bk, 'partial')} / {acc(bk, 'complete')} \\\\")

    def label(d):
        parts = []
        if d.get("nbest", 1) > 1:
            parts.append(f"top-{d['nbest']} candidates")
        if d.get("doublets"):
            parts.append("doublets")
        return "round seven, " + (" $+$ ".join(parts) if len(parts) < 2 else "both")
    its6 = t6["iterations"]
    lines = [r"\begin{tabular}{lrrrrrrrrrr}", r"\toprule",
             r"assembly & sets & cand.\ R & pair F$_1$ (P / R) & B$^3$P & B$^3$R & B$^3$F & exact & mixed & word acc. & mixed / part. / compl. \\",
             r"\midrule", row("round four", its6[0], its6[0]["pairwise"])]
    if loop5:
        lines.append(row("round five (the loop)", loop5["loop"][-1]))
    lines.append(row("round six (three iterations)", its6[-1], its6[-1]["pairwise"]))
    order = sorted(runs, key=lambda k: (runs[k].get("doublets", False), runs[k].get("nbest", 1)))
    for tag in order:
        d = runs[tag]
        h = d["iterations"][-1]
        lines.append(row(label(d) + f" ({len(d['iterations']) - 1} it.)", h, h["pairwise"]))
    if ceiling:
        lines += [r"\midrule", f"gold groups, one word per language & {ceiling['n_sets']:,} & -- & -- & {ceiling['bcubed_p']:.1f} & "
                  f"{ceiling['bcubed_r']:.1f} & {ceiling['bcubed_f']:.1f} & {ceiling['exact_sets']:.1f} & 0.0 & -- & -- \\\\"]
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "round7.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    summary["round7"] = {"sweep": sweep, "ceiling_test": ceiling, "ceiling_dev": one_per_language_ceiling("dev"),
                         "runs": {tag: {"nbest": d.get("nbest"), "doublets": d.get("doublets"), "test": d["iterations"], "best_iter": d.get("best_iter"),
                                        "thresholds": d.get("thresholds"), "doublet_thresholds": d.get("doublet_thresholds"),
                                        "decoded_sets": d.get("decoded_sets"),
                                        "dev": (load(RES / "protorom_iter" / f"reassemble_dev_{tag}.json") or {}).get("iterations"),
                                        "ablation": (load(RES / "protorom_iter" / f"reassemble_dev_{tag}.json") or {}).get("ablation")}
                                  for tag, d in runs.items()}}


def round8_tables(summary):
    """Round 8: the second stage on the five List et al. families (results/families_iter/<family>/<tag>.json):
    the first-stage feature sets under the two blockings (paper/tables/families_stage1.tex) and the first
    stage, the second stage trained on the same re-split's dev list or on the pooled dev lists, and the
    end-to-end word accuracy against the gold sets (paper/tables/families_cognates.tex)."""
    fam_label = {"bai": "Bai", "burmish": "Burmish", "karen": "Karen", "lalo": "Lalo", "purus": "Purus"}
    fs_short = {"surface": "surface", "nocrf": "+ PMI", "all": "+ CRF"}
    runs = {}
    for name in fam_label:
        for tag in ("con_all", "con_same", "noc_all", "noc_same"):
            d = load(RES / "families_iter" / name / f"{tag}.json")
            if d:
                runs[(name, tag)] = d
    if not runs:
        return

    def ms(x, dec=1, sd=True):
        if not x or x.get("mean") is None:
            return "--"
        return f"{x['mean']:.{dec}f}" + (f" ({x['sd']:.{dec}f})" if sd and x.get("sd") is not None else "")

    # first-stage feature sets
    lines = [r"\begin{tabular}{llrrrrrrr}", r"\toprule",
             r"family & block & words & cand.\ R & \multicolumn{3}{c}{first-stage B$^3$F (test)} & chosen & pair F$_1$ \\",
             r"\cmidrule(lr){5-7}", r" & & & & surface & + PMI & + CRF & & \\", r"\midrule"]
    for name, lab in fam_label.items():
        for block, tag in (("concept", "con_all"), ("none", "noc_all")):
            d = runs.get((name, tag))
            if not d:
                continue
            m = d["mean"]
            s1 = m["stage1"]
            n_all = sum(x["stage1"]["all"]["test"]["n_words"] for x in d["resplits"].values()) / len(d["resplits"])
            words = f"{m['n_kept_words']['mean']:.0f} + {n_all - m['n_kept_words']['mean']:.0f}"
            chosen = ", ".join(f"{fs_short[fs]} ({k})" for fs, k in m["chosen"].items() if k)
            cr = ms(s1["all"]["candidate_recall"], 1, False)
            lines.append(f"{lab} & {block} & {words} & {cr} & {ms(s1['surface']['f'])} & {ms(s1['nocrf']['f'])} & {ms(s1['all']['f'])} & {chosen} & "
                         f"{ms(m['it0_pair_f1'], 1, False)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "families_stage1.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    # the second stage, end to end
    lines = [r"\begin{tabular}{llrrrrrrrrrrr}", r"\toprule",
             r"family & block & \multicolumn{3}{c}{first stage} & \multicolumn{2}{c}{second stage, own dev} & \multicolumn{4}{c}{second stage, pooled dev lists} & \multicolumn{2}{c}{word acc.} \\",
             r"\cmidrule(lr){3-5}\cmidrule(lr){6-7}\cmidrule(lr){8-11}\cmidrule(lr){12-13}",
             r" & & B$^3$F & exact & pair F$_1$ & B$^3$F & word acc. & B$^3$F & exact & pair F$_1$ & it. & 1st $\to$ 2nd & gold sets \\", r"\midrule"]
    r8 = {}
    for name, lab in fam_label.items():
        for block, tag in (("concept", "con"), ("none", "noc")):
            da, ds = runs.get((name, f"{tag}_all")), runs.get((name, f"{tag}_same"))
            if not da and not ds:
                continue
            d = da or ds
            m = d["mean"]
            same = f"{ms(ds['mean']['final_bcubed_f'], 1, False)} & {ms(ds['mean']['final_word_acc'], 1, False)}" if ds else "-- & --"
            if da:
                ma = da["mean"]
                pooled = (f"{ms(ma['final_bcubed_f'])} & {ms(ma['final_exact_kept'], 1, False)} & {ms(ma['final_pair_f1'], 1, False)} & "
                          f"{ma['best_iter']['mean']:.1f}")
                wacc = rf"{ms(m['it0_word_acc'], 1, False)} $\to$ {ms(ma['final_word_acc'])}"
            else:
                pooled, wacc = "-- & -- & -- & --", rf"{ms(m['it0_word_acc'], 1, False)} $\to$ --"
            lines.append(f"{lab} & {block} & {ms(m['it0_bcubed_f'])} & {ms(m['it0_exact_kept'], 1, False)} & {ms(m['it0_pair_f1'], 1, False)} & "
                         f"{same} & {pooled} & {wacc} & {ms(m['gold_word_acc'])} \\\\")
            r8[f"{name}_{block}"] = {"first_stage": {k: m[k] for k in ("it0_bcubed_f", "it0_bcubed_p", "it0_bcubed_r", "it0_exact_kept", "it0_pair_f1",
                                                                      "it0_pair_candidate_recall", "it0_word_acc", "it0_mixed_sets_pct")},
                                    "stage1_feature_sets": m["stage1"], "chosen": m["chosen"], "gold_word_acc": m["gold_word_acc"],
                                    "n_kept_words": m["n_kept_words"], "n_gold_sets": m["n_gold_sets"],
                                    "own_dev": ({k: ds["mean"][k] for k in ("final_bcubed_f", "final_exact_kept", "final_pair_f1", "final_word_acc", "best_iter")}
                                                if ds else None),
                                    "pooled": ({k: da["mean"][k] for k in ("final_bcubed_f", "final_bcubed_p", "final_bcubed_r", "final_exact_kept",
                                                                           "final_pair_f1", "final_pair_precision", "final_pair_recall", "final_word_acc",
                                                                           "final_mixed_sets_pct", "best_iter")} if da else None)}
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "families_cognates.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    summary["round8"] = r8


def round9_tables(summary):
    """Round 9: partial, morpheme-level cognates (results/families_iter/<family>/morph_*.json): the four
    variants (block concept / morpheme, with / without same-language links), first and second stage, the
    morphemes and the round-8 words reconstructed correctly (paper/tables/partial_cognates.tex)."""
    fam_label = {"burmish": "Burmish", "karen": "Karen"}
    variants = [("morph_concept_all", "concept", "--"), ("morph_concept_same_all", "concept", "yes"),
                ("morph_morpheme_all", "morpheme", "--"), ("morph_morpheme_same_all", "morpheme", "yes"),
                ("morph_morpheme_same_all_oracle_cross", "morpheme", "yes, new pairs by the gold"),
                ("morph_morpheme_same_all_oracle_all", "morpheme", "yes, all pairs by the gold")]
    runs = {(name, tag): load(RES / "families_iter" / name / f"{tag}.json") for name in fam_label for tag, _, _ in variants}
    runs = {k: v for k, v in runs.items() if v}
    if not runs:
        return

    def ms(x, dec=1, sd=True):
        if not x or x.get("mean") is None:
            return "--"
        return f"{x['mean']:.{dec}f}" + (f" ({x['sd']:.{dec}f})" if sd and x.get("sd") is not None else "")

    lines = [r"\begin{tabular}{lllrrrrrrrrrrrrr}", r"\toprule",
             r"family & block & same & words & \multicolumn{4}{c}{first stage} & \multicolumn{4}{c}{second stage (pooled)} & \multicolumn{2}{c}{morphemes right} & \multicolumn{2}{c}{round-8 words right} \\",
             r"\cmidrule(lr){5-8}\cmidrule(lr){9-12}\cmidrule(lr){13-14}\cmidrule(lr){15-16}",
             r" & & & & cand.\ R & B$^3$F & exact & pair F$_1$ & B$^3$F & exact & pair F$_1$ & it. & 1st $\to$ 2nd & gold & 1st $\to$ 2nd & gold \\", r"\midrule"]
    r9 = {}
    for name, lab in fam_label.items():
        for tag, block, same in variants:
            d = runs.get((name, tag))
            if not d:
                continue
            m = d["mean"]
            n_all = sum(x["stage1"]["all"]["test"]["n_words"] for x in d["resplits"].values()) / len(d["resplits"])
            words = f"{m['n_first_words']['mean']:.0f} + {m['n_kept_words']['mean'] - m['n_first_words']['mean']:.0f} + {n_all - m['n_kept_words']['mean']:.0f}"
            lines.append(f"{lab} & {block} & {same} & {words} & {ms(m['it0_pair_candidate_recall'], 1, False)} & {ms(m['it0_bcubed_f'])} & "
                         f"{ms(m['it0_exact_kept'], 1, False)} & {ms(m['it0_pair_f1'], 1, False)} & {ms(m['final_bcubed_f'])} & "
                         f"{ms(m['final_exact_kept'], 1, False)} & {ms(m['final_pair_f1'], 1, False)} & {m['best_iter']['mean']:.1f} & "
                         + ms(m['it0_word_acc'], 1, False) + r" $\to$ " + ms(m['final_word_acc']) + f" & {ms(m['gold_word_acc'])} & "
                         + ms(m['it0_word_acc_first'], 1, False) + r" $\to$ " + ms(m['final_word_acc_first']) + f" & {ms(m['gold_word_acc_first'])} \\\\")
            r9[f"{name}_{tag}"] = {k: m[k] for k in ("it0_bcubed_f", "it0_bcubed_p", "it0_bcubed_r", "it0_exact_kept", "it0_exact_first", "it0_pair_f1",
                                                     "it0_pair_candidate_recall", "it0_word_acc", "it0_word_acc_first", "it0_mixed_sets_pct",
                                                     "final_bcubed_f", "final_bcubed_p", "final_bcubed_r", "final_exact_kept", "final_exact_first",
                                                     "final_pair_f1", "final_pair_candidate_recall", "final_word_acc", "final_word_acc_first",
                                                     "final_mixed_sets_pct", "final_n_multi_sets", "final_n_cross_slot_sets", "best_iter",
                                                     "gold_word_acc", "gold_word_acc_first", "n_first_words", "n_kept_words", "chosen")}
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "partial_cognates.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    summary["round9"] = r9


def round10_tables(summary):
    """Round 10: the cross-slot scorer (results/families_iter/<family>/r10_*.json) next to the round-9 chain
    and its oracle, with the pairwise F1 by kind of pair (paper/tables/cross_slot.tex)."""
    spec = [("burmish", "morph_concept_all", "Burmish, round-8 chain (concept block, one per language)", "--"),
            ("burmish", "morph_morpheme_same_all", "Burmish, round 9 (the block follows the morphemes)", "--"),
            ("burmish", "r10_morpheme_same_all_detector", "Burmish, round 10", "detector"),
            ("burmish", "r10_morpheme_same_all_detector+propagation", "Burmish, round 10", "+ propagation"),
            ("burmish", "r10_morpheme_same_all_detector+support", "Burmish, round 10", "+ support"),
            ("burmish", "r10_morpheme_same_all_detector+structure", "Burmish, round 10", "+ structure"),
            ("burmish", "r10_morpheme_same_all", "Burmish, round 10", "all four groups"),
            ("burmish", "morph_morpheme_same_all_oracle_cross", "Burmish, oracle: the new pairs by the gold", "--"),
            ("karen", "morph_concept_all", "Karen, round-8 chain", "--"),
            ("karen", "morph_morpheme_same_all", "Karen, round 9", "--"),
            ("karen", "r10_morpheme_same_all", "Karen, round 10", "all four groups")]
    runs = {(n, t): load(RES / "families_iter" / n / f"{t}.json") for n, t, _, _ in spec}
    if not any(v for (n, t), v in runs.items() if t.startswith("r10_")):
        return

    def ms(x, dec=1, sd=True):
        if not x or x.get("mean") is None:
            return "--"
        return f"{x['mean']:.{dec}f}" + (f" ({x['sd']:.{dec}f})" if sd and x.get("sd") is not None else "")

    lines = [r"\begin{tabular}{llrrrrrrrrrrr}", r"\toprule",
             r"chain & features & cand.\ R & \multicolumn{2}{c}{B$^3$F} & exact & \multicolumn{4}{c}{pairwise F$_1$ after the second stage} & it. & \multicolumn{2}{c}{morphemes right} \\",
             r"\cmidrule(lr){4-5}\cmidrule(lr){7-10}\cmidrule(lr){12-13}",
             r" & & & 1st & 2nd & & all & in slot & cross slot & same lang. & & 1st $\to$ 2nd & gold \\", r"\midrule"]
    r10 = {}
    for name, tag, lab, feats in spec:
        d = runs.get((name, tag))
        if not d:
            continue
        m = d["mean"]
        pk = m.get("pairs_by_kind", {}).get("final", {})
        kinds = " & ".join(ms(pk[k]["f1"], 1, False) if k in pk else "--" for k in ("in_slot", "cross_slot", "same_language"))
        lines.append(f"{lab} & {feats} & {ms(m['it0_pair_candidate_recall'], 1, False)} & {ms(m['it0_bcubed_f'], 1, False)} & "
                     f"{ms(m['final_bcubed_f'])} & {ms(m['final_exact_kept'], 1, False)} & {ms(m['final_pair_f1'], 1, False)} & {kinds} & "
                     f"{m['best_iter']['mean']:.1f} & " + ms(m['it0_word_acc'], 1, False) + r" $\to$ " + ms(m['final_word_acc'])
                     + f" & {ms(m['gold_word_acc'])} \\\\")
        r10[f"{name}_{tag}"] = {k: m[k] for k in ("it0_bcubed_f", "final_bcubed_f", "final_bcubed_p", "final_bcubed_r", "final_exact_kept",
                                                   "final_pair_f1", "it0_pair_candidate_recall", "it0_word_acc", "final_word_acc",
                                                   "final_word_acc_first", "gold_word_acc", "best_iter")} | {"pairs_by_kind": m.get("pairs_by_kind")}
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "cross_slot.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    summary["round10"] = r10


def round11_tables(summary):
    """Round 11: the LingPy baselines (results/families_iter/<family>/lingpy_{word,morpheme}.json) next to
    the project's chains: paper/tables/lingpy_word.tex (the five families at the word level: B-cubed F at
    the published and at the dev-tuned threshold, exact sets, pairwise F1, words right) and
    paper/tables/lingpy_morpheme.tex (Burmish and Karen at the morpheme level: Partial with and without
    the glossless cross-semantic merge, next to rounds 8-10)."""
    fams = [("purus", "Purus"), ("karen", "Karen"), ("bai", "Bai"), ("lalo", "Lalo"), ("burmish", "Burmish")]
    word = {n: load(RES / "families_iter" / n / "lingpy_word.json") for n, _ in fams}
    r8 = {n: load(RES / "families_iter" / n / "con_all.json") for n, _ in fams}
    if not any(word.values()):
        return

    def ms(x, dec=1, sd=True):
        if not x or x.get("mean") is None:
            return "--"
        return f"{x['mean']:.{dec}f}" + (f" ({x['sd']:.{dec}f})" if sd and x.get("sd") is not None else "")

    def mcell(n, tag, key, dec=1, sd=True):
        d = word.get(n)
        if not d or tag not in d["methods"]:
            return "--"
        return ms(d["methods"][tag]["mean"].get(key), dec, sd)

    def r8cell(n, key, dec=1, sd=True):
        return ms(r8[n]["mean"].get(key), dec, sd) if r8.get(n) else "--"

    methods = [("sca", "SCA"), ("lexstat", "LexStat"), ("lexstat_infomap", "LexStat + Infomap"), ("edit", "edit distance"), ("turchin", "Turchin")]
    tdef = {}
    for d in word.values():
        if d:
            tdef = {t: d["methods"][t]["default_threshold"] for t in d["methods"]}
            break
    lines = [r"\begin{tabular}{llrrrrr}", r"\toprule", r"measure & method & Purus & Karen & Bai & Lalo & Burmish \\", r"\midrule"]

    def row(label, method, cell):
        lines.append(f"{label} & {method} & " + " & ".join(cell(n) for n, _ in fams) + r" \\")

    first = True
    for tag, lab in methods:
        if tag not in tdef:
            continue
        row(r"B$^3$F" if first else "", f"{lab} ({tdef[tag]:.2f})", lambda n, t=tag: mcell(n, t, "default_f", 1, False))
        first = False
        if tag != "turchin":
            row("", f"{lab}, tuned on dev", lambda n, t=tag: mcell(n, t, "tuned_f"))
    row("", "every word its own set", lambda n: mcell(n, "singletons", "default_f", 1, False))
    row("", "one set per concept slot", lambda n: mcell(n, "slot", "default_f", 1, False))
    row("", "round 8, first stage (concept block)", lambda n: r8cell(n, "it0_bcubed_f", 1, False))
    row("", "round 8, second stage", lambda n: r8cell(n, "final_bcubed_f"))
    lines.append(r"\midrule")
    row("exact sets", "LexStat, tuned", lambda n: mcell(n, "lexstat", "tuned_exact_kept", 1, False))
    row("", "one set per concept slot", lambda n: mcell(n, "slot", "default_exact_kept", 1, False))
    row("", "round 8, second stage", lambda n: r8cell(n, "final_exact_kept", 1, False))
    lines.append(r"\midrule")
    row(r"pair F$_1$", "LexStat, tuned", lambda n: mcell(n, "lexstat", "tuned_pair_f1", 1, False))
    row("", "Turchin", lambda n: mcell(n, "turchin", "tuned_pair_f1", 1, False))
    row("", "one set per concept slot", lambda n: mcell(n, "slot", "default_pair_f1", 1, False))
    row("", "round 8, second stage", lambda n: r8cell(n, "final_pair_f1", 1, False))
    lines.append(r"\midrule")
    first = True
    for tag, lab in methods[:3]:
        if tag in tdef:
            row("words right" if first else "", f"{lab}, tuned", lambda n, t=tag: mcell(n, t, "tuned_word_acc"))
            first = False
    row("", "Turchin", lambda n: mcell(n, "turchin", "tuned_word_acc"))
    row("", "one set per concept slot", lambda n: mcell(n, "slot", "tuned_word_acc"))
    row("", "round 8, second stage", lambda n: r8cell(n, "final_word_acc"))
    row("", "gold sets", lambda n: r8cell(n, "gold_word_acc"))
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "lingpy_word.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    r11 = {"word": {n: {"gold_word_acc": word[n]["gold_word_acc"], "n_words": word[n]["n_words"],
                        "methods": {t: {k: word[n]["methods"][t]["mean"].get(k) for k in ("default_f", "tuned_f", "tuned_threshold", "tuned_exact_kept",
                                                                                           "tuned_pair_f1", "tuned_word_acc")}
                                    for t in word[n]["methods"]},
                        "round8": {k: r8[n]["mean"].get(k) for k in ("it0_bcubed_f", "final_bcubed_f", "final_exact_kept", "final_pair_f1", "final_word_acc")} if r8.get(n) else None}
                    for n, _ in fams if word.get(n)}}

    # ---- the morpheme level
    morph = {n: load(RES / "families_iter" / n / "lingpy_morpheme.json") for n in ("burmish", "karen")}
    if any(morph.values()):
        chains = [("morph_concept_all", "round-8 chain on the morpheme list"), ("morph_morpheme_same_all", "round 9"),
                  ("r10_morpheme_same_all", "round 10"), ("morph_morpheme_same_all_oracle_cross", "oracle: the new pairs by the gold")]
        runs = {(n, t): load(RES / "families_iter" / n / f"{t}.json") for n in morph for t, _ in chains}
        lines = [r"\begin{tabular}{llrrrrrrrr}", r"\toprule",
                 r" & & \multicolumn{5}{c}{Burmish} & \multicolumn{3}{c}{Karen} \\", r"\cmidrule(lr){3-7}\cmidrule(lr){8-10}",
                 r"method & threshold / merge & B$^3$F & exact & pair F$_1$ & morph.\ right & words right & B$^3$F & exact & words right \\", r"\midrule"]

        def cells(n, get):
            return [get(n, k) for k in (("f", "exact_kept", "pair_f1", "word_acc", "word_acc_first") if n == "burmish" else ("f", "exact_kept", "word_acc_first"))]

        for tag, lab in methods[:3]:
            for var, vlab in (("default", None), ("tuned", "tuned"), ("merged", "tuned, + merge")):
                def get(n, k, tag=tag, var=var):
                    d = morph.get(n)
                    if not d or tag not in d["methods"]:
                        return "--"
                    m = d["methods"][tag]["mean"]
                    key = f"{var}_pair_f1" if k == "pair_f1" else f"{var}_{k}"
                    return ms(m.get(key), 1, k == "f" and var != "default")
                anyd = next((d for d in morph.values() if d and tag in d["methods"]), None)
                if not anyd:
                    continue
                if var == "default":
                    lab2 = f"{anyd['methods'][tag]['default_threshold']:.2f}"
                else:
                    th = {n: morph[n]["methods"][tag]["mean"].get(f"{var}_threshold", {}).get("mean") for n in morph if morph.get(n)}
                    mg = {n: morph[n]["methods"][tag]["mean"].get(f"{var}_merge", {}).get("mean") for n in morph if morph.get(n)}
                    lab2 = vlab + " (" + ", ".join(f"{th[n]:.2f}" + (f" / {mg[n]:.2f}" if var == "merged" and mg.get(n) is not None else "") for n in th if th[n] is not None) + ")"
                lines.append(f"Partial, {lab} & {lab2} & " + " & ".join(cells("burmish", get) + cells("karen", get)) + r" \\")
        for tag, lab, var in (("singletons", "every morpheme its own set", "default"), ("singletons", "same morpheme of a language merged", "merged"),
                              ("slot", "one set per concept slot", "default")):
            def get(n, k, tag=tag, var=var):
                d = morph.get(n)
                if not d or tag not in d["methods"]:
                    return "--"
                m = d["methods"][tag]["mean"]
                return ms(m.get(f"{var}_pair_f1" if k == "pair_f1" else f"{var}_{k}"), 1, False)
            if any(d and tag in d["methods"] for d in morph.values()):
                mg = {n: morph[n]["methods"][tag]["mean"].get("merged_merge", {}).get("mean") for n in morph if morph.get(n)}
                lab2 = "--" if var == "default" else "m = " + ", ".join(f"{v:.2f}" for v in mg.values() if v is not None)
                lines.append(f"{lab} & {lab2} & " + " & ".join(cells("burmish", get) + cells("karen", get)) + r" \\")
        lines.append(r"\midrule")
        for t, lab in chains:
            def get(n, k, t=t):
                d = runs.get((n, t))
                if not d:
                    return "--"
                m = d["mean"]
                key = {"f": "final_bcubed_f", "exact_kept": "final_exact_kept", "pair_f1": "final_pair_f1", "word_acc": "final_word_acc",
                       "word_acc_first": "final_word_acc_first"}[k]
                return ms(m.get(key), 1, k == "f")
            lines.append(f"{lab} & -- & " + " & ".join(cells("burmish", get) + cells("karen", get)) + r" \\")

        def ggold(n, k):
            d = morph.get(n)
            if not d:
                return "--"
            return {"f": "--", "exact_kept": "--", "pair_f1": "--", "word_acc": ms(d["gold_word_acc"]), "word_acc_first": ms(d["gold_word_acc_first"])}[k]
        lines.append("gold groups & -- & " + " & ".join(cells("burmish", ggold) + cells("karen", ggold)) + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}"]
        (TAB / "lingpy_morpheme.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
        r11["morpheme"] = {n: {"gold_word_acc": morph[n]["gold_word_acc"], "gold_word_acc_first": morph[n]["gold_word_acc_first"],
                               "methods": {t: {k: morph[n]["methods"][t]["mean"].get(k) for k in
                                               ("default_f", "tuned_f", "tuned_threshold", "merged_f", "merged_threshold", "merged_merge",
                                                "tuned_exact_kept", "merged_exact_kept", "tuned_pair_f1", "merged_pair_f1", "tuned_word_acc",
                                                "merged_word_acc", "tuned_word_acc_first", "merged_word_acc_first", "merged_n_cross_slot_sets")}
                                           for t in morph[n]["methods"]}}
                           for n in morph if morph.get(n)}
    summary["round11"] = r11


def round12_tables(summary, suffix=""):
    """Round 12: SCA inside the chain (results/families_iter/<family>/sca_word[_sca|_s2none].json,
    sca_morpheme[_sca].json, results/protorom/sca_detectors.json): paper/tables/sca_word.tex (the five
    families at the word level: every first-stage variant, the round-11 partitions, the chains of rounds 8
    and 12), paper/tables/sca_morpheme.tex (Burmish and Karen at the morpheme level next to rounds 10 and
    11) and paper/tables/sca_protorom.tex (the round-4 detector on ProtoRom with the SCA distance)."""
    fams = [("purus", "Purus"), ("karen", "Karen"), ("bai", "Bai"), ("lalo", "Lalo"), ("burmish", "Burmish")]
    W = {n: load(RES / "families_iter" / n / f"sca_word{suffix}.json") for n, _ in fams}
    P = load(RES / "protorom" / f"sca_detectors{suffix}.json")
    if not any(W.values()) and not P:
        return
    WS = {n: load(RES / "families_iter" / n / f"sca_word_sca{suffix}.json") for n, _ in fams}
    WN = {n: load(RES / "families_iter" / n / f"sca_word_s2none{suffix}.json") for n, _ in fams}
    WA = {n: load(RES / "families_iter" / n / f"sca_word_sca_s2all{suffix}.json") for n, _ in fams}
    CS = {n: load(RES / "families_iter" / n / f"sca_word_cs1{suffix}.json") for n, _ in fams}
    r8 = {n: load(RES / "families_iter" / n / "con_all.json") for n, _ in fams}
    r11 = {n: load(RES / "families_iter" / n / "lingpy_word.json") for n, _ in fams}
    VLAB = {"surface": "surface", "nocrf": "+ PMI", "all": "+ CRF", "surface_sca": "surface + distances", "nocrf_sca": "+ PMI + distances",
            "all_sca": "+ CRF + distances", "sca": "SCA distance alone", "lexstat": "LexStat distance alone",
            "all_cs": "+ CRF, concept-slot negatives", "surface_sca_cs": "surface + distances, concept-slot negatives",
            "all_sca_cs": "+ CRF + distances, concept-slot negatives"}
    VORDER = ["surface", "nocrf", "all", "surface_sca", "nocrf_sca", "all_sca", "sca", "lexstat"]
    CSORDER = ["all_cs", "surface_sca_cs", "all_sca_cs"]

    def ms(x, dec=1, sd=True):
        if not x or x.get("mean") is None:
            return "--"
        return f"{x['mean']:.{dec}f}" + (f" ({x['sd']:.{dec}f})" if sd and x.get("sd") is not None else "")

    def s1(n, fs, key="f", sd=True, D=None):
        d = (W if D is None else D).get(n)
        if not d or fs not in d["mean"]["stage1"]:
            return "--"
        return ms(d["mean"]["stage1"][fs].get(key), 1, sd)

    def chain(D, n, key, dec=1, sd=True):
        d = D.get(n)
        return ms(d["mean"].get(key), dec, sd) if d else "--"

    def lp(n, tag, key, sd=False):
        d = r11.get(n)
        return ms(d["methods"][tag]["mean"].get(key), 1, sd) if d and tag in d["methods"] else "--"

    def chosen(n):
        d = W.get(n)
        if not d:
            return "--"
        c = sorted(((fs, k) for fs, k in d["mean"]["chosen"].items() if k), key=lambda x: -x[1])
        short = {"sca": "SCA", "lexstat": "LexStat", "surface_sca": "surface + dist.", "all_sca": "+ CRF + dist.", "nocrf_sca": "+ PMI + dist."}
        return ", ".join(f"{short.get(fs, VLAB.get(fs, fs))} ({k})" for fs, k in c)

    r12 = {"word": {}, "morpheme": {}, "protorom": None}
    if any(W.values()):
        variants = [fs for fs in VORDER if any(d and fs in d["mean"]["stage1"] for d in W.values())]
        lines = [r"\begin{tabular}{llrrrrr}", r"\toprule", r"measure & system & Purus & Karen & Bai & Lalo & Burmish \\", r"\midrule"]

        def row(label, system, cell):
            lines.append(f"{label} & {system} & " + " & ".join(cell(n) for n, _ in fams) + r" \\")
        first = True
        for fs in variants:
            row(r"first stage, B$^3$F" if first else "", VLAB[fs], lambda n, fs=fs: s1(n, fs))
            first = False
        for fs in CSORDER:
            if any(d and fs in d["mean"]["stage1"] for d in CS.values()):
                row("", VLAB[fs], lambda n, fs=fs: s1(n, fs, D=CS))
        row("", "SCA, UPGMA, no constraint (round 11)", lambda n: lp(n, "sca", "tuned_f"))
        row("", "LexStat, UPGMA, no constraint (round 11)", lambda n: lp(n, "lexstat", "tuned_f"))
        lines.append(r"\midrule")
        lines.append(r"\multicolumn{2}{l}{chosen on dev (re-splits)} & " + " & ".join(r"\multicolumn{1}{l}{" + chosen(n) + "}" for n, _ in fams) + r" \\")
        lines.append(r"\midrule")
        row(r"second stage, B$^3$F", "round 8", lambda n: chain(r8, n, "final_bcubed_f"))
        row("", "round 12, chosen first stage, distances in both stages", lambda n: chain(W, n, "final_bcubed_f"))
        row("", "round 12, SCA distance as the first stage", lambda n: chain(WS, n, "final_bcubed_f"))
        row("", "round 12, SCA first stage, round-8 probability in the second", lambda n: chain(WA, n, "final_bcubed_f"))
        row("", "round 12, chosen first stage, round-8 second stage", lambda n: chain(WN, n, "final_bcubed_f"))
        lines.append(r"\midrule")
        row("exact sets", "round 8", lambda n: chain(r8, n, "final_exact_kept", 1, False))
        row("", "round 12", lambda n: chain(W, n, "final_exact_kept", 1, False))
        row("", "round 12, SCA first stage", lambda n: chain(WS, n, "final_exact_kept", 1, False))
        row("", "round 12, SCA first stage, round-8 probability in the second", lambda n: chain(WA, n, "final_exact_kept", 1, False))
        row("", "SCA, UPGMA (round 11)", lambda n: lp(n, "sca", "tuned_exact_kept"))
        lines.append(r"\midrule")
        row(r"pair F$_1$", "round 8", lambda n: chain(r8, n, "final_pair_f1", 1, False))
        row("", "round 12", lambda n: chain(W, n, "final_pair_f1", 1, False))
        row("", "round 12, SCA first stage", lambda n: chain(WS, n, "final_pair_f1", 1, False))
        row("", "round 12, SCA first stage, round-8 probability in the second", lambda n: chain(WA, n, "final_pair_f1", 1, False))
        row("", "SCA, UPGMA (round 11)", lambda n: lp(n, "sca", "tuned_pair_f1"))
        lines.append(r"\midrule")
        row("words right", "round 8", lambda n: chain(r8, n, "final_word_acc"))
        row("", "round 12", lambda n: chain(W, n, "final_word_acc"))
        row("", "round 12, SCA first stage", lambda n: chain(WS, n, "final_word_acc"))
        row("", "round 12, SCA first stage, round-8 probability in the second", lambda n: chain(WA, n, "final_word_acc"))
        row("", "round 12, round-8 second stage", lambda n: chain(WN, n, "final_word_acc"))
        row("", "SCA, UPGMA (round 11)", lambda n: lp(n, "sca", "tuned_word_acc", True))
        row("", "gold sets", lambda n: chain(r8, n, "gold_word_acc"))
        lines += [r"\bottomrule", r"\end{tabular}"]
        (TAB / "sca_word.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
        for n, _ in fams:
            if W.get(n):
                keys = ("it0_bcubed_f", "final_bcubed_f", "final_exact_kept", "final_pair_f1", "final_word_acc", "gold_word_acc", "best_iter")
                r12["word"][n] = {"stage1": {fs: W[n]["mean"]["stage1"][fs] for fs in W[n]["mean"]["stage1"]}, "chosen": W[n]["mean"]["chosen"],
                                  "round12": {k: W[n]["mean"].get(k) for k in keys},
                                  "sca_first": {k: WS[n]["mean"].get(k) for k in keys} if WS.get(n) else None,
                                  "s2none": {k: WN[n]["mean"].get(k) for k in keys} if WN.get(n) else None,
                                  "s2all": {k: WA[n]["mean"].get(k) for k in keys} if WA.get(n) else None,
                                  "stage1_cs": {fs: CS[n]["mean"]["stage1"][fs] for fs in CS[n]["mean"]["stage1"]} if CS.get(n) else None,
                                  "round8": {k: r8[n]["mean"].get(k) for k in keys} if r8.get(n) else None,
                                  "round11_sca": {k: r11[n]["methods"]["sca"]["mean"].get(k) for k in ("tuned_f", "tuned_exact_kept", "tuned_pair_f1", "tuned_word_acc")} if r11.get(n) else None,
                                  "dist": W[n].get("dist"), "seconds": W[n].get("seconds")}

    # ---- the morpheme level
    M = {n: load(RES / "families_iter" / n / f"sca_morpheme{suffix}.json") for n in ("burmish", "karen")}
    if any(M.values()):
        MS = {n: load(RES / "families_iter" / n / f"sca_morpheme_sca{suffix}.json") for n in M}
        MA = {n: load(RES / "families_iter" / n / f"sca_morpheme_sca_s2all{suffix}.json") for n in M}
        r10 = {n: load(RES / "families_iter" / n / "r10_morpheme_same_all.json") for n in M}
        lm = {n: load(RES / "families_iter" / n / "lingpy_morpheme.json") for n in M}
        lines = [r"\begin{tabular}{lrrrrrrrr}", r"\toprule",
                 r" & \multicolumn{5}{c}{Burmish} & \multicolumn{3}{c}{Karen} \\", r"\cmidrule(lr){2-6}\cmidrule(lr){7-9}",
                 r"system & B$^3$F & exact & pair F$_1$ & morph.\ right & words right & B$^3$F & exact & words right \\", r"\midrule"]
        KEYS = {"burmish": ("f", "exact", "pair_f1", "word_acc", "word_acc_first"), "karen": ("f", "exact", "word_acc_first")}

        def cells(get):
            return [get(n, k) for n in ("burmish", "karen") for k in KEYS[n]]

        def s1m(n, k, fs):
            d = M.get(n)
            if not d or fs not in d["mean"]["stage1"]:
                return "--"
            m = d["mean"]["stage1"][fs]
            return {"f": ms(m.get("f")), "exact": ms(m.get("exact_kept"), 1, False), "pair_f1": ms(m.get("pair_f1"), 1, False),
                    "word_acc": "--", "word_acc_first": "--"}[k]

        def fin(D, n, k):
            d = D.get(n)
            if not d:
                return "--"
            m = d["mean"]
            return {"f": ms(m.get("final_bcubed_f")), "exact": ms(m.get("final_exact_kept"), 1, False), "pair_f1": ms(m.get("final_pair_f1"), 1, False),
                    "word_acc": ms(m.get("final_word_acc")), "word_acc_first": ms(m.get("final_word_acc_first"))}[k]

        def partial(n, k, tag, var):
            d = lm.get(n)
            if not d or tag not in d["methods"]:
                return "--"
            m = d["methods"][tag]["mean"]
            return {"f": ms(m.get(f"{var}_f")), "exact": ms(m.get(f"{var}_exact_kept"), 1, False), "pair_f1": ms(m.get(f"{var}_pair_f1"), 1, False),
                    "word_acc": ms(m.get(f"{var}_word_acc")), "word_acc_first": ms(m.get(f"{var}_word_acc_first"))}[k]

        def gold(n, k):
            d = M.get(n)
            if not d:
                return "--"
            return {"word_acc": ms(d["mean"].get("gold_word_acc")), "word_acc_first": ms(d["mean"].get("gold_word_acc_first"))}.get(k, "--")
        variants = [fs for fs in VORDER if any(d and fs in d["mean"]["stage1"] for d in M.values())]
        for fs in variants:
            lines.append(f"first stage, {VLAB[fs]} & " + " & ".join(cells(lambda n, k, fs=fs: s1m(n, k, fs))) + r" \\")
        lines.append(r"\midrule")
        lines.append("round 10 & " + " & ".join(cells(lambda n, k: fin(r10, n, k))) + r" \\")
        lines.append("Partial, LexStat + merge (round 11) & " + " & ".join(cells(lambda n, k: partial(n, k, "lexstat", "merged"))) + r" \\")
        lines.append("Partial, LexStat + Infomap (round 11) & " + " & ".join(cells(lambda n, k: partial(n, k, "lexstat_infomap", "tuned"))) + r" \\")
        lines.append("round 12, chosen first stage, distances in both stages & " + " & ".join(cells(lambda n, k: fin(M, n, k))) + r" \\")
        lines.append("round 12, SCA distance as the first stage & " + " & ".join(cells(lambda n, k: fin(MS, n, k))) + r" \\")
        lines.append("round 12, SCA first stage, round-8 probability in the second & " + " & ".join(cells(lambda n, k: fin(MA, n, k))) + r" \\")
        lines.append("gold groups & " + " & ".join(cells(gold)) + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}"]
        (TAB / "sca_morpheme.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
        keys = ("it0_bcubed_f", "final_bcubed_f", "final_exact_kept", "final_pair_f1", "final_word_acc", "final_word_acc_first", "gold_word_acc",
                "gold_word_acc_first", "best_iter")
        for n in M:
            if M.get(n):
                r12["morpheme"][n] = {"stage1": M[n]["mean"]["stage1"], "chosen": M[n]["mean"]["chosen"], "round12": {k: M[n]["mean"].get(k) for k in keys},
                                      "sca_first": {k: MS[n]["mean"].get(k) for k in keys} if MS.get(n) else None,
                                      "s2all": {k: MA[n]["mean"].get(k) for k in keys} if MA.get(n) else None,
                                      "round10": {k: r10[n]["mean"].get(k) for k in keys} if r10.get(n) else None,
                                      "pairs_by_kind": M[n]["mean"].get("pairs_by_kind"), "dist": M[n].get("dist"), "seconds": M[n].get("seconds")}

    # ---- ProtoRom: the round-4 detector with the SCA distance
    if P:
        r4 = load(RES / "protorom" / "cognates.json")
        lines = [r"\begin{tabular}{llrrrrrrr}", r"\toprule",
                 r"round & features & threshold & dev B$^3$F & test B$^3$F & P & R & exact & pair F$_1$ \\", r"\midrule"]

        def prow(rnd, lab, res):
            lines.append(f"{rnd} & {lab} & {res['threshold_cluster']:.2f} & {res['dev']['clustering']['f']:.1f} & {res['test']['clustering']['f']:.1f} & "
                         f"{res['test']['clustering']['p']:.1f} & {res['test']['clustering']['r']:.1f} & {res['test']['clustering']['exact_sets']:.1f} & "
                         f"{res['test']['pairwise']['f1']:.1f} \\\\")
        if r4:
            for fs in ("surface", "nocrf", "all"):
                if fs in r4["detectors"]:
                    prow("4", VLAB[fs], r4["detectors"][fs])
            lines.append(r"\midrule")
        for fs in VORDER:
            if fs in P["detectors"]:
                prow("12", VLAB[fs], P["detectors"][fs])
        chains = [("7", "round-7 chain on the + CRF first stage", "_nb5_dbl"), ("12", "round-7 chain on the SCA first stage", "_sca_nb5_dbl")]
        chain_rows = {}
        for rnd, lab, tag in chains:
            dv = load(RES / "protorom_iter" / f"reassemble_dev{tag}.json")
            ts = load(RES / "protorom_iter" / f"reassemble_test{tag}.json")
            if not (dv and ts):
                continue
            hd, ht = dv["iterations"][dv["best_iter"]], ts["iterations"][ts["best_iter"]]
            chain_rows[tag] = {"dev_f": hd["bcubed_f"], "test_f": ht["bcubed_f"], "test_p": ht["bcubed_p"], "test_r": ht["bcubed_r"], "exact": ht["exact_sets"],
                               "pair_f1": ht["pairwise"]["f1"], "word_acc": ht["word_acc"], "it0_f": ts["iterations"][0]["bcubed_f"],
                               "it0_word_acc": ts["iterations"][0]["word_acc"], "best_iter": ts["best_iter"], "dev_word_acc": hd["word_acc"],
                               "mixed_sets_pct": ht["mixed_sets_pct"], "n_doublet_sets": ht.get("n_doublet_sets")}
            c = chain_rows[tag]
            if len(chain_rows) == 1:
                lines.append(r"\midrule")
            lines.append(f"{rnd} & {lab} & -- & {c['dev_f']:.1f} & {c['test_f']:.1f} & {c['test_p']:.1f} & {c['test_r']:.1f} & {c['exact']:.1f} & {c['pair_f1']:.1f} \\\\")
        lines += [r"\bottomrule", r"\end{tabular}"]
        (TAB / "sca_protorom.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
        r12["protorom_chain"] = chain_rows
        r12["protorom"] = {fs: {"threshold": v["threshold_cluster"], "dev_f": v["dev"]["clustering"]["f"], "test_f": v["test"]["clustering"]["f"],
                                "test_p": v["test"]["clustering"]["p"], "test_r": v["test"]["clustering"]["r"], "exact": v["test"]["clustering"]["exact_sets"],
                                "pair_f1": v["test"]["pairwise"]["f1"], "candidate_recall": v["test"]["pairwise"]["candidate_recall"],
                                "train_seconds": v["train_seconds"]} for fs, v in P["detectors"].items()}
        if r4:
            r12["protorom_round4"] = {fs: {"threshold": v["threshold_cluster"], "test_f": v["test"]["clustering"]["f"], "pair_f1": v["test"]["pairwise"]["f1"]}
                                      for fs, v in r4["detectors"].items()}
    summary["round12"] = r12


def main():
    summary = {}
    cognates_table(summary)
    regularity_table(summary)
    p2d_table(summary)
    iteration_table(summary)
    iteration_figure(summary)
    reassembly_table(summary)
    round7_tables(summary)
    round8_tables(summary)
    round9_tables(summary)
    round10_tables(summary)
    round11_tables(summary)
    round12_tables(summary)
    fam = load(RES / "families" / "summary.json")
    if fam:
        summary["families"] = {n: {k: {"bcfs": round(s["bcfs"]["mean"], 3), "acc": round(s["acc"]["mean"], 1)}
                                   for k, s in f["systems"].items()} | {"published_svm": fam["published_bcubed"].get(n, {}).get("svm")}
                               for n, f in fam["families"].items()}
    (RES / "protorom" / "round4_summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
