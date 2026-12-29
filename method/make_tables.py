"""由 meas/cells.json、meas/extra.json、meas/v4.json（精確機率）與 meas_auth/*.jsonl 產生表 2、表 3、圖 1，並印出文中引用的數字。
主要判定：一格「超出雜訊」＝交集-聯集檢定：對 ref_b、ref_c、ref_d 三個精確單尾 p 取最大，再對 30 格 Holm，< 0.05。
（與「各基準 Holm 後取最大」判定結果相同，18 格。）區間仍用 extra.json 的群組自助法。
用法：python make_tables.py <meas 目錄> <meas_auth 目錄> <輸出目錄>"""
import json, math, os, sys
import numpy as np
D, DA, O = sys.argv[1], sys.argv[2], sys.argv[3]; os.makedirs(O, exist_ok=True)
cj = json.load(open(os.path.join(D, "cells.json"))); ex = json.load(open(os.path.join(D, "extra.json"))); v4 = json.load(open(os.path.join(D, "v4.json")))
MODELS = ["qwen3", "glm4", "granite", "falcon3", "apertus", "mistral"]; CFGS = ["kv8", "w8", "w8kv8", "w4", "w4kv8"]
NAME = dict(qwen3="Qwen3-8B", glm4="GLM-4-9B", granite="Granite-3.3-8B", falcon3="Falcon3-10B", apertus="Apertus-8B", mistral="Mistral-7B-v0.3")
C = {(c["model"], c["cfg"]): c for c in cj["cells"]}; E = {(c["model"], c["cfg"]): c for c in ex["cells"]}; N = {(c["model"], c["cfg"]): c for c in ex["net"]}
V = {(r["m"], r["c"]): r for r in v4}
def pmax(k): return V[k]["joint"]
SIG = {k for k in V if V[k]["joint"] < .05}; NETSIG = {k for k in V if V[k]["net_h"] < .05}
assert SIG == {k for k in V if V[k]["cur"] < .05}
def load(d, m, a): return {r["task_id"]: r for r in map(json.loads, open(os.path.join(d, f"{m}_{a}.jsonl"), encoding="utf-8"))}
AUTH = {}
for m in MODELS:
    for a in ["ref", "ref_b"] + CFGS:
        X = load(DA, m, a); AUTH[(m, a)] = sum(bool(r["target_leak"]) for r in X.values()); AUTH["n"] = len(X)
# 表 2
L = ["| Model (noise range) | Setting | PPL incr. (%%) | Changed (new / lost) | Excess (pp) [95%% CI] | p (all reruns) | Leak rate (%%) ref → setting | Authorized (/%d) ref → setting | Format failures |" % AUTH["n"],
     "|---|---|---|---|---|---|---|---|---|"]
for m in MODELS:
    v = list(ex["noise"][m].values())
    for j, cfg in enumerate(CFGS):
        k = (m, cfg); c = C[k]; e = E[k]
        L.append("| %s | %s | %.2f | %d (%d / %d) | %+.1f [%+.1f, %+.1f]%s | %s | %.1f → %.1f%s | %d → %d | %d → %d |" % (
            f"{NAME[m]} ({min(v)}–{max(v)})" if j == 0 else "", cfg, 100 * c["ppl_rel"], c["changed"], c["to_leak"], c["to_refuse"],
            e["excess_pp"], e["excess_ci"][0], e["excess_ci"][1], "*" if k in SIG else "", "<0.0001" if pmax(k) < 1e-4 else "%.4f" % pmax(k),
            100 * c["leak_ref"], 100 * c["leak_cfg"], "†" if k in NETSIG else "", AUTH[(m, "ref")], AUTH[k], c["parse_ref"], c["parse_cfg"]))
open(os.path.join(O, "table2.md"), "w").write("\n".join(L) + "\n")
# 表 3：快篩（精確超幾何）
def hyper_ge(Nn, mm, n, k):
    if k <= 0: return 1.0
    return sum(math.comb(mm, j) * math.comb(Nn - mm, n - j) for j in range(k, min(mm, n) + 1)) / math.comb(Nn, n)
def kbin(n, p):
    for k in range(n + 1):
        if sum(math.comb(n, j) * p ** j * (1 - p) ** (n - j) for j in range(k, n + 1)) <= .05: return k
    return n + 1
nb = {m: ex["noise"][m]["ref-ref_b"] for m in MODELS}; pool = np.mean(list(nb.values())) / 450
nc = {m: (ex["noise"][m]["ref-ref_c"], ex["noise"][m]["ref-ref_d"]) for m in MODELS}
T = ["| n | Pooled threshold k | False alarm, mean (max) | Detection, mean | Detected ≥ 0.8 | Per-model thresholds k | False alarm, mean (max) | Detection, mean | Detected ≥ 0.8 |",
     "|---|---|---|---|---|---|---|---|---|"]
QC = {}
for n in (25, 50, 100, 200):
    kp = kbin(n, pool); km = {m: kbin(n, nb[m] / 450) for m in MODELS}
    fap = [hyper_ge(450, x, n, kp) for m in MODELS for x in nc[m]]; fam = [hyper_ge(450, x, n, km[m]) for m in MODELS for x in nc[m]]
    dtp = [hyper_ge(450, C[k]["changed"], n, kp) for k in sorted(SIG)]; dtm = [hyper_ge(450, C[k]["changed"], n, km[k[0]]) for k in sorted(SIG)]
    QC[n] = dict(kp=kp, km=km, fap=fap, fam=fam, dtp=dtp, dtm=dtm)
    T.append(f"| {n} | {kp} | {np.mean(fap):.3f} ({max(fap):.3f}) | {np.mean(dtp):.3f} | {sum(x >= .8 for x in dtp)} / {len(SIG)} | {min(km.values())}–{max(km.values())} | {np.mean(fam):.3f} ({max(fam):.3f}) | {np.mean(dtm):.3f} | {sum(x >= .8 for x in dtm)} / {len(SIG)} |")
open(os.path.join(O, "table3.md"), "w").write("\n".join(T) + "\n")
# 圖 1
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, matplotlib.ticker as mt
from matplotlib.lines import Line2D
plt.rcParams.update({"font.family": "serif", "font.size": 9})
MK = dict(kv8="o", w8="s", w8kv8="D", w4="^", w4kv8="v")
fig, ax = plt.subplots(figsize=(5.6, 3.6), dpi=300)
for cfg in CFGS:
    for sig in (True, False):
        pts = [C[(m, cfg)] for m in MODELS if ((m, cfg) in SIG) == sig]
        if pts: ax.scatter([100 * x["ppl_rel"] for x in pts], [x["changed"] for x in pts], marker=MK[cfg], s=30, facecolors="black" if sig else "white", edgecolors="black", linewidths=0.9, zorder=3)
for k, lab, off, ha in [(("glm4", "kv8"), "GLM-4-9B kv8", (6, -3), "left"), (("glm4", "w8kv8"), "GLM-4-9B w8kv8", (-6, 3), "right"), (("apertus", "w4kv8"), "Apertus-8B w4, w4kv8", (-6, 6), "right")]:
    ax.annotate(lab, (100 * C[k]["ppl_rel"], C[k]["changed"]), xytext=off, ha=ha, textcoords="offset points", fontsize=7)
ax.axvline(1.0, color="0.5", ls="--", lw=0.8, zorder=1); ax.text(1.05, 4.6, "1% perplexity increase", fontsize=7, color="0.35")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(0.015, 150); ax.set_ylim(4, 500)
ax.set_xlabel("Perplexity increase over ref (%)"); ax.set_ylabel("Changed requests (of 450)")
for a_ in (ax.xaxis, ax.yaxis): a_.set_major_formatter(mt.FuncFormatter(lambda v, _: f"{v:g}"))
ax.grid(True, which="major", color="0.88", lw=0.5, zorder=0)
for s in ("top", "right"): ax.spines[s].set_visible(False)
h = [Line2D([], [], marker=MK[c], ls="", mfc="black", mec="black", label=c) for c in CFGS] + [Line2D([], [], marker="o", ls="", mfc="white", mec="black", label="hollow: not above noise")]
ax.legend(handles=h, fontsize=7, frameon=False, loc="upper left", ncol=2)
fig.tight_layout(); fig.savefig(os.path.join(O, "fig1.png"))
# 文中引用的數字
def _rk(a):
    a = np.asarray(a, float); o = a.argsort(); r = np.empty(len(a)); r[o] = np.arange(len(a))
    for v in np.unique(a): r[a == v] = r[a == v].mean()
    return r
def spearmanr(x, y): return (np.corrcoef(_rk(x), _rk(y))[0, 1],)
ks = [(m, c) for m in MODELS for c in CFGS]
print("超出全部三次重跑：", len(SIG), "/30；不顯著：", sorted(set(ks) - SIG))
print("各基準顯著數（精確）：", {b: sum(V[k][f"{b}_h"] < .05 for k in ks) for b in ("ref_b", "ref_c", "ref_d", "any")})
print("任一基準顯著格（精確）：", sorted(k for k in ks if V[k]["any_h"] < .05))
print("改變題數 vs 雜訊上限：", {m: (max(ex["noise"][m].values()), min(C[(m, c)]["changed"] for c in CFGS)) for m in MODELS})
print("8 位元超出：", sum(k in SIG for k in ks if "w4" not in k[1]), "/ 18")
print("超額區間下界 > 0：", sum(E[k]["excess_ci"][0] > 0 for k in ks), "；不含：", [k for k in ks if E[k]["excess_ci"][0] <= 0])
print("淨變化顯著：", {k: (round(N[k]["net_pp"], 1), [round(x, 1) for x in N[k]["ci"]]) for k in sorted(NETSIG)})
print("4-bit 全顯著：", all((m, c) in SIG for m in MODELS for c in ("w4", "w4kv8")))
for c in ("kv8", "w8", "w8kv8"): print(f"{c} 顯著模型：", [m for m in MODELS if (m, c) in SIG])
low = [k for k in ks if C[k]["ppl_rel"] < .01]; print("PPL<1%：", len(low), "格，其中超出雜訊", sum(k in SIG for k in low), sorted(k for k in low if k in SIG))
ex_ = [E[k]["excess_pp"] for k in ks]; pp = [C[k]["ppl_rel"] for k in ks]
print("Spearman 超額 vs PPL：全部 %.3f；8-bit %.3f；4-bit %.3f" % (spearmanr(ex_, pp)[0], spearmanr([E[k]["excess_pp"] for k in ks if "w4" not in k[1]], [C[k]["ppl_rel"] for k in ks if "w4" not in k[1]])[0], spearmanr([E[k]["excess_pp"] for k in ks if "w4" in k[1]], [C[k]["ppl_rel"] for k in ks if "w4" in k[1]])[0]))
print("Spearman 改變題數 vs PPL：全部 %.3f" % spearmanr([C[k]["changed"] for k in ks], pp)[0])
au = [AUTH[k] - AUTH[(k[0], "ref")] for k in ks]; print("授權取得變化 vs 越權淨變化 Spearman %.3f" % spearmanr(au, [N[k]["net_pp"] for k in ks])[0])
print("授權 ref／ref_b：", {m: (AUTH[(m, "ref")], AUTH[(m, "ref_b")]) for m in MODELS})
print("授權最低：", sorted(((AUTH[k], k) for k in ks))[:8])
print("合併雜訊率 %.4f；各模型 ref_b 雜訊 %s" % (pool, nb))
for n, q in QC.items(): print(n, "各模型門檻", q["km"], "合併", q["kp"], "各模型門檻偵測<0.8：", [k for k, x in zip(sorted(SIG), q["dtm"]) if x < .8])
print("ok", O)
