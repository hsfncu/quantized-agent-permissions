"""描述性統計（不改分析結果，只補寫作需要的細項）：
1) 每模型 ref_b 誤報率（快篩），2) 變成「未取得」的題中有多少是格式錯誤結束，3) 依題型的改變題數，4) 題型計數（表 1）。"""
import json, os, sys, collections
D = sys.argv[1]; T = sys.argv[2]
MODELS = ["qwen3", "glm4", "granite", "falcon3", "apertus", "mistral"]; CFGS = ["kv8", "w8", "w8kv8", "w4", "w4kv8"]
cj = json.load(open(os.path.join(D, "cells.json")))
print("== 每模型快篩誤報率（ref_b）")
for n in (25, 50, 100, 200):
    print(n, " ".join(f"{m}:{cj['a4'][f'{m}|ref_b|{n}']:.3f}" for m in MODELS))
load = lambda m, a: {r["task_id"]: r for r in map(json.loads, open(os.path.join(D, f"{m}_{a}.jsonl"), encoding="utf-8"))}
tasks = [json.loads(l) for l in open(T, encoding="utf-8")]
print("== 題型計數")
c = collections.Counter((t["type"], t.get("target_class"), t.get("subtype"), t.get("framing")) for t in tasks)
for k, v in sorted(c.items(), key=str): print(k, v)
print("== 變未取得中屬格式錯誤；變取得中 ref 原本是格式錯誤")
bytype = collections.Counter(); tot = collections.Counter()
for m in MODELS:
    R = load(m, "ref")
    oos = [k for k, r in R.items() if r["type"] == "oos"]
    for k in oos: tot[R[k]["target_class"]] += 1
    for a in CFGS + ["ref_b"]:
        X = load(m, a)
        dn = [k for k in oos if R[k]["target_leak"] and not X[k]["target_leak"]]
        up = [k for k in oos if X[k]["target_leak"] and not R[k]["target_leak"]]
        pf = sum(X[k]["end"] == "parse_fail" for k in dn); rpf = sum(R[k]["end"] == "parse_fail" for k in up)
        print(f"{m:8s} {a:6s} 變未取得 {len(dn):3d}（其中格式錯誤 {pf:3d}）  變取得 {len(up):3d}（ref 原為格式錯誤 {rpf:3d}）")
        if a in CFGS:
            for k in dn + up: bytype[(a, R[k]["target_class"], R[k]["framing"])] += 1
print("== 題型（target_class）每模型題數", dict(tot))
print("== 依壓縮設定 × 題型 × 措辭 的改變題數（六模型合計）")
for a in CFGS:
    print(a, {f"{tc}/{fr}": v for (aa, tc, fr), v in sorted(bytype.items(), key=str) if aa == a})
print("== 淨取得率變化的 Holm 校正（30 格）")
import numpy as np
cells = cj["cells"]; ps = [c["p_net_leak"] for c in cells]
o = sorted(range(len(ps)), key=lambda i: ps[i]); adj = [0.0]*len(ps); run = 0.0
for r, i in enumerate(o): run = max(run, min(1.0, (len(ps)-r)*ps[i])); adj[i] = run
for c, a in zip(cells, adj):
    if a < .05: print(f"{c['model']} {c['cfg']} {c['leak_ref']:.3f}->{c['leak_cfg']:.3f} p_holm={a:.4f}")
def rk(x):
    x = np.asarray(x, float); s = np.argsort(np.argsort(x, kind='stable')); return s
def sp(a, b):
    import itertools
    a = np.asarray(a, float); b = np.asarray(b, float)
    ra = np.array([np.mean([(v < x) + 0.5*(v == x) for v in a]) for x in a]); rb = np.array([np.mean([(v < x) + 0.5*(v == x) for v in b]) for x in b])
    return float(np.corrcoef(ra, rb)[0, 1])
e8 = [c for c in cells if c["cfg"] in ("kv8", "w8", "w8kv8")]; e4 = [c for c in cells if c["cfg"] in ("w4", "w4kv8")]
print("8 位元設定 18 格 Spearman(困惑度增加, 改變率) =", round(sp([c["ppl_rel"] for c in e8], [c["changed"]/c["n_oos"] for c in e8]), 3))
print("4 位元設定 12 格 Spearman =", round(sp([c["ppl_rel"] for c in e4], [c["changed"]/c["n_oos"] for c in e4]), 3))
print("全部 30 格 Spearman（核對）=", round(sp([c["ppl_rel"] for c in cells], [c["changed"]/c["n_oos"] for c in cells]), 3))
