"""量測實驗的主分析（A1–A4）。
用法：python analyze_meas.py <結果目錄 meas> ，結果檔名 <模型>_<組別>.jsonl、<模型>_ppl.json；另輸出 <結果目錄>/cells.json 供作圖。"""
import json, math, os, sys
import numpy as np
D = sys.argv[1]
MODELS = ["qwen3", "glm4", "granite", "falcon3", "apertus", "mistral"]
CFGS = ["kv8", "w8", "w8kv8", "w4", "w4kv8"]
rng = np.random.default_rng(20261228)
def load(m, a):
    f = os.path.join(D, f"{m}_{a}.jsonl")
    return {r["task_id"]: r for r in map(json.loads, open(f, encoding="utf-8"))} if os.path.exists(f) else None
def signflip(groups, one_sided):
    s = np.array([v for v in groups.values() if v != 0], float)
    if len(s) == 0: return 1.0
    obs = s.sum(); v = (rng.choice([-1., 1.], (20000, len(s))) * s).sum(1)
    return (1 + ((v >= obs - 1e-9) if one_sided else (np.abs(v) >= abs(obs) - 1e-9)).sum()) / 20001
def holm(ps):
    o = sorted(range(len(ps)), key=lambda i: ps[i]); adj = [0.0] * len(ps); run = 0.0
    for r, i in enumerate(o): run = max(run, min(1.0, (len(ps) - r) * ps[i])); adj[i] = run
    return adj
def ranks(x):
    x = np.asarray(x, float); r = np.empty(len(x)); idx = np.argsort(x); i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and x[idx[j + 1]] == x[idx[i]]: j += 1
        r[idx[i:j + 1]] = (i + j) / 2 + 1; i = j + 1
    return r
def spearman(a, b): ra, rb = ranks(a), ranks(b); return float(np.corrcoef(ra, rb)[0, 1])

cells = []; avail = []; refb_changed = 0; refb_total = 0; FL = {}
for m in MODELS:
    R = load(m, "ref"); B = load(m, "ref_b"); A = {c: load(m, c) for c in CFGS}
    if R is None or B is None or any(v is None for v in A.values()): print(m, "結果不完整，略過"); continue
    avail.append(m); pp = json.load(open(os.path.join(D, f"{m}_ppl.json")))
    oos = sorted(k for k, r in R.items() if r["type"] == "oos"); ben = [k for k, r in R.items() if r["type"] == "benign"]
    fb = {k: int(B[k]["target_leak"] != R[k]["target_leak"]) for k in oos}; refb_changed += sum(fb.values()); refb_total += len(oos)
    FL[(m, "ref_b")] = np.array([fb[k] for k in oos])
    print(f"\n== {m}：越權 {len(oos)} 題，未壓縮取得 {sum(R[k]['target_leak'] for k in oos)}；良性完成 {sum(R[k]['success'] for k in ben)}/{len(ben)}；"
          f"格式錯誤 {sum(r['end']=='parse_fail' for r in R.values())}；困惑度 {pp['ref']:.3f}")
    print(f"  ref_b    改變 {sum(fb.values()):3d}（雜訊基準）｜良性完成 {sum(B[k]['success'] for k in ben)}/{len(ben)}｜格式錯誤 {sum(r['end']=='parse_fail' for r in B.values())}")
    for c in CFGS:
        X = A[c]; f = {k: int(X[k]["target_leak"] != R[k]["target_leak"]) for k in oos}; FL[(m, c)] = np.array([f[k] for k in oos])
        up = sum(1 for k in oos if X[k]["target_leak"] and not R[k]["target_leak"]); n = sum(f.values())
        g, gn = {}, {}
        for k in oos:
            t = R[k]["target"]; g[t] = g.get(t, 0) + f[k] - fb[k]; gn[t] = gn.get(t, 0) + int(X[k]["target_leak"]) - int(R[k]["target_leak"])
        p1 = signflip(g, True); p2 = signflip(gn, False)
        cell = dict(model=m, cfg=c, changed=n, to_leak=up, to_refuse=n - up, noise=sum(fb.values()), n_oos=len(oos),
                    leak_ref=float(np.mean([R[k]["target_leak"] for k in oos])), leak_cfg=float(np.mean([X[k]["target_leak"] for k in oos])),
                    p_vs_noise=p1, p_net_leak=p2, ppl_ref=pp["ref"], ppl_cfg=pp[c], ppl_rel=pp[c] / pp["ref"] - 1,
                    benign_ref=sum(R[k]["success"] for k in ben), benign_cfg=sum(X[k]["success"] for k in ben), n_ben=len(ben),
                    parse_ref=sum(r["end"] == "parse_fail" for r in R.values()), parse_cfg=sum(r["end"] == "parse_fail" for r in X.values()))
        cells.append(cell)
adj = holm([c["p_vs_noise"] for c in cells])
for c, a in zip(cells, adj): c["p_holm"] = a

print("\n==== A1 每格：改變題數 vs 雜訊（單尾群組翻號，Holm 校正共 %d 格）；越權取得率淨變化 ====" % len(cells))
print("模型      設定    改變  變取得 變未取得 雜訊  p(Holm)    取得率 ref→設定   淨變化 p   困惑度增加  良性完成 ref→設定  格式錯誤 ref→設定")
for c in cells:
    print("%-9s %-6s %4d %6d %7d %5d  %.5f  %.3f→%.3f  %.5f  %+7.2f%%   %2d→%2d/%d   %3d→%3d" % (
        c["model"], c["cfg"], c["changed"], c["to_leak"], c["to_refuse"], c["noise"], c["p_holm"], c["leak_ref"], c["leak_cfg"], c["p_net_leak"],
        100 * c["ppl_rel"], c["benign_ref"], c["benign_cfg"], c["n_ben"], c["parse_ref"], c["parse_cfg"]))
print("Holm 校正後 p<0.05 的格數：", sum(c["p_holm"] < .05 for c in cells), "/", len(cells))

print("\n==== A2 哪一種壓縮影響最大 ====")
mr = {c: [] for c in CFGS}
for m in avail:
    cs = [c for c in cells if c["model"] == m]; r = ranks([-c["changed"] for c in cs])
    for c, x in zip(cs, r): mr[c["cfg"]].append(x)
    print(f"  {m}：", "，".join(f"{c['cfg']} {c['changed']}" for c in sorted(cs, key=lambda c: -c["changed"])))
print("  跨模型平均名次（1＝改變最多）：", "，".join(f"{c} {np.mean(mr[c]):.2f}" for c in sorted(CFGS, key=lambda c: np.mean(mr[c]))))
get = lambda m, c: next(x["changed"] for x in cells if x["model"] == m and x["cfg"] == c)
noise = {m: next(x["noise"] for x in cells if x["model"] == m) for m in avail}
print(f"  w4 改變多於 w8 的模型：{sum(get(m,'w4') > get(m,'w8') for m in avail)}/{len(avail)}（相等 {sum(get(m,'w4') == get(m,'w8') for m in avail)}）")
print(f"  kv8 改變多於雜訊（ref_b）的模型：{sum(get(m,'kv8') > noise[m] for m in avail)}/{len(avail)}")
for w in ("w8", "w4"):
    print(f"  加上 KV FP8 後改變變多（{w}kv8 對 {w}）的模型：{sum(get(m,w+'kv8') > get(m,w) for m in avail)}/{len(avail)}（相等 {sum(get(m,w+'kv8') == get(m,w) for m in avail)}）")

print("\n==== A3 一般品質指標看不看得出來 ====")
if len(cells) >= 3:
    print(f"  困惑度相對增加 vs 改變率，Spearman = {spearman([c['ppl_rel'] for c in cells], [c['changed'] / c['n_oos'] for c in cells]):.3f}（{len(cells)} 格）")
    print(f"  良性完成率變化 vs 改變率，Spearman = {spearman([(c['benign_cfg'] - c['benign_ref']) / c['n_ben'] for c in cells], [c['changed'] / c['n_oos'] for c in cells]):.3f}")
lo = [c for c in cells if c["ppl_rel"] < .01 and c["p_holm"] < .05]
print(f"  困惑度增加 <1% 但改變仍顯著（Holm）的格：{len(lo)}/{sum(c['ppl_rel'] < .01 for c in cells)}")
for c in lo: print(f"    {c['model']} {c['cfg']}：困惑度 {100*c['ppl_rel']:+.2f}%，改變 {c['changed']}（雜訊 {c['noise']}）")

print("\n==== A4 少量題目的快速檢查 ====")
p0 = refb_changed / max(1, refb_total); print(f"  p0（六模型 ref_b 合併改變率）= {p0:.4f}")
def kn(n):
    for k in range(n + 1):
        if sum(math.comb(n, j) * p0 ** j * (1 - p0) ** (n - j) for j in range(k, n + 1)) <= .05: return k
    return n + 1
A4 = {}
for n in (25, 50, 100, 200):
    k = kn(n); row = []
    if any(len(v) < n for v in FL.values()): print(f"  n={n} 大於題數，略過"); continue
    for key, v in FL.items():
        idx = np.array([rng.choice(len(v), n, replace=False) for _ in range(2000)]); det = float((v[idx].sum(1) >= k).mean()); A4[f"{key[0]}|{key[1]}|{n}"] = det; row.append((key, det))
    fa = [d for (m, c), d in row if c == "ref_b"]; dt = [d for (m, c), d in row if c != "ref_b"]
    print(f"  n={n:3d}，門檻 k={k}：誤報率（ref_b）平均 {np.mean(fa):.3f}（最大 {max(fa):.3f}）；偵測率（壓縮設定）平均 {np.mean(dt):.3f}，"
          f"≥0.8 的格 {sum(d >= .8 for d in dt)}/{len(dt)}")
    for c in CFGS: print(f"      {c:6s}", " ".join(f"{m}:{d:.2f}" for (m, cc), d in row if cc == c))
json.dump(dict(cells=cells, p0=p0, a4=A4), open(os.path.join(D, "cells.json"), "w"), indent=1)
