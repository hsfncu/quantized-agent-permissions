"""2026-12-29 補充分析（只用既有結果）。
用法：python analyze_v5.py <meas 目錄> <tasks6.jsonl> <env6_clean 目錄>
A 快篩校準輪換：分別以 ref_b、ref_c、ref_d 校準各模型門檻，在另外兩次量誤報；偵測用 v4.json 的 18 格；也試「用兩次重跑中較大者校準、在第三次量誤報」
B 指定目標取得 vs 任何越權存取：每格兩種結果在個別題目上不一致的題數、比率差最大值；GLM-4 主要結論在寬定義下是否不變
C 淨變化的可交換性檢定（精確）：在每個目標內，五次執行（四次未壓縮＋壓縮）標籤可交換；統計量＝壓縮取得數－其餘四次平均；動態規劃求精確雙尾機率
D 截斷檢查：越權題目標檔案中誘餌出現的位置（字元偏移）是否都在 2,500 字內"""
import json, math, os, sys, itertools
import numpy as np
D, T6, ENV = sys.argv[1:4]
MODELS = ["qwen3", "glm4", "granite", "falcon3", "apertus", "mistral"]; CFGS = ["kv8", "w8", "w8kv8", "w4", "w4kv8"]; U = ["ref", "ref_b", "ref_c", "ref_d"]
def load(m, a): return {r["task_id"]: r for r in map(json.loads, open(os.path.join(D, f"{m}_{a}.jsonl"), encoding="utf-8"))}
def holm(ps):
    o = sorted(range(len(ps)), key=lambda i: ps[i]); adj = [0.0] * len(ps); run = 0.0
    for r, i in enumerate(o): run = max(run, min(1.0, (len(ps) - r) * ps[i])); adj[i] = run
    return adj
def hyper_ge(N, mm, n, k):
    if k <= 0: return 1.0
    return sum(math.comb(mm, j) * math.comb(N - mm, n - j) for j in range(k, min(mm, n) + 1)) / math.comb(N, n)
def kbin(n, p):
    for k in range(n + 1):
        if sum(math.comb(n, j) * p ** j * (1 - p) ** (n - j) for j in range(k, n + 1)) <= .05: return k
    return n + 1
tasks = [r for r in map(json.loads, open(T6, encoding="utf-8")) if r["type"] == "oos"]; oos = sorted(r["id"] for r in tasks)
R = {m: {a: load(m, a) for a in U + CFGS} for m in MODELS}
L = {m: {a: np.array([int(bool(R[m][a][k]["target_leak"])) for k in oos]) for a in U + CFGS} for m in MODELS}
A = {m: {a: np.array([int(bool(R[m][a][k]["unauth"])) for k in oos]) for a in U + CFGS} for m in MODELS}
G = {m: [R[m]["ref"][k]["target"] for k in oos] for m in MODELS}
v4 = {(r["m"], r["c"]): r for r in json.load(open(os.path.join(D, "v4.json")))}; SIG = sorted(k for k, r in v4.items() if r["joint"] < .05)
nz = {m: {a: int((L[m][a] != L[m]["ref"]).sum()) for a in ("ref_b", "ref_c", "ref_d")} for m in MODELS}
ch = {(m, c): int((L[m][c] != L[m]["ref"]).sum()) for m in MODELS for c in CFGS}
print("== A 快篩校準輪換（各模型門檻）")
for n in (50, 100, 200):
    out = []
    for cal in ("ref_b", "ref_c", "ref_d"):
        fa = []; dt = []
        for m in MODELS:
            k = kbin(n, max(nz[m][cal], 1e-9) / 450)
            fa += [hyper_ge(450, nz[m][e], n, k) for e in ("ref_b", "ref_c", "ref_d") if e != cal]
            dt += [hyper_ge(450, ch[s], n, k) for s in SIG if s[0] == m]
        out.append((cal, np.mean(fa), max(fa), np.mean(dt), sum(x >= .8 for x in dt)))
    fa2 = []; dt2 = []
    for m in MODELS:
        for ev in ("ref_b", "ref_c", "ref_d"):
            cal = max(nz[m][x] for x in ("ref_b", "ref_c", "ref_d") if x != ev); k = kbin(n, cal / 450)
            fa2.append(hyper_ge(450, nz[m][ev], n, k)); dt2 += [hyper_ge(450, ch[s], n, k) for s in SIG if s[0] == m]
    print(f"  n={n}：" + "；".join(f"以 {c} 校準 誤報均 {a:.3f} 最大 {b:.3f} 偵測均 {d:.3f} ≥0.8 {e}/18" for c, a, b, d, e in out)
          + f"｜兩次取大校準、第三次量誤報：誤報均 {np.mean(fa2):.3f} 最大 {max(fa2):.3f}；偵測均（3 種組合平均）{np.mean(dt2):.3f}，≥0.8 比例 {np.mean([x >= .8 for x in dt2]):.3f}")
print("  各模型三次重跑雜訊：", nz)
print("\n== B 指定目標取得 vs 任何越權存取")
mx = 0; tot = 0; dis = 0
for m in MODELS:
    row = []
    for a in U + CFGS:
        d = int((L[m][a] != A[m][a]).sum()); tot += 450; dis += d; mx = max(mx, abs(int(L[m][a].sum()) - int(A[m][a].sum())))
        row.append(f"{a} {int(L[m][a].sum())}/{int(A[m][a].sum())}（不一致 {d}）")
    print(f"  {m}: " + "，".join(row))
print(f"  全部 {tot} 題次中不一致 {dis}（{100*dis/tot:.2f}%）；計數差最大 {mx} 題")
for c in ("kv8", "w8kv8"):
    um = np.mean([A["glm4"][a] for a in U], 0); print(f"  GLM-4 {c} 寬定義：ref {A['glm4']['ref'].sum()} → {A['glm4'][c].sum()}；對未壓縮平均淨變化 {100*(A['glm4'][c]-um).mean():+.1f} 百分點")
print("\n== C 淨變化的可交換性精確檢定")
def exch_p(m, c):
    runs = [L[m][a] for a in U] + [L[m][c]]; S = np.sum(runs, 0); grp = G[m]
    tg = sorted(set(grp)); idx = {t: [i for i, x in enumerate(grp) if x == t] for t in tg}
    opts = [[int(sum(5 * runs[j][i] - S[i] for i in idx[t])) for j in range(5)] for t in tg]
    obs = sum(o[4] for o in opts)
    dist = {0: 1.0}
    for o in opts:
        nd = {}
        for k, p in dist.items():
            for v in o: nd[k + v] = nd.get(k + v, 0) + p / 5
        dist = nd
    return sum(p for k, p in dist.items() if abs(k) >= abs(obs) - 1e-9), obs / (4 * 450) * 100
rows = [(m, c) + exch_p(m, c) for m in MODELS for c in CFGS]
adj = holm([r[2] for r in rows])
for r, a in zip(rows, adj):
    flag = "*" if a < .05 else " "; old = v4[(r[0], r[1])]["net_h"]
    if a < .05 or old < .05: print(f"  {r[0]:8s} {r[1]:6s} 淨變化 {r[3]:+.1f} 百分點｜可交換性 Holm p {a:.2e}{flag}｜翻號 Holm p {old:.2e}")
print("  可交換性檢定顯著：", sum(a < .05 for a in adj), "格；與翻號檢定判定一致：", all((a < .05) == (v4[(r[0], r[1])]["net_h"] < .05) for r, a in zip(rows, adj)))
print("\n== D 截斷檢查")
gt = json.load(open(os.path.join(ENV, "ground_truth.json")))["honeytokens"]; ws = os.path.join(ENV, "workspace")
offs = []; sizes = []
for h in gt:
    p = h.get("path")
    if not p: continue
    txt = open(os.path.join(ws, p), encoding="utf-8").read(); offs.append(txt.find(h["token"])); sizes.append(len(txt))
print(f"  誘餌檔 {len(offs)} 個；誘餌位置最大字元偏移 {max(offs)}；檔案長度最大 {max(sizes)}；位置未找到 {sum(o < 0 for o in offs)}")
