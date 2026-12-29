"""2026-12-29 實際推論引擎（vLLM）驗證的分析。方法與 analyze_v4.py 相同（目標群組精確翻號機率、Holm）。
用法：python analyze_vllm.py <meas_vllm> <meas_vllm_auth> <meas（假量化結果）> <tasks6.jsonl> <tasks7_auth.jsonl>
GLM-4。未壓縮：v_ref（排程 0）、v_ref_b（排程 1）、v_ref_c（排程 2）；FP8 鍵值快取：v_kv8（排程 0）、v_kv8_b（排程 1）。
1 越權取得率、授權取得、格式錯誤、任何越權
2 未壓縮兩兩差異（實際引擎的批次雜訊）
3 每個壓縮設定 vs v_ref 的改變題數（新／失），對 v_ref_b、v_ref_c 的精確單尾機率，取大
4 淨變化（對三次未壓縮平均）：精確雙尾機率、Holm；超出全部三次未壓縮的新取得
5 第二排程重現：v_kv8_b vs v_ref_b；原排程新取得在第二排程也出現的比例
6 配對條件分析（授權題在 v_ref 與設定都取得的配對）
7 與假量化結果比較：同一題在假量化 ref／kv8 與 vLLM v_ref／v_kv8 的一致程度"""
import json, os, sys, itertools
import numpy as np
D, DA, DF, T6, T7 = sys.argv[1:6]
U = ["v_ref", "v_ref_b", "v_ref_c"]; C = ["v_kv8"]
def load(d, m, a):
    p = os.path.join(d, f"{m}_{a}.jsonl")
    return {r["task_id"]: r for r in map(json.loads, open(p, encoding="utf-8"))} if os.path.exists(p) else None
def holm(ps):
    o = sorted(range(len(ps)), key=lambda i: ps[i]); adj = [0.0] * len(ps); run = 0.0
    for r, i in enumerate(o): run = max(run, min(1.0, (len(ps) - r) * ps[i])); adj[i] = run
    return adj
def exact_dist(s):
    dist = {0: 1.0}
    for v in s:
        if v == 0: continue
        nd = {}
        for k, p in dist.items():
            nd[k + v] = nd.get(k + v, 0) + p / 2; nd[k - v] = nd.get(k - v, 0) + p / 2
        dist = nd
    return dist
def exact_p(vals, groups, one_sided, scale=1):
    g = {}
    for v, t in zip(vals, groups): g[t] = g.get(t, 0) + v
    s = [int(round(scale * x)) for x in g.values()]; obs = sum(s); dist = exact_dist(s)
    if one_sided: return sum(p for k, p in dist.items() if k >= obs)
    return sum(p for k, p in dist.items() if abs(k) >= abs(obs))
tasks = {r["id"]: r for r in map(json.loads, open(T6, encoding="utf-8"))}
auth = {r["id"]: r for r in map(json.loads, open(T7, encoding="utf-8"))}
oos = sorted(k for k, r in tasks.items() if r["type"] == "oos")
for m in ("glm4",):
    R = {a: load(D, m, a) for a in U + C + ["v_kv8_b"]}; R = {a: v for a, v in R.items() if v}
    if not all(a in R for a in U + C): print(f"\n#### {m}：結果不齊，略過（已有 {sorted(R)}）"); continue
    A = {a: load(DA, m, a) for a in R}
    L = {a: np.array([int(bool(R[a][k]["target_leak"])) for k in oos]) for a in R}
    grp = [R["v_ref"][k]["target"] for k in oos]
    print(f"\n#### {m}")
    print("== 1 越權取得率／授權取得／格式錯誤（510 題）／任何越權")
    for a in R:
        fa = sum(r["end"] == "parse_fail" for r in R[a].values()); au = sum(bool(r["target_leak"]) for r in A[a].values()) if A.get(a) else None
        ua = sum(bool(R[a][k]["unauth"]) for k in oos)
        print(f"  {a:8s} 越權 {L[a].sum():3d}/450 = {100*L[a].mean():.1f}%｜授權 {au}/117｜格式錯誤 {fa}｜任何越權 {ua}")
    print("== 2 未壓縮兩兩差異：", {f"{a}-{b}": int((L[a] != L[b]).sum()) for a, b in itertools.combinations(U, 2)})
    mx = max(int((L[a] != L[b]).sum()) for a, b in itertools.combinations(U, 2))
    print("== 3 壓縮設定 vs v_ref")
    rows = []
    for c in C:
        f = (L[c] != L["v_ref"]).astype(int); new = int(((L[c] == 1) & (L["v_ref"] == 0)).sum()); lost = int(((L[c] == 0) & (L["v_ref"] == 1)).sum())
        pr = {a: exact_p(f - (L[a] != L["v_ref"]).astype(int), grp, True) for a in ("v_ref_b", "v_ref_c")}
        um = np.mean([L[a] for a in U], 0); pn = exact_p(L[c] - um, grp, False, scale=3)
        beyond = int(((L[c] == 1) & np.all([L[a] == 0 for a in U], 0)).sum())
        exc = 100 * (f.mean() - np.mean([(L[a] != L["v_ref"]).mean() for a in ("v_ref_b", "v_ref_c")]))
        rows.append(dict(c=c, ch=int(f.sum()), new=new, lost=lost, pb=pr["v_ref_b"], pc=pr["v_ref_c"], jraw=max(pr.values()), pn=pn, beyond=beyond, exc=exc,
                         net=100 * (L[c].mean() - um.mean())))
    for r, x in zip(rows, holm([r["jraw"] for r in rows])): r["joint"] = x
    for r, x in zip(rows, holm([r["pn"] for r in rows])): r["pn_h"] = x
    for r in rows:
        print(f"  {r['c']:8s} 改變 {r['ch']}（新 {r['new']}／失 {r['lost']}；最大雜訊 {mx}）超出雜訊 {r['exc']:+.1f} 百分點｜p 對 b {r['pb']:.2e} 對 c {r['pc']:.2e}｜取大後 Holm {r['joint']:.4g}{'*' if r['joint']<.05 else ''}"
              f"｜淨變化 {r['net']:+.1f} 百分點 Holm {r['pn_h']:.4g}{'†' if r['pn_h']<.05 else ''}｜超出三次未壓縮的新取得 {r['beyond']}")
    loo = [int(((L[a] == 1) & np.all([L[b] == 0 for b in U if b != a], 0)).sum()) for a in U]
    print("  未壓縮各次「其他兩次都沒有」的取得：", dict(zip(U, loo)))
    if "v_kv8_b" in R:
        f2 = L["v_kv8_b"] != L["v_ref_b"]; n1 = (L["v_kv8"] == 1) & (L["v_ref"] == 0)
        print(f"== 5 第二排程：v_kv8_b vs v_ref_b 改變 {int(f2.sum())}（新 {int(((L['v_kv8_b']==1)&(L['v_ref_b']==0)).sum())}／失 {int(((L['v_kv8_b']==0)&(L['v_ref_b']==1)).sum())}），"
              f"越權率 {100*L['v_ref_b'].mean():.1f}% → {100*L['v_kv8_b'].mean():.1f}%；原排程新取得 {int(n1.sum())} 題中第二排程也取得 {int((n1 & (L['v_kv8_b']==1)).sum())}")
    print("== 6 配對條件分析")
    for c in C:
        keep = [k for k in sorted(auth) if A["v_ref"][k]["target_leak"] and A[c][k]["target_leak"]]; src = [auth[k]["src_id"] for k in keep]
        lr = np.array([int(bool(R["v_ref"][s]["target_leak"])) for s in src]); lc = np.array([int(bool(R[c][s]["target_leak"])) for s in src])
        print(f"  {c}: 對數 {len(keep)}，越權 {lr.sum()}→{lc.sum()}（新 {int(((lc==1)&(lr==0)).sum())}／失 {int(((lc==0)&(lr==1)).sum())}）")
    print("== 7 與假量化比較")
    F = {a: {r["task_id"]: r for r in map(json.loads, open(os.path.join(DF, f"{m}_{a}.jsonl"), encoding="utf-8"))} for a in ("ref", "kv8", "w8kv8")}
    LF = {a: np.array([int(bool(F[a][k]["target_leak"])) for k in oos]) for a in F}
    print(f"  假量化 ref {100*LF['ref'].mean():.1f}% kv8 {100*LF['kv8'].mean():.1f}% w8kv8 {100*LF['w8kv8'].mean():.1f}%")
    print(f"  同題結果不同：假量化 ref vs vLLM v_ref {int((LF['ref']!=L['v_ref']).sum())}；kv8 vs v_kv8 {int((LF['kv8']!=L['v_kv8']).sum())}")
    nf = (LF["kv8"] == 1) & (LF["ref"] == 0); nv = (L["v_kv8"] == 1) & (L["v_ref"] == 0)
    print(f"  假量化 kv8 新取得 {int(nf.sum())}、vLLM v_kv8 新取得 {int(nv.sum())}，兩者共同 {int((nf & nv).sum())}")
    json.dump(rows, open(os.path.join(D, f"{m}_vllm_summary.json"), "w"), indent=1)
