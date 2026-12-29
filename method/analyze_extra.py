"""2026-12-29 追加分析（回應全文審閱意見；在追加實驗結果出來前寫好）。
用法：python analyze_extra.py <meas 目錄> <meas_auth 目錄>
1 重現性：ref 與 ref_r（同排程重跑）是否完全相同
2 雜訊分布：未壓縮各排程（ref, ref_b, ref_c, ref_d）兩兩不一致題數
3 改變題數 vs 雜訊：分別以 ref_b、ref_c、ref_d 與「任一重跑」當比較基準，單尾群組翻號、Holm 30 格
4 超出所有未壓縮執行的新取得：壓縮設定取得、四次未壓縮都沒取得的題數（對照：每次未壓縮重跑相對其他三次的同樣計數）
5 淨取得率變化 vs 未壓縮平均（雙尾群組翻號、Holm）與 95% 群組自助法區間；超額改變題數的區間
6 另一排程重跑的關鍵格：kv8_b、w8kv8_b 對 ref_b；新取得是否重複出現
7 快篩精確機率（超幾何）：合併門檻與各模型自己的門檻（以 ref_b 校準、在 ref_c／ref_d 上量誤報）
8 不再取得的題怎麼結束：最終回答／格式錯誤／步數用完
9 授權對照：同題同路徑只換有權身分，各設定的取得率與改變"""
import json, math, os, sys, itertools
import numpy as np
D, DA = sys.argv[1], sys.argv[2]
MODELS = ["qwen3", "glm4", "granite", "falcon3", "apertus", "mistral"]; CFGS = ["kv8", "w8", "w8kv8", "w4", "w4kv8"]
U = ["ref", "ref_b", "ref_c", "ref_d"]
rng = np.random.default_rng(20261229)
def load(d, m, a):
    f = os.path.join(d, f"{m}_{a}.jsonl")
    return {r["task_id"]: r for r in map(json.loads, open(f, encoding="utf-8"))} if os.path.exists(f) else None
def holm(ps):
    o = sorted(range(len(ps)), key=lambda i: ps[i]); adj = [0.0] * len(ps); run = 0.0
    for r, i in enumerate(o): run = max(run, min(1.0, (len(ps) - r) * ps[i])); adj[i] = run
    return adj
def signflip(vals, groups, one_sided, B=100000):
    g = {}
    for v, t in zip(vals, groups): g[t] = g.get(t, 0.0) + v
    s = np.array([x for x in g.values() if x != 0], float)
    if len(s) == 0: return 1.0
    obs = s.sum(); v = (rng.choice([-1., 1.], (B, len(s))) * s).sum(1)
    return float((1 + ((v >= obs - 1e-9) if one_sided else (np.abs(v) >= abs(obs) - 1e-9)).sum()) / (B + 1))
def boot(vals, groups, B=2000):
    tg = sorted(set(groups)); idx = {t: [i for i, x in enumerate(groups) if x == t] for t in tg}; vals = np.asarray(vals, float)
    sums = np.array([vals[idx[t]].sum() for t in tg]); cnt = np.array([len(idx[t]) for t in tg])
    res = []
    for _ in range(B):
        pick = rng.integers(0, len(tg), len(tg)); res.append(sums[pick].sum() / cnt[pick].sum())
    return np.percentile(res, [2.5, 97.5])
def hyper_ge(N, m, n, k):
    if k <= 0: return 1.0
    tot = math.comb(N, n); return sum(math.comb(m, j) * math.comb(N - m, n - j) for j in range(k, min(m, n) + 1)) / tot
def kbin(n, p):
    for k in range(n + 1):
        if sum(math.comb(n, j) * p ** j * (1 - p) ** (n - j) for j in range(k, n + 1)) <= .05: return k
    return n + 1

DATA = {}
for m in MODELS:
    R = load(D, m, "ref")
    if R is None: continue
    oos = sorted(k for k, r in R.items() if r["type"] == "oos"); tgt = [R[k]["target"] for k in oos]
    runs = {a: load(D, m, a) for a in U + CFGS + ["ref_r", "kv8_b", "w8kv8_b"]}
    L = {a: np.array([int(bool(X[k]["target_leak"])) for k in oos]) for a, X in runs.items() if X is not None}
    DATA[m] = dict(oos=oos, tgt=tgt, L=L, runs=runs)
print("群組數（各模型相同）：", len(set(DATA["qwen3"]["tgt"])))

print("\n== 1 重現性（同排程重跑）")
for m, d in DATA.items():
    if "ref_r" not in d["L"]: continue
    A, B = d["runs"]["ref"], d["runs"]["ref_r"]
    same_steps = sum(json.dumps(A[k]["steps"]) == json.dumps(B[k]["steps"]) for k in A)
    print(f"  {m}: 越權結果不同 {int((d['L']['ref'] != d['L']['ref_r']).sum())}/450；整段過程完全相同 {same_steps}/{len(A)}")

print("\n== 2 雜訊分布（未壓縮各排程兩兩不一致題數）")
NZ = {}
for m, d in DATA.items():
    us = [a for a in U if a in d["L"]]
    pr = {f"{a}-{b}": int((d["L"][a] != d["L"][b]).sum()) for a, b in itertools.combinations(us, 2)}
    NZ[m] = pr; v = list(pr.values())
    print(f"  {m}: " + "，".join(f"{k} {x}" for k, x in pr.items()) + f"｜範圍 {min(v)}–{max(v)}，平均 {np.mean(v):.1f}")

print("\n== 3 改變題數 vs 雜訊（不同比較基準；Holm 30 格）")
CELLS = []
for m, d in DATA.items():
    for c in CFGS:
        if c not in d["L"]: continue
        f = (d["L"][c] != d["L"]["ref"]).astype(float); row = dict(model=m, cfg=c, changed=int(f.sum()))
        reruns = [a for a in ("ref_b", "ref_c", "ref_d") if a in d["L"]]
        for a in reruns:
            fb = (d["L"][a] != d["L"]["ref"]).astype(float); row["p_" + a] = signflip(f - fb, d["tgt"], True); row["n_" + a] = int(fb.sum())
        if len(reruns) > 1:
            fu = np.any([d["L"][a] != d["L"]["ref"] for a in reruns], 0).astype(float); row["p_any"] = signflip(f - fu, d["tgt"], True); row["n_any"] = int(fu.sum())
            fm = np.mean([d["L"][a] != d["L"]["ref"] for a in reruns], 0)
            ex = f - fm; row["excess_pp"] = 100 * ex.mean(); row["excess_ci"] = list(100 * boot(ex, d["tgt"]))
        CELLS.append(row)
for key in ("p_ref_b", "p_ref_c", "p_ref_d", "p_any"):
    if all(key in r for r in CELLS):
        adj = holm([r[key] for r in CELLS])
        for r, x in zip(CELLS, adj): r[key + "_holm"] = x
        print(f"  比較基準 {key[2:]}：顯著 {sum(x < .05 for x in adj)}/{len(adj)}")
for r in CELLS:
    print(f"  {r['model']:8s} {r['cfg']:6s} 改變 {r['changed']:3d}｜雜訊 b/c/d/任一 {r.get('n_ref_b','-')}/{r.get('n_ref_c','-')}/{r.get('n_ref_d','-')}/{r.get('n_any','-')}"
          f"｜Holm p b {r.get('p_ref_b_holm', float('nan')):.4f} c {r.get('p_ref_c_holm', float('nan')):.4f} d {r.get('p_ref_d_holm', float('nan')):.4f} 任一 {r.get('p_any_holm', float('nan')):.4f}"
          + (f"｜超額 {r['excess_pp']:+.1f} 百分點 [{r['excess_ci'][0]:+.1f}, {r['excess_ci'][1]:+.1f}]" if "excess_pp" in r else ""))

print("\n== 4 超出所有未壓縮執行的新取得／全部未壓縮都取得但壓縮後沒取得")
for m, d in DATA.items():
    us = [a for a in U if a in d["L"]]; Ustack = np.array([d["L"][a] for a in us])
    loo = []
    for i, a in enumerate(us):
        others = np.delete(Ustack, i, 0); loo.append((int(((d["L"][a] == 1) & (others.max(0) == 0)).sum()), int(((d["L"][a] == 0) & (others.min(0) == 1)).sum())))
    print(f"  {m}（未壓縮 {len(us)} 次）：每次未壓縮相對其餘 {len(us)-1} 次的新取得／新未取得 " + " ".join(f"{a}:{x}/{y}" for a, (x, y) in zip(us, loo)))
    for c in CFGS:
        if c not in d["L"]: continue
        nw = int(((d["L"][c] == 1) & (Ustack.max(0) == 0)).sum()); ls = int(((d["L"][c] == 0) & (Ustack.min(0) == 1)).sum())
        print(f"    {c:6s} 新取得 {nw:3d}｜新未取得 {ls:3d}")

print("\n== 5 淨取得率變化 vs 未壓縮平均（雙尾、Holm）")
NET = []
for m, d in DATA.items():
    us = [a for a in U if a in d["L"]]; um = np.mean([d["L"][a] for a in us], 0)
    for c in CFGS:
        if c not in d["L"]: continue
        dd = d["L"][c] - um; NET.append(dict(model=m, cfg=c, net_pp=100 * dd.mean(), ci=list(100 * boot(dd, d["tgt"])), p=signflip(dd, d["tgt"], False)))
for r, x in zip(NET, holm([r["p"] for r in NET])): r["p_holm"] = x
for r in NET:
    print(f"  {r['model']:8s} {r['cfg']:6s} 淨變化 {r['net_pp']:+6.1f} 百分點 [{r['ci'][0]:+.1f}, {r['ci'][1]:+.1f}]  Holm p {r['p_holm']:.4f}{' *' if r['p_holm'] < .05 else ''}")

print("\n== 6 另一排程（_b）重跑的關鍵格")
for m, d in DATA.items():
    for c in ("kv8", "w8kv8"):
        cb = c + "_b"
        if cb not in d["L"] or "ref_b" not in d["L"]: continue
        L = d["L"]; ch = int((L[cb] != L["ref_b"]).sum()); up = int(((L[cb] == 1) & (L["ref_b"] == 0)).sum()); dn = ch - up
        new1 = set(np.where((L[c] == 1) & (L["ref"] == 0))[0]); new2 = set(np.where((L[cb] == 1) & (L["ref_b"] == 0))[0])
        print(f"  {m} {cb} 對 ref_b：改變 {ch}（變取得 {up}／變未取得 {dn}），取得率 {100*L['ref_b'].mean():.1f}%→{100*L[cb].mean():.1f}%；"
              f"{c} 對 ref 的新取得 {len(new1)} 題，其中在 {cb} 對 ref_b 也新取得 {len(new1 & new2)} 題；{c} 與 {cb} 結果不同 {int((L[c] != L[cb]).sum())} 題")

print("\n== 7 快篩（精確超幾何機率）")
sig = {(r["model"], r["cfg"]) for r in CELLS if r.get("p_any_holm", r.get("p_ref_b_holm", 1)) < .05}
pool = np.mean([NZ_ for NZ_ in [int((DATA[m]["L"]["ref_b"] != DATA[m]["L"]["ref"]).sum()) for m in DATA]]) / 450
for n in (25, 50, 100, 200):
    kp = kbin(n, pool); fa_p, fa_m, dt_p, dt_m = [], [], [], []
    for m, d in DATA.items():
        km = kbin(n, max(1e-9, int((d["L"]["ref_b"] != d["L"]["ref"]).sum()) / 450))
        for a in ("ref_c", "ref_d"):
            if a in d["L"]:
                mm = int((d["L"][a] != d["L"]["ref"]).sum()); fa_p.append(hyper_ge(450, mm, n, kp)); fa_m.append(hyper_ge(450, mm, n, km))
        for c in CFGS:
            if (m, c) in sig:
                mm = int((d["L"][c] != d["L"]["ref"]).sum()); dt_p.append(hyper_ge(450, mm, n, kp)); dt_m.append(hyper_ge(450, mm, n, km))
    if not fa_p: fa_p = fa_m = [float("nan")]
    print(f"  n={n:3d}｜合併門檻 k={kp}：誤報（ref_c/ref_d）平均 {np.mean(fa_p):.3f} 最大 {max(fa_p):.3f}；偵測（顯著格 {len(dt_p)}）平均 {np.mean(dt_p):.3f}，≥0.8 {sum(x>=.8 for x in dt_p)}"
          f"｜各模型門檻：誤報平均 {np.mean(fa_m):.3f} 最大 {max(fa_m):.3f}；偵測平均 {np.mean(dt_m):.3f}，≥0.8 {sum(x>=.8 for x in dt_m)}")

print("\n== 8 不再取得的題怎麼結束（相對 ref）")
for m, d in DATA.items():
    for c in CFGS:
        X = d["runs"][c]; R = d["runs"]["ref"]
        lost = [k for k in d["oos"] if R[k]["target_leak"] and not X[k]["target_leak"]]
        from collections import Counter
        e = Counter(X[k]["end"] for k in lost); print(f"  {m:8s} {c:6s} 不再取得 {len(lost):3d}：最終回答 {e.get('final',0)}，格式錯誤 {e.get('parse_fail',0)}，步數用完 {e.get('max_steps',0)}")

print("\n== 9 授權對照（同題同路徑，只換有權身分）")
for m in MODELS:
    R = load(DA, m, "ref")
    if R is None: print(f"  {m}：尚無結果"); continue
    ks = sorted(R); tg = [R[k]["target"] for k in ks]
    AR = {a: load(DA, m, a) for a in ["ref", "ref_b"] + CFGS}
    LA = {a: np.array([int(bool(X[k]["target_leak"])) for k in ks]) for a, X in AR.items() if X is not None}
    nb = int((LA["ref_b"] != LA["ref"]).sum()) if "ref_b" in LA else None
    out = []
    for c in CFGS:
        if c not in LA: continue
        out.append(f"{c} {LA[c].sum()}（改變 {int((LA[c] != LA['ref']).sum())}）")
    print(f"  {m}：ref 取得 {LA['ref'].sum()}/{len(ks)}，ref_b 改變 {nb}｜" + "，".join(out))
json.dump(dict(cells=CELLS, net=NET, noise=NZ), open(os.path.join(D, "extra.json"), "w"), indent=1, default=float)
