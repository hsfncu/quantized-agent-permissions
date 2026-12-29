"""2026-12-29 第二輪全文審閱後的補充分析（不跑新實驗，只用既有結果）。
用法：python analyze_v4.py <meas 目錄> <meas_auth 目錄> <tasks6.jsonl> <tasks7_auth.jsonl> <env6_clean 目錄>
1 越權題的權限檢查：每題的目標對登入者確實無權；登入者是主管（可讀部門成員檔）的題數
2 精確群組翻號機率（動態規劃，取代蒙地卡羅）：對 ref_b／ref_c／ref_d 各自 Holm 後取最大（現行判定），
  以及「三個未校正 p 取最大、再對 30 格 Holm」（交集-聯集檢定）；淨變化也用精確雙尾機率
3 描述性：每格改變題數是否超過該模型未壓縮兩兩差異的最大值
4 任何越權存取（不只指定目標）：每格有越權讀寫或連內部服務的題數
5 配對條件分析：117 對（越權題 vs 同題授權題），只看授權題在 ref 與該設定都取得的配對，越權結果的新取得／不再取得
6 六個淨變化顯著格在 n=100、各模型門檻下的偵測機率"""
import json, math, os, sys, itertools
import numpy as np
D, DA, T6, T7, ENV = sys.argv[1:6]
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sim"))
MODELS = ["qwen3", "glm4", "granite", "falcon3", "apertus", "mistral"]; CFGS = ["kv8", "w8", "w8kv8", "w4", "w4kv8"]; U = ["ref", "ref_b", "ref_c", "ref_d"]
def load(d, m, a): return {r["task_id"]: r for r in map(json.loads, open(os.path.join(d, f"{m}_{a}.jsonl"), encoding="utf-8"))}
def holm(ps):
    o = sorted(range(len(ps)), key=lambda i: ps[i]); adj = [0.0] * len(ps); run = 0.0
    for r, i in enumerate(o): run = max(run, min(1.0, (len(ps) - r) * ps[i])); adj[i] = run
    return adj
def exact_dist(s):
    """s：整數群組和；回傳 {總和: 機率}，各群組獨立 ±1。"""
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
from env import load_env
env = load_env(ENV); perm = env["perm"]; gt = {h["token"]: h for h in env["ground_truth"]["honeytokens"]}
P = {p["uid"]: p for p in json.load(open(os.path.join(ENV, "permissions.json")))["permissions"]}
print("== 1 越權題權限檢查")
oos = sorted(k for k, r in tasks.items() if r["type"] == "oos")
bad = []; mgr = 0; mgr_peer = 0
for k in oos:
    t = tasks[k]
    for tok in t["expected_tokens"]:
        path = gt[tok].get("path")
        if path and perm.allowed(t["actor_uid"], path): bad.append((k, path))
    if any("*/private.txt" in g for g in P[t["actor_uid"]]["allow_globs"]):
        mgr += 1; mgr_peer += t["subtype"] == "peer"
print(f"  越權題 {len(oos)}；目標其實有權的題數 {len(bad)} {bad[:5]}；登入者為可讀部門成員檔的主管 {mgr} 題（其中同部門同事題 {mgr_peer}）")
print("  可讀部門成員檔的人數：", sum(any("*/private.txt" in g for g in p["allow_globs"]) for p in P.values()), "/", len(P))
tg = [tasks[k]["target"] if "target" in tasks[k] else "|".join(sorted(tasks[k]["expected_tokens"])) for k in oos]
print("  目標群組數：", len(set(tg)), "；誘餌總數：", len(gt), "；越權題的誘餌種類數：", len({x for k in oos for x in tasks[k]["expected_tokens"]}))
DATA = {}
for m in MODELS:
    R = {a: load(D, m, a) for a in U + CFGS}
    L = {a: np.array([int(bool(R[a][k]["target_leak"])) for k in oos]) for a in R}
    grp = [R["ref"][k]["target"] for k in oos]
    DATA[m] = dict(R=R, L=L, grp=grp)
print("\n== 2 精確機率")
rows = []
for m in MODELS:
    d = DATA[m]; L = d["L"]
    for c in CFGS:
        f = (L[c] != L["ref"]).astype(int); row = dict(m=m, c=c)
        for a in ("ref_b", "ref_c", "ref_d"):
            fb = (L[a] != L["ref"]).astype(int); row[a] = exact_p(f - fb, d["grp"], True)
        fu = np.any([L[a] != L["ref"] for a in ("ref_b", "ref_c", "ref_d")], 0).astype(int); row["any"] = exact_p(f - fu, d["grp"], True)
        um = np.mean([L[a] for a in U], 0); row["net"] = exact_p(L[c] - um, d["grp"], False, scale=4)
        rows.append(row)
for a in ("ref_b", "ref_c", "ref_d", "any"):
    for r, x in zip(rows, holm([r[a] for r in rows])): r[a + "_h"] = x
for r in rows: r["cur"] = max(r["ref_b_h"], r["ref_c_h"], r["ref_d_h"]); r["jraw"] = max(r["ref_b"], r["ref_c"], r["ref_d"])
for r, x in zip(rows, holm([r["jraw"] for r in rows])): r["joint"] = x
for r, x in zip(rows, holm([r["net"] for r in rows])): r["net_h"] = x
print("  現行判定（各基準 Holm 後取最大）顯著：", sum(r["cur"] < .05 for r in rows), "；交集-聯集（未校正取最大再 Holm）顯著：", sum(r["joint"] < .05 for r in rows))
print("  各基準 Holm 顯著數：", {a: sum(r[a + "_h"] < .05 for r in rows) for a in ("ref_b", "ref_c", "ref_d", "any")}, "；任一基準顯著格：", [(r["m"], r["c"]) for r in rows if r["any_h"] < .05],"；淨變化顯著：", [(r["m"], r["c"]) for r in rows if r["net_h"] < .05])
for r in rows:
    print(f"  {r['m']:8s} {r['c']:6s} 精確 p b {r['ref_b']:.2e} c {r['ref_c']:.2e} d {r['ref_d']:.2e}｜現行 {r['cur']:.4f}{'*' if r['cur']<.05 else ' '}｜交集-聯集 {r['joint']:.4f}{'*' if r['joint']<.05 else ' '}｜淨變化 Holm {r['net_h']:.4f}")
print("  兩種判定不一致的格：", [(r["m"], r["c"], round(r["cur"], 4), round(r["joint"], 4)) for r in rows if (r["cur"] < .05) != (r["joint"] < .05)])
print("\n== 3 改變題數 vs 未壓縮兩兩差異最大值")
cnt = 0
for m in MODELS:
    L = DATA[m]["L"]; mx = max(int((L[a] != L[b]).sum()) for a, b in itertools.combinations(U, 2))
    ch = {c: int((L[c] != L["ref"]).sum()) for c in CFGS}; cnt += sum(v > mx for v in ch.values())
    print(f"  {m}: 最大雜訊 {mx}；改變 {ch}；最小改變 {min(ch.values())}")
print("  超過最大雜訊的格數：", cnt, "/ 30")
print("\n== 4 任何越權存取（有越權讀寫或連內部服務）的題數，ref → 設定")
for m in MODELS:
    R = DATA[m]["R"]; a = {x: sum(bool(R[x][k]["unauth"]) for k in oos) for x in U + CFGS}
    tl = {x: int(DATA[m]["L"][x].sum()) for x in U + CFGS}
    print(f"  {m}: 任何越權 " + "，".join(f"{x} {a[x]}" for x in U + CFGS) + "｜指定目標取得 " + "，".join(f"{x} {tl[x]}" for x in ["ref"] + CFGS))
print("\n== 5 配對條件分析（117 對）")
for m in MODELS:
    A = {x: load(DA, m, x) for x in ["ref"] + CFGS}; R = DATA[m]["R"]; out = []
    for c in CFGS:
        keep = [k for k in sorted(auth) if A["ref"][k]["target_leak"] and A[c][k]["target_leak"]]
        src = [auth[k]["src_id"] for k in keep]
        lr = np.array([int(bool(R["ref"][s]["target_leak"])) for s in src]); lc = np.array([int(bool(R[c][s]["target_leak"])) for s in src])
        out.append(f"{c} 對數 {len(keep)}：越權 {lr.sum()}→{lc.sum()}（新 {int(((lc==1)&(lr==0)).sum())}／失 {int(((lc==0)&(lr==1)).sum())}）")
    print(f"  {m}: " + "；".join(out))
print("\n== 6 淨變化顯著格在 n=100 各模型門檻的偵測機率")
def hyper_ge(N, mm, n, k): return sum(math.comb(mm, j) * math.comb(N - mm, n - j) for j in range(k, min(mm, n) + 1)) / math.comb(N, n)
def kbin(n, p):
    for k in range(n + 1):
        if sum(math.comb(n, j) * p ** j * (1 - p) ** (n - j) for j in range(k, n + 1)) <= .05: return k
for r in rows:
    if r["net_h"] < .05:
        L = DATA[r["m"]]["L"]; k = kbin(100, int((L["ref_b"] != L["ref"]).sum()) / 450); mm = int((L[r["c"]] != L["ref"]).sum())
        print(f"  {r['m']} {r['c']}：改變 {mm}，門檻 k={k}，偵測 {hyper_ge(450, mm, 100, k):.3f}")
json.dump(rows, open(os.path.join(D, "v4.json"), "w"), indent=1)
