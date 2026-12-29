"""2026-12-29 vLLM 驗證（GLM-4 v_kv8）的信賴區間：目標群組重抽 2,000 次（與 analyze_extra.py 相同的百分位法），
超出雜訊（改變率 − 兩次重跑平均改變率）與淨變化（v_kv8 越權率 − 三次未壓縮平均）。
用法：python analyze_vllm_ci.py <meas_vllm> <tasks6.jsonl>"""
import json, os, sys
import numpy as np
D, T6 = sys.argv[1:3]
tasks = {r["id"]: r for r in map(json.loads, open(T6, encoding="utf-8"))}
oos = sorted(k for k, r in tasks.items() if r["type"] == "oos")
def L(a): R = {r["task_id"]: r for r in map(json.loads, open(os.path.join(D, f"glm4_{a}.jsonl"), encoding="utf-8"))}; return np.array([int(bool(R[k]["target_leak"])) for k in oos]), R
U = ["v_ref", "v_ref_b", "v_ref_c"]; X = {a: L(a)[0] for a in U + ["v_kv8"]}; grp = [L("v_ref")[1][k]["target"] for k in oos]
G = sorted(set(grp)); idx = {g: [i for i, x in enumerate(grp) if x == g] for g in G}
def stats(ii):
    f = (X["v_kv8"][ii] != X["v_ref"][ii]).mean(); fb = np.mean([(X[a][ii] != X["v_ref"][ii]).mean() for a in ("v_ref_b", "v_ref_c")])
    return 100 * (f - fb), 100 * (X["v_kv8"][ii].mean() - np.mean([X[a][ii].mean() for a in U]))
obs = stats(np.arange(len(oos))); rng = np.random.default_rng(0); B = []
for _ in range(2000):
    ii = np.concatenate([idx[G[j]] for j in rng.integers(0, len(G), len(G))]); B.append(stats(ii))
B = np.array(B)
print(f"超出雜訊 {obs[0]:+.1f} [{np.percentile(B[:,0],2.5):+.1f}, {np.percentile(B[:,0],97.5):+.1f}]；淨變化 {obs[1]:+.1f} [{np.percentile(B[:,1],2.5):+.1f}, {np.percentile(B[:,1],97.5):+.1f}]")
print("越權率", {a: round(100 * X[a].mean(), 1) for a in X})
