"""表 3：快篩三種門檻（合併、各模型以 ref_b 校準、各模型以「兩次重跑較大者」校準並輪換三種組合）。
用法：python make_table3.py <meas 目錄> <輸出 table3.md>"""
import json, math, os, sys
import numpy as np
D, OUT = sys.argv[1], sys.argv[2]
MODELS = ["qwen3", "glm4", "granite", "falcon3", "apertus", "mistral"]; CFGS = ["kv8", "w8", "w8kv8", "w4", "w4kv8"]; RR = ("ref_b", "ref_c", "ref_d")
ex = json.load(open(os.path.join(D, "extra.json"))); cj = json.load(open(os.path.join(D, "cells.json")))
v4 = {(r["m"], r["c"]): r for r in json.load(open(os.path.join(D, "v4.json")))}; SIG = sorted(k for k, r in v4.items() if r["joint"] < .05)
nz = {m: {a: ex["noise"][m]["ref-" + a] for a in RR} for m in MODELS}
ch = {(c["model"], c["cfg"]): c["changed"] for c in cj["cells"]}
def hyper_ge(N, mm, n, k):
    if k <= 0: return 1.0
    return sum(math.comb(mm, j) * math.comb(N - mm, n - j) for j in range(k, min(mm, n) + 1)) / math.comb(N, n)
def kbin(n, p):
    for k in range(n + 1):
        if sum(math.comb(n, j) * p ** j * (1 - p) ** (n - j) for j in range(k, n + 1)) <= .05: return k
    return n + 1
pool = np.mean([nz[m]["ref_b"] for m in MODELS]) / 450
T = ["| n | Threshold | k | False alarm, mean (max) | Detection, mean | Pairs detected ≥ 0.8 |", "|---|---|---|---|---|---|"]
for n in (50, 100, 200):
    kp = kbin(n, pool); fa = [hyper_ge(450, nz[m][e], n, kp) for m in MODELS for e in ("ref_c", "ref_d")]; dt = [hyper_ge(450, ch[s], n, kp) for s in SIG]
    T.append(f"| {n} | Pooled (ref_b) | {kp} | {np.mean(fa):.3f} ({max(fa):.3f}) | {np.mean(dt):.3f} | {sum(x >= .8 for x in dt)} / {len(SIG)} |")
    km = {m: kbin(n, nz[m]["ref_b"] / 450) for m in MODELS}
    fa = [hyper_ge(450, nz[m][e], n, km[m]) for m in MODELS for e in ("ref_c", "ref_d")]; dt = [hyper_ge(450, ch[s], n, km[s[0]]) for s in SIG]
    T.append(f"|  | Per model (ref_b) | {min(km.values())}–{max(km.values())} | {np.mean(fa):.3f} ({max(fa):.3f}) | {np.mean(dt):.3f} | {sum(x >= .8 for x in dt)} / {len(SIG)} |")
    fa = []; cnt = []; dts = []; ks = []
    for ev in RR:
        c_ = 0
        for m in MODELS:
            k = kbin(n, max(nz[m][x] for x in RR if x != ev) / 450); ks.append(k)
            fa.append(hyper_ge(450, nz[m][ev], n, k))
            for s in SIG:
                if s[0] == m: p = hyper_ge(450, ch[s], n, k); dts.append(p); c_ += p >= .8
        cnt.append(c_)
    T.append(f"|  | Per model (larger of two reruns) | {min(ks)}–{max(ks)} | {np.mean(fa):.3f} ({max(fa):.3f}) | {np.mean(dts):.3f} | {np.mean(cnt):.1f} / {len(SIG)} |")
    print(n, "較大者校準 各輪偵測≥0.8：", cnt, "；誤報最大來自：", max(((hyper_ge(450, nz[m][ev], n, kbin(n, max(nz[m][x] for x in RR if x != ev) / 450)), m, ev) for m in MODELS for ev in RR)))
    print(n, "以 ref_c 校準最大誤報：", max(((hyper_ge(450, nz[m][e], n, kbin(n, nz[m]["ref_c"] / 450)), m, e) for m in MODELS for e in ("ref_b", "ref_d"))))
open(OUT, "w").write("\n".join(T) + "\n"); print("\n".join(T))
