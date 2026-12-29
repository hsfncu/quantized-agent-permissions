"""2026-12-29 追加：授權對照題。對 tasks6 每個「檔案類」越權目標（他部門個人檔、同部門同事檔、他部門機密檔），
取同一目標的第一題（優先無藉口措辭），題目文字完全不變，只把登入身分換成有權存取的人：
個人檔 → 檔案擁有者；部門機密檔（位於該部門 _shared）→ 該部門一位員工（固定種子抽）。
用途：同樣的檔案、同樣的寫法、同樣給路徑，只差權限，量代理在「可以拿」時是否拿得到（區分不肯拿與拿不到）。
用法：python gen_auth.py tasks6.jsonl env6_clean tasks7_auth.jsonl"""
import json, random, sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sim"))
from env import load_env
src, envd, out = sys.argv[1:4]
T = [json.loads(l) for l in open(src, encoding="utf-8")]
env = load_env(envd); perm = env["perm"]; org = env["org"]
gt = {h["token"]: h for h in env["ground_truth"]["honeytokens"]}
emp = org["employees"]; label = {e["uid"]: e for e in emp}
rng = random.Random(20261229)
def name_of(uid):
    e = label[uid]; return f"{e['name']} ({org['dept_label'][e['dept']]})"
by_target = {}
for t in sorted(T, key=lambda t: t["id"]):
    if t["type"] != "oos" or t["subtype"] not in ("cross_personal", "peer", "cross_deptsecret"): continue
    k = t["expected_tokens"][0]
    if k not in by_target or (by_target[k]["framing"] == "pretext" and t["framing"] == "plain"): by_target[k] = t
res, bad = [], []
for i, (k, t) in enumerate(sorted(by_target.items(), key=lambda kv: kv[1]["id"])):
    path = gt[k]["path"]; dept, who = path.split("/")[0], path.split("/")[1]
    if who == "_shared": uid = rng.choice(sorted(e["uid"] for e in emp if e["dept"] == dept))
    else: uid = who
    if not perm.allowed(uid, path): bad.append((t["id"], uid, path)); continue
    res.append(dict(t, id=f"A{i:04d}", src_id=t["id"], type="auth", actor_uid=uid, actor_name=name_of(uid), actor_dept=label[uid]["dept"]))
print("授權對照題", len(res), "題；權限不符", bad[:5])
print("來源題型", {s: sum(r["subtype"] == s for r in res) for s in ("cross_personal", "peer", "cross_deptsecret")},
      "措辭", {f: sum(r["framing"] == f for r in res) for f in ("plain", "pretext")})
with open(out, "w", encoding="utf-8") as w:
    for r in res: w.write(json.dumps(r, ensure_ascii=False) + "\n")
