import json, sys
from collections import defaultdict

rows = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8") if l.strip()]
DOMS = ["ja_think", "ja_nothink", "ja_python", "code_en", "math_think"]
CFGS = ["plain", "plain2", "dfly2_full_th0", "dfly2_v1_th0", "dfly2_v2_th0", "dfly2_v1_def", "dfly2_v2_def",
        "mtp_full_th0", "mtp_v1_th0", "mtp_v2_th0", "mtp_v1_def", "mtp_v2_def"]
plain_tps = {r["prompt"]: r["tps"] for r in rows if r["config"] == "plain" and "tps" in r}
agg = defaultdict(lambda: {"acc": 0, "rounds": 0, "tps": [], "spd": [], "n": 0, "exact": 0, "div": []})
for r in rows:
    for key in ((r["domain"], r["config"]), ("ALL", r["config"])):
        a = agg[key]
        a["n"] += 1
        if "tps" in r:
            a["tps"].append(r["tps"])
            if r["prompt"] in plain_tps:
                a["spd"].append(r["tps"] / plain_tps[r["prompt"]])
        a["acc"] += r.get("acc", 0)
        a["rounds"] += r.get("rounds", 0)
        a["exact"] += 1 if r.get("exact") else 0
        if r.get("first_div") is not None:
            a["div"].append(r["first_div"])

def tau(a):
    return (a["acc"] + a["rounds"]) / a["rounds"] if a["rounds"] else float("nan")

def mean(x):
    return sum(x) / len(x) if x else float("nan")

done = sorted({r["prompt"] for r in rows})
print(f"runs={len(rows)} prompts_seen={len(done)}")
hdr = f"{'domain':11s} {'config':15s} {'tau':>6s} {'tok/s':>7s} {'x plain':>7s} {'exact':>6s} {'1st div (median)':>16s}"
for dom in DOMS + ["ALL"]:
    print("\n" + hdr)
    for c in CFGS:
        a = agg.get((dom, c))
        if not a or not a["n"]:
            continue
        d = sorted(a["div"])
        med = d[len(d) // 2] if d else "-"
        t = tau(a)
        print(f"{dom:11s} {c:15s} {t:6.3f} {mean(a['tps']):7.2f} {mean(a['spd']):7.3f} {a['exact']:>3d}/{a['n']:<2d} {str(med):>16s}")
