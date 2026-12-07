#!/usr/bin/env python3
"""Draft-vocab v1/v2 A/B for DFly2 and MTP on the IKISUGI qsa27b engine (single-GPU local benchmark).

Runs every prompt of configs/draft_vocab/ab_prompts_16.json (official Qwen3.8 chat template, 256 tokens) through
plain decode (twice, determinism check) and DFly2 / MTP k=3 with {full vocab, v1, v2} x {default controller,
--draft-thresh 0 --no-adaptive-spec}.  One JSON line per run: tok/s, rounds, accepted/drafted, mean_tau, generated
ids and the first token where the output departs from plain decode.  Summarise with report_draft_vocab_ab.py.

  python3 bench_draft_vocab_ab.py ab_prompts_16.json results.jsonl [--v1 OLD.txt] [--v2 NEW.txt]
"""
import json, os, re, subprocess, sys, time

BIN = os.path.expanduser("~/Strata-dfly2/engine/build-sm70/strata-qsa27b")
MODEL = "./models/qsa27b/v2-check-20261120/Qwen3.8-27B-QSA-Unsloth-UD-Q4_K_M.gguf"
DFLY2 = "./models/qsa27b/dfly2-runs/dfly2-p4/best.safetensors"
V1 = "./models/qsa27b/draft_vocab_48k.txt"
V2 = "./models/qsa27b/draft_vocab_48k_v2.txt"
for _flag, _name in (("--v1", "V1"), ("--v2", "V2")):
    if _flag in sys.argv:
        _i = sys.argv.index(_flag)
        globals()[_name] = sys.argv[_i + 1]
        del sys.argv[_i : _i + 2]
TH0 = ["--draft-thresh", "0", "--no-adaptive-spec"]
DF = ["--dfly2", DFLY2, "--dfly2-q4"]
MTP = ["--mtp-k", "3"]
CONFIGS = [
    ("plain", []),
    ("plain2", []),  # determinism check of the reference itself
    ("dfly2_full_th0", DF + TH0),
    ("dfly2_v1_def", DF + ["--draft-vocab-file", V1]),
    ("dfly2_v2_def", DF + ["--draft-vocab-file", V2]),
    ("dfly2_v1_th0", DF + ["--draft-vocab-file", V1] + TH0),
    ("dfly2_v2_th0", DF + ["--draft-vocab-file", V2] + TH0),
    ("mtp_full_th0", MTP + TH0),
    ("mtp_v1_def", MTP + ["--draft-vocab-file", V1]),
    ("mtp_v2_def", MTP + ["--draft-vocab-file", V2]),
    ("mtp_v1_th0", MTP + ["--draft-vocab-file", V1] + TH0),
    ("mtp_v2_th0", MTP + ["--draft-vocab-file", V2] + TH0),
]

prompts = json.load(open(sys.argv[1]))
out = open(sys.argv[2], "a", encoding="utf-8")
env = dict(os.environ, CUDA_VISIBLE_DEVICES="1")  # GPU1 only: GPU0 belongs to another agent
for p in prompts:
    ref_tokens = None
    for cname, extra in CONFIGS:
        cmd = [BIN, "-m", MODEL, "--tokens", ",".join(map(str, p["ids"])), "-n", str(p["n_gen"]), "--ctx", "8192"] + extra
        t0 = time.time()
        r = subprocess.run(cmd, env=env, capture_output=True, text=True)
        txt = r.stdout + "\n" + r.stderr
        gen = [l for l in txt.splitlines() if "gen=" in l and "tok/s" in l]
        toks = [l for l in r.stdout.splitlines() if l.startswith("tokens:")]
        rec = {"prompt": p["name"], "domain": p["domain"], "config": cname, "rc": r.returncode,
               "wall": round(time.time() - t0, 1)}
        if gen:
            g = gen[-1]
            m = re.search(r"gen=(\d+) \(([0-9.]+) ms, ([0-9.]+) tok/s\)", g)
            if m:
                rec.update(n=int(m.group(1)), tps=float(m.group(3)))
            m = re.search(r"rounds=(\d+) accepted=(\d+)/(\d+) mean_tau=([0-9.]+)", g)
            if m:
                rec.update(rounds=int(m.group(1)), acc=int(m.group(2)), drafted=int(m.group(3)), tau=float(m.group(4)))
            bo = re.search(r"adaptive back-off ran (\d+) plain tokens", txt)
            rec["backoff_plain"] = int(bo.group(1)) if bo else 0
        if toks:
            ids = [int(x) for x in re.findall(r"-?\d+", toks[-1].split(":", 1)[1])]
            if cname == "plain":
                ref_tokens = ids
            rec["gen_ids"] = ids
            if ref_tokens is not None:
                rec["exact"] = ids == ref_tokens
                div = next((i for i, (a, b) in enumerate(zip(ids, ref_tokens)) if a != b), None)
                rec["first_div"] = div if div is not None else (None if len(ids) == len(ref_tokens) else min(len(ids), len(ref_tokens)))
        if r.returncode != 0:
            rec["err"] = txt[-400:]
        out.write(json.dumps(rec, ensure_ascii=False) + "\n")
        out.flush()
print("AB_DONE", flush=True)
