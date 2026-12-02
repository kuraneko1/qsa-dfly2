"""Phase 1/2: Single-GPU BF16 Full-Model Chunked DFly2 Trainer for Qwen3.8-27B QSA.

Two-stage execution fits BF16 27B target + 1B DFly2 drafter cleanly on a single 80GB GPU
(Colab A100-80GB / H100-80GB) with zero quantization compromise:
  Stage A (extract): Load frozen BF16 27B QSA -> dump paired-layer (K, V, top_blocks)
                     + last_hidden + init_bundle.pt to local SSD -> free 27B.
  Stage B (train):   Initialize DFly2Drafter from init_bundle.pt (target weight copy)
                     -> train with Chunked LK + D-PACE (alpha=0.5)
                     -> emit real-time metrics.jsonl, periodic checkpoints, best/final
                     safetensors, manifest.json (SHA256), and optional Google Drive mirror.

Examples:
  # Local synthetic E2E check:
  PYTHONPATH=src python scripts/train_dfly2.py --synthetic-e2e --out-dir /tmp/dfly2-e2e --steps 20

  # Colab A100/H100 80GB Phase 1 smoke (real BF16 Qwen3.8-27B-QSA):
  PYTHONPATH=src python scripts/train_dfly2.py \
      --model-id higa2515/Qwen3.8-27B-QSA-BF16 \
      --out-dir /content/runs/smoke \
      --mirror-dir /content/drive/MyDrive/qsa-dfly2-runs/smoke \
      --num-samples 24 --seq-len 4096 --steps 150 --save-every 50
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import gzip
import hashlib
import json
import math
import os
import shutil
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from qsa_dfly2.model import (
    DFly2Config,
    DFly2Drafter,
    ZeroCenteredRMSNorm,
    apply_partial_rope,
    chunked_lk_dpace_loss,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_text(path: Path, text: str) -> None:
    tmp_path = path.with_name(path.name + ".tmp")
    try:
        tmp_path.write_text(text, encoding="utf-8")
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def save_weights(
    state_dict: dict[str, torch.Tensor],
    path: Path,
    metadata: dict[str, str] | None = None,
) -> Path:
    """Atomically save weights as safetensors (with optional string metadata), falling back to .pt."""
    path.parent.mkdir(parents=True, exist_ok=True)
    cpu_sd = {k: v.detach().cpu().contiguous() for k, v in state_dict.items()}
    meta_arg = {str(k): str(v) for k, v in metadata.items()} if metadata else None
    try:
        from safetensors.torch import save_file

        target_path = path if path.suffix == ".safetensors" else path.with_suffix(".safetensors")
        tmp_path = target_path.with_name(target_path.name + ".tmp")
        try:
            if meta_arg is not None:
                save_file(cpu_sd, str(tmp_path), metadata=meta_arg)
            else:
                save_file(cpu_sd, str(tmp_path))
            os.replace(tmp_path, target_path)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise
        return target_path
    except ImportError:
        pt_path = path.with_suffix(".pt")
        tmp_path = pt_path.with_name(pt_path.name + ".tmp")
        try:
            torch.save(cpu_sd, tmp_path)
            os.replace(tmp_path, pt_path)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise
        return pt_path


_HF_REPO_ID: str | None = None
_HF_PREFIX: str = ""


def mirror_file(src: Path, mirror_dir: Path | None, rel_name: str | None = None) -> None:
    if not src.exists():
        return
    name = rel_name or src.name
    if mirror_dir is not None:
        dst = mirror_dir / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    # Also push durable weights/checkpoints to private HF repo if configured
    if _HF_REPO_ID and name in ("best.safetensors", "manifest.json"):
        tok = os.environ.get("HF_TOKEN")
        if tok:
            try:
                from huggingface_hub import HfApi
                api = HfApi(token=tok)
                api.create_repo(repo_id=_HF_REPO_ID, private=True, exist_ok=True)
                path_in_repo = f"{_HF_PREFIX}/{name}".lstrip("/")
                api.upload_file(path_or_fileobj=str(src), path_in_repo=path_in_repo, repo_id=_HF_REPO_ID)
                print(f"[hf-mirror] uploaded {path_in_repo} -> {_HF_REPO_ID}", flush=True)
            except Exception as e:
                print(f"[hf-mirror] warning: failed to upload {name}: {e}", flush=True)


def write_manifest(out_dir: Path, cfg: DFly2Config, summary: dict[str, Any], mirror_dir: Path | None) -> None:
    cfg_path = out_dir / "config.json"
    _atomic_write_text(cfg_path, json.dumps(dataclasses.asdict(cfg), indent=2))
    mirror_file(cfg_path, mirror_dir)

    files = []
    for p in sorted(out_dir.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(out_dir)
        if any(part in {"cache", ".gdrive_stage", "checkpoints"} for part in rel.parts):
            continue
        if p.name == "manifest.json" or p.name.endswith(".tmp"):
            continue
        files.append({"path": str(rel), "bytes": p.stat().st_size, "sha256": sha256_file(p)})

    manifest = {
        "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "summary": summary,
        "files": files,
    }
    m_path = out_dir / "manifest.json"
    _atomic_write_text(m_path, json.dumps(manifest, indent=2))
    mirror_file(m_path, mirror_dir)


def append_metric(metrics_path: Path, record: dict[str, Any], mirror_dir: Path | None = None) -> None:
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()
    mirror_file(metrics_path, mirror_dir)


def build_rope_cos_sin(
    positions: torch.Tensor, rope_dim: int, rope_theta: float = 10_000_000.0
) -> tuple[torch.Tensor, torch.Tensor]:
    half = rope_dim // 2
    inv_freq = 1.0 / (
        rope_theta ** (torch.arange(0, half, device=positions.device, dtype=torch.float32) / half)
    )
    freqs = positions.float().unsqueeze(-1) * inv_freq
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos(), emb.sin()


@torch.no_grad()
def compute_slot_acceptance_metrics(
    draft_hidden: torch.Tensor,
    teacher_hidden: torch.Tensor,
    lm_head_weight: torch.Tensor,
    target_norm: nn.Module | None,
) -> tuple[float, list[float]]:
    dh = target_norm(draft_hidden) if target_norm is not None else draft_hidden
    th = target_norm(teacher_hidden) if target_norm is not None else teacher_hidden
    d_logits = F.linear(dh.to(lm_head_weight.dtype), lm_head_weight).float()
    t_logits = F.linear(th.to(lm_head_weight.dtype), lm_head_weight).float()

    p = F.softmax(t_logits, dim=-1)
    q = F.softmax(d_logits, dim=-1)
    acc = torch.minimum(p, q).sum(dim=-1)
    slot_means = acc.mean(dim=0).tolist()
    surv = torch.cumprod(acc, dim=-1)
    mean_tau = (1.0 + surv.sum(dim=-1)).mean().item()
    return mean_tau, [round(x, 4) for x in slot_means]


def gather_block_kv(
    k_seq: torch.Tensor,
    v_seq: torch.Tensor,
    top_blocks: torch.Tensor,
    anchors: torch.Tensor | None = None,
    block_size: int = 4,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gather target GQA K/V for top_blocks plus the current tail block right before each anchor."""
    n_kv, seq_len, head_dim = k_seq.shape
    n_anc, k_blk = top_blocks.shape
    offsets = torch.arange(block_size, device=top_blocks.device, dtype=torch.long)
    tok_idx = top_blocks.long().unsqueeze(-1) * block_size + offsets
    tok_idx = tok_idx.reshape(n_anc, k_blk * block_size)

    if anchors is not None:
        # Include the incomplete tail block [((A-1)//r)*r .. A-1] excluded from QSAIndexer block scoring
        tail_offsets = torch.arange(-block_size, 0, device=top_blocks.device, dtype=torch.long)
        tail_idx = anchors.long().unsqueeze(-1) + tail_offsets  # [N_anc, block_size]
        tok_idx = torch.cat((tok_idx, tail_idx), dim=-1)
        # Strict causality: context must be strictly before anchor (kv_idx < anchor)
        valid = (tok_idx >= 0) & (tok_idx < anchors.long().unsqueeze(-1)) & (tok_idx < seq_len)
    else:
        valid = (tok_idx >= 0) & (tok_idx < seq_len)

    safe_idx = tok_idx.clamp(0, seq_len - 1)
    flat_idx = safe_idx.reshape(-1)
    ctx_k = k_seq[:, flat_idx, :].view(n_kv, n_anc, -1, head_dim).permute(1, 0, 2, 3).contiguous()
    ctx_v = v_seq[:, flat_idx, :].view(n_kv, n_anc, -1, head_dim).permute(1, 0, 2, 3).contiguous()
    return ctx_k, ctx_v, valid[:, None, None, :]


def load_text_samples(
    data_path: Path | None, num_samples: int, hf_dataset: str, mix_domains: bool = False, skip_offset: int = 0, mix_v2: bool = False
) -> list[str]:
    """Load training texts from local file or ungated HF streaming datasets (web + code + math/reasoning)."""
    texts: list[str] = []
    if data_path is not None and data_path.exists():
        opener = gzip.open if data_path.suffix == ".gz" else open
        with opener(data_path, "rt", encoding="utf-8", errors="ignore") as f:
            if data_path.name.endswith((".jsonl", ".jsonl.gz")):
                for line in f:
                    obj = json.loads(line)
                    for key in ("text", "doc", "content", "prompt"):
                        if key in obj and isinstance(obj[key], str) and len(obj[key]) > 200:
                            texts.append(obj[key])
                            break
                    if len(texts) >= num_samples + skip_offset:
                        break
            else:
                raw = f.read()
                chunk = max(4000, len(raw) // max(1, num_samples))
                for i in range(0, len(raw), chunk):
                    if len(texts) >= num_samples + skip_offset:
                        break
                    texts.append(raw[i : i + chunk])
        return texts[skip_offset : skip_offset + num_samples]

    from datasets import load_dataset

    def _pull(ds_name: str, config: str | None, quota: int, min_chars: int = 1200) -> list[str]:
        out: list[str] = []
        try:
            ds = load_dataset(ds_name, config, split="train", streaming=True) if config else load_dataset(ds_name, split="train", streaming=True)
            seen = 0
            for row in ds:
                txt = ""
                if "text" in row and isinstance(row["text"], str):
                    txt = row["text"]
                elif "content" in row and isinstance(row["content"], str):
                    txt = row["content"]
                elif "messages" in row and isinstance(row["messages"], list):
                    txt = "\n\n".join(f"{m.get('role','')}: {m.get('content','')}" for m in row["messages"] if isinstance(m, dict))
                elif "problem" in row and "solution" in row:
                    txt = f"Problem:\n{row['problem']}\n\nSolution:\n{row['solution']}"
                elif "instruction" in row and "response" in row:
                    txt = f"Instruction:\n{row['instruction']}\n\nResponse:\n{row['response']}"
                if len(txt) < min_chars:
                    continue
                if seen < skip_offset:
                    seen += 1
                    continue
                out.append(txt)
                if len(out) >= quota:
                    break
        except Exception as e:
            print(f"[data] warning: failed to stream {ds_name} ({e}), falling back", flush=True)
        return out

    def _pull_packed(ds_name: str, config: str | None, quota: int, mode: str, target_chars: int = 20000) -> list[str]:
        out, buf, buf_len = [], [], 0
        try:
            ds = load_dataset(ds_name, config, split="train", streaming=True) if config else load_dataset(ds_name, split="train", streaming=True)
            seen = 0
            for row in ds:
                txt = ""
                if mode == "math_chat" and "problem" in row and "solution" in row:
                    sol = row.get("solution") or ""
                    gens = row.get("generations")
                    if isinstance(gens, list) and gens and isinstance(gens[0], str) and len(gens[0]) > len(sol):
                        sol = gens[0]
                    if "<think>" in sol:
                        txt = f"<|im_start|>user\n{row['problem']}<|im_end|>\n<|im_start|>assistant\n{sol}<|im_end|>"
                    else:
                        txt = f"<|im_start|>user\n{row['problem']}<|im_end|>\n<|im_start|>assistant\n<think>\n{sol}\n</think>\n{row.get('answer', '')}<|im_end|>"
                elif mode == "code_chat" and "instruction" in row and "response" in row:
                    txt = f"<|im_start|>user\n{row['instruction']}<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n\n{row['response']}<|im_end|>"
                elif "text" in row and isinstance(row["text"], str):
                    txt = row["text"]
                if len(txt) < 400:
                    continue
                if seen < skip_offset:
                    seen += 1
                    continue
                buf.append(txt); buf_len += len(txt)
                if buf_len >= target_chars:
                    out.append("\n\n".join(buf)); buf, buf_len = [], 0
                    if len(out) >= quota:
                        break
            if buf and len(out) < quota and buf_len >= 4000:
                out.append("\n\n".join(buf))
        except Exception as e:
            print(f"[data] warning: failed to stream {ds_name} ({e})", flush=True)
        print(f"[data] packed {len(out)}/{quota} samples from {ds_name} ({mode})", flush=True)
        return out

    if mix_v2:
        q_math = max(1, int(num_samples * 0.28))
        q_code = max(1, int(num_samples * 0.27))
        q_en = max(1, int(num_samples * 0.23))
        q_ja = max(1, num_samples - q_math - q_code - q_en)
        q_ja_web = max(1, q_ja // 2)
        q_ja_wiki = max(1, q_ja - q_ja_web)
        texts.extend(_pull_packed("open-r1/OpenR1-Math-220k", "default", q_math, "math_chat", target_chars=24000))
        texts.extend(_pull_packed("ise-uiuc/Magicoder-Evol-Instruct-110K", None, q_code, "code_chat", target_chars=22000))
        texts.extend(_pull_packed(hf_dataset, "sample-10BT", q_en, "raw", target_chars=24000))
        texts.extend(_pull_packed("HuggingFaceFW/fineweb-2", "jpn_Jpan", q_ja_web, "raw", target_chars=14000))
        texts.extend(_pull_packed("wikimedia/wikipedia", "20231101.ja", q_ja_wiki, "raw", target_chars=14000))
        import random
        rng = random.Random(1024 + skip_offset)
        rng.shuffle(texts)
        return texts[:num_samples]

    if mix_domains:
        q_math = max(1, int(num_samples * 0.35))
        q_code = max(1, int(num_samples * 0.35))
        q_web = max(1, num_samples - q_math - q_code)
        texts.extend(_pull("open-r1/OpenR1-Math-220k", "default", q_math, min_chars=1500))
        texts.extend(_pull("ise-uiuc/Magicoder-Evol-Instruct-110K", None, q_code, min_chars=800))
        if len(texts) < num_samples:
            texts.extend(_pull(hf_dataset, "sample-10BT", num_samples - len(texts), min_chars=2500))
        import random
        rng = random.Random(42 + skip_offset)
        rng.shuffle(texts)
        return texts[:num_samples]

    return _pull(hf_dataset, "sample-10BT", num_samples, min_chars=1500)


@torch.no_grad()
def extract_real_qsa_cache(
    model_id: str,
    cfg: DFly2Config,
    cache_dir: Path,
    metrics_path: Path,
    mirror_dir: Path | None,
    num_samples: int,
    seq_len: int,
    data_path: Path | None,
    hf_dataset: str,
    top_k_blocks: int = 512,
    mix_domains: bool = False,
    skip_offset: int = 0,
    mix_v2: bool = False,
) -> None:
    """Stage A: Load BF16 Qwen3.8-27B QSA, dump paired-layer (K, V, top_blocks) + h_last + init_bundle."""
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    cache_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    append_metric(metrics_path, {"phase": "extract_load_model", "step": 0, "total_steps": num_samples, "elapsed_sec": 0.0}, mirror_dir)

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
    )
    model.eval()
    lm = model.model.language_model

    # Export init bundle: embed, lm_head, final_norm, paired layers, and optional MTP fusion
    paired_sd = {}
    for idx, il in enumerate(cfg.paired_layers):
        layer = lm.layers[il]
        paired_sd[idx] = {
            "input_layernorm.weight": layer.input_layernorm.weight.detach().cpu(),
            "post_attention_layernorm.weight": layer.post_attention_layernorm.weight.detach().cpu(),
            "self_attn.q_proj.weight": layer.self_attn.q_proj.weight.detach().cpu(),
            "self_attn.k_proj.weight": layer.self_attn.k_proj.weight.detach().cpu(),
            "self_attn.v_proj.weight": layer.self_attn.v_proj.weight.detach().cpu(),
            "self_attn.o_proj.weight": layer.self_attn.o_proj.weight.detach().cpu(),
            "self_attn.q_norm.weight": layer.self_attn.q_norm.weight.detach().cpu(),
            "self_attn.k_norm.weight": layer.self_attn.k_norm.weight.detach().cpu(),
            "mlp.gate_proj.weight": layer.mlp.gate_proj.weight.detach().cpu(),
            "mlp.up_proj.weight": layer.mlp.up_proj.weight.detach().cpu(),
            "mlp.down_proj.weight": layer.mlp.down_proj.weight.detach().cpu(),
        }

    mtp_fusion = None
    mtp_mod = getattr(model, "mtp", None) or getattr(lm, "mtp", None)
    if mtp_mod is not None and hasattr(mtp_mod, "fc"):
        mtp_fusion = {
            "pre_fc_norm_emb": mtp_mod.pre_fc_norm_embedding.weight.detach().cpu(),
            "pre_fc_norm_hid": mtp_mod.pre_fc_norm_hidden.weight.detach().cpu(),
            "fc": mtp_mod.fc.weight.detach().cpu(),
        }

    torch.save(
        {
            "embed_weight": lm.embed_tokens.weight.detach().cpu(),
            "lm_head_weight": model.lm_head.weight.detach().cpu(),
            "final_norm_weight": lm.norm.weight.detach().cpu(),
            "paired_layers_sd": paired_sd,
            "mtp_fusion": mtp_fusion,
        },
        cache_dir / "init_bundle.pt",
    )

    # Register lightweight hooks on paired QSA layers and final decoder layer
    captured_top: dict[int, torch.Tensor] = {}
    captured_k: dict[int, torch.Tensor] = {}
    captured_v: dict[int, torch.Tensor] = {}
    captured_last_h: list[torch.Tensor] = []

    def make_qsa_pre_hook(layer_idx: int):
        def _hook(module, args, kwargs):
            hidden_states = args[0] if args else kwargs["hidden_states"]
            pos_emb = args[1] if len(args) > 1 else kwargs["position_embeddings"]
            cos, sin = pos_emb
            b, l, _ = hidden_states.shape
            k = module.k_norm(module.k_proj(hidden_states).view(b, l, -1, module.head_dim)).transpose(1, 2)
            v = module.v_proj(hidden_states).view(b, l, -1, module.head_dim).transpose(1, 2)
            rope_d = min(cfg.rope_dim, cos.shape[-1])
            k = apply_partial_rope(
                k,
                cos[:, None, :, :rope_d].to(k.dtype),
                sin[:, None, :, :rope_d].to(k.dtype),
                rope_d,
            )
            captured_k[layer_idx] = k[0].detach().to(torch.bfloat16).cpu()
            captured_v[layer_idx] = v[0].detach().to(torch.bfloat16).cpu()

            indexer = module._qsa_indexer
            scores, valid = indexer(hidden_states.float(), cos[0].float(), sin[0].float())
            nb = scores.shape[-1]
            kb = min(nb, top_k_blocks)
            if kb > 0:
                top_idx = scores.topk(kb, dim=-1).indices[0].to(torch.int32).cpu()
            else:
                top_idx = torch.zeros(l, 1, dtype=torch.int32)
            captured_top[layer_idx] = top_idx

        return _hook

    def last_layer_hook(module, args, output):
        h = output[0] if isinstance(output, tuple) else output
        captured_last_h.append(h[0].detach().to(torch.bfloat16).cpu())

    handles = []
    for il in cfg.paired_layers:
        handles.append(lm.layers[il].self_attn.register_forward_pre_hook(make_qsa_pre_hook(il), with_kwargs=True))
    handles.append(lm.layers[-1].register_forward_hook(last_layer_hook))

    req_n = int(num_samples * 1.15) + 4 if mix_v2 else num_samples * 2
    texts = load_text_samples(data_path, req_n, hf_dataset, mix_domains=mix_domains, skip_offset=skip_offset, mix_v2=mix_v2)
    saved = 0
    for txt in texts:
        if saved >= num_samples:
            break
        ids = tokenizer.encode(txt, add_special_tokens=True)
        if len(ids) < max(256, seq_len // 2):
            continue
        out_pt = cache_dir / f"sample_{saved:04d}.pt"
        if out_pt.exists() and out_pt.stat().st_size > 1_000_000:
            saved += 1
            if saved % 50 == 0:
                print(f"[extract {saved:03d}/{num_samples}] skipped existing cache", flush=True)
            continue
        ids = ids[:seq_len]
        input_ids = torch.tensor([ids], dtype=torch.long, device="cuda")

        captured_top.clear()
        captured_k.clear()
        captured_v.clear()
        captured_last_h.clear()
        out = model(input_ids=input_ids, use_cache=False, logits_to_keep=1)
        ks = [captured_k[il] for il in cfg.paired_layers]
        vs = [captured_v[il] for il in cfg.paired_layers]
        tops = [captured_top[il] for il in cfg.paired_layers]

        torch.save(
            {
                "input_ids": input_ids[0].cpu(),
                "last_hidden": captured_last_h[0],
                "ks": ks,
                "vs": vs,
                "tops": tops,
            },
            cache_dir / f"sample_{saved:04d}.pt",
        )
        saved += 1
        append_metric(
            metrics_path,
            {
                "phase": "extract",
                "step": saved,
                "total_steps": num_samples,
                "seq_len": len(ids),
                "vram_gb": round(torch.cuda.memory_allocated() / (1024**3), 2),
                "elapsed_sec": round(time.time() - t0, 2),
            },
            mirror_dir,
        )
        print(f"[extract {saved:03d}/{num_samples}] len={len(ids)} vram={torch.cuda.memory_allocated()/(1024**3):.1f}GB", flush=True)
        del out
        torch.cuda.empty_cache()

    for h in handles:
        h.remove()
    del model, lm
    gc.collect()
    torch.cuda.empty_cache()
    append_metric(
        metrics_path,
        {"phase": "extract_done", "step": saved, "total_steps": saved, "elapsed_sec": round(time.time() - t0, 2)},
        mirror_dir,
    )


def init_drafter_from_bundle(drafter: DFly2Drafter, bundle: dict[str, Any]) -> None:
    """Copy paired QSA layer Attention/FFN + optional MTP fusion weights into DFly2Drafter."""
    paired_sd = bundle.get("paired_layers_sd")
    if paired_sd is not None:
        for i, layer in enumerate(drafter.layers):
            if i in paired_sd:
                layer.load_state_dict(paired_sd[i], strict=True)
    if drafter.correction is not None:
        drafter.correction.init_from_paired_attention(drafter.layers[-1].self_attn)
    mtp_fusion = bundle.get("mtp_fusion")
    if mtp_fusion is not None:
        drafter.init_mtp_fusion_from_target(
            mtp_fusion["pre_fc_norm_emb"],
            mtp_fusion["pre_fc_norm_hid"],
            mtp_fusion["fc"],
        )


def train_from_cache(
    cfg: DFly2Config,
    cache_dir: Path,
    out_dir: Path,
    mirror_dir: Path | None,
    steps: int,
    lr: float,
    n_anchors: int,
    save_every: int,
    eval_every: int,
    chunk_blocks: int,
    device: torch.device,
    dtype: torch.dtype,
    resume_ckpt: Path | None = None,
    init_weights: Path | None = None,
    max_pos_offset: int = 0,
    grad_accum: int = 1,
    warmup_steps: int = 20,
    use_compile: bool = False,
) -> None:
    """Stage B: Train DFly2Drafter from SSD cache with checkpoints, best tracking, and manifest."""
    metrics_path = out_dir / "metrics.jsonl"
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    stop_flag = out_dir / "STOP"
    if stop_flag.exists():
        stop_flag.unlink()
    meta = {
        "title": f"Qwen3.8-27B QSA x DFly2 ({out_dir.name})",
        "paired_layers": list(cfg.paired_layers),
        "gamma": cfg.gamma,
        "steps": steps,
        "lr": lr,
        "n_anchors": n_anchors,
        "pid": os.getpid(),
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    meta_path = out_dir / "run_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    mirror_file(meta_path, mirror_dir)

    bundle = torch.load(cache_dir / "init_bundle.pt", map_location="cpu")
    emb_w = bundle["embed_weight"].to(device=device, dtype=dtype)
    head_w = bundle["lm_head_weight"].to(device=device, dtype=dtype)
    target_norm = ZeroCenteredRMSNorm(cfg.hidden_size, cfg.rms_norm_eps).to(device=device, dtype=dtype)
    target_norm.weight.data.copy_(bundle["final_norm_weight"].to(device=device, dtype=dtype))
    target_norm.requires_grad_(False)

    drafter = DFly2Drafter(cfg).to(device=device, dtype=dtype)
    init_drafter_from_bundle(drafter, bundle)
    if init_weights is not None and init_weights.exists():
        from safetensors.torch import load_file as st_load
        drafter.load_state_dict(st_load(str(init_weights), device=str(device)), strict=True)
        print(f"Warm-started drafter weights from {init_weights}", flush=True)
    raw_drafter = drafter
    if use_compile and device.type == "cuda":
        drafter = torch.compile(drafter, dynamic=True)
        print("Enabled torch.compile(drafter, dynamic=True)", flush=True)
    opt = torch.optim.AdamW(raw_drafter.parameters(), lr=lr, weight_decay=0.01, fused=(device.type == "cuda"))

    start_step = 0
    best_tau = -1.0
    if resume_ckpt is not None and resume_ckpt.exists():
        state = torch.load(resume_ckpt, map_location=device)
        raw_drafter.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        start_step = int(state.get("step", 0))
        best_tau = float(state.get("best_tau", -1.0))
        print(f"Resumed from {resume_ckpt} at step {start_step} (best_tau={best_tau:.3f})", flush=True)
        # Seed metrics.jsonl from Drive mirror (steps <= start_step) so charts stay continuous from Step 1
        if mirror_dir is not None and (mirror_dir / "metrics.jsonl").exists():
            kept_lines = []
            for raw_line in (mirror_dir / "metrics.jsonl").read_text(encoding="utf-8", errors="ignore").splitlines():
                raw_line = raw_line.strip()
                if not raw_line:
                    continue
                try:
                    rec = json.loads(raw_line)
                except Exception:
                    continue
                if rec.get("phase") in ("done", "preempted", "error", "stopping"):
                    continue
                if int(rec.get("step", 0)) <= start_step:
                    kept_lines.append(raw_line)
            if kept_lines:
                txt = "\n".join(kept_lines) + "\n"
                metrics_path.write_text(txt, encoding="utf-8")
                mirror_file(metrics_path, mirror_dir)

    sample_files = sorted(cache_dir.glob("sample_*.pt"))
    if len(sample_files) < 2:
        train_files, val_files = sample_files, sample_files
    else:
        n_val = max(1, len(sample_files) // 10)
        val_files, train_files = sample_files[:n_val], sample_files[n_val:]

    import queue, threading

    def _load_and_pin(path: Path):
        sample = torch.load(path, map_location="cpu")
        if device.type == "cuda":
            sample["input_ids"] = sample["input_ids"].pin_memory()
            sample["last_hidden"] = sample["last_hidden"].pin_memory()
            sample["ks"] = [k.pin_memory() for k in sample["ks"]]
            sample["vs"] = [v.pin_memory() for v in sample["vs"]]
            sample["tops"] = [t.pin_memory() for t in sample["tops"]]
        return sample

    ga_n = max(1, grad_accum)
    prefetch_q: "queue.Queue" = queue.Queue(maxsize=6)
    stop_prefetch = threading.Event()

    def _prefetch_worker():
        idx_cursor = start_step * ga_n
        total_micro = steps * ga_n
        while not stop_prefetch.is_set() and idx_cursor < total_micro:
            fpath = train_files[idx_cursor % len(train_files)]
            try:
                s_obj = _load_and_pin(fpath)
            except Exception as exc:
                prefetch_q.put(exc)
                return
            while not stop_prefetch.is_set():
                try:
                    prefetch_q.put((idx_cursor, s_obj), timeout=0.5)
                    break
                except queue.Full:
                    continue
            idx_cursor += 1

    prefetch_thread = threading.Thread(target=_prefetch_worker, daemon=True)
    prefetch_thread.start()

    def forward_sample(sample_or_path, is_eval: bool = False):
        sample = _load_and_pin(sample_or_path) if isinstance(sample_or_path, Path) else sample_or_path
        nb = device.type == "cuda"
        input_ids = sample["input_ids"].to(device, non_blocking=nb)
        last_hidden = sample["last_hidden"].to(device=device, dtype=dtype, non_blocking=nb)
        ks = [k.to(device=device, dtype=dtype, non_blocking=nb) for k in sample["ks"]]
        vs = [v.to(device=device, dtype=dtype, non_blocking=nb) for v in sample["vs"]]
        tops = [t.to(device, non_blocking=nb) for t in sample["tops"]]

        seq_len = input_ids.shape[0]
        lo = min(64, max(8, seq_len // 8))
        hi = seq_len - cfg.gamma - 2
        if is_eval:
            anchors = torch.linspace(lo, hi, steps=min(n_anchors, max(1, hi - lo)), device=device).long()
        else:
            anchors = torch.randint(lo, hi, (n_anchors,), device=device)

        anchor_emb = F.embedding(input_ids[anchors], emb_w)
        h_prev = last_hidden[anchors - 1]

        pos_delta = 0
        if (not is_eval) and max_pos_offset > seq_len and (torch.rand(1).item() < 0.5):
            pos_delta = int(torch.randint(0, max_pos_offset - seq_len, (1,)).item())
        if pos_delta > 0:
            from qsa_dfly2.model import apply_partial_rope
            d_pos = torch.tensor([[pos_delta]], device=device, dtype=torch.long)
            cos_d, sin_d = build_rope_cos_sin(d_pos, cfg.rope_dim)
            cos_d = cos_d.unsqueeze(1).to(dtype)
            sin_d = sin_d.unsqueeze(1).to(dtype)

        ctx_ks, ctx_vs, ctx_masks = [], [], []
        for i in range(cfg.num_layers):
            ck, cv, cm = gather_block_kv(ks[i], vs[i], tops[i][anchors - 1], anchors=anchors, block_size=4)
            if pos_delta > 0:
                ck = apply_partial_rope(ck, cos_d, sin_d, cfg.rope_dim)
            ctx_ks.append(ck)
            ctx_vs.append(cv)
            ctx_masks.append(cm)

        blk_pos = anchors.unsqueeze(1) + pos_delta + torch.arange(0, 1 + cfg.gamma, device=device).unsqueeze(0)
        cos_blk, sin_blk = build_rope_cos_sin(blk_pos, cfg.rope_dim)
        cos_blk = cos_blk.unsqueeze(1).to(dtype)
        sin_blk = sin_blk.unsqueeze(1).to(dtype)

        h_blk = drafter.forward_block(anchor_emb, h_prev, ctx_ks, ctx_vs, cos_blk, sin_blk, ctx_masks)

        prev_pos = anchors.unsqueeze(1) + torch.arange(0, cfg.gamma, device=device).unsqueeze(0)
        prev_embs = F.embedding(input_ids[prev_pos], emb_w)
        if drafter.correction is not None:
            draft_h = drafter.correction.forward_parallel(
                h_blk, prev_embs, cos_blk, sin_blk, ctx_k=ctx_ks[-1], ctx_v=ctx_vs[-1], ctx_valid_mask=ctx_masks[-1]
            )
        else:
            draft_h = h_blk[:, 1:]

        teacher_h = last_hidden[prev_pos]
        target_ids = input_ids[prev_pos + 1]
        return draft_h, teacher_h, target_ids

    last_step = start_step
    last_loss = float("nan")
    last_tau_cached, last_slots_cached = 1.0, [0.0] * cfg.gamma
    try:
        for step in range(start_step + 1, steps + 1):
            if stop_flag.exists():
                print(f"[STOP] Graceful stop requested before step {step}. Saving checkpoint & exiting...", flush=True)
                append_metric(
                    metrics_path,
                    {"phase": "stopping", "step": last_step, "total_steps": steps, "elapsed_sec": round(time.time() - t0, 2)},
                    mirror_dir,
                )
                break
            last_step = step
            st = time.time()
            # Linear warmup + Cosine LR schedule
            if warmup_steps > 0 and step <= warmup_steps:
                cur_lr = lr * (step / max(1, warmup_steps))
            else:
                progress = (step - warmup_steps) / max(1, steps - warmup_steps)
                cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

            drafter.train()
            opt.zero_grad(set_to_none=True)
            accum_loss = 0.0
            last_dh, last_th = None, None
            for ga in range(ga_n):
                item = prefetch_q.get()
                if isinstance(item, Exception):
                    raise item
                _, s_obj = item
                draft_h, teacher_h, target_ids = forward_sample(s_obj, is_eval=False)
                loss = chunked_lk_dpace_loss(
                    draft_h, teacher_h, head_w, target_norm=target_norm, target_ids=target_ids,
                    chunk_blocks=chunk_blocks, dpace_alpha=0.5,
                ) / ga_n
                loss.backward()
                accum_loss += loss.item()
                if ga == ga_n - 1:
                    last_dh, last_th = draft_h.detach(), teacher_h

            torch.nn.utils.clip_grad_norm_(raw_drafter.parameters(), 1.0)
            opt.step()

            last_loss = accum_loss
            is_log_step = (step == 1 or step % 5 == 0 or step == steps)
            if is_log_step:
                mean_tau, slot_acc = compute_slot_acceptance_metrics(last_dh, last_th, head_w, target_norm)
                last_tau_cached, last_slots_cached = mean_tau, slot_acc
            else:
                mean_tau, slot_acc = last_tau_cached, last_slots_cached
            dt = max(time.time() - st, 1e-6)
            vram_gb = torch.cuda.memory_allocated() / (1024**3) if device.type == "cuda" else 0.0
            rec = {
                "phase": "train",
                "step": step,
                "total_steps": steps,
                "loss": round(last_loss, 5),
                "mean_tau": round(mean_tau, 4),
                "slot_acc": slot_acc,
                "lr": round(cur_lr, 7),
                "tok_per_sec": round((n_anchors * cfg.gamma * ga_n) / dt, 1),
                "vram_gb": round(vram_gb, 2),
                "elapsed_sec": round(time.time() - t0, 2),
            }
            if is_log_step:
                append_metric(metrics_path, rec, mirror_dir)
                print(f"[step {step:04d}/{steps}] loss={rec['loss']:.4f} tau={rec['mean_tau']:.3f} slots={rec['slot_acc']} tok/s={rec['tok_per_sec']:.0f} vram={vram_gb:.1f}GB", flush=True)

            if eval_every > 0 and (step % eval_every == 0 or step == steps):
                drafter.eval()
                with torch.no_grad():
                    val_taus = []
                    for vf in val_files:
                        dh_v, th_v, _ = forward_sample(vf, is_eval=True)
                        vt, vslots = compute_slot_acceptance_metrics(dh_v, th_v, head_w, target_norm)
                        val_taus.append(vt)
                    val_tau = sum(val_taus) / len(val_taus)
                append_metric(
                    metrics_path,
                    {"phase": "eval", "step": step, "total_steps": steps, "mean_tau": round(val_tau, 4), "slot_acc": vslots, "elapsed_sec": round(time.time() - t0, 2)},
                    mirror_dir,
                )
                print(f"[eval {step:04d}] val_tau={val_tau:.4f} (best={best_tau:.4f})", flush=True)
                if val_tau > best_tau:
                    best_tau = val_tau
                    best_path = save_weights(
                        raw_drafter.state_dict(), out_dir / "best.safetensors", metadata=cfg.checkpoint_metadata()
                    )
                    mirror_file(best_path, mirror_dir)

            if save_every > 0 and step % save_every == 0:
                sp = save_weights(
                    raw_drafter.state_dict(), ckpt_dir / f"step_{step:06d}.safetensors", metadata=cfg.checkpoint_metadata()
                )
                mirror_file(sp, mirror_dir, f"checkpoints/{sp.name}")
                resume_path = ckpt_dir / "resume_state.pt"
                torch.save(
                    {"model": raw_drafter.state_dict(), "optimizer": opt.state_dict(), "step": step, "best_tau": best_tau},
                    resume_path,
                )
                mirror_file(resume_path, mirror_dir, "checkpoints/resume_state.pt")
                write_manifest(out_dir, cfg, {"last_step": step, "last_loss": last_loss, "best_tau": best_tau}, mirror_dir)
    finally:
        stop_prefetch.set()
        # Always save final weights, resume state, and manifest even if interrupted or gracefully stopped
        final_path = save_weights(
            raw_drafter.state_dict(), out_dir / "final.safetensors", metadata=cfg.checkpoint_metadata()
        )
        mirror_file(final_path, mirror_dir)
        resume_path = ckpt_dir / "resume_state.pt"
        torch.save(
            {"model": raw_drafter.state_dict(), "optimizer": opt.state_dict(), "step": last_step, "best_tau": best_tau},
            resume_path,
        )
        mirror_file(resume_path, mirror_dir, "checkpoints/resume_state.pt")
        write_manifest(out_dir, cfg, {"last_step": last_step, "last_loss": last_loss, "best_tau": best_tau}, mirror_dir)
        append_metric(
            metrics_path,
            {"phase": "done", "step": last_step, "total_steps": steps, "best_tau": round(best_tau, 4), "elapsed_sec": round(time.time() - t0, 2)},
            mirror_dir,
        )


def run_synthetic_e2e(out_dir: Path, steps: int = 20, device: torch.device = torch.device("cpu")) -> None:
    cache_dir = out_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.jsonl"
    if metrics_path.exists():
        metrics_path.unlink()

    cfg = DFly2Config(
        hidden_size=64, intermediate_size=128, num_attention_heads=4, num_key_value_heads=2,
        head_dim=16, rope_dim=8, paired_layers=(3, 7, 11), gamma=5,
    )
    vocab_size, seq_len, top_k_blk = 128, 96, 8
    torch.manual_seed(42)
    embed_w = torch.randn(vocab_size, cfg.hidden_size) * 0.05
    lm_head_w = torch.randn(vocab_size, cfg.hidden_size) * 0.05
    final_norm_w = torch.zeros(cfg.hidden_size)

    for s_idx in range(4):
        input_ids = torch.randint(0, vocab_size, (seq_len,))
        emb_seq = F.embedding(input_ids, embed_w)
        last_hidden = torch.roll(emb_seq, shifts=-1, dims=0) * 8.0
        ks = [torch.randn(cfg.num_key_value_heads, seq_len, cfg.head_dim) for _ in cfg.paired_layers]
        vs = [torch.randn(cfg.num_key_value_heads, seq_len, cfg.head_dim) for _ in cfg.paired_layers]
        n_blk = seq_len // 4
        tops = [torch.randint(0, max(1, n_blk - 1), (seq_len, min(top_k_blk, n_blk)), dtype=torch.int32) for _ in cfg.paired_layers]
        torch.save({"input_ids": input_ids, "last_hidden": last_hidden, "ks": ks, "vs": vs, "tops": tops}, cache_dir / f"sample_{s_idx:04d}.pt")
    torch.save({"embed_weight": embed_w, "lm_head_weight": lm_head_w, "final_norm_weight": final_norm_w}, cache_dir / "init_bundle.pt")

    train_from_cache(
        cfg=cfg, cache_dir=cache_dir, out_dir=out_dir, mirror_dir=None,
        steps=steps, lr=3e-3, n_anchors=12, save_every=10, eval_every=10,
        chunk_blocks=4, device=device, dtype=torch.float32,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Single-GPU BF16 Full-Model DFly2 Trainer")
    parser.add_argument("--synthetic-e2e", action="store_true")
    parser.add_argument("--model-id", type=str, default="higa2515/Qwen3.8-27B-QSA-BF16")
    parser.add_argument("--data-path", type=Path, default=None)
    parser.add_argument("--hf-dataset", type=str, default="HuggingFaceFW/fineweb-edu")
    parser.add_argument("--out-dir", type=Path, default=Path("runs/smoke"))
    parser.add_argument("--mirror-dir", type=Path, default=None, help="Optional Google Drive mirror dir")
    parser.add_argument("--hf-repo", type=str, default=None, help="Optional private HF repo for weight/checkpoint backup")
    parser.add_argument("--hf-prefix", type=str, default="", help="Subdir prefix inside --hf-repo")
    parser.add_argument("--skip-extract", action="store_true")
    parser.add_argument("--num-samples", type=int, default=24)
    parser.add_argument("--seq-len", type=int, default=4096)
    parser.add_argument("--steps", type=int, default=150)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--n-anchors", type=int, default=32)
    parser.add_argument("--chunk-blocks", type=int, default=8)
    parser.add_argument("--save-every", type=int, default=50)
    parser.add_argument("--eval-every", type=int, default=25)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--mix-domains", action="store_true", help="Mix math/reasoning + code + web datasets")
    parser.add_argument("--mix-v2", action="store_true", help="Phase 2b 4-domain packed mix (Math <think> + Code + EN + JA prose)")
    parser.add_argument("--init-weights", type=Path, default=None, help="Warm-start drafter weights from .safetensors")
    parser.add_argument("--max-pos-offset", type=int, default=0, help="Random RoPE position offset augmentation up to N (e.g. 262144)")
    parser.add_argument("--skip-offset", type=int, default=0)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--warmup-steps", type=int, default=20)
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile(drafter, dynamic=True) for faster training")
    args = parser.parse_args()

    global _HF_REPO_ID, _HF_PREFIX
    _HF_REPO_ID = args.hf_repo
    _HF_PREFIX = args.hf_prefix
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.synthetic_e2e:
        run_synthetic_e2e(args.out_dir, steps=args.steps, device=device)
        return

    cfg = DFly2Config()
    cache_dir = args.out_dir / "cache"
    metrics_path = args.out_dir / "metrics.jsonl"
    if not args.skip_extract:
        extract_real_qsa_cache(
            model_id=args.model_id,
            cfg=cfg,
            cache_dir=cache_dir,
            metrics_path=metrics_path,
            mirror_dir=args.mirror_dir,
            num_samples=args.num_samples,
            seq_len=args.seq_len,
            data_path=args.data_path,
            hf_dataset=args.hf_dataset,
            mix_domains=args.mix_domains,
            skip_offset=args.skip_offset,
            mix_v2=args.mix_v2,
        )

    train_from_cache(
        cfg=cfg,
        cache_dir=cache_dir,
        out_dir=args.out_dir,
        mirror_dir=args.mirror_dir,
        steps=args.steps,
        lr=args.lr,
        n_anchors=args.n_anchors,
        save_every=args.save_every,
        eval_every=args.eval_every,
        chunk_blocks=args.chunk_blocks,
        device=device,
        dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
        resume_ckpt=args.resume,
        init_weights=args.init_weights,
        max_pos_offset=args.max_pos_offset,
        grad_accum=args.grad_accum,
        warmup_steps=args.warmup_steps,
        use_compile=args.compile,
    )


if __name__ == "__main__":
    main()
