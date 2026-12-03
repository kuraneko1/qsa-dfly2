#!/usr/bin/env python3
"""Phase 3 v2 Online Distillation Trainer for Qwen3.8-27B QSA DFly2.

Upgrades in v2:
1. Hard HF Write Pre-Flight Check: If --hf-repo is set, verifies HF_TOKEN and uploads
   a preflight marker BEFORE loading the 27B model. Fails immediately instead of silently skipping.
2. Stratified 4-Domain Batching: Dedicated background queues for math / code / en / ja so every
   optimizer step trains on a balanced 4-domain batch (1 math + 1 code + 1 en + 1 ja),
   eliminating step-to-step domain gradient variance.
3. Per-Domain Val Tau Logging: Fixed held-out validation set (3 per domain = 12 seqs) logs
   both overall val_tau and per-domain domain_tau={math, code, en, ja} for WebUI switching.
4. Zero-disk online distillation + FLA 0.6.0 + W8A8 FP8 Teacher/Drafter + static-shape torch.compile.

Phase 5 (``--data-mix v2``, default): one document per row from src/qsa_dfly2/data_v2.py (no orphaned
document tails, no cross-document context, official Qwen3.8 chat format, generated-token masks, held-out val
split), anchors only on generated tokens from the first response token on (no 64-token floor, no 15% non-assistant
share, sampled without replacement), D-PACE weights on the teacher argmax (``--dpace-target``), optional argmax CE,
and a greedy-chain validation metric (``greedy_tau``) used for best-checkpoint selection.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import queue
import random
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Iterator, Sequence

import torch
import torch.nn.functional as F
from safetensors.torch import load_file as st_load

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from qsa_dfly2 import data_v2
from qsa_dfly2.fast_ops import (
    ar_greedy_chain_metrics,
    compute_observable_confidence_targets,
    fast_chunked_lk_dpace_loss,
    gather_block_kv_fixed,
    greedy_chain_metrics,
    maybe_enable_fp8_drafter,
    maybe_enable_fp8_teacher,
    sampling_acceptance_metrics,
)
from qsa_dfly2.model import (
    DFly2Config,
    DFly2Drafter,
    ZeroCenteredRMSNorm,
    apply_partial_rope,
)
from qsa_dfly2.optim import (
    MasterWeightMuonAdamW,
    build_new_module_lr_scales,
    validate_adamw_inner_state,
)

sys.path.insert(0, str(REPO_ROOT / "scripts"))
import train_dfly2 as _td
from train_dfly2 import (
    append_metric,
    build_rope_cos_sin,
    compute_slot_acceptance_metrics,
    init_drafter_from_bundle,
    mirror_file,
    save_weights,
    sha256_file,
    write_manifest,
)

DOMAINS = ("math", "code", "en", "ja")


def verify_hf_write_access(repo_id: str, prefix: str) -> None:
    """Hard pre-flight check: fail immediately if HF_TOKEN is missing or repo upload fails."""
    tok = (os.environ.get("HF_TOKEN") or "").strip()
    if not tok:
        tok_path = Path.home() / ".cache" / "huggingface" / "token"
        if tok_path.exists():
            tok = tok_path.read_text(encoding="utf-8").strip()
            if tok:
                os.environ["HF_TOKEN"] = tok
    if not tok:
        raise RuntimeError(
            "FATAL: --hf-repo was specified but HF_TOKEN is empty (env & ~/.cache/huggingface/token missing). "
            "Refusing to start training without verified checkpoint backup."
        )
    from huggingface_hub import HfApi

    api = HfApi(token=tok)
    api.create_repo(repo_id=repo_id, private=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
        json.dump({"preflight_ok": True, "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, tf)
        tmp_path = tf.name
    try:
        path_in_repo = f"{prefix}/.preflight_ok".lstrip("/")
        api.upload_file(path_or_fileobj=tmp_path, path_in_repo=path_in_repo, repo_id=repo_id)
        print(f"[hf-preflight] OK: verified write access to {repo_id}/{path_in_repo}", flush=True)
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass


def verify_gdrive_access(gdrive_dest: str) -> None:
    """Verify rclone + gdrive remote works BEFORE loading 27B model."""
    import subprocess
    try:
        r = subprocess.run(
            ["rclone", "mkdir", "--timeout=60s", "--contimeout=30s", "--retries=2", gdrive_dest],
            capture_output=True,
            text=True,
            timeout=60.0,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"FATAL: --gdrive-dest '{gdrive_dest}' preflight timed out after 60s") from exc
    if r.returncode != 0:
        raise RuntimeError(f"FATAL: --gdrive-dest '{gdrive_dest}' failed preflight: {r.stderr.strip()}")
    print(f"[gdrive-preflight] OK: verified write access to {gdrive_dest}", flush=True)


def rclone_upload_file(
    src: Path,
    gdrive_dest: str,
    remote_name: str | None = None,
    timeout_sec: float | None = None,
) -> bool:
    import subprocess
    if not src.exists():
        return False
    eff_timeout = max(300.0, src.stat().st_size / 1.5e6) if timeout_sec is None else float(timeout_sec)
    dst_name = remote_name or src.name
    try:
        r = subprocess.run(
            [
                "rclone",
                "copyto",
                "--drive-chunk-size=128M",
                "--timeout=60s",
                "--contimeout=30s",
                "--retries=2",
                str(src),
                f"{gdrive_dest}/{dst_name}",
            ],
            capture_output=True,
            text=True,
            timeout=eff_timeout,
        )
    except subprocess.TimeoutExpired:
        print(f"[gdrive] warning: upload {dst_name} timed out after {eff_timeout:.0f}s", flush=True)
        return False
    if r.returncode == 0:
        print(f"[gdrive] uploaded {dst_name} -> {gdrive_dest}/{dst_name}", flush=True)
        return True
    print(f"[gdrive] warning: failed to upload {dst_name}: {r.stderr.strip()[:300]}", flush=True)
    return False


class AsyncGDriveUploader:
    """Non-blocking background uploader so mid-training rclone never stalls the GPU at 0%."""

    def __init__(self, gdrive_dest: str, stage_dir: Path) -> None:
        self.gdrive_dest = gdrive_dest
        self.stage_dir = stage_dir
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._pending: tuple[list[tuple[Path, str]], int | None] | None = None
        self._seq = 0
        self.last_uploaded_best_step: int | None = None

    def _cleanup_batch(self, items: list[tuple[Path, str]]) -> None:
        dirs: set[Path] = set()
        for path, _ in items:
            dirs.add(path.parent)
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
        for d in dirs:
            if d != self.stage_dir:
                try:
                    d.rmdir()
                except OSError:
                    pass

    def submit(self, files: list[tuple[Path, str]], best_step_tag: int | None = None) -> None:
        import shutil
        if not self.gdrive_dest:
            return
        self.stage_dir.mkdir(parents=True, exist_ok=True)
        with self._lock:
            self._seq += 1
            batch_id = self._seq
        ts = int(time.time() * 1000)
        batch_dir = self.stage_dir / f"{ts}_{batch_id}"
        batch_dir.mkdir(parents=True, exist_ok=True)
        staged: list[tuple[Path, str]] = []
        for src_path, remote_name in files:
            if src_path.exists():
                dst = batch_dir / remote_name
                shutil.copy2(src_path, dst)
                staged.append((dst, remote_name))
        if not staged:
            try:
                batch_dir.rmdir()
            except OSError:
                pass
            return
        with self._lock:
            old_pending = self._pending
            self._pending = (staged, best_step_tag)
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._run, daemon=True)
                self._thread.start()
        if old_pending is not None:
            self._cleanup_batch(old_pending[0])

    def _run(self) -> None:
        while True:
            with self._lock:
                item = self._pending
                self._pending = None
            if not item:
                return
            batch, best_step_tag = item
            aborted = False
            try:
                for local_path, remote_name in batch:
                    try:
                        if aborted:
                            continue
                        ok = rclone_upload_file(local_path, self.gdrive_dest, remote_name=remote_name)
                        if not ok:
                            aborted = True
                            print(f"[gdrive] warning: aborting remaining uploads in batch after {remote_name} failed", flush=True)
                            continue
                        if remote_name == "best.safetensors" and best_step_tag is not None:
                            self.last_uploaded_best_step = best_step_tag
                    finally:
                        try:
                            local_path.unlink(missing_ok=True)
                        except OSError:
                            pass
            finally:
                self._cleanup_batch(batch)

    def wait_idle(self) -> None:
        t = None
        with self._lock:
            t = self._thread
        if t is not None and t.is_alive():
            print("[gdrive] waiting for background upload thread to finish...", flush=True)
            t.join()


def _infinite_packed_stream(
    ds_name: str,
    config: str | None,
    mode: str,
    target_chars: int,
    seed: int,
) -> Iterator[str]:
    """Infinite per-document text stream (token-level packing + doc_id handled in worker)."""
    from datasets import load_dataset

    epoch = 0
    while True:
        try:
            ds = (
                load_dataset(ds_name, config, split="train", streaming=True)
                if config
                else load_dataset(ds_name, split="train", streaming=True)
            )
            if epoch > 0:
                ds = ds.shuffle(seed=seed + epoch * 997, buffer_size=1024)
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
                        txt = (
                            f"<|im_start|>user\n{row['problem']}<|im_end|>\n"
                            f"<|im_start|>assistant\n<think>\n{sol}\n</think>\n{row.get('answer', '')}<|im_end|>"
                        )
                elif mode == "code_chat" and "instruction" in row and "response" in row:
                    txt = (
                        f"<|im_start|>user\n{row['instruction']}<|im_end|>\n"
                        f"<|im_start|>assistant\n<think>\n</think>\n\n{row['response']}<|im_end|>"
                    )
                elif "text" in row and isinstance(row["text"], str):
                    txt = row["text"]
                if len(txt) < 400:
                    continue
                yield txt
        except Exception as e:
            print(f"[stream] warning on {ds_name} (epoch={epoch}): {e}", flush=True)
            time.sleep(2.0)
        epoch += 1


def _ja_mixed_stream(seed: int) -> Iterator[str]:
    """Alternates 50/50 between FineWeb-2 Japanese and Japanese Wikipedia."""
    web = _infinite_packed_stream("HuggingFaceFW/fineweb-2", "jpn_Jpan", "raw", 15000, seed + 4)
    wiki = _infinite_packed_stream("wikimedia/wikipedia", "20231101.ja", "raw", 15000, seed + 5)
    toggle = 0
    while True:
        yield next(web if toggle % 2 == 0 else wiki)
        toggle += 1


def _infinite_pretokenized_stream(ds_name: str, seq_len: int, seed: int, source_filter: str | None = None) -> Iterator[tuple[list[int], list[bool], list[int]]]:
    """Infinite packed (input_ids, assistant_mask, doc_id) stream from pre-tokenized Qwen3.8-27B on-policy datasets."""
    from datasets import load_dataset
    epoch = 0
    doc_counter = 0
    while True:
        buf_ids: list[int] = []
        buf_msk: list[bool] = []
        buf_doc: list[int] = []
        try:
            ds = load_dataset(ds_name, split="train", streaming=True)
            ds = ds.shuffle(seed=seed + epoch * 997, buffer_size=512)
            for row in ds:
                if source_filter is not None:
                    src = str(row.get("source", "") or row.get("kind", "")).lower()
                    if source_filter == "code" and not any(k in src for k in ("code", "agent", "swe", "prog")):
                        continue
                    if source_filter == "math" and not any(k in src for k in ("math", "gsm", "aime", "reason", "olymp", "science")):
                        continue
                ids = row.get("input_ids")
                if not isinstance(ids, list) or len(ids) < 64:
                    continue
                n = len(ids)
                lm = row.get("loss_mask")
                if isinstance(lm, list) and len(lm) == n:
                    msk = [bool(x) for x in lm]
                elif row.get("answer_start") is not None:
                    astart = int(row["answer_start"])
                    msk = [i >= astart for i in range(n)]
                else:
                    msk = [True] * n
                doc_counter += 1
                buf_ids.extend(int(x) for x in ids)
                buf_msk.extend(msk)
                buf_doc.extend([doc_counter] * n)
                while len(buf_ids) >= seq_len:
                    yield (buf_ids[:seq_len], buf_msk[:seq_len], buf_doc[:seq_len])
                    buf_ids = buf_ids[seq_len:]
                    buf_msk = buf_msk[seq_len:]
                    buf_doc = buf_doc[seq_len:]
        except Exception as e:
            print(f"[stream] warning on pretokenized {ds_name} (epoch={epoch}): {e}", flush=True)
            time.sleep(2.0)
        epoch += 1


def _build_assistant_mask_from_ids(ids: list[int], asst_prefix: list[int], im_end_id: int) -> list[bool]:
    """Mark tokens strictly inside <|im_start|>assistant\n ... <|im_end|> spans."""
    n = len(ids)
    plen = len(asst_prefix)
    if plen == 0 or im_end_id < 0:
        return [True] * n
    msk = [False] * n
    in_asst = False
    i = 0
    found_any = False
    while i < n:
        if not in_asst and i + plen <= n and ids[i : i + plen] == asst_prefix:
            in_asst = True
            found_any = True
            i += plen
            continue
        if in_asst:
            if ids[i] == im_end_id:
                in_asst = False
            else:
                msk[i] = True
        i += 1
    return msk if found_any else [True] * n


def _infinite_messages_chat_stream(ds_name: str, target_chars: int, seed: int) -> Iterator[str]:
    """Infinite per-conversation Qwen3.8 chat stream (token-level packing + doc_id in worker)."""
    from datasets import load_dataset
    epoch = 0
    while True:
        try:
            ds = load_dataset(ds_name, split="train", streaming=True)
            ds = ds.shuffle(seed=seed + epoch * 997, buffer_size=512)
            for row in ds:
                msgs = row.get("messages")
                if not isinstance(msgs, list) or not msgs:
                    continue
                parts = []
                for m in msgs:
                    role = m.get("role", "user")
                    content = m.get("content", "")
                    if content:
                        parts.append(f"<|im_start|>{role}\n{content}<|im_end|>")
                txt = "\n".join(parts)
                if len(txt) < 120:
                    continue
                yield txt
        except Exception as e:
            print(f"[stream] warning on messages {ds_name} (epoch={epoch}): {e}", flush=True)
            time.sleep(2.0)
        epoch += 1


def _pack_text_to_seq_stream(
    text_iter: Iterator[str],
    tokenizer,
    seq_len: int,
    asst_prefix: list[int],
    im_end_id: int,
    doc_id_start: int = 10_000_000,
) -> Iterator[tuple[list[int], list[bool], list[int]]]:
    """Pack per-document text stream into exact seq_len (ids, mask, doc_id) 3-tuples before blending."""
    buf_ids: list[int] = []
    buf_msk: list[bool] = []
    buf_doc: list[int] = []
    doc_counter = doc_id_start
    for txt in text_iter:
        ids = tokenizer.encode(txt, add_special_tokens=True)
        if len(ids) < 32:
            continue
        msk = _build_assistant_mask_from_ids(ids, asst_prefix, im_end_id)
        doc_counter += 1
        buf_ids.extend(ids)
        buf_msk.extend(msk)
        buf_doc.extend([doc_counter] * len(ids))
        while len(buf_ids) >= seq_len:
            yield (buf_ids[:seq_len], buf_msk[:seq_len], buf_doc[:seq_len])
            buf_ids = buf_ids[seq_len:]
            buf_msk = buf_msk[seq_len:]
            buf_doc = buf_doc[seq_len:]


def _blend_streams(primary: Iterator, secondary: Iterator, secondary_every: int = 5) -> Iterator:
    """Yields (secondary_every-1) items from primary, then 1 item from secondary (e.g. 80/20 on-policy + QSA long-ctx)."""
    idx = 0
    while True:
        idx += 1
        yield next(secondary if (idx % secondary_every == 0) else primary)


class StratifiedTokenStream:
    """4 dedicated per-domain background queues (math / code / en / ja) for stratified balanced batching."""

    def __init__(self, tokenizer, seq_len: int, seed: int = 2026, queue_size: int = 6, data_mix: str = "onpolicy",
                 split: str = "train", val_pct: float = 1.0, buckets: tuple[int, ...] = data_v2.DEFAULT_BUCKETS,
                 gamma: int = 5, local_dir: str | None = None, ja_nothink_weight: float = 0.4,
                 ja_think_hf_id: str = data_v2.DEFAULT_JA_THINK_HF_ID,
                 ja_think_revision: str | None = None,
                 en_think_hf_id: str = "",
                 en_own_weight: float = 0.0,
                 en_think_revision: str | None = None,
                 code_think_hf_id: str = "",
                 code_own_weight: float = 0.0,
                 code_think_revision: str | None = None,
                 math_think_hf_id: str = "",
                 math_own_weight: float = 0.0,
                 math_think_revision: str | None = None,
                 exclude_user_prompt_hashes: set[str] | None = None) -> None:
        self.tokenizer = tokenizer
        self.stats: dict = {}
        self.stats_lock = threading.Lock()
        self.seq_len = seq_len
        self.seed = seed
        self.data_mix = data_mix
        self.stop_event = threading.Event()
        self._exclude_hashes = set(exclude_user_prompt_hashes) if exclude_user_prompt_hashes else set()
        self.queues: dict[str, "queue.Queue[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]"] = {
            d: queue.Queue(maxsize=queue_size) for d in DOMAINS
        }
        self._user_prefix = tokenizer.encode("<|im_start|>user\n", add_special_tokens=False)
        self._asst_prefix = tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
        _end_ids = tokenizer.encode("<|im_end|>", add_special_tokens=False)
        self._im_end_id = _end_ids[0] if _end_ids else -1
        def _pack_txt(it: Iterator[str], doc_start: int) -> Iterator[tuple[list[int], list[bool], list[int]]]:
            return _pack_text_to_seq_stream(it, tokenizer, seq_len, self._asst_prefix, self._im_end_id, doc_id_start=doc_start)

        if data_mix == "v2":
            # Phase 5/6: one document per row (no orphaned tails / cross-doc context), official chat format,
            # generated-token masks only, no raw web text, held-out split (see src/qsa_dfly2/data_v2.py).
            stream_map = data_v2.build_domain_streams(
                tokenizer, seq_len, gamma=gamma, seed=seed, split=split, val_pct=val_pct,
                buckets=buckets, local_dir=local_dir, stats=self.stats, stats_lock=self.stats_lock,
                ja_nothink_weight=ja_nothink_weight, ja_think_hf_id=ja_think_hf_id,
                ja_think_revision=ja_think_revision,
                en_think_hf_id=en_think_hf_id, en_own_weight=en_own_weight,
                en_think_revision=en_think_revision,
                code_think_hf_id=code_think_hf_id, code_own_weight=code_own_weight,
                code_think_revision=code_think_revision,
                math_think_hf_id=math_think_hf_id, math_own_weight=math_own_weight,
                math_think_revision=math_think_revision,
            )
        elif data_mix == "onpolicy":
            # 80% Qwen3.8-27B On-policy generated responses + 20% QSA long-context corpus (all blended at exact seq_len units)
            dao_en = _infinite_pretokenized_stream("DaoCloud/Qwen3.8-27B-Drafter-SFT", seq_len, seed + 11)
            whittle_math = _infinite_pretokenized_stream("logic65/whittle-distill-qwen3.8-27b", seq_len, seed + 12)
            whittle_code = _infinite_pretokenized_stream("logic65/whittle-distill-qwen3.8-27b", seq_len, seed + 22)
            dao_code = _infinite_pretokenized_stream("DaoCloud/Qwen3.8-27B-Drafter-SFT", seq_len, seed + 13, source_filter="code")
            math_qsa = _pack_txt(_infinite_packed_stream("open-r1/OpenR1-Math-220k", "default", "math_chat", 26000, seed + 1), 10_000_000)
            ja_onpolicy = _pack_txt(_infinite_messages_chat_stream("Takenoko12345678/Japanese-SFT-Qwen3.8-27B-10K", 18000, seed + 15), 20_000_000)
            en_qsa = _pack_txt(_infinite_packed_stream("HuggingFaceFW/fineweb-edu", "sample-10BT", "raw", 26000, seed + 3), 30_000_000)
            ja_qsa = _pack_txt(_ja_mixed_stream(seed), 40_000_000)
            stream_map: dict[str, Iterator] = {
                "math": _blend_streams(whittle_math, math_qsa, secondary_every=5),
                "code": _blend_streams(dao_code, whittle_code, secondary_every=4),
                "en": _blend_streams(dao_en, en_qsa, secondary_every=5),
                "ja": _blend_streams(ja_onpolicy, ja_qsa, secondary_every=5),
            }
        else:
            stream_map = {
                "math": _pack_txt(_infinite_packed_stream("open-r1/OpenR1-Math-220k", "default", "math_chat", 26000, seed + 1), 10_000_000),
                "code": _pack_txt(_infinite_packed_stream("ise-uiuc/Magicoder-Evol-Instruct-110K", None, "code_chat", 24000, seed + 2), 20_000_000),
                "en": _pack_txt(_infinite_packed_stream("HuggingFaceFW/fineweb-edu", "sample-10BT", "raw", 26000, seed + 3), 30_000_000),
                "ja": _pack_txt(_ja_mixed_stream(seed), 40_000_000),
            }
        self.threads = []
        for dom, it in stream_map.items():
            t = threading.Thread(target=self._worker, args=(dom, it), daemon=True)
            t.start()
            self.threads.append(t)

    def _worker(self, dom: str, it: Iterator) -> None:
        q = self.queues[dom]
        buf_ids: list[int] = []
        buf_msk: list[bool] = []
        buf_doc: list[int] = []
        doc_counter = 10_000_000  # distinct range from pretokenized doc_ids

        def _put_item(obj) -> None:
            while not self.stop_event.is_set():
                try:
                    q.put(obj, timeout=0.5)
                    return
                except queue.Full:
                    continue

        def _emit(ids_c: list[int], msk_c: list[bool], doc_c: list[int]) -> None:
            t_ids = torch.tensor(ids_c, dtype=torch.long)
            t_msk = torch.tensor(msk_c, dtype=torch.bool)
            t_doc = torch.tensor(doc_c, dtype=torch.long)
            _put_item((t_ids, t_msk, t_doc))

        consec_err = 0
        while not self.stop_event.is_set():
            try:
                item = next(it)
                consec_err = 0
            except StopIteration:
                _put_item(RuntimeError(f"Data stream exhausted for domain '{dom}'"))
                return
            except Exception as exc:
                consec_err += 1
                if consec_err >= 20:
                    _put_item(RuntimeError(f"Data stream for domain '{dom}' failed {consec_err}x: {exc}"))
                    return
                time.sleep(0.5)
                continue
            if isinstance(item, tuple) and len(item) == 3:
                ids, msk, doc = item
                if 0 < len(ids) <= self.seq_len:  # v2 rows are bucketed (<= seq_len); legacy rows == seq_len
                    if self.data_mix == "v2" and self._exclude_hashes:
                        u_hash = data_v2.user_prompt_hash_from_ids(ids, self._user_prefix, self._im_end_id, self.tokenizer)
                        if u_hash and u_hash in self._exclude_hashes:
                            with self.stats_lock:
                                self.stats["_val_leak_skipped"] = self.stats.get("_val_leak_skipped", 0) + 1
                            continue
                    _emit(ids, msk, doc)
                continue
            elif isinstance(item, tuple) and len(item) == 2:
                ids, msk = item
                doc_counter += 1
                doc = [doc_counter] * len(ids)
            elif isinstance(item, list):
                ids = item
                msk = _build_assistant_mask_from_ids(ids, self._asst_prefix, self._im_end_id)
                doc_counter += 1
                doc = [doc_counter] * len(ids)
            else:
                ids = self.tokenizer.encode(item, add_special_tokens=True)
                if len(ids) < 32:
                    continue
                msk = _build_assistant_mask_from_ids(ids, self._asst_prefix, self._im_end_id)
                doc_counter += 1
                doc = [doc_counter] * len(ids)
            buf_ids.extend(ids)
            buf_msk.extend(msk)
            buf_doc.extend(doc)
            while len(buf_ids) >= self.seq_len and not self.stop_event.is_set():
                _emit(buf_ids[: self.seq_len], buf_msk[: self.seq_len], buf_doc[: self.seq_len])
                buf_ids = buf_ids[self.seq_len :]
                buf_msk = buf_msk[self.seq_len :]
                buf_doc = buf_doc[self.seq_len :]

    def next_seq(self, domain: str, timeout: float = 120.0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        try:
            item = self.queues[domain].get(timeout=timeout)
        except queue.Empty as exc:
            raise TimeoutError(f"Data stream timed out after {timeout:.0f}s for domain '{domain}'") from exc
        if isinstance(item, BaseException):
            raise item
        return item

    def snapshot_stats(self) -> dict[str, dict[str, int]]:
        """Thread-safe shallow snapshot of per-source loader stats while workers are running."""
        with self.stats_lock:
            return {
                str(sk): dict(sv)
                for sk, sv in self.stats.items()
                if isinstance(sv, dict)
            }

    def close(self) -> None:
        self.stop_event.set()


def sort_domains_by_length(rows_step: dict[str, tuple[torch.Tensor, ...]], domains: Sequence[str] = DOMAINS) -> list[str]:
    """Order domains by bucket sequence length so Teacher B=2 pairs short with short and long with long."""
    return sorted(domains, key=lambda d: int(rows_step[d][0].shape[0]))


def domain_chunk_divisor(chunks_step: dict[str, int], dom: str, balance_mode: str) -> float:
    """Loss denominator per micro-chunk: domain-equal prevents short-doc domains (e.g. JA NoThink) from shrinking."""
    if balance_mode == "equal":
        n_active = sum(1 for c in chunks_step.values() if c > 0)
        return float(max(1, n_active) * max(1, chunks_step[dom]))
    if balance_mode == "chunk":
        return float(max(1, sum(chunks_step.values())))
    raise ValueError(f"unknown domain_loss_balance: {balance_mode}")


def build_optimizer_param_groups(
    model: torch.nn.Module,
    weight_decay: float = 0.01,
    new_module_lr_scale: float = 1.0,
) -> list[dict]:
    """Split trainable params into matrix weights (decayed) and 1D/norm/bias/gate/mask params (no decay)."""
    no_decay_tags = ("norm", "bias", "inj_gate", "inj_mask_gate", "mask_emb", "block_gate_bias")
    scale_val = float(new_module_lr_scale)
    if scale_val <= 0.0:
        raise ValueError(f"new_module_lr_scale must be > 0, got {new_module_lr_scale}")
    lr_scales = build_new_module_lr_scales(model, scale_val) if scale_val != 1.0 else {}

    if not lr_scales:
        decay: list[torch.nn.Parameter] = []
        no_decay: list[torch.nn.Parameter] = []
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            lname = name.lower()
            if param.ndim < 2 or any(tag in lname for tag in no_decay_tags):
                no_decay.append(param)
            else:
                decay.append(param)
        groups: list[dict] = []
        if decay:
            groups.append({"params": decay, "weight_decay": weight_decay})
        if no_decay:
            groups.append({"params": no_decay, "weight_decay": 0.0})
        return groups

    grouped: dict[tuple[float, float], list[torch.nn.Parameter]] = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        lname = name.lower()
        wd = 0.0 if (param.ndim < 2 or any(tag in lname for tag in no_decay_tags)) else weight_decay
        sc = lr_scales.get(name, 1.0)
        grouped.setdefault((wd, sc), []).append(param)
    return [
        {"params": grouped[(wd, sc)], "weight_decay": wd, "lr_scale": sc}
        for (wd, sc) in sorted(grouped.keys(), key=lambda x: (x[1], x[0]))
    ]


class MasterWeightAdamW:
    """Maintain FP32 master copies alongside BF16 model weights so small LR steps never underflow half-ULP."""

    def __init__(
        self,
        param_groups: list[dict],
        lr: float,
        fused: bool = False,
        betas: tuple[float, float] = (0.9, 0.999),
    ) -> None:
        self._base_lr = float(lr)
        self._step_count = 0
        self.last_conf_grad_norm: float | None = None
        self._pairs: list[tuple[torch.nn.Parameter, torch.nn.Parameter]] = []
        self._model_params: list[torch.nn.Parameter] = []
        self._master_params: list[torch.nn.Parameter] = []
        master_groups: list[dict] = []
        for group in param_groups:
            m_params: list[torch.nn.Parameter] = []
            for p in group["params"]:
                self._model_params.append(p)
                if p.dtype != torch.float32:
                    mp = torch.nn.Parameter(p.detach().to(torch.float32).clone(), requires_grad=True)
                    self._pairs.append((p, mp))
                else:
                    mp = p
                m_params.append(mp)
                self._master_params.append(mp)
            new_group = {k: v for k, v in group.items() if k != "params"}
            new_group["params"] = m_params
            new_group["lr"] = self._base_lr * float(new_group.get("lr_scale", 1.0))
            master_groups.append(new_group)
        self._opt = torch.optim.AdamW(master_groups, lr=lr, betas=betas, fused=fused)

    @property
    def param_groups(self) -> list[dict]:
        return self._opt.param_groups

    def set_lr(self, base_lr: float) -> None:
        self._base_lr = float(base_lr)
        for group in self._opt.param_groups:
            group["lr"] = self._base_lr * float(group.get("lr_scale", 1.0))

    def zero_grad(self, set_to_none: bool = True) -> None:
        for p in self._model_params:
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.detach_()
                p.grad.zero_()
        self._opt.zero_grad(set_to_none=set_to_none)

    def clip_grad_norm_(
        self,
        max_norm: float = 1.0,
        *,
        isolated_param_ids: set[int] | None = None,
    ) -> torch.Tensor:
        self.last_conf_grad_norm = None
        for p, mp in self._pairs:
            mp.grad = None if p.grad is None else p.grad.detach().to(torch.float32)
        if not isolated_param_ids:
            grads = [mp for mp in self._master_params if mp.grad is not None]
            if not grads:
                return torch.zeros((), dtype=torch.float32)
            return torch.nn.utils.clip_grad_norm_(grads, max_norm)
        main_params: list[torch.nn.Parameter] = []
        iso_params: list[torch.nn.Parameter] = []
        for p, mp in zip(self._model_params, self._master_params):
            if mp.grad is None:
                continue
            if id(p) in isolated_param_ids:
                iso_params.append(mp)
            else:
                main_params.append(mp)
        zero = torch.zeros(
            (),
            device=self._master_params[0].device if self._master_params else "cpu",
            dtype=torch.float32,
        )
        main_norm = torch.nn.utils.clip_grad_norm_(main_params, max_norm) if main_params else zero
        if iso_params:
            iso_norm = torch.nn.utils.clip_grad_norm_(iso_params, max_norm)
            self.last_conf_grad_norm = float(iso_norm.item())
            if not torch.isfinite(iso_norm):
                return iso_norm
            if not main_params:
                return iso_norm
        return main_norm

    def discard_grads(self) -> None:
        for _, mp in self._pairs:
            mp.grad = None
        self.zero_grad(set_to_none=True)

    def step(self) -> None:
        self._opt.step()
        self._step_count += 1
        with torch.no_grad():
            for p, mp in self._pairs:
                p.data.copy_(mp.data)
                mp.grad = None

    def sync_from_model(self) -> None:
        with torch.no_grad():
            for p, mp in self._pairs:
                mp.data.copy_(p.data.to(torch.float32))

    def state_dict(self) -> dict:
        return {
            "format": "fp32_master_adamw_v1",
            "step_count": int(self._step_count),
            "inner_optimizer": self._opt.state_dict(),
            "master_weights": [mp.detach().to(device="cpu", copy=True) for _, mp in self._pairs],
        }

    def load_state_dict(self, state: dict) -> None:
        if not isinstance(state, dict) or state.get("format") != "fp32_master_adamw_v1":
            raise ValueError("incompatible optimizer state format for MasterWeightAdamW")
        saved_weights = state.get("master_weights") or []
        if len(saved_weights) != len(self._pairs):
            raise ValueError(f"master weight count mismatch: {len(saved_weights)} vs {len(self._pairs)}")
        for (p, mp), saved_w in zip(self._pairs, saved_weights):
            if tuple(saved_w.shape) != tuple(mp.shape):
                raise ValueError(f"master weight shape mismatch: {tuple(saved_w.shape)} vs {tuple(mp.shape)}")
        inner_state = state.get("inner_optimizer")
        if inner_state is None:
            raise ValueError("missing inner optimizer state in MasterWeightAdamW checkpoint")
        expect_pop = int(state.get("step_count", 0)) > 0
        adam_params = [p for grp in self._opt.param_groups for p in grp["params"]]
        validate_adamw_inner_state(inner_state, adam_params, expect_pop, "MasterWeightAdamW")
        self._opt.load_state_dict(inner_state)
        has_state = isinstance(inner_state, dict) and bool(inner_state.get("state"))
        self._step_count = int(state.get("step_count", 1 if has_state else 0))
        with torch.no_grad():
            for (p, mp), saved_w in zip(self._pairs, saved_weights):
                mp.data.copy_(saved_w.to(device=mp.device, dtype=torch.float32))
                p.data.copy_(mp.data)


def clip_and_step_optimizer(
    opt,
    model: torch.nn.Module,
    loss_tensor: torch.Tensor,
    max_norm: float = 1.0,
) -> tuple[float, bool]:
    """Compute exact FP32 grad norm (decoupling confidence_head.*), skip on non-finite loss/grad, clip, and step."""
    loss_finite = bool(torch.isfinite(loss_tensor).all().item())
    conf_ids = {id(p) for n, p in model.named_parameters() if n.startswith("confidence_head.")}
    if isinstance(opt, (MasterWeightAdamW, MasterWeightMuonAdamW)):
        grad_norm_t = (
            opt.clip_grad_norm_(max_norm, isolated_param_ids=conf_ids)
            if isinstance(opt, MasterWeightAdamW)
            else opt.clip_grad_norm_(max_norm)
        )
        grad_norm = float(grad_norm_t.item())
        if not (math.isfinite(grad_norm) and loss_finite):
            opt.discard_grads()
            return grad_norm, False
        opt.step()
        return grad_norm, True

    def _l2_norm(grads: list[torch.Tensor]) -> float:
        if not grads:
            return 0.0
        return float(torch.linalg.vector_norm(torch.stack([g.detach().float().norm(2) for g in grads])).item())

    main_grads = [p.grad for n, p in model.named_parameters() if p.grad is not None and not n.startswith("confidence_head.")]
    conf_grads = [p.grad for n, p in model.named_parameters() if p.grad is not None and n.startswith("confidence_head.")]
    main_gn = _l2_norm(main_grads)
    conf_gn = _l2_norm(conf_grads)
    setattr(opt, "last_conf_grad_norm", conf_gn if conf_grads else None)
    grad_norm = conf_gn if (conf_grads and (not math.isfinite(conf_gn) or not main_grads)) else main_gn
    if not (math.isfinite(main_gn) and math.isfinite(conf_gn) and loss_finite):
        opt.zero_grad(set_to_none=True)
        return grad_norm, False
    for g_list, gn in ((main_grads, main_gn), (conf_grads, conf_gn)):
        if g_list and gn > max_norm:
            scale = max_norm / (gn + 1e-6)
            with torch.no_grad():
                for g in g_list:
                    g.mul_(scale)
    opt.step()
    return grad_norm, True


def _atomic_torch_save(obj, path: Path) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    try:
        torch.save(obj, tmp_path)
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _finite_or_none(val: float) -> float | None:
    return float(val) if math.isfinite(val) else None


def verify_resume_best_manifest(out_dir: Path, best_tau: float, best_step: int) -> tuple[float, int]:
    """Verify existing best.safetensors matches manifest.json SHA256 on resume and restore higher verified best."""
    best_ckpt_file = out_dir / "best.safetensors"
    manifest_file = out_dir / "manifest.json"
    if not best_ckpt_file.exists():
        return best_tau, best_step
    if not manifest_file.exists():
        raise RuntimeError(f"Resume integrity error: {best_ckpt_file} exists without {manifest_file}")
    try:
        man_data = json.loads(manifest_file.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise RuntimeError(f"Resume integrity error: failed to parse {manifest_file}: {e}") from e
    if not isinstance(man_data, dict):
        raise RuntimeError(f"Resume integrity error: malformed {manifest_file} (expected JSON object)")
    files_list = man_data.get("files") or []
    best_entry = next(
        (f for f in files_list if isinstance(f, dict) and f.get("path") == "best.safetensors"),
        None,
    )
    recorded_sha = best_entry.get("sha256") if best_entry else None
    actual_sha = sha256_file(best_ckpt_file)
    if not recorded_sha or recorded_sha != actual_sha:
        raise RuntimeError(
            f"Resume integrity error: {best_ckpt_file} sha256 ({actual_sha[:12]}...) != "
            f"manifest.json ({str(recorded_sha)[:12]}...); refusing to resume with mismatched best generation"
        )
    man_summary = man_data.get("summary") or {}
    man_best_tau = man_summary.get("best_tau")
    man_best_step = man_summary.get("best_step")
    if man_best_tau is not None and float(man_best_tau) > best_tau:
        best_tau = float(man_best_tau)
        if man_best_step is not None:
            best_step = int(man_best_step)
        print(
            f"[online-v2] Restored verified best from manifest: best_tau={best_tau:.4f} @ step {best_step}",
            flush=True,
        )
    return best_tau, best_step


def parse_paired_layers(spec: str) -> tuple[int, ...]:
    vals = tuple(int(x.strip()) for x in str(spec).split(",") if x.strip())
    if not vals:
        raise ValueError(f"--paired-layers must contain at least one layer index, got {spec!r}")
    for i, idx in enumerate(vals):
        if idx < 0 or idx > 63:
            raise ValueError(f"--paired-layers layer index {idx} out of range [0, 63]")
        if idx % 4 != 3:
            raise ValueError(
                f"--paired-layers layer index {idx} is a GDN layer (not QSA); Qwen3.8 QSA layers satisfy idx % 4 == 3"
            )
        if i > 0 and idx <= vals[i - 1]:
            raise ValueError(f"--paired-layers must be strictly increasing without duplicates, got {vals}")
    return vals


def build_dfly2_config_from_args(args: argparse.Namespace) -> DFly2Config:
    paired_layers = parse_paired_layers(getattr(args, "paired_layers", "51,55,59"))
    return DFly2Config(
        paired_layers=paired_layers,
        gamma=int(getattr(args, "gamma", 5)),
        context_corr_layer_idx=len(paired_layers) - 1,
        mtp_fusion_mode=str(getattr(args, "mtp_fusion_mode", "slot0")),
        causal_attn=bool(getattr(args, "causal_attn", False)),
        inj_gate_init=float(getattr(args, "inj_gate_init", 0.0)),
        block_gate_bias_init=float(getattr(args, "block_gate_bias_init", 0.0)),
        enable_confidence_head=bool(getattr(args, "enable_confidence_head", False)),
        confidence_detach=not bool(getattr(args, "no_confidence_detach", False)),
        confidence_semantics=str(getattr(args, "confidence_semantics", "conditional")),
    )


def build_checkpoint_metadata(cfg: DFly2Config) -> dict[str, str]:
    """Build string metadata written into safetensors headers for C++ engine / exporter parity."""
    return cfg.checkpoint_metadata()


def _wsd_pre_decay_step(
    total_steps: int,
    warmup_steps: int,
    decay_steps: int,
    *,
    extend_from_step: int = 0,
    extend_warmup_steps: int = 50,
) -> int:
    """Return the optimizer step immediately before WSD decay begins, or 0 when decay is disabled."""
    if extend_from_step > 0:
        rem = max(1, int(total_steps) - int(extend_from_step))
        ew = min(max(0, int(extend_warmup_steps)), max(1, rem // 10))
        eff_decay = max(0, min(int(decay_steps), max(0, rem - ew)))
        return int(total_steps) - eff_decay if eff_decay > 0 else 0
    eff_decay = max(0, min(int(decay_steps), max(0, int(total_steps) - int(warmup_steps))))
    if eff_decay <= 0:
        return 0
    return max(int(warmup_steps), int(total_steps) - eff_decay)


def compute_step_lr(
    base_lr: float,
    step: int,
    warmup_steps: int,
    total_steps: int,
    *,
    schedule: str = "cosine",
    min_lr_ratio: float = 0.1,
    decay_steps: int = 0,
    extend_from_step: int = 0,
    extend_from_lr: float = 0.0,
    extend_lr_scale: float = 0.5,
    extend_warmup_steps: int = 50,
) -> float:
    """Compute LR for 1-indexed optimizer step (cosine, WSD plateau+decay, constant, or extended resume)."""
    sched = str(schedule or "cosine").strip().lower()
    if sched not in ("cosine", "wsd", "constant"):
        raise ValueError(f"Unsupported lr_schedule {schedule!r}; expected 'cosine', 'wsd', or 'constant'")
    min_lr = float(base_lr) * float(min_lr_ratio)

    if sched in ("cosine", "wsd") and extend_from_step > 0 and step > extend_from_step:
        rem = max(1, int(total_steps) - int(extend_from_step))
        ew = min(max(0, int(extend_warmup_steps)), max(1, rem // 10))
        peak = float(base_lr) * float(extend_lr_scale)
        start_lr = float(extend_from_lr) if float(extend_from_lr) > 0.0 else min_lr
        elapsed = step - int(extend_from_step)
        if ew > 0 and elapsed <= ew:
            return start_lr + (peak - start_lr) * (elapsed / ew)
        if sched == "wsd":
            eff_decay = max(0, min(int(decay_steps), max(0, rem - ew)))
            decay_start = int(total_steps) - eff_decay
            if eff_decay == 0 or step <= decay_start:
                return peak
            prog = min(1.0, max(0.0, (step - decay_start) / max(1, eff_decay)))
            return min_lr + (peak - min_lr) * 0.5 * (1.0 + math.cos(math.pi * prog))
        rem_decay = max(1, rem - ew)
        prog = min(1.0, max(0.0, (elapsed - ew) / rem_decay))
        return min_lr + (peak - min_lr) * 0.5 * (1.0 + math.cos(math.pi * prog))

    if warmup_steps > 0 and step <= warmup_steps:
        return float(base_lr) * (step / max(1, warmup_steps))
    if sched == "constant":
        return float(base_lr)
    if sched == "wsd":
        eff_decay = max(0, min(int(decay_steps), max(0, int(total_steps) - int(warmup_steps))))
        decay_start = max(int(warmup_steps), int(total_steps) - eff_decay)
        if eff_decay == 0 or step <= decay_start:
            return float(base_lr)
        prog = min(1.0, max(0.0, (step - decay_start) / max(1, eff_decay)))
        return min_lr + (float(base_lr) - min_lr) * 0.5 * (1.0 + math.cos(math.pi * prog))

    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return float(base_lr) * (float(min_lr_ratio) + (1.0 - float(min_lr_ratio)) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))


def _lr_kwargs_from_args(
    args: argparse.Namespace,
    *,
    saved_step: int = 0,
    saved_fp: dict | None = None,
    saved_last_lr: float = 0.0,
    saved_extend_from_step: int = 0,
    saved_extend_from_lr: float = 0.0,
) -> dict:
    """Resolve ``compute_step_lr`` keyword args from CLI flags and optional resumed checkpoint metadata."""
    sched = str(getattr(args, "lr_schedule", "cosine"))
    min_ratio = float(getattr(args, "lr_min_ratio", 0.1))
    decay_steps = int(getattr(args, "lr_decay_steps", 0))
    kw: dict = {
        "schedule": sched,
        "min_lr_ratio": min_ratio,
        "decay_steps": decay_steps,
        "extend_from_step": 0,
        "extend_from_lr": 0.0,
        "extend_lr_scale": float(getattr(args, "extend_lr_scale", 0.5)),
        "extend_warmup_steps": int(getattr(args, "extend_warmup_steps", 50)),
    }
    if (
        saved_fp is not None
        and int(saved_extend_from_step) > 0
        and int(args.steps) == int(saved_fp.get("steps", 0))
    ):
        kw["extend_from_step"] = int(saved_extend_from_step)
        kw["extend_from_lr"] = float(saved_extend_from_lr)
    elif (
        getattr(args, "allow_step_extension", False)
        and sched in ("cosine", "wsd")
        and saved_fp is not None
        and saved_step > int(saved_fp.get("warmup_steps", 0))
        and (
            (0.0 < float(saved_last_lr) < float(args.lr) * 0.99)
            or (
                float(saved_last_lr) <= 0.0
                and saved_step >= int(saved_fp.get("steps", 0))
                and not (
                    str(saved_fp.get("lr_schedule", "cosine")) == "wsd"
                    and int(saved_fp.get("lr_decay_steps", 0)) == 0
                )
            )
        )
    ):
        kw["extend_from_step"] = int(saved_step)
        kw["extend_from_lr"] = float(saved_last_lr) if float(saved_last_lr) > 0.0 else (float(args.lr) * min_ratio)
    return kw


def load_drafter_warmstart(raw_drafter: DFly2Drafter, init_weights: Path, device: torch.device) -> list[str]:
    """Load warm-start safetensors strictly, allowing missing only newly enabled optional heads."""
    from safetensors import safe_open

    with safe_open(str(init_weights), framework="pt", device="cpu") as f:
        ckpt_meta = f.metadata() or {}
    sd = st_load(str(init_weights), device=str(device))
    if raw_drafter.confidence_head is not None and "confidence_head.proj.weight" in sd:
        saved_norm = str(ckpt_meta.get("confidence_input_norm", "none"))
        if saved_norm != "l2":
            raise RuntimeError(
                f"Warm-start confidence_input_norm mismatch for {init_weights}: "
                f"saved={saved_norm!r}, expected='l2'"
            )
    incompat = raw_drafter.load_state_dict(sd, strict=False)
    allowed_prefixes = ("confidence_head.", "inj_mask_gate")
    bad_missing = [k for k in incompat.missing_keys if not any(k.startswith(p) for p in allowed_prefixes)]
    if bad_missing or incompat.unexpected_keys:
        raise RuntimeError(
            f"Warm-start state_dict mismatch for {init_weights}: "
            f"missing={bad_missing}, unexpected={incompat.unexpected_keys}"
        )
    return list(incompat.missing_keys)


def compute_ar_confidence_loss(
    raw_drafter: DFly2Drafter,
    draft_h_ar: torch.Tensor,
    pred_ids_ar: torch.Tensor,
    teacher_h: torch.Tensor,
    lm_head_weight: torch.Tensor,
    target_norm,
    confidence_head_weight: float,
    data_ids: torch.Tensor | None = None,
    confidence_semantics: str = "conditional",
) -> torch.Tensor:
    """Masked BCE loss training AcceptRatePredictor against observable AR prefix labels."""
    with torch.no_grad():
        th_n = target_norm(teacher_h) if target_norm is not None else teacher_h
        t_arg = F.linear(th_n.to(lm_head_weight.dtype), lm_head_weight).float().argmax(dim=-1)
        d_ids = t_arg if data_ids is None else data_ids.to(t_arg.device)
        conf_tgt, conf_valid = compute_observable_confidence_targets(
            pred_ids_ar, t_arg, d_ids, semantics=confidence_semantics
        )
    conf_logits = raw_drafter.predict_confidence(draft_h_ar)
    assert conf_logits is not None
    valid_cnt = int(conf_valid.sum().item())
    if valid_cnt == 0:
        return conf_logits.sum() * 0.0
    vf = conf_valid.float()
    bce = F.binary_cross_entropy_with_logits(conf_logits.float(), conf_tgt, reduction="none")
    return float(confidence_head_weight) * ((bce * vf).sum() / vf.sum().clamp_min(1.0))


def build_resume_fingerprint(args: argparse.Namespace) -> dict:
    """Configuration fingerprint stored in resume_state.pt so A/B flag changes cannot silently resume stale state."""
    return {
        "data_mix": str(args.data_mix),
        "loss_mode": str(args.loss_mode),
        "dpace_target": str(args.dpace_target),
        "teacher_top_k": int(args.teacher_top_k),
        "teacher_top_p": float(args.teacher_top_p),
        "ja_nothink_weight": float(args.ja_nothink_weight),
        "ja_think_hf_id": str(getattr(args, "ja_think_hf_id", data_v2.DEFAULT_JA_THINK_HF_ID)),
        "ja_think_revision": str(getattr(args, "ja_think_revision", "")),
        "en_think_hf_id": str(getattr(args, "en_think_hf_id", "")),
        "en_own_weight": float(getattr(args, "en_own_weight", 0.0)),
        "en_think_revision": str(getattr(args, "en_think_revision", "")),
        "code_think_hf_id": str(getattr(args, "code_think_hf_id", "")),
        "code_own_weight": float(getattr(args, "code_own_weight", 0.0)),
        "code_think_revision": str(getattr(args, "code_think_revision", "")),
        "math_think_hf_id": str(getattr(args, "math_think_hf_id", "")),
        "math_own_weight": float(getattr(args, "math_own_weight", 0.0)),
        "math_think_revision": str(getattr(args, "math_think_revision", "")),
        "optimizer_precision": str(getattr(args, "optimizer_precision", "bf16")),
        "seed": int(getattr(args, "seed", 2026)),
        "select_metric": str(args.select_metric),
        "reinit_mtp_fusion": bool(args.reinit_mtp_fusion),
        "seq_len": int(args.seq_len),
        "val_pct": float(getattr(args, "val_pct", 1.0)),
        "steps": int(getattr(args, "steps", 650)),
        "weight_decay": float(args.weight_decay),
        "lr": float(getattr(args, "lr", 1.2e-4)),
        "lr_schedule": str(getattr(args, "lr_schedule", "cosine")),
        "lr_min_ratio": float(getattr(args, "lr_min_ratio", 0.1)),
        "lr_decay_steps": int(getattr(args, "lr_decay_steps", 0)),
        "warmup_steps": int(getattr(args, "warmup_steps", 50)),
        "paired_layers": str(getattr(args, "paired_layers", "51,55,59")),
        "gamma": int(getattr(args, "gamma", 5)),
        "mtp_fusion_mode": str(getattr(args, "mtp_fusion_mode", "slot0")),
        "causal_attn": bool(getattr(args, "causal_attn", False)),
        "enable_confidence_head": bool(getattr(args, "enable_confidence_head", False)),
        "confidence_input_norm": "l2" if bool(getattr(args, "enable_confidence_head", False)) else "none",
        "no_confidence_detach": bool(getattr(args, "no_confidence_detach", False)),
        "confidence_semantics": str(getattr(args, "confidence_semantics", "conditional")),
        "confidence_head_weight": float(getattr(args, "confidence_head_weight", 0.0)),
        "confidence_target": str(getattr(args, "confidence_target", "overlap")),
        "ar_conf_rollout": bool(getattr(args, "ar_conf_rollout", False)),
        "ar_conf_max_chunks": int(getattr(args, "ar_conf_max_chunks", 1)),
        "optimizer": str(getattr(args, "optimizer", "adamw")),
        "muon_weight_decay": float(getattr(args, "muon_weight_decay", 0.1)),
        "muon_momentum": float(getattr(args, "muon_momentum", 0.95)),
        "muon_ns_steps": int(getattr(args, "muon_ns_steps", 5)),
        "adam_beta2": float(getattr(args, "adam_beta2", 0.999)),
        "new_module_lr_scale": float(getattr(args, "new_module_lr_scale", 1.0)),
        "argmax_ce_weight": float(getattr(args, "argmax_ce_weight", 0.0)),
        "e2e_tv_weight": float(getattr(args, "e2e_tv_weight", 0.0)),
        "early_anchor_boost": float(getattr(args, "early_anchor_boost", 0.0)),
        "early_anchor_window": int(getattr(args, "early_anchor_window", 256)),
    }


def normalize_resume_fingerprint(saved_fp: dict, current_fp: dict) -> dict:
    """Backfill legacy checkpoints missing newly added fingerprint keys while preserving explicit mismatches."""
    out = dict(saved_fp)
    out.setdefault("ja_think_hf_id", data_v2.DEFAULT_JA_THINK_HF_ID)
    out.setdefault("ja_think_revision", "")
    out.setdefault("en_think_hf_id", "")
    out.setdefault("en_own_weight", 0.0)
    out.setdefault("en_think_revision", "")
    out.setdefault("code_think_hf_id", "")
    out.setdefault("code_own_weight", 0.0)
    out.setdefault("code_think_revision", "")
    out.setdefault("math_think_hf_id", "")
    out.setdefault("math_own_weight", 0.0)
    out.setdefault("math_think_revision", "")
    out.setdefault("optimizer_precision", "bf16")
    out.setdefault("paired_layers", "51,55,59")
    out.setdefault("gamma", 5)
    out.setdefault("mtp_fusion_mode", "slot0")
    out.setdefault("causal_attn", False)
    out.setdefault("enable_confidence_head", False)
    out.setdefault("confidence_input_norm", "none")
    out.setdefault("no_confidence_detach", False)
    out.setdefault("confidence_semantics", "conditional")
    out.setdefault("confidence_head_weight", 0.0)
    out.setdefault("confidence_target", "overlap")
    out.setdefault("ar_conf_rollout", False)
    out.setdefault("ar_conf_max_chunks", 1)
    out.setdefault("optimizer", "adamw")
    out.setdefault("muon_weight_decay", 0.1)
    out.setdefault("muon_momentum", 0.95)
    out.setdefault("muon_ns_steps", 5)
    out.setdefault("new_module_lr_scale", 1.0)
    out.setdefault("argmax_ce_weight", 0.0)
    out.setdefault("e2e_tv_weight", 0.0)
    out.setdefault("early_anchor_boost", 0.0)
    out.setdefault("early_anchor_window", 256)
    out.setdefault("lr_schedule", "cosine")
    out.setdefault("lr_min_ratio", 0.1)
    out.setdefault("lr_decay_steps", 0)
    for k in ("seed", "lr", "warmup_steps", "adam_beta2", "steps", "val_pct"):
        if k not in out and k in current_fp:
            out[k] = current_fp[k]
    return out


_STEP_EXT_MUTABLE_KEYS = frozenset({"steps", "lr_schedule", "lr_decay_steps", "lr_min_ratio", "lr"})


def verify_resume_fingerprint(saved_fp: dict, current_fp: dict, *, allow_step_extension: bool = False) -> None:
    """Validate resume checkpoint fingerprint strictly, or allow safe step/LR extension when enabled."""
    norm_saved = normalize_resume_fingerprint(saved_fp, current_fp)
    if norm_saved == current_fp:
        return
    if not allow_step_extension:
        raise ValueError(f"Resume checkpoint config_fingerprint mismatch: saved={norm_saved} vs current={current_fp}")
    saved_steps = int(norm_saved.get("steps", 0))
    cur_steps = int(current_fp.get("steps", 0))
    if cur_steps <= saved_steps:
        raise ValueError(
            f"--allow-step-extension requires current steps ({cur_steps}) > saved steps ({saved_steps})"
        )
    s_fixed = {k: v for k, v in norm_saved.items() if k not in _STEP_EXT_MUTABLE_KEYS}
    c_fixed = {k: v for k, v in current_fp.items() if k not in _STEP_EXT_MUTABLE_KEYS}
    if s_fixed != c_fixed:
        raise ValueError(
            f"Resume checkpoint immutable config mismatch under --allow-step-extension: "
            f"saved={s_fixed} vs current={c_fixed}"
        )


VAL_EFFORT_BUCKETS = ("none", "low", "medium", "xhigh")


def collect_stratified_val_domain_rows(
    next_seq_fn,
    val_per_dom: int,
    tokenizer,
    *,
    stratify_efforts: bool = True,
    domain: str = "",
) -> tuple[list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]], dict[str, int], list[str]]:
    """Collect ``val_per_dom`` unique validation sequences stratified across effort/mode buckets."""
    quota = max(1, val_per_dom // 8) if (stratify_efforts and val_per_dom >= 4) else 0
    max_draws = val_per_dom * 8 if quota > 0 else val_per_dom * 4
    seen_hashes: set[str] = set()
    eff_counts = {b: 0 for b in VAL_EFFORT_BUCKETS}
    selected: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    doc_hashes: list[str] = []
    overflow: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, str, str]] = []
    draws = 0
    warned_dup = False

    while len(selected) < val_per_dom:
        if quota > 0 and draws >= max_draws and overflow:
            seq_cpu, msk_cpu, doc_cpu, eff_b, seq_h = overflow.pop(0)
            selected.append((seq_cpu, msk_cpu, doc_cpu))
            eff_counts[eff_b] = eff_counts.get(eff_b, 0) + 1
            doc_hashes.append(seq_h[:16])
            continue
        seq_cpu, msk_cpu, doc_cpu = next_seq_fn()
        draws += 1
        seq_h = hashlib.sha1(seq_cpu.numpy().tobytes()).hexdigest()
        rem_need = val_per_dom - len(selected)
        if seq_h in seen_hashes:
            if draws <= max_draws - rem_need:
                continue
            if not warned_dup:
                print(f"[online-v2] warning: held-out '{domain}' yielded duplicate row after {draws} draws", flush=True)
                warned_dup = True
        seen_hashes.add(seq_h)
        eff_b = data_v2.infer_effort_bucket_from_ids(seq_cpu.tolist(), msk_cpu.tolist(), tokenizer) if stratify_efforts else "medium"
        if quota == 0 or draws >= max_draws or eff_counts.get(eff_b, 0) < quota:
            accept = True
        else:
            unmet = sum(max(0, quota - eff_counts[b]) for b in VAL_EFFORT_BUCKETS)
            accept = (len(selected) + 1) + unmet <= val_per_dom
        if accept:
            selected.append((seq_cpu, msk_cpu, doc_cpu))
            eff_counts[eff_b] = eff_counts.get(eff_b, 0) + 1
            doc_hashes.append(seq_h[:16])
        else:
            overflow.append((seq_cpu, msk_cpu, doc_cpu, eff_b, seq_h))

    return selected, {k: v for k, v in eff_counts.items() if v > 0}, doc_hashes


def _load_mtp_fusion_from_hf(model, lm, model_id: str) -> dict[str, torch.Tensor] | None:
    """Fetch Qwen3.8's trained mtp.* fusion weights from module or directly from safetensors shards."""
    mtp_mod = getattr(model, "mtp", None) or getattr(lm, "mtp", None)
    if mtp_mod is not None and hasattr(mtp_mod, "fc"):
        return {
            "pre_fc_norm_emb": mtp_mod.pre_fc_norm_embedding.weight.detach().cpu(),
            "pre_fc_norm_hid": mtp_mod.pre_fc_norm_hidden.weight.detach().cpu(),
            "fc": mtp_mod.fc.weight.detach().cpu(),
        }
    need = {
        "pre_fc_norm_emb": "mtp.pre_fc_norm_embedding.weight",
        "pre_fc_norm_hid": "mtp.pre_fc_norm_hidden.weight",
        "fc": "mtp.fc.weight",
    }
    try:
        from safetensors import safe_open

        model_dir = Path(model_id)
        if model_dir.is_dir():
            idx_path = model_dir / "model.safetensors.index.json"
            if not idx_path.exists():
                single = model_dir / "model.safetensors"
                if single.exists():
                    with safe_open(str(single), framework="pt", device="cpu") as f:
                        if all(k in f.keys() for k in need.values()):
                            return {alias: f.get_tensor(k) for alias, k in need.items()}
                return None

            def _shard_path(fname: str) -> str:
                return str(model_dir / fname)
        else:
            from huggingface_hub import hf_hub_download

            idx_path = Path(hf_hub_download(model_id, "model.safetensors.index.json"))

            def _shard_path(fname: str) -> str:
                return hf_hub_download(model_id, fname)

        wm = json.loads(idx_path.read_text(encoding="utf-8")).get("weight_map", {})
        if not all(k in wm for k in need.values()):
            return None
        by_shard: dict[str, list[tuple[str, str]]] = {}
        for alias, key in need.items():
            by_shard.setdefault(wm[key], []).append((alias, key))
        out: dict[str, torch.Tensor] = {}
        for shard_name, items in by_shard.items():
            with safe_open(_shard_path(shard_name), framework="pt", device="cpu") as f:
                for alias, key in items:
                    out[alias] = f.get_tensor(key)
        return out
    except Exception as e:
        print(f"[online-v2] warning reading mtp.* fusion weights from {model_id}: {e}", flush=True)
        return None


def build_anchor_pools(
    msk: torch.Tensor, doc_id: torch.Tensor, lo: int, hi: int, gamma: int = 5
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (valid_asst, valid_any) anchors in [lo, hi) with strict doc & horizon masking (P0-3).

    Guarantees A-1, A, and A+1..A+gamma all belong to the same document.
    For valid_asst, also requires all gamma labels msk[A+1..A+gamma] to be True.
    """
    if hi <= lo:
        empty = torch.empty(0, dtype=torch.long, device=msk.device)
        return empty, empty
    cand = torch.arange(lo, hi, device=msk.device, dtype=torch.long)
    doc_offsets = torch.arange(-1, gamma + 1, device=msk.device, dtype=torch.long)
    win_doc = doc_id[cand.unsqueeze(1) + doc_offsets.unsqueeze(0)]
    same_doc = (win_doc == win_doc[:, 1:2]).all(dim=-1)
    lbl_offsets = torch.arange(1, gamma + 1, device=msk.device, dtype=torch.long)
    all_asst = msk[cand.unsqueeze(1) + lbl_offsets.unsqueeze(0)].all(dim=-1)
    return cand[same_doc & all_asst], cand[same_doc]


def build_online_optimizer(raw_drafter: DFly2Drafter, args: argparse.Namespace, fused: bool = False):
    """Instantiate the configured optimizer (FP32-master Muon+AdamW, FP32-master AdamW, or plain AdamW)."""
    if args.optimizer == "muon":
        lr_scales = (
            build_new_module_lr_scales(raw_drafter, args.new_module_lr_scale)
            if args.new_module_lr_scale != 1.0
            else None
        )
        return MasterWeightMuonAdamW(
            raw_drafter,
            lr=args.lr,
            weight_decay=args.weight_decay,
            muon_weight_decay=args.muon_weight_decay,
            betas=(0.9, args.adam_beta2),
            muon_momentum=args.muon_momentum,
            muon_ns_steps=args.muon_ns_steps,
            lr_scales=lr_scales,
            fused=fused,
        )
    opt_groups = build_optimizer_param_groups(
        raw_drafter,
        weight_decay=args.weight_decay,
        new_module_lr_scale=args.new_module_lr_scale,
    )
    if args.optimizer_precision == "fp32_master":
        return MasterWeightAdamW(
            opt_groups,
            lr=args.lr,
            betas=(0.9, args.adam_beta2),
            fused=fused,
        )
    return torch.optim.AdamW(
        opt_groups,
        lr=args.lr,
        betas=(0.9, args.adam_beta2),
        fused=fused,
    )


def _infer_drafter_config_from_state(base_cfg: DFly2Config, model_sd: dict[str, torch.Tensor]) -> DFly2Config:
    mask_emb = model_sd.get("mask_emb")
    hidden_size = int(mask_emb.shape[1]) if mask_emb is not None and mask_emb.ndim == 2 else base_cfg.hidden_size
    inter = base_cfg.intermediate_size
    gate_proj = model_sd.get("layers.0.mlp.gate_proj.weight")
    if gate_proj is not None and gate_proj.ndim == 2:
        inter = int(gate_proj.shape[0])
    q_norm = model_sd.get("layers.0.self_attn.q_norm.weight")
    head_dim = int(q_norm.shape[0]) if q_norm is not None and q_norm.ndim == 1 else base_cfg.head_dim
    k_proj = model_sd.get("layers.0.self_attn.k_proj.weight")
    n_kv = int(k_proj.shape[0]) // head_dim if k_proj is not None and k_proj.ndim == 2 else base_cfg.num_key_value_heads
    o_proj = model_sd.get("layers.0.self_attn.o_proj.weight")
    n_q = int(o_proj.shape[1]) // head_dim if o_proj is not None and o_proj.ndim == 2 else base_cfg.num_attention_heads
    rope_dim = min(base_cfg.rope_dim, head_dim)
    attn_gate = True
    q_proj = model_sd.get("layers.0.self_attn.q_proj.weight")
    if q_proj is not None and q_proj.ndim == 2:
        attn_gate = int(q_proj.shape[0]) == 2 * n_q * head_dim
    return DFly2Config(
        hidden_size=hidden_size,
        intermediate_size=inter,
        num_attention_heads=n_q,
        num_key_value_heads=n_kv,
        head_dim=head_dim,
        rope_dim=rope_dim,
        attn_output_gate=attn_gate,
        rms_norm_eps=base_cfg.rms_norm_eps,
        paired_layers=base_cfg.paired_layers,
        gamma=base_cfg.gamma,
        use_last_hidden_injection=base_cfg.use_last_hidden_injection,
        use_intra_block_correction=base_cfg.use_intra_block_correction,
        use_intra_block_context_attn=base_cfg.use_intra_block_context_attn,
        context_corr_layer_idx=base_cfg.context_corr_layer_idx,
        mtp_fusion_mode=base_cfg.mtp_fusion_mode,
        causal_attn=base_cfg.causal_attn,
        inj_gate_init=base_cfg.inj_gate_init,
        block_gate_bias_init=base_cfg.block_gate_bias_init,
        enable_confidence_head=base_cfg.enable_confidence_head,
        confidence_detach=base_cfg.confidence_detach,
        confidence_semantics=base_cfg.confidence_semantics,
    )


def verify_resume_checkpoint_parity(
    resume_path: Path,
    args: argparse.Namespace,
    cfg: DFly2Config | None = None,
) -> dict:
    """Restore ``resume_state.pt`` in a clean model+optimizer and verify next-step LR & optimizer step integrity."""
    import gc

    if not resume_path.is_file():
        raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")
    state = torch.load(resume_path, map_location="cpu", weights_only=False)
    saved_step = int(state.get("step", 0))
    if saved_step <= 0:
        raise ValueError(
            f"Resume checkpoint {resume_path} has non-positive step={saved_step}; expected a trained checkpoint"
        )
    expected_fp = build_resume_fingerprint(args)
    saved_fp = state.get("config_fingerprint")
    if saved_fp is None:
        if not getattr(args, "allow_legacy_resume", False):
            raise ValueError(
                f"Resume checkpoint {resume_path} is missing config_fingerprint; pass --allow-legacy-resume to override"
            )
    else:
        verify_resume_fingerprint(
            saved_fp, expected_fp, allow_step_extension=bool(getattr(args, "allow_step_extension", False))
        )

    base_cfg = cfg or build_dfly2_config_from_args(args)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_sd = state.pop("model")
    inferred_cfg = _infer_drafter_config_from_state(base_cfg, model_sd)
    ckpt_dtype = next((t.dtype for t in model_sd.values() if torch.is_floating_point(t)), torch.float32)
    with torch.device(device):
        m = DFly2Drafter(inferred_cfg).to(dtype=ckpt_dtype)
    m.load_state_dict(model_sd)
    del model_sd
    gc.collect()

    opt = build_online_optimizer(m, args, fused=False)
    opt_sd = state.pop("optimizer")
    saved_last_lr = float(state.get("last_lr", 0.0))
    saved_ext_step = int(state.get("extend_from_step", 0))
    saved_ext_lr = float(state.get("extend_from_lr", 0.0))
    del state
    opt.load_state_dict(opt_sd)
    del opt_sd
    gc.collect()
    if isinstance(opt, (MasterWeightAdamW, MasterWeightMuonAdamW)) and getattr(opt, "_step_count", 0) <= 0:
        raise ValueError("Trained resume checkpoint is missing populated optimizer step state")

    next_step = saved_step + 1
    lr_kw = _lr_kwargs_from_args(
        args,
        saved_step=saved_step,
        saved_fp=saved_fp,
        saved_last_lr=saved_last_lr,
        saved_extend_from_step=saved_ext_step,
        saved_extend_from_lr=saved_ext_lr,
    )
    next_lr = compute_step_lr(float(args.lr), next_step, int(args.warmup_steps), int(args.steps), **lr_kw)
    if hasattr(opt, "set_lr"):
        opt.set_lr(next_lr)
    else:
        for pg in opt.param_groups:
            pg["lr"] = next_lr * float(pg.get("lr_scale", 1.0))

    opt.zero_grad(set_to_none=True)
    for p in m.parameters():
        if p.requires_grad:
            p.grad = torch.full_like(p.data, 1e-3)
    gn, stepped = clip_and_step_optimizer(opt, m, torch.tensor(1.0, device=device), max_norm=1.0)
    if not stepped or not math.isfinite(gn):
        raise RuntimeError(f"Resume verification step failed (stepped={stepped}, grad_norm={gn})")
    for name, p in m.named_parameters():
        if not bool(torch.isfinite(p).all()):
            raise RuntimeError(f"Non-finite parameter after resume verification step: {name}")
    return {
        "status": "ok",
        "resume_path": str(resume_path),
        "device": str(device),
        "saved_step": saved_step,
        "next_step": next_step,
        "next_lr": next_lr,
        "grad_norm": float(gn),
        "stepped": bool(stepped),
    }


def verify_fast_kernels(
    device: torch.device,
    *,
    allow_slow_pytorch_fallback: bool = False,
) -> dict[str, bool]:
    """Ensure FLA and causal-conv1d CUDA kernels are available (and executable on CUDA) unless fallback is allowed."""
    missing: list[str] = []
    fla_ok = False
    try:
        import fla  # noqa: F401
        fla_ok = True
    except Exception as e:
        missing.append(f"fla ({e})")

    causal_conv1d_ok = False
    cc_fn = None
    try:
        from causal_conv1d import causal_conv1d_fn, causal_conv1d_update
        causal_conv1d_ok = callable(causal_conv1d_fn) and callable(causal_conv1d_update)
        if not causal_conv1d_ok:
            missing.append("causal_conv1d (causal_conv1d_fn/update not callable)")
        else:
            cc_fn = causal_conv1d_fn
    except Exception as e:
        missing.append(f"causal_conv1d ({e})")

    if device.type == "cuda" and causal_conv1d_ok and cc_fn is not None and torch.cuda.is_available():
        try:
            x = torch.randn(1, 16, 32, device=device, dtype=torch.bfloat16)
            w = torch.randn(16, 4, device=device, dtype=torch.bfloat16)
            y = cc_fn(x, w, activation="silu")
            if y.shape != x.shape or not bool(torch.isfinite(y).all().item()):
                raise RuntimeError("non-finite or mismatched output shape")
        except Exception as e:
            causal_conv1d_ok = False
            missing.append(f"causal_conv1d CUDA smoke test failed ({e})")

    if device.type == "cuda" and (not fla_ok or not causal_conv1d_ok) and not allow_slow_pytorch_fallback:
        raise RuntimeError(
            "Refusing to run on CUDA with slow PyTorch reference fallback; missing/broken fast kernels: "
            + "; ".join(missing)
            + ". Pass --allow-slow-pytorch-fallback to override."
        )
    return {"fla": fla_ok, "causal_conv1d": causal_conv1d_ok}


def train_online(args: argparse.Namespace) -> None:
    # 0. HARD HF PRE-FLIGHT CHECK BEFORE LOADING MODEL!
    if args.hf_repo:
        prefix = args.hf_prefix or args.out_dir.name
        verify_hf_write_access(args.hf_repo, prefix)
        _td._HF_REPO_ID = args.hf_repo
        _td._HF_PREFIX = prefix
    if args.gdrive_dest:
        verify_gdrive_access(args.gdrive_dest)

    if args.anchors_per_seq <= 0 or args.anchor_batch <= 0 or (args.anchors_per_seq % args.anchor_batch != 0):
        raise ValueError(
            f"anchors_per_seq ({args.anchors_per_seq}) must be a positive multiple of anchor_batch ({args.anchor_batch})"
        )
    if args.data_mix == "v2" and args.val_pct <= 0.0 and args.eval_every > 0:
        raise ValueError("--val-pct must be > 0 when --data-mix v2 and --eval-every > 0")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    run_id = (args.run_id or "").strip() or f"{args.out_dir.name}-{int(time.time())}"

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    gdrive_stage_dir = Path(tempfile.gettempdir()) / f"dfly2_gdrive_stage_{run_id}"
    gdrive_uploader = AsyncGDriveUploader(args.gdrive_dest, gdrive_stage_dir) if args.gdrive_dest else None
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.jsonl"
    stop_flag = out_dir / "STOP"
    if stop_flag.exists():
        stop_flag.unlink()

    cfg = build_dfly2_config_from_args(args)
    if (
        cfg.enable_confidence_head
        and float(getattr(args, "confidence_head_weight", 0.0)) > 0.0
        and not bool(getattr(args, "ar_conf_rollout", False))
        and not bool(getattr(args, "allow_non_ar_confidence_head", False))
    ):
        raise ValueError(
            "enable_confidence_head requires --ar-conf-rollout so checkpoint metadata 'confidence_semantics' matches training; "
            "pass --allow-non-ar-confidence-head to override"
        )
    if args.wakeup_dead_gates and args.optimizer == "adamw" and args.optimizer_precision == "bf16":
        raise ValueError(
            "--wakeup-dead-gates requires --optimizer-precision fp32_master (or --optimizer muon) "
            "so 0.25 gate values do not underflow BF16 ULP"
        )
    if args.ar_conf_rollout and args.no_confidence_detach:
        print(
            "[online-v2] warning: --no-confidence-detach has no effect with --ar-conf-rollout "
            "because rollout_autoregressive executes under @torch.no_grad()",
            flush=True,
        )
    t0 = time.time()

    fk = verify_fast_kernels(
        device,
        allow_slow_pytorch_fallback=bool(getattr(args, "allow_slow_pytorch_fallback", False)),
    )
    fla_ok = fk["fla"]
    causal_conv1d_ok = fk["causal_conv1d"]
    print(
        f"[online-v2] device={device} dtype={dtype} fla={fla_ok} causal_conv1d={causal_conv1d_ok} "
        f"stratified=4-domains layers={cfg.paired_layers} gamma={cfg.gamma} fusion={cfg.mtp_fusion_mode} "
        f"causal={cfg.causal_attn} opt={args.optimizer} loss_mode={args.loss_mode} "
        f"e2e_tv={args.e2e_tv_weight}",
        flush=True,
    )

    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    gpu_cc = list(torch.cuda.get_device_capability(0)) if device.type == "cuda" else [0, 0]
    meta = {
        "run_id": run_id,
        "mode": "online_phase4_stratified",
        "gpu_name": gpu_name,
        "gpu_cc": gpu_cc,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "model_id": args.model_id,
        "paired_layers": list(cfg.paired_layers),
        "gamma": cfg.gamma,
        "context_corr_layer_idx": cfg.context_corr_layer_idx,
        "mtp_fusion_mode": cfg.mtp_fusion_mode,
        "causal_attn": cfg.causal_attn,
        "enable_confidence_head": cfg.enable_confidence_head,
        "confidence_input_norm": "l2" if cfg.enable_confidence_head else "none",
        "no_confidence_detach": bool(args.no_confidence_detach),
        "confidence_semantics": cfg.confidence_semantics,
        "confidence_head_weight": args.confidence_head_weight,
        "confidence_target": args.confidence_target,
        "ar_conf_rollout": args.ar_conf_rollout,
        "ar_conf_max_chunks": int(getattr(args, "ar_conf_max_chunks", 1)),
        "inj_gate_init": args.inj_gate_init,
        "block_gate_bias_init": args.block_gate_bias_init,
        "wakeup_dead_gates": args.wakeup_dead_gates,
        "seq_len": args.seq_len,
        "total_steps": args.steps,
        "seqs_per_step": 4,
        "domains": list(DOMAINS),
        "anchors_per_seq": args.anchors_per_seq,
        "anchor_batch": args.anchor_batch,
        "early_anchor_boost": args.early_anchor_boost,
        "early_anchor_window": args.early_anchor_window,
        "max_pos_offset": args.max_pos_offset,
        "loss_mode": args.loss_mode,
        "topk": args.topk,
        "e2e_tv_weight": args.e2e_tv_weight,
        "data_mix": args.data_mix,
        "seq_buckets": args.seq_buckets,
        "val_pct": args.val_pct,
        "ja_nothink_weight": args.ja_nothink_weight,
        "ja_think_hf_id": args.ja_think_hf_id,
        "ja_think_revision": args.ja_think_revision,
        "en_think_hf_id": args.en_think_hf_id,
        "en_own_weight": args.en_own_weight,
        "en_think_revision": getattr(args, "en_think_revision", ""),
        "code_think_hf_id": args.code_think_hf_id,
        "code_own_weight": args.code_own_weight,
        "code_think_revision": getattr(args, "code_think_revision", ""),
        "math_think_hf_id": args.math_think_hf_id,
        "math_own_weight": args.math_own_weight,
        "math_think_revision": getattr(args, "math_think_revision", ""),
        "allow_fresh_optimizer_on_resume": bool(getattr(args, "allow_fresh_optimizer_on_resume", False)),
        "seed": args.seed,
        "optimizer": args.optimizer,
        "optimizer_precision": args.optimizer_precision,
        "muon_weight_decay": args.muon_weight_decay,
        "muon_momentum": args.muon_momentum,
        "muon_ns_steps": args.muon_ns_steps,
        "adam_beta2": args.adam_beta2,
        "new_module_lr_scale": args.new_module_lr_scale,
        "init_weights": str(args.init_weights) if args.init_weights else None,
        "init_weights_sha256": None,
        "dpace_target": args.dpace_target,
        "argmax_ce_weight": args.argmax_ce_weight,
        "teacher_temp": args.teacher_temp,
        "teacher_top_k": args.teacher_top_k,
        "teacher_top_p": args.teacher_top_p,
        "domain_loss_balance": args.domain_loss_balance,
        "select_metric": args.select_metric,
        "eval_temperature": args.eval_temperature,
        "eval_top_k": args.eval_top_k,
        "eval_top_p": args.eval_top_p,
        "eval_draft_vocab": str(args.eval_draft_vocab) if args.eval_draft_vocab else None,
        "fp8_teacher": args.fp8_teacher,
        "fp8_teacher_granularity": args.fp8_teacher_granularity,
        "fp8_teacher_granularity_used": "none",
        "fp8_drafter": args.fp8_drafter,
        "reinit_mtp_fusion": args.reinit_mtp_fusion,
        "compile": args.compile,
        "fla_enabled": fla_ok,
        "causal_conv1d_enabled": causal_conv1d_ok,
        "lr": args.lr,
        "lr_schedule": getattr(args, "lr_schedule", "cosine"),
        "lr_min_ratio": getattr(args, "lr_min_ratio", 0.1),
        "lr_decay_steps": getattr(args, "lr_decay_steps", 0),
        "allow_step_extension": bool(getattr(args, "allow_step_extension", False)),
        "seq_len": args.seq_len,
        "weight_decay": args.weight_decay,
        "warmup_steps": args.warmup_steps,
        "max_wall_min": args.max_wall_min,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    meta_path = out_dir / "run_meta.json"
    if args.resume is not None and meta_path.exists():
        try:
            prev_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(prev_meta, dict):
                if meta["init_weights"] is None and prev_meta.get("init_weights") is not None:
                    meta["init_weights"] = prev_meta["init_weights"]
                if meta["init_weights_sha256"] is None and prev_meta.get("init_weights_sha256") is not None:
                    meta["init_weights_sha256"] = prev_meta["init_weights_sha256"]
                meta["initial_started_at"] = prev_meta.get("initial_started_at", prev_meta.get("started_at"))
        except Exception:
            pass
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    # 1. Load Frozen 27B Teacher
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    if args.resume is None and int(args.start_step) == 0:
        append_metric(metrics_path, {"phase": "load_teacher", "run_id": run_id, "step": 0, "total_steps": args.steps, "elapsed_sec": 0.0}, None)
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_id,
        trust_remote_code=True,
        dtype=dtype,
        device_map={"": 0} if device.type == "cuda" else None,
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    lm = model.model.language_model

    emb_w = lm.embed_tokens.weight.detach().to(device=device, dtype=dtype)
    head_w = model.lm_head.weight.detach().to(device=device, dtype=dtype)
    target_norm = ZeroCenteredRMSNorm(cfg.hidden_size, cfg.rms_norm_eps).to(device=device, dtype=dtype)
    target_norm.weight.data.copy_(lm.norm.weight.detach().to(device=device, dtype=dtype))
    target_norm.requires_grad_(False)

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
    mtp_fusion = _load_mtp_fusion_from_hf(model, lm, args.model_id)
    if mtp_fusion is not None:
        print("[online-v2] MTP fusion weights: loaded (pre_fc_norm_embedding, pre_fc_norm_hidden, fc)", flush=True)
    else:
        print("[online-v2] MTP fusion weights: not found (using random init for inj_proj)", flush=True)
    bundle = {"paired_layers_sd": paired_sd, "mtp_fusion": mtp_fusion}

    if args.fp8_teacher and device.type == "cuda":
        ok = maybe_enable_fp8_teacher(lm, granularity=args.fp8_teacher_granularity)
        meta["fp8_teacher_granularity_used"] = getattr(lm, "_fp8_teacher_granularity_used", "none")
        meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        print(
            f"[online-v2] FP8 Teacher enabled: {ok} (used={meta['fp8_teacher_granularity_used']}, "
            f"vram={torch.cuda.memory_allocated()/(1024**3):.1f}GB)",
            flush=True,
        )

    # 2. Initialize Drafter
    raw_drafter = DFly2Drafter(cfg).to(device=device, dtype=dtype)
    init_drafter_from_bundle(raw_drafter, bundle)
    del bundle, paired_sd

    if args.init_weights is not None:
        if not args.init_weights.exists():
            raise FileNotFoundError(f"FATAL: --init-weights file not found: {args.init_weights}")
        init_sha = sha256_file(args.init_weights)
        meta["init_weights"] = str(args.init_weights)
        meta["init_weights_sha256"] = init_sha
        meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        new_heads = load_drafter_warmstart(raw_drafter, args.init_weights, device)
        extra_msg = f", new_heads={new_heads}" if new_heads else ""
        print(f"[online-v2] Warm-started drafter from {args.init_weights} (sha256={init_sha[:12]}...{extra_msg})", flush=True)
        if args.reinit_mtp_fusion:
            if mtp_fusion is None:
                raise RuntimeError("--reinit-mtp-fusion requested but mtp.* fusion weights were not found in teacher checkpoint")
            raw_drafter.init_mtp_fusion_from_target(
                mtp_fusion["pre_fc_norm_emb"],
                mtp_fusion["pre_fc_norm_hid"],
                mtp_fusion["fc"],
            )
            raw_drafter.inj_gate.data.fill_(float(args.inj_gate_init))
            if raw_drafter.inj_mask_gate is not None:
                raw_drafter.inj_mask_gate.data.fill_(float(args.inj_gate_init))
            print(
                f"[online-v2] Re-initialized inj_* from Teacher mtp.* fusion weights "
                f"(inj_gate={args.inj_gate_init})",
                flush=True,
            )

    if args.fp8_drafter and device.type == "cuda":
        ok = maybe_enable_fp8_drafter(raw_drafter)
        print(f"[online-v2] FP8 Drafter enabled: {ok}", flush=True)

    if args.compile and device.type == "cuda":
        import torch._inductor.config as inductor_cfg
        inductor_cfg.coordinate_descent_tuning = False
        inductor_cfg.coordinate_descent_check_all_directions = False
        drafter = torch.compile(raw_drafter)
        print(
            f"[online-v2] Enabled static-shape torch.compile(drafter) "
            f"(coordesc={inductor_cfg.coordinate_descent_tuning})",
            flush=True,
        )
    else:
        drafter = raw_drafter

    opt = build_online_optimizer(raw_drafter, args, fused=(device.type == "cuda"))
    if args.optimizer == "muon":
        print(f"[online-v2] Optimizer: {opt.summary()}", flush=True)
    elif args.optimizer_precision == "fp32_master":
        print("[online-v2] Optimizer: FP32 MasterWeightAdamW (eliminates BF16 small-LR underflow)", flush=True)

    resume_fp = build_resume_fingerprint(args)
    lr_kw = _lr_kwargs_from_args(args)
    start_step = max(0, int(args.start_step))
    successful_steps = start_step
    skipped_steps = 0
    best_tau = -1.0
    best_step = 0
    total_teacher_tokens = 0
    total_draft_tokens = 0
    elapsed_offset = 0.0
    if args.resume is not None and args.resume.exists():
        state = torch.load(args.resume, map_location="cpu", weights_only=False)
        saved_fp = state.get("config_fingerprint")
        if saved_fp is None:
            if not getattr(args, "allow_legacy_resume", False):
                raise ValueError(
                    f"Resume checkpoint {args.resume} is missing config_fingerprint; pass --allow-legacy-resume to override"
                )
        else:
            verify_resume_fingerprint(
                saved_fp, resume_fp, allow_step_extension=bool(getattr(args, "allow_step_extension", False))
            )
        raw_drafter.load_state_dict(state.pop("model"))
        saved_step_ckpt = int(state.get("step", 0))
        try:
            opt.load_state_dict(state.pop("optimizer"))
            if (
                saved_step_ckpt > 0
                and isinstance(opt, (MasterWeightAdamW, MasterWeightMuonAdamW))
                and getattr(opt, "_step_count", 0) <= 0
            ):
                raise ValueError("Trained resume checkpoint is missing populated optimizer step state")
        except Exception as e:
            if not getattr(args, "allow_fresh_optimizer_on_resume", False):
                raise RuntimeError(
                    f"Optimizer state resume failed ({e}); pass --allow-fresh-optimizer-on-resume to override"
                ) from e
            print(
                f"[online-v2] warning skipping optimizer resume due to --allow-fresh-optimizer-on-resume ({e}); "
                f"continuing with fresh optimizer state",
                flush=True,
            )
            if isinstance(opt, (MasterWeightAdamW, MasterWeightMuonAdamW)):
                opt.sync_from_model()
        start_step = saved_step_ckpt
        successful_steps = int(state.get("successful_steps", start_step))
        skipped_steps = int(state.get("skipped_steps", 0))
        best_tau = float(state.get("best_tau", -1.0))
        best_step = int(state.get("best_step", 0))
        total_teacher_tokens = int(state.get("total_teacher_tokens", 0))
        total_draft_tokens = int(state.get("total_draft_tokens", 0))
        elapsed_offset = float(state.get("elapsed_sec", 0.0))
        saved_last_lr = float(state.get("last_lr", 0.0))
        saved_ext_step = int(state.get("extend_from_step", 0))
        saved_ext_lr = float(state.get("extend_from_lr", 0.0))
        lr_kw = _lr_kwargs_from_args(
            args,
            saved_step=saved_step_ckpt,
            saved_fp=saved_fp,
            saved_last_lr=saved_last_lr,
            saved_extend_from_step=saved_ext_step,
            saved_extend_from_lr=saved_ext_lr,
        )
        del state
        import gc
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        best_tau, best_step = verify_resume_best_manifest(out_dir, best_tau, best_step)
        print(f"[online-v2] Resumed from {args.resume} at step {start_step} (best_tau={best_tau:.3f} @ step {best_step})", flush=True)
    if start_step > 0 and metrics_path.exists():
        for _line in metrics_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not _line.strip():
                continue
            try:
                _d = json.loads(_line)
            except json.JSONDecodeError:
                continue
            if _d.get("phase") == "train" and int(_d.get("step", 0)) <= start_step:
                if total_teacher_tokens == 0 and _d.get("total_teacher_m_tok") is not None:
                    total_teacher_tokens = int(round(float(_d["total_teacher_m_tok"]) * 1e6))
                if elapsed_offset == 0.0 and _d.get("elapsed_sec") is not None:
                    elapsed_offset = float(_d["elapsed_sec"])
        print(
            f"[online-v2] Seamless log resume at step {start_step}: best_tau={best_tau:.4f} @ step {best_step}, "
            f"seen={total_teacher_tokens/1e6:.3f}M, elapsed_offset={elapsed_offset:.1f}s",
            flush=True,
        )

    # 3. GPU-resident hooks on Teacher QSA layers
    captured_top: dict[int, torch.Tensor] = {}
    captured_k: dict[int, torch.Tensor] = {}
    captured_v: dict[int, torch.Tensor] = {}
    captured_last_h: list[torch.Tensor] = []

    def make_qsa_pre_hook(layer_idx: int):
        def _hook(module, hook_args, hook_kwargs):
            hidden_states = hook_args[0] if hook_args else hook_kwargs["hidden_states"]
            pos_emb = hook_args[1] if len(hook_args) > 1 else hook_kwargs["position_embeddings"]
            cos, sin = pos_emb
            b, l, _ = hidden_states.shape
            k = module.k_norm(module.k_proj(hidden_states).view(b, l, -1, module.head_dim)).transpose(1, 2)
            v = module.v_proj(hidden_states).view(b, l, -1, module.head_dim).transpose(1, 2)
            rope_d = min(cfg.rope_dim, cos.shape[-1])
            k = apply_partial_rope(k, cos[:, None, :, :rope_d].to(k.dtype), sin[:, None, :, :rope_d].to(k.dtype), rope_d)
            captured_k[layer_idx] = k.detach().to(dtype)
            captured_v[layer_idx] = v.detach().to(dtype)

            indexer = module._qsa_indexer
            scores, _ = indexer(hidden_states.float(), cos[0].float(), sin[0].float())
            nb = scores.shape[-1]
            kb = min(nb, args.top_k_blocks)
            if kb > 0:
                vals, idx = scores.topk(kb, dim=-1)
                idx = torch.where(torch.isfinite(vals), idx, torch.full_like(idx, -1))
                captured_top[layer_idx] = idx.to(torch.int32)
            else:
                captured_top[layer_idx] = torch.full((b, l, 1), -1, dtype=torch.int32, device=hidden_states.device)

        return _hook

    def last_layer_hook(module, hook_args, output):
        h = output[0] if isinstance(output, tuple) else output
        captured_last_h.append(h.detach().to(dtype))

    for il in cfg.paired_layers:
        lm.layers[il].self_attn.register_forward_pre_hook(make_qsa_pre_hook(il), with_kwargs=True)
    lm.layers[-1].register_forward_hook(last_layer_hook)

    @torch.no_grad()
    def run_teacher_batch_on_gpu(seqs_cpu: list[torch.Tensor]) -> list[dict]:
        """Run 27B Teacher on a batch of equal-length sequences (B=2 halves weight HBM reads!)."""
        lens = [int(s.shape[0]) for s in seqs_cpu]
        if len(seqs_cpu) > 1 and len(set(lens)) > 1:
            # v2 rows come in length buckets: right-pad to the longest (causal teacher -> earlier positions are
            # unaffected), keep the batched forward, slice every capture back to its own length.
            lmax = max(lens)
            padded = [torch.cat((s, torch.full((lmax - s.shape[0],), data_v2.PAD_ID, dtype=s.dtype))) for s in seqs_cpu]
            outs = run_teacher_batch_on_gpu(padded)
            for o, L in zip(outs, lens):
                o["input_ids"] = o["input_ids"][:L]
                o["last_hidden"] = o["last_hidden"][:L]
                o["ks"] = [k[:, :L] for k in o["ks"]]
                o["vs"] = [v[:, :L] for v in o["vs"]]
                o["tops"] = [t[:L] for t in o["tops"]]
            return outs
        if len(seqs_cpu) == 1:
            out_list = []
            for s in seqs_cpu:
                inp = s.to(device, non_blocking=True)
                captured_top.clear(); captured_k.clear(); captured_v.clear(); captured_last_h.clear()
                _ = model(input_ids=inp.unsqueeze(0), use_cache=False, logits_to_keep=1)
                out_list.append({
                    "input_ids": inp,
                    "last_hidden": captured_last_h[0][0],
                    "ks": [captured_k[il][0] for il in cfg.paired_layers],
                    "vs": [captured_v[il][0] for il in cfg.paired_layers],
                    "tops": [captured_top[il][0] for il in cfg.paired_layers],
                })
            captured_top.clear(); captured_k.clear(); captured_v.clear(); captured_last_h.clear()
            return out_list
        batch_ids = torch.stack(seqs_cpu, dim=0).to(device, non_blocking=True)
        captured_top.clear(); captured_k.clear(); captured_v.clear(); captured_last_h.clear()
        _ = model(input_ids=batch_ids, use_cache=False, logits_to_keep=1)
        out_list = []
        for bi in range(len(seqs_cpu)):
            out_list.append({
                "input_ids": batch_ids[bi],
                "last_hidden": captured_last_h[0][bi],
                "ks": [captured_k[il][bi] for il in cfg.paired_layers],
                "vs": [captured_v[il][bi] for il in cfg.paired_layers],
                "tops": [captured_top[il][bi] for il in cfg.paired_layers],
            })
        captured_top.clear(); captured_k.clear(); captured_v.clear(); captured_last_h.clear()
        return out_list

    @torch.no_grad()
    def run_teacher_on_gpu(seq_ids_cpu: torch.Tensor) -> dict:
        return run_teacher_batch_on_gpu([seq_ids_cpu])[0]

    # 4. Balanced Stratified Fixed Val Set -> Cross-Source Exclusion Hashes -> 4-Domain Train Stream
    v2 = args.data_mix == "v2"
    buckets = tuple(int(x) for x in str(args.seq_buckets).split(",") if x.strip())
    stream_kw = dict(buckets=buckets, gamma=cfg.gamma, local_dir=args.data_local_dir, val_pct=args.val_pct,
                     ja_nothink_weight=args.ja_nothink_weight, ja_think_hf_id=args.ja_think_hf_id,
                     ja_think_revision=(args.ja_think_revision or None),
                     en_think_hf_id=args.en_think_hf_id, en_own_weight=args.en_own_weight,
                     en_think_revision=(getattr(args, "en_think_revision", "") or None),
                     code_think_hf_id=args.code_think_hf_id, code_own_weight=args.code_own_weight,
                     code_think_revision=(getattr(args, "code_think_revision", "") or None),
                     math_think_hf_id=args.math_think_hf_id, math_own_weight=args.math_own_weight,
                     math_think_revision=(getattr(args, "math_think_revision", "") or None))
    train_seed = args.seed + (start_step * 997 if start_step > 0 else 0)
    val_seed = args.seed + 7
    draft_vocab_mask = None
    if args.eval_draft_vocab is not None:
        ids_dv = [int(x) for x in args.eval_draft_vocab.read_text().split()]
        draft_vocab_mask = torch.zeros(head_w.shape[0], dtype=torch.bool, device=device)
        draft_vocab_mask[torch.tensor([i for i in ids_dv if 0 <= i < head_w.shape[0]], device=device)] = True
        print(f"[online-v2] greedy eval restricted to draft vocab {args.eval_draft_vocab} ({int(draft_vocab_mask.sum())} ids)", flush=True)
    val_per_dom = max(1, args.val_samples // len(DOMAINS))
    val_cache: dict[str, list[dict]] = {d: [] for d in DOMAINS}
    val_effort_counts: dict[str, dict[str, int]] = {}
    val_doc_hashes: dict[str, list[str]] = {}
    val_user_prompt_hashes: set[str] = set()
    val_tb = max(1, min(2, args.teacher_batch))
    print(f'[online-v2] Data mix: {args.data_mix} (train_seed={train_seed}, val_seed={val_seed})', flush=True)
    print(f"[online-v2] Caching balanced val set ({val_per_dom} per domain x 4 = {val_per_dom*4} seqs, teacher_batch={val_tb})...", flush=True)

    if v2:
        val_stream = StratifiedTokenStream(tokenizer=tokenizer, seq_len=args.seq_len, seed=val_seed, queue_size=2,
                                           data_mix="v2", split="val", **stream_kw)
    else:
        stream = StratifiedTokenStream(tokenizer=tokenizer, seq_len=args.seq_len, seed=train_seed, queue_size=6,
                                       data_mix=args.data_mix, split="train", **stream_kw)
        val_stream = stream

    for dom in DOMAINS:
        dom_rows, dom_eff_cnt, dom_hashes = collect_stratified_val_domain_rows(
            lambda d=dom: val_stream.next_seq(d),
            val_per_dom,
            tokenizer,
            stratify_efforts=v2,
            domain=dom,
        )
        val_effort_counts[dom] = dom_eff_cnt
        val_doc_hashes[dom] = dom_hashes
        if v2:
            for seq_cpu, _, _ in dom_rows:
                u_h = data_v2.user_prompt_hash_from_ids(
                    seq_cpu.tolist(), val_stream._user_prefix, val_stream._im_end_id, tokenizer
                )
                if u_h:
                    val_user_prompt_hashes.add(u_h)
        dom_rows.sort(key=lambda r: int(r[0].shape[0]))
        for vi in range(0, len(dom_rows), val_tb):
            grp = dom_rows[vi : vi + val_tb]
            samples_gpu = run_teacher_batch_on_gpu([r[0] for r in grp])
            for sample_gpu, (_, msk_cpu, doc_cpu) in zip(samples_gpu, grp):
                val_cache[dom].append(
                    {
                        "input_ids": sample_gpu["input_ids"].cpu().pin_memory(),
                        "anchor_mask": msk_cpu.pin_memory(),
                        "doc_id": doc_cpu.pin_memory(),
                        "last_hidden": sample_gpu["last_hidden"].cpu().pin_memory(),
                        "ks": [k.cpu().pin_memory() for k in sample_gpu["ks"]],
                        "vs": [v.cpu().pin_memory() for v in sample_gpu["vs"]],
                        "tops": [t.cpu().pin_memory() for t in sample_gpu["tops"]],
                    }
                )
            sample_gpu = None
            del samples_gpu
    if v2:
        val_stream.close()
        stream = StratifiedTokenStream(tokenizer=tokenizer, seq_len=args.seq_len, seed=train_seed, queue_size=6,
                                       data_mix=args.data_mix, split="train",
                                       exclude_user_prompt_hashes=val_user_prompt_hashes, **stream_kw)
    meta["val_effort_counts"] = val_effort_counts
    meta["val_doc_hashes"] = val_doc_hashes
    meta["val_user_prompt_exclusion_count"] = len(val_user_prompt_hashes)
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    torch.cuda.empty_cache()
    print(
        f"[online-v2] Val set ready (effort_counts={val_effort_counts} | "
        f"cross_source_exclusion_hashes={len(val_user_prompt_hashes)}). "
        f"Starting stratified online training for {args.steps} steps!",
        flush=True,
    )

    def build_anchor_inputs(sample: dict, anchors: torch.Tensor, is_eval: bool = False):
        input_ids = sample["input_ids"]
        last_hidden = sample["last_hidden"]
        ks, vs, tops = sample["ks"], sample["vs"], sample["tops"]
        seq_len = input_ids.shape[0]

        anchor_emb = F.embedding(input_ids[anchors], emb_w)
        h_prev = last_hidden[anchors - 1]

        pos_delta = 0
        if (not is_eval) and args.max_pos_offset > seq_len and (torch.rand(1).item() < 0.5):
            pos_delta = int(torch.randint(0, args.max_pos_offset - seq_len, (1,)).item())
        if pos_delta > 0:
            d_pos = torch.tensor([[pos_delta]], device=device, dtype=torch.long)
            cos_d, sin_d = build_rope_cos_sin(d_pos, cfg.rope_dim)
            cos_d = cos_d.unsqueeze(1).to(dtype)
            sin_d = sin_d.unsqueeze(1).to(dtype)

        ctx_ks, ctx_vs, ctx_masks = [], [], []
        for i in range(cfg.num_layers):
            ck, cv, cm = gather_block_kv_fixed(
                ks[i], vs[i], tops[i][anchors - 1], anchors=anchors, max_top_k_blocks=args.top_k_blocks, block_size=4
            )
            if pos_delta > 0:
                ck = apply_partial_rope(ck, cos_d, sin_d, cfg.rope_dim)
            ctx_ks.append(ck)
            ctx_vs.append(cv)
            ctx_masks.append(cm)

        blk_pos = anchors.unsqueeze(1) + pos_delta + torch.arange(0, 1 + cfg.gamma, device=device).unsqueeze(0)
        cos_blk, sin_blk = build_rope_cos_sin(blk_pos, cfg.rope_dim)
        cos_blk = cos_blk.unsqueeze(1).to(dtype)
        sin_blk = sin_blk.unsqueeze(1).to(dtype)

        prev_pos = anchors.unsqueeze(1) + torch.arange(0, cfg.gamma, device=device).unsqueeze(0)
        return anchor_emb, h_prev, ctx_ks, ctx_vs, ctx_masks, cos_blk, sin_blk, prev_pos

    def forward_anchors(sample: dict, anchors: torch.Tensor, is_eval: bool = False):
        anchor_emb, h_prev, ctx_ks, ctx_vs, ctx_masks, cos_blk, sin_blk, prev_pos = build_anchor_inputs(
            sample, anchors, is_eval=is_eval
        )
        prev_embs = F.embedding(sample["input_ids"][prev_pos], emb_w)
        draft_h = drafter(anchor_emb, h_prev, ctx_ks, ctx_vs, cos_blk, sin_blk, ctx_masks, prev_embs)
        teacher_h = sample["last_hidden"][prev_pos]
        target_ids = sample["input_ids"][prev_pos + 1]
        return draft_h, teacher_h, target_ids

    def run_validation(
        eval_step: int,
        best_so_far: float | None = None,
        eval_tag: str | None = None,
    ) -> tuple[float, dict[str, float], list[float]]:
        drafter.eval()
        dom_val_tau: dict[str, float] = {}
        all_val_taus: list[float] = []
        all_vslots: list[list[float]] = []
        s_sum: dict[str, float] = {}
        m_sum: dict[str, float] = {}
        s_slots = torch.zeros(cfg.gamma, dtype=torch.float64)
        g_sum: dict[str, float] = {}
        ar_sum: dict[str, float] = {}
        o_sum: dict[str, float] = {}
        c_sum: dict[str, float] = {}
        g_n: dict[str, int] = {}
        g_slots = torch.zeros(cfg.gamma, dtype=torch.float64)
        ar_slots = torch.zeros(cfg.gamma, dtype=torch.float64)
        ar_reached_num = torch.zeros(cfg.gamma, dtype=torch.float64)
        ar_reached_den = torch.zeros(cfg.gamma, dtype=torch.float64)
        ar_conf_abs_sum = 0.0
        ar_conf_sq_sum = 0.0
        ar_conf_target_sum = 0.0
        ar_conf_valid_cnt = 0
        with torch.no_grad():
            for dom in DOMAINS:
                d_taus = []
                for vs_cpu in val_cache[dom]:
                    vs_gpu = {
                        "input_ids": vs_cpu["input_ids"].to(device, non_blocking=True),
                        "last_hidden": vs_cpu["last_hidden"].to(device=device, dtype=dtype, non_blocking=True),
                        "ks": [k.to(device=device, dtype=dtype, non_blocking=True) for k in vs_cpu["ks"]],
                        "vs": [v.to(device=device, dtype=dtype, non_blocking=True) for v in vs_cpu["vs"]],
                        "tops": [t.to(device, non_blocking=True) for t in vs_cpu["tops"]],
                    }
                    sl = int(vs_gpu["input_ids"].shape[0])
                    if v2:
                        v_pool = data_v2.anchor_pool_v2(vs_cpu["anchor_mask"], vs_cpu["doc_id"], cfg.gamma)
                        if v_pool.numel() == 0:
                            del vs_gpu
                            continue
                        pick = torch.linspace(0, v_pool.numel() - 1, steps=args.anchor_batch).long()
                        v_anchors = v_pool[pick].to(device, non_blocking=True)
                    else:
                        lo_v = min(64, max(8, sl // 8))
                        hi_v = sl - cfg.gamma - 2
                        v_asst, v_any = build_anchor_pools(vs_cpu["anchor_mask"], vs_cpu["doc_id"], lo_v, hi_v, cfg.gamma)
                        v_pool = v_asst if v_asst.numel() >= args.anchor_batch else v_any
                        if v_pool.numel() >= args.anchor_batch:
                            pick = torch.linspace(0, v_pool.numel() - 1, steps=args.anchor_batch).long()
                            v_anchors = v_pool[pick].to(device, non_blocking=True)
                        else:
                            v_anchors = torch.linspace(lo_v, hi_v, steps=args.anchor_batch, device=device).long()
                    a_emb_v, h_prev_v, cks_v, cvs_v, cmsk_v, cos_v, sin_v, ppos_v = build_anchor_inputs(
                        vs_gpu, v_anchors, is_eval=True
                    )
                    prev_embs_v = F.embedding(vs_gpu["input_ids"][ppos_v], emb_w)
                    dh_v = drafter(a_emb_v, h_prev_v, cks_v, cvs_v, cos_v, sin_v, cmsk_v, prev_embs_v)
                    th_v = vs_gpu["last_hidden"][ppos_v]
                    tgt_v = vs_gpu["input_ids"][ppos_v + 1]

                    vt, vslots = compute_slot_acceptance_metrics(dh_v, th_v, head_w, target_norm)
                    st_v, sslots_v, _, smass_v = sampling_acceptance_metrics(
                        dh_v, th_v, head_w, target_norm, draft_vocab_mask,
                        temperature=args.eval_temperature, top_k=args.eval_top_k, top_p=args.eval_top_p,
                        chunk_blocks=args.chunk_blocks, return_shortlist_mass=True,
                    )
                    gt, gslots, gn, ot, cr = greedy_chain_metrics(
                        dh_v, th_v, head_w, tgt_v, target_norm, draft_vocab_mask,
                        chunk_blocks=args.chunk_blocks, return_oracle=True,
                    )
                    _, pred_ar_v, conf_ar_v = raw_drafter.rollout_autoregressive(
                        a_emb_v, h_prev_v, cks_v, cvs_v, cos_v, sin_v,
                        emb_w, head_w, target_norm=target_norm,
                        ctx_valid_masks=cmsk_v, draft_vocab_mask=draft_vocab_mask,
                    )
                    ar_m = ar_greedy_chain_metrics(
                        pred_ar_v, th_v, head_w, tgt_v, target_norm=target_norm,
                        chunk_blocks=args.chunk_blocks, conf_probs=conf_ar_v,
                        confidence_semantics=cfg.confidence_semantics,
                    )
                    s_sum[dom] = s_sum.get(dom, 0.0) + st_v * gn
                    m_sum[dom] = m_sum.get(dom, 0.0) + smass_v * gn
                    s_slots += torch.tensor(sslots_v, dtype=torch.float64) * gn
                    g_sum[dom] = g_sum.get(dom, 0.0) + gt * gn
                    ar_sum[dom] = ar_sum.get(dom, 0.0) + ar_m["tau"] * gn
                    o_sum[dom] = o_sum.get(dom, 0.0) + ot * gn
                    c_sum[dom] = c_sum.get(dom, 0.0) + cr * gn
                    g_n[dom] = g_n.get(dom, 0) + gn
                    g_slots += torch.tensor(gslots, dtype=torch.float64) * gn
                    ar_slots += torch.tensor(ar_m["slot_acc"], dtype=torch.float64) * gn
                    ar_reached_num += torch.tensor(ar_m["reached_acc_counts"], dtype=torch.float64)
                    ar_reached_den += torch.tensor(ar_m["reached_counts"], dtype=torch.float64)
                    if int(ar_m.get("conf_valid_cnt", 0)) > 0:
                        ar_conf_abs_sum += float(ar_m["conf_abs_sum"])
                        ar_conf_sq_sum += float(ar_m["conf_sq_sum"])
                        ar_conf_target_sum += float(ar_m["conf_target_sum"])
                        ar_conf_valid_cnt += int(ar_m["conf_valid_cnt"])
                    d_taus.append(vt)
                    all_val_taus.append(vt)
                    all_vslots.append(vslots)
                    del vs_gpu
                dom_val_tau[dom] = round(sum(d_taus) / max(1, len(d_taus)), 4)
        val_anchors_total = int(sum(g_n.values()))
        if val_anchors_total == 0 or not all_val_taus:
            raise RuntimeError(f"Validation at step {eval_step} evaluated 0 anchors; refusing to record empty eval")
        val_tau = sum(all_val_taus) / len(all_val_taus)
        mean_vslots = [round(sum(s[i] for s in all_vslots) / len(all_vslots), 4) for i in range(cfg.gamma)]
        g_total = val_anchors_total
        sampling_tau = sum(s_sum.values()) / g_total
        dom_sampling = {d: round(s_sum[d] / max(1, g_n[d]), 4) for d in s_sum}
        sampling_slots = [round(float(x) / g_total, 4) for x in s_slots]
        shortlist_mass = sum(m_sum.values()) / g_total
        greedy_tau = sum(g_sum.values()) / g_total
        dom_greedy = {d: round(g_sum[d] / max(1, g_n[d]), 4) for d in g_sum}
        greedy_slots = [round(float(x) / g_total, 4) for x in g_slots]
        ar_greedy_tau = sum(ar_sum.values()) / g_total
        dom_ar_greedy = {d: round(ar_sum[d] / max(1, g_n[d]), 4) for d in ar_sum}
        ar_greedy_slots = [round(float(x) / g_total, 4) for x in ar_slots]
        ar_reached_slots = [
            round(float(ar_reached_num[k]) / max(1.0, float(ar_reached_den[k])), 4) for k in range(cfg.gamma)
        ]
        ar_reached_counts = [int(ar_reached_den[k].item()) for k in range(cfg.gamma)]
        oracle_greedy_tau = sum(o_sum.values()) / g_total
        dom_oracle = {d: round(o_sum[d] / max(1, g_n[d]), 4) for d in o_sum}
        teacher_data_agree = sum(c_sum.values()) / g_total
        wh_stats = raw_drafter.weight_health_stats()
        raw_dstats = stream.snapshot_stats()
        data_stats_snap = {
            sk: {
                "docs": int(sv.get("docs", 0)),
                "rows": int(sv.get("rows", 0)),
                "gen_tok": int(sv.get("gen_tok", 0)),
                "truncated": int(sv.get("truncated", 0)),
                "trunc_rate": round(int(sv.get("truncated", 0)) / max(1, int(sv.get("docs", 0))), 4),
            }
            for sk, sv in raw_dstats.items()
            if isinstance(sv, dict) and sv.get("docs", 0) > 0
        }
        eval_rec = {
            "phase": "eval",
            "run_id": run_id,
            "step": eval_step,
            "total_steps": args.steps,
            "val_anchors": val_anchors_total,
            "val_domain_anchors": {str(dk): int(dv_n) for dk, dv_n in g_n.items()},
            "mean_tau": round(val_tau, 4),
            "domain_tau": dom_val_tau,
            "slot_acc": mean_vslots,
            "sampling_tau": round(sampling_tau, 4),
            "domain_sampling_tau": dom_sampling,
            "sampling_slot_acc": sampling_slots,
            "shortlist_mass": round(shortlist_mass, 4),
            "greedy_tau": round(greedy_tau, 4),
            "domain_greedy_tau": dom_greedy,
            "greedy_slot_acc": greedy_slots,
            "ar_greedy_tau": round(ar_greedy_tau, 4),
            "domain_ar_greedy_tau": dom_ar_greedy,
            "ar_greedy_slot_acc": ar_greedy_slots,
            "ar_reached_acc": ar_reached_slots,
            "ar_reached_counts": ar_reached_counts,
            "oracle_greedy_tau": round(oracle_greedy_tau, 4),
            "domain_oracle_greedy_tau": dom_oracle,
            "teacher_data_agree": round(teacher_data_agree, 4),
            "confidence_semantics": cfg.confidence_semantics,
            "post_wakeup": (eval_tag == "post_wakeup") if eval_tag is not None else bool(eval_step == 0 and args.wakeup_dead_gates),
            "weight_health": wh_stats,
            "select_metric": args.select_metric,
            "total_teacher_m_tok": round(total_teacher_tokens / 1e6, 3),
            "elapsed_sec": round(elapsed_offset + (time.time() - t0), 2),
        }
        if eval_tag is not None:
            eval_rec["eval_tag"] = eval_tag
        if data_stats_snap:
            eval_rec["data_stats"] = data_stats_snap
        if ar_conf_valid_cnt > 0:
            eval_rec["ar_conf_mae"] = round(ar_conf_abs_sum / ar_conf_valid_cnt, 4)
            eval_rec["ar_conf_brier"] = round(ar_conf_sq_sum / ar_conf_valid_cnt, 4)
            _mean_y = ar_conf_target_sum / ar_conf_valid_cnt
            eval_rec["ar_conf_brier_base"] = round(_mean_y * (1.0 - _mean_y), 4)
            eval_rec["ar_conf_valid_cnt"] = ar_conf_valid_cnt
        append_metric(metrics_path, eval_rec, None)
        if args.select_metric == "sampling_tau":
            sel_val, sel_dom, sel_slots = sampling_tau, dom_sampling, sampling_slots
        elif args.select_metric == "greedy_tau":
            sel_val, sel_dom, sel_slots = greedy_tau, dom_greedy, greedy_slots
        elif args.select_metric == "ar_greedy_tau":
            sel_val, sel_dom, sel_slots = ar_greedy_tau, dom_ar_greedy, ar_greedy_slots
        else:
            sel_val, sel_dom, sel_slots = val_tau, dom_val_tau, mean_vslots
        best_lbl = "baseline" if best_so_far is None else f"best={max(best_so_far, sel_val):.4f}"
        conf_str = (
            f" conf_brier={eval_rec['ar_conf_brier']:.3f}(base={eval_rec['ar_conf_brier_base']:.3f})"
            if ar_conf_valid_cnt > 0
            else ""
        )
        print(
            f"[eval {eval_step:05d}] sampling_tau={sampling_tau:.4f} "
            f"(T={args.eval_temperature} k={args.eval_top_k} p={args.eval_top_p}, {best_lbl}, "
            f"v48k_mass={shortlist_mass:.4f}) slots={sampling_slots} | "
            + " ".join(f"{k}={v:.3f}" for k, v in dom_sampling.items())
            + f" || tf_greedy={greedy_tau:.4f} ar_greedy={ar_greedy_tau:.4f} (oracle={oracle_greedy_tau:.4f})",
            flush=True,
        )
        print(
            f"[eval-ar {eval_step:05d}] ar_greedy={ar_greedy_tau:.4f} slots={ar_greedy_slots} "
            f"reached={ar_reached_slots} | "
            + " ".join(f"{k}={v:.3f}" for k, v in dom_ar_greedy.items())
            + f"{conf_str} | gate: inj={wh_stats.get('inj_gate_rms', 0.0):.4f} "
            f"blk_tanh={wh_stats.get('block_gate_tanh_rms', 0.0):.4f} "
            f"o_proj={wh_stats.get('corr_o_proj_rms', 0.0):.4f}",
            flush=True,
        )
        return sel_val, sel_dom, sel_slots

    n_chunks_per_seq = args.anchors_per_seq // args.anchor_batch
    total_micro = len(DOMAINS) * n_chunks_per_seq
    completed_step = start_step
    stopped_by_flag = False
    failed = False
    nonfinite_streak = 0
    last_loss = float("nan")
    last_lr = float(args.lr)
    last_tau, last_slots = 1.0, [0.0] * cfg.gamma
    last_dom_train_tau: dict[str, float] = {}
    best_path = out_dir / "best.safetensors"
    ckpt_meta = build_checkpoint_metadata(cfg)
    ar_conf_max = max(0, int(getattr(args, "ar_conf_max_chunks", 1)))

    def _build_ckpt_payload(step_val: int) -> dict:
        return {
            "model": raw_drafter.state_dict(),
            "optimizer": opt.state_dict(),
            "step": step_val,
            "successful_steps": successful_steps,
            "skipped_steps": skipped_steps,
            "best_tau": best_tau,
            "best_step": best_step,
            "config_fingerprint": resume_fp,
            "total_teacher_tokens": total_teacher_tokens,
            "total_draft_tokens": total_draft_tokens,
            "elapsed_sec": elapsed_offset + (time.time() - t0),
            "last_lr": float(last_lr),
            "prev_total_steps": int(args.steps),
            "extend_from_step": int(lr_kw.get("extend_from_step", 0)),
            "extend_from_lr": float(lr_kw.get("extend_from_lr", 0.0)),
        }

    def _write_resume_meta(step_val: int) -> None:
        meta_file = ckpt_dir / "resume_state.meta.json"
        tmp_meta = ckpt_dir / "resume_state.meta.json.tmp"
        tmp_meta.write_text(
            json.dumps(
                {
                    "step": int(step_val),
                    "target_steps": int(args.steps),
                    "last_lr": float(last_lr),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        os.replace(tmp_meta, meta_file)

    pre_decay_step = (
        _wsd_pre_decay_step(
            int(args.steps),
            int(args.warmup_steps),
            int(getattr(args, "lr_decay_steps", 0)),
            extend_from_step=int(lr_kw.get("extend_from_step", 0)),
            extend_warmup_steps=int(lr_kw.get("extend_warmup_steps", 50)),
        )
        if str(getattr(args, "lr_schedule", "cosine")) == "wsd"
        else 0
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    try:
        need_wakeup = bool(start_step == 0 and args.init_weights is not None and args.wakeup_dead_gates)
        # Step 0 baseline validation (record untouched warm-start before wakeup when enabled)
        if start_step == 0 and args.eval_every > 0:
            if need_wakeup:
                run_validation(0, best_so_far=None, eval_tag="pre_wakeup")
                woken = raw_drafter.wakeup_dead_gates(
                    inj_gate_init=(args.inj_gate_init if args.inj_gate_init != 0.0 else 0.25),
                    block_gate_bias_init=(args.block_gate_bias_init if args.block_gate_bias_init != 0.0 else 0.25),
                )
                if hasattr(opt, "sync_from_model"):
                    opt.sync_from_model()
                print(f"[online-v2] Wakeup dead gates applied (step 0): {woken}", flush=True)
                v0, dom_v0, _ = run_validation(0, best_so_far=None, eval_tag="post_wakeup")
            else:
                v0, dom_v0, _ = run_validation(0, best_so_far=None)
            best_path = save_weights(raw_drafter.state_dict(), best_path, metadata=ckpt_meta)
            best_tau = v0
            best_step = 0
            write_manifest(
                out_dir,
                cfg,
                {
                    "run_id": run_id,
                    "completed_step": completed_step,
                    "successful_steps": successful_steps,
                    "skipped_steps": skipped_steps,
                    "last_step": completed_step,
                    "best_step": best_step,
                    "last_loss": _finite_or_none(last_loss),
                    "best_tau": best_tau,
                    "domain_val_tau": dom_v0,
                    "total_teacher_tokens": total_teacher_tokens,
                    "total_draft_tokens": total_draft_tokens,
                },
                None,
            )
            print(f"[ckpt] saved step 0 baseline best.safetensors (best_tau={best_tau:.4f})", flush=True)
            if gdrive_uploader is not None:
                gdrive_uploader.submit(
                    [(best_path, "best.safetensors"), (out_dir / "manifest.json", "manifest.json")],
                    best_step_tag=0,
                )
        elif need_wakeup:
            woken = raw_drafter.wakeup_dead_gates(
                inj_gate_init=(args.inj_gate_init if args.inj_gate_init != 0.0 else 0.25),
                block_gate_bias_init=(args.block_gate_bias_init if args.block_gate_bias_init != 0.0 else 0.25),
            )
            if hasattr(opt, "sync_from_model"):
                opt.sync_from_model()
            print(f"[online-v2] Wakeup dead gates applied (step 0): {woken}", flush=True)

        for step in range(start_step + 1, args.steps + 1):
            if stop_flag.exists():
                stopped_by_flag = True
                print(f"[STOP] Graceful stop requested before step {step}.", flush=True)
                break
            if args.max_wall_min > 0.0 and (time.time() - t0) >= args.max_wall_min * 60.0:
                stopped_by_flag = True
                print(f"[STOP] Reached --max-wall-min={args.max_wall_min:.1f}m budget before step {step}.", flush=True)
                break
            st = time.time()

            cur_lr = compute_step_lr(float(args.lr), step, int(args.warmup_steps), int(args.steps), **lr_kw)
            last_lr = float(cur_lr)
            if hasattr(opt, "set_lr"):
                opt.set_lr(cur_lr)
            else:
                for pg in opt.param_groups:
                    pg["lr"] = cur_lr * float(pg.get("lr_scale", 1.0))

            drafter.train()
            opt.zero_grad(set_to_none=True)
            accum_loss_t = torch.zeros((), device=device, dtype=torch.float32)
            step_loss_terms = {"lk_tv": 0.0, "argmax_ce": 0.0, "e2e_tv": 0.0, "conf_bce": 0.0}
            step_teacher_toks = 0
            t_teacher_sum = 0.0
            t_draft_sum = 0.0
            is_tau_step = (step == 1 or step % 5 == 0 or step == args.steps)
            step_dom_taus: dict[str, float] = {}
            step_slots_list: list[list[float]] = []

            tb = max(1, min(len(DOMAINS), args.teacher_batch))
            t_ev_pairs: list[tuple] = []
            d_ev_pairs: list[tuple] = []
            # Fetch the step's rows first so the loss normaliser (number of micro-chunks) is known up front.
            rows_step = {d: stream.next_seq(d) for d in DOMAINS}
            if v2:
                anchors_step = {
                    d: data_v2.sample_anchors(
                        data_v2.anchor_pool_v2(rows_step[d][1], rows_step[d][2], cfg.gamma),
                        args.anchors_per_seq,
                        args.anchor_batch,
                        early_boost=args.early_anchor_boost,
                        early_window=args.early_anchor_window,
                    )
                    for d in DOMAINS
                }
                chunks_step = {d: int(anchors_step[d].numel()) // args.anchor_batch for d in DOMAINS}
            else:
                chunks_step = {d: n_chunks_per_seq for d in DOMAINS}
            total_micro_step = sum(chunks_step.values())
            if total_micro_step == 0:
                skipped_steps += 1
                print(f"[step {step:05d}] no valid anchors in this step's rows; skipped", flush=True)
                continue
            ar_active_domains = sum(1 for nc in chunks_step.values() if nc > 0)
            step_domains = sort_domains_by_length(rows_step)
            for gi in range(0, len(step_domains), tb):
                dom_grp = step_domains[gi : gi + tb]
                pairs_grp = [rows_step[d] for d in dom_grp]
                seqs_grp = [p[0] for p in pairs_grp]
                msks_grp = [p[1] for p in pairs_grp]
                docs_grp = [p[2] for p in pairs_grp]
                for dc in docs_grp:
                    step_teacher_toks += int((dc >= 0).sum())  # real tokens only (v2 rows are padded)

                if device.type == "cuda":
                    ev_t0 = torch.cuda.Event(enable_timing=True)
                    ev_t1 = torch.cuda.Event(enable_timing=True)
                    ev_t0.record()
                else:
                    _tt0 = time.time()
                samples_grp = run_teacher_batch_on_gpu(seqs_grp)
                if device.type == "cuda":
                    ev_t1.record()
                    t_ev_pairs.append((ev_t0, ev_t1))
                else:
                    t_teacher_sum += time.time() - _tt0

                if device.type == "cuda":
                    ev_d0 = torch.cuda.Event(enable_timing=True)
                    ev_d1 = torch.cuda.Event(enable_timing=True)
                    ev_d0.record()
                else:
                    _td0 = time.time()
                for dom, sample_gpu, msk_cpu, doc_cpu in zip(dom_grp, samples_grp, msks_grp, docs_grp):
                    seq_len = int(sample_gpu["input_ids"].shape[0])
                    lo = min(64, max(8, seq_len // 8))
                    hi = seq_len - cfg.gamma - 2
                    valid_asst = valid_any = None
                    if not v2:
                        v_asst_cpu, v_any_cpu = build_anchor_pools(msk_cpu, doc_cpu, lo, hi, cfg.gamma)
                        valid_asst = v_asst_cpu.to(device, non_blocking=True) if v_asst_cpu.numel() >= 32 else None
                        valid_any = v_any_cpu.to(device, non_blocking=True) if v_any_cpu.numel() >= 32 else None
                    dom_dh, dom_th = None, None
                    n_chunks_dom = chunks_step[dom]
                    loss_denom = domain_chunk_divisor(chunks_step, dom, args.domain_loss_balance)
                    ar_dom_chunks = n_chunks_dom if ar_conf_max == 0 else min(ar_conf_max, n_chunks_dom)
                    ar_denom = (
                        float(loss_denom)
                        if ar_conf_max == 0
                        else float(max(1, ar_active_domains * max(1, ar_dom_chunks)))
                    )
                    anchors_dom = anchors_step[dom].to(device, non_blocking=True) if v2 else None
                    for c_idx in range(n_chunks_dom):
                        if v2:
                            anchors = anchors_dom[c_idx * args.anchor_batch : (c_idx + 1) * args.anchor_batch]
                        elif valid_asst is not None and valid_any is not None:
                            n_asst = int(args.anchor_batch * 0.85)
                            n_unif = args.anchor_batch - n_asst
                            a_idx = torch.randint(0, valid_asst.numel(), (n_asst,), device=device)
                            u_idx = torch.randint(0, valid_any.numel(), (n_unif,), device=device)
                            anchors = torch.cat((valid_asst[a_idx], valid_any[u_idx]), dim=0)
                        elif valid_any is not None:
                            u_idx = torch.randint(0, valid_any.numel(), (args.anchor_batch,), device=device)
                            anchors = valid_any[u_idx]
                        else:
                            anchors = torch.randint(lo, hi, (args.anchor_batch,), device=device)
                        anchor_emb, h_prev, ctx_ks, ctx_vs, ctx_masks, cos_blk, sin_blk, prev_pos = build_anchor_inputs(
                            sample_gpu, anchors, is_eval=False
                        )
                        prev_embs = F.embedding(sample_gpu["input_ids"][prev_pos], emb_w)
                        draft_h = drafter(anchor_emb, h_prev, ctx_ks, ctx_vs, cos_blk, sin_blk, ctx_masks, prev_embs)
                        teacher_h = sample_gpu["last_hidden"][prev_pos]
                        target_ids = sample_gpu["input_ids"][prev_pos + 1]

                        conf_logits = None
                        ar_conf_loss = None
                        if cfg.enable_confidence_head and args.confidence_head_weight > 0.0:
                            if args.ar_conf_rollout:
                                run_ar_here = (ar_conf_max == 0) or (((c_idx - step) % n_chunks_dom) < ar_conf_max)
                                if run_ar_here:
                                    dh_ar, pred_ar, _ = raw_drafter.rollout_autoregressive(
                                        anchor_emb, h_prev, ctx_ks, ctx_vs, cos_blk, sin_blk,
                                        emb_w, head_w, target_norm=target_norm,
                                        ctx_valid_masks=ctx_masks, draft_vocab_mask=draft_vocab_mask,
                                    )
                                    ar_conf_loss = compute_ar_confidence_loss(
                                        raw_drafter, dh_ar, pred_ar, teacher_h, head_w,
                                        target_norm, args.confidence_head_weight,
                                        data_ids=target_ids,
                                        confidence_semantics=cfg.confidence_semantics,
                                    )
                            else:
                                conf_logits = raw_drafter.predict_confidence(draft_h)

                        chunk_terms: dict[str, float] = {}
                        loss = fast_chunked_lk_dpace_loss(
                            draft_h,
                            teacher_h,
                            head_w,
                            target_norm=target_norm,
                            target_ids=target_ids,
                            chunk_blocks=args.chunk_blocks,
                            dpace_alpha=0.5,
                            loss_mode=args.loss_mode,
                            topk=args.topk,
                            dpace_target=args.dpace_target,
                            argmax_ce_weight=args.argmax_ce_weight,
                            teacher_temp=args.teacher_temp,
                            teacher_top_k=args.teacher_top_k,
                            teacher_top_p=args.teacher_top_p,
                            e2e_tv_weight=args.e2e_tv_weight,
                            confidence_logits=conf_logits,
                            confidence_head_weight=(0.0 if args.ar_conf_rollout else args.confidence_head_weight),
                            confidence_target=args.confidence_target,
                            loss_stats=chunk_terms,
                        )
                        loss = loss / loss_denom
                        step_loss_terms["lk_tv"] += chunk_terms.get("lk_tv", 0.0) / loss_denom
                        step_loss_terms["argmax_ce"] += chunk_terms.get("argmax_ce", 0.0) / loss_denom
                        step_loss_terms["e2e_tv"] += chunk_terms.get("e2e_tv", 0.0) / loss_denom
                        step_loss_terms["conf_bce"] += chunk_terms.get("conf_bce", 0.0) / loss_denom
                        if ar_conf_loss is not None:
                            ar_term = ar_conf_loss / ar_denom
                            loss = loss + ar_term
                            step_loss_terms["conf_bce"] += float(ar_term.detach().item())
                        loss.backward()
                        accum_loss_t += loss.detach()
                        if is_tau_step and c_idx == n_chunks_dom - 1:
                            dom_dh, dom_th = draft_h.detach(), teacher_h
                    if is_tau_step and dom_dh is not None:
                        dtau, dslots = compute_slot_acceptance_metrics(dom_dh[:32], dom_th[:32], head_w, target_norm)
                        step_dom_taus[dom] = round(dtau, 4)
                        step_slots_list.append(dslots)
                if device.type == "cuda":
                    ev_d1.record()
                    d_ev_pairs.append((ev_d0, ev_d1))
                else:
                    t_draft_sum += time.time() - _td0
                sample_gpu = None
                del samples_grp

            grad_norm, stepped = clip_and_step_optimizer(opt, raw_drafter, accum_loss_t, max_norm=1.0)
            conf_grad_norm = getattr(opt, "last_conf_grad_norm", None)
            if not stepped:
                nonfinite_streak += 1
                skipped_steps += 1
                print(
                    f"[warn] step {step}: non-finite loss={accum_loss_t.item()} grad_norm={grad_norm}; "
                    f"skipping optimizer step (streak={nonfinite_streak}/5)",
                    flush=True,
                )
                if nonfinite_streak >= 5:
                    raise RuntimeError("Aborting after 5 consecutive non-finite gradient steps")
            else:
                nonfinite_streak = 0
                successful_steps += 1
            completed_step = step
            if device.type == "cuda":
                torch.cuda.synchronize()
                t_teacher_sum = sum(e0.elapsed_time(e1) for e0, e1 in t_ev_pairs) / 1000.0
                t_draft_sum = sum(e0.elapsed_time(e1) for e0, e1 in d_ev_pairs) / 1000.0

            total_teacher_tokens += step_teacher_toks
            step_draft_toks = total_micro_step * args.anchor_batch * cfg.gamma
            total_draft_tokens += step_draft_toks
            last_loss = float(accum_loss_t.item())

            if is_tau_step and step_dom_taus:
                last_dom_train_tau = step_dom_taus
                last_tau = sum(step_dom_taus.values()) / len(step_dom_taus)
                last_slots = [round(sum(s[i] for s in step_slots_list) / len(step_slots_list), 4) for i in range(cfg.gamma)]

            dt = max(time.time() - st, 1e-6)
            vram_gb = torch.cuda.memory_allocated() / (1024**3) if device.type == "cuda" else 0.0
            peak_vram_gb = torch.cuda.max_memory_allocated() / (1024**3) if device.type == "cuda" else 0.0
            reserved_vram_gb = torch.cuda.max_memory_reserved() / (1024**3) if device.type == "cuda" else 0.0

            rec = {
                "phase": "train",
                "run_id": run_id,
                "step": step,
                "total_steps": args.steps,
                "loss": round(last_loss, 5) if math.isfinite(last_loss) else None,
                "loss_lk_tv": round(step_loss_terms["lk_tv"], 5) if math.isfinite(step_loss_terms["lk_tv"]) else None,
                "loss_argmax_ce": round(step_loss_terms["argmax_ce"], 5) if math.isfinite(step_loss_terms["argmax_ce"]) else None,
                "loss_e2e_tv": round(step_loss_terms["e2e_tv"], 5) if math.isfinite(step_loss_terms["e2e_tv"]) else None,
                "loss_conf_bce": round(step_loss_terms["conf_bce"], 5) if math.isfinite(step_loss_terms["conf_bce"]) else None,
                "grad_norm": round(grad_norm, 4) if math.isfinite(grad_norm) else None,
                "conf_grad_norm": round(conf_grad_norm, 4) if (conf_grad_norm is not None and math.isfinite(conf_grad_norm)) else None,
                "skipped_step": (not stepped),
                "mean_tau": round(last_tau, 4),
                "domain_tau": last_dom_train_tau,
                "slot_acc": last_slots,
                "lr": round(cur_lr, 7),
                "tok_per_sec": round(step_draft_toks / dt, 1),
                "teacher_tok_per_sec": round(step_teacher_toks / dt, 1),
                "total_teacher_m_tok": round(total_teacher_tokens / 1e6, 3),
                "vram_gb": round(vram_gb, 2),
                "peak_vram_gb": round(peak_vram_gb, 2),
                "reserved_vram_gb": round(reserved_vram_gb, 2),
                "elapsed_sec": round(elapsed_offset + (time.time() - t0), 2),
            }
            append_metric(metrics_path, rec, None)
            dstr = " ".join(f"{k}={v:.2f}" for k, v in last_dom_train_tau.items())
            loss_str = f"{rec['loss']:.4f}" if rec["loss"] is not None else "nan"
            gn_str = f"{grad_norm:.2f}" if math.isfinite(grad_norm) else "nan"
            conf_gn_str = (
                f" conf_gn={conf_grad_norm:.2f}"
                if (conf_grad_norm is not None and math.isfinite(conf_grad_norm))
                else (" conf_gn=nan" if conf_grad_norm is not None else "")
            )
            skip_tag = " SKIPPED" if not stepped else ""
            print(
                f"[step {step:05d}/{args.steps}] loss={loss_str} lr={cur_lr:.2e} gnorm={gn_str}{conf_gn_str} tau={rec['mean_tau']:.3f} ({dstr}) "
                f"draft_tok/s={rec['tok_per_sec']:.0f} (t_T={t_teacher_sum:.1f}s t_D={t_draft_sum:.1f}s) "
                f"seen={rec['total_teacher_m_tok']:.2f}M vram={vram_gb:.1f}/{peak_vram_gb:.1f}GB{skip_tag}",
                flush=True,
            )

            if args.eval_every > 0 and (step % args.eval_every == 0 or step == args.steps):
                val_tau, dom_val_tau, _ = run_validation(step, best_so_far=best_tau)
                if val_tau > best_tau:
                    best_path = save_weights(raw_drafter.state_dict(), out_dir / "best.safetensors", metadata=ckpt_meta)
                    best_tau = val_tau
                    best_step = step
                    write_manifest(
                        out_dir,
                        cfg,
                        {
                            "run_id": run_id,
                            "completed_step": completed_step,
                            "successful_steps": successful_steps,
                            "skipped_steps": skipped_steps,
                            "last_step": completed_step,
                            "best_step": best_step,
                            "last_loss": _finite_or_none(last_loss),
                            "best_tau": best_tau,
                            "domain_val_tau": dom_val_tau,
                            "total_teacher_tokens": total_teacher_tokens,
                            "total_draft_tokens": total_draft_tokens,
                        },
                        None,
                    )
                    print(f"[ckpt] saved step {step} best.safetensors (best_tau={best_tau:.4f})", flush=True)
                    mirror_file(best_path, None)
                    if gdrive_uploader is not None:
                        gdrive_uploader.submit(
                            [(best_path, "best.safetensors"), (out_dir / "manifest.json", "manifest.json")],
                            best_step_tag=best_step,
                        )

            if pre_decay_step > 0 and step == pre_decay_step:
                _atomic_torch_save(_build_ckpt_payload(step), ckpt_dir / "resume_state_pre_decay.pt")
                print(f"[ckpt] saved step {step} resume_state_pre_decay.pt", flush=True)

            if (args.save_every > 0 and step % args.save_every == 0) or step == args.steps:
                _atomic_torch_save(_build_ckpt_payload(step), ckpt_dir / "resume_state.pt")
                _write_resume_meta(step)
                print(f"[ckpt] saved step {step} resume_state.pt", flush=True)
    except BaseException:
        failed = True
        raise
    finally:
        stream.close()
        if not failed:
            save_weights(raw_drafter.state_dict(), out_dir / "final.safetensors", metadata=ckpt_meta)
        if stopped_by_flag and not failed and completed_step > start_step:
            _atomic_torch_save(_build_ckpt_payload(completed_step), ckpt_dir / "resume_state.pt")
            _write_resume_meta(completed_step)
            print(f"[ckpt] saved step {completed_step} resume_state.pt", flush=True)
        # Ensure best.safetensors exists only if no baseline/eval best was saved yet
        best_path = out_dir / "best.safetensors"
        if not failed and not stopped_by_flag and completed_step >= args.steps and not best_path.exists():
            best_path = save_weights(raw_drafter.state_dict(), best_path, metadata=ckpt_meta)

        if failed:
            final_phase = "failed"
        elif stopped_by_flag or completed_step < args.steps:
            final_phase = "stopped"
        else:
            final_phase = "done"

        if gdrive_uploader is not None:
            gdrive_uploader.wait_idle()

        gdrive_status = "skipped"
        write_manifest(
            out_dir,
            cfg,
            {
                "run_id": run_id,
                "status": final_phase,
                "completed_step": completed_step,
                "successful_steps": successful_steps,
                "skipped_steps": skipped_steps,
                "last_step": completed_step,
                "best_step": best_step,
                "last_loss": _finite_or_none(last_loss),
                "best_tau": best_tau,
                "total_teacher_tokens": total_teacher_tokens,
                "total_draft_tokens": total_draft_tokens,
            },
            None,
        )
        if args.gdrive_dest and final_phase in ("done", "stopped"):
            already_up = (
                gdrive_uploader is not None
                and gdrive_uploader.last_uploaded_best_step == best_step
            )
            ok_b = True if already_up else rclone_upload_file(best_path, args.gdrive_dest)
            if already_up:
                print(
                    f"[gdrive] best.safetensors (step {best_step}) already uploaded; uploading final manifest.json only",
                    flush=True,
                )
            ok_m = rclone_upload_file(out_dir / "manifest.json", args.gdrive_dest, timeout_sec=120.0) if ok_b else False
            if ok_b and ok_m:
                gdrive_status = "ok"
            else:
                gdrive_status = "upload_failed"
                print("[online-v2] WARNING: final Google Drive upload failed (local/Volume checkpoints remain intact)", flush=True)
                write_manifest(
                    out_dir,
                    cfg,
                    {
                        "run_id": run_id,
                        "status": final_phase,
                        "gdrive_status": gdrive_status,
                        "completed_step": completed_step,
                        "successful_steps": successful_steps,
                        "skipped_steps": skipped_steps,
                        "last_step": completed_step,
                        "best_step": best_step,
                        "last_loss": _finite_or_none(last_loss),
                        "best_tau": best_tau,
                        "total_teacher_tokens": total_teacher_tokens,
                        "total_draft_tokens": total_draft_tokens,
                    },
                    None,
                )

        append_metric(
            metrics_path,
            {
                "phase": final_phase,
                "gdrive_status": gdrive_status,
                "run_id": run_id,
                "step": completed_step,
                "successful_steps": successful_steps,
                "skipped_steps": skipped_steps,
                "total_steps": args.steps,
                "best_tau": round(best_tau, 4),
                "best_step": best_step,
                "elapsed_sec": round(elapsed_offset + (time.time() - t0), 2),
            },
            None,
        )
        print(
            f"[online-v2] {final_phase.upper()} at step {completed_step}/{args.steps} "
            f"(run_id={run_id}, ok_steps={successful_steps}, skipped={skipped_steps}, best_tau={best_tau:.4f} @ step {best_step}, "
            f"seen={total_teacher_tokens/1e6:.2f}M tok, gdrive={gdrive_status})",
            flush=True,
        )


def main() -> None:
    p = argparse.ArgumentParser(description="Phase 3 v2 Stratified Online Distillation Trainer")
    p.add_argument("--model-id", type=str, default="higa2515/Qwen3.8-27B-QSA-BF16")
    p.add_argument("--out-dir", type=Path, default=Path("runs/dfly2-p4"))
    p.add_argument("--run-id", type=str, default="", help="Unique run execution ID for manifest & watcher verification")
    p.add_argument("--init-weights", type=Path, default=None)
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument("--allow-fresh-optimizer-on-resume", action="store_true",
                   help="Explicitly allow continuing with fresh optimizer state if resume optimizer state is incompatible")
    p.add_argument("--allow-legacy-resume", action="store_true",
                   help="Explicitly allow resuming an old checkpoint missing config_fingerprint")
    p.add_argument("--allow-non-ar-confidence-head", action="store_true",
                   help="Explicitly allow training confidence_head without --ar-conf-rollout")
    p.add_argument("--allow-step-extension", action="store_true",
                   help="Allow resuming past saved --steps (mutable: steps, lr_schedule, lr_decay_steps, lr_min_ratio, lr)")
    p.add_argument("--verify-resume-parity", type=Path, default=None,
                   help="Fresh-process CPU verification: load resume_state.pt strictly and verify one next optimizer step")
    p.add_argument("--start-step", type=int, default=0, help="Resume step counter seamlessly when warm-resuming from weights")
    p.add_argument("--hf-repo", type=str, default=None)
    p.add_argument("--hf-prefix", type=str, default="")
    p.add_argument("--gdrive-dest", type=str, default="", help="Optional rclone Google Drive destination (e.g. gdrive:qsa-dfly2-archive/dfly2-p3)")
    p.add_argument("--seq-len", type=int, default=8192)
    p.add_argument("--top-k-blocks", type=int, default=512)
    p.add_argument("--max-pos-offset", type=int, default=0)
    p.add_argument("--steps", type=int, default=650)
    p.add_argument("--anchors-per-seq", type=int, default=512)
    p.add_argument("--anchor-batch", type=int, default=128)
    p.add_argument("--teacher-batch", type=int, default=2, help="Teacher batch size per forward (2 halves 27B weight HBM reads)")
    p.add_argument("--chunk-blocks", type=int, default=64)
    p.add_argument("--loss-mode", choices=["exact", "topk"], default="topk")
    p.add_argument("--topk", type=int, default=128)
    p.add_argument("--lr", type=float, default=1.2e-4)
    p.add_argument("--lr-schedule", choices=["cosine", "wsd", "constant"], default="cosine")
    p.add_argument("--lr-min-ratio", type=float, default=0.1)
    p.add_argument("--lr-decay-steps", type=int, default=0)
    p.add_argument("--extend-lr-scale", type=float, default=0.5)
    p.add_argument("--extend-warmup-steps", type=int, default=50)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-steps", type=int, default=50)
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--save-every", type=int, default=150)
    p.add_argument("--val-samples", type=int, default=12)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--data-mix", choices=["v2", "onpolicy", "offpolicy"], default="v2",
                   help="v2 = Phase 5 doc-aligned pipeline (src/qsa_dfly2/data_v2.py); onpolicy = Phase 4 packed mix (kept for reproduction)")
    p.add_argument("--ja-nothink-weight", type=float, default=0.0,
                   help="share of takenoko NoThink rows inside JA domain (0.0 = 100%% Thinking-ON)")
    p.add_argument("--ja-think-hf-id", type=str, default=data_v2.DEFAULT_JA_THINK_HF_ID,
                   help="v2: HF dataset ID for Thinking-ON JA corpus (e.g. higa2515/ja-think-qwen38-27b-t10)")
    p.add_argument("--ja-think-revision", type=str, default="",
                   help="v2: optional HF git revision/SHA to pin the Thinking-ON JA corpus")
    p.add_argument("--optimizer-precision", choices=["fp32_master", "bf16"], default="fp32_master",
                   help="fp32_master keeps FP32 master copies for BF16 weights to prevent small-LR underflow")
    p.add_argument("--seq-buckets", type=str, default="1024,2048,4096,8192,16384",
                   help="v2: row length buckets (each row = one document, right-padded to the smallest bucket that fits, capped at --seq-len)")
    p.add_argument("--val-pct", type=float, default=1.0, help="v2: percent of documents held out for validation (stable hash)")
    p.add_argument("--data-local-dir", type=str, default=None,
                   help="v2: read sources from local files (layout of scripts/build_draft_vocab.py) instead of the HF Hub")
    p.add_argument("--dpace-target", choices=["overlap", "teacher_argmax", "data"], default="overlap",
                   help="D-PACE survival prob: overlap = sum(min(p, q)) for sampling deploy; teacher_argmax for greedy; data for Phase 4")
    p.add_argument("--argmax-ce-weight", type=float, default=0.0, help="optional aux CE on the teacher argmax (greedy deploy); try 0.1-0.3")
    p.add_argument("--teacher-temp", type=float, default=1.0, help="optional teacher logit temperature (<1 sharpens top-1 for greedy deploy)")
    p.add_argument("--teacher-top-k", type=int, default=0,
                   help="optional top-k truncation on teacher distribution in loss (0=off; e.g. 20 for sampling-nucleus distillation)")
    p.add_argument("--teacher-top-p", type=float, default=1.0,
                   help="optional top-p truncation on teacher distribution in loss (1.0=off; e.g. 0.95)")
    p.add_argument("--domain-loss-balance", choices=["equal", "chunk"], default="equal",
                   help="equal = each active domain gets equal gradient weight per step regardless of chunk count; chunk = proportional to chunks")
    p.add_argument("--eval-draft-vocab", type=Path, default=None, help="restrict the drafter in eval to this shortlist (engine --draft-vocab-file)")
    p.add_argument("--eval-temperature", type=float, default=1.0, help="temperature for sampling_tau evaluation")
    p.add_argument("--eval-top-k", type=int, default=20, help="top-k for sampling_tau evaluation")
    p.add_argument("--eval-top-p", type=float, default=0.95, help="top-p for sampling_tau evaluation")
    p.add_argument("--select-metric", choices=["sampling_tau", "greedy_tau", "ar_greedy_tau", "val_tau"], default="sampling_tau",
                   help="best.safetensors selection: sampling_tau, greedy_tau, ar_greedy_tau, or Phase 4 raw val_tau")
    p.add_argument("--paired-layers", type=str, default="51,55,59",
                   help="Comma-separated paired QSA layer indices in target model (e.g. 51,55,59 or 47,51,55,59,63)")
    p.add_argument("--gamma", type=int, default=5, help="Number of speculative draft slots per block")
    p.add_argument("--mtp-fusion-mode", choices=["slot0", "slot1", "broadcast"], default="slot0",
                   help="How last_hidden MTP fusion enters the block input")
    p.add_argument("--causal-attn", action="store_true", help="Use block-causal intra-block mask in backbone attention")
    p.add_argument("--enable-confidence-head", action="store_true", help="Attach AngelSpec AcceptRatePredictor head")
    p.add_argument("--no-confidence-detach", action="store_true", help="Allow confidence BCE gradients into draft_h")
    p.add_argument("--confidence-semantics", choices=["conditional", "cumulative"], default="conditional",
                   help="AcceptRatePredictor semantics shared between AR rollout BCE and evaluation")
    p.add_argument("--inj-gate-init", type=float, default=0.0, help="Initial constant value for inj_gate (0.0=legacy)")
    p.add_argument("--block-gate-bias-init", type=float, default=0.0, help="Initial constant value for block_gate_bias")
    p.add_argument("--wakeup-dead-gates", action="store_true",
                   help="After loading --init-weights, wake up zero-collapsed inj_gate/block_gate_bias")
    p.add_argument("--optimizer", choices=["adamw", "muon"], default="adamw",
                   help="adamw = FP32 master AdamW; muon = AngelSpec FP32 master Muon+AdamW")
    p.add_argument("--muon-weight-decay", type=float, default=0.1, help="Weight decay on Muon matrices")
    p.add_argument("--muon-momentum", type=float, default=0.95, help="SGD/Nesterov momentum for Muon")
    p.add_argument("--muon-ns-steps", type=int, default=5, help="Newton-Schulz orthogonalization steps for Muon")
    p.add_argument("--adam-beta2", type=float, default=0.999, help="AdamW beta2 (legacy default 0.999; Phase 6 uses 0.95)")
    p.add_argument("--new-module-lr-scale", type=float, default=1.0,
                   help="LR multiplier for inj_*/mask_emb/correction.*/confidence_head.* vs backbone layers")
    p.add_argument("--e2e-tv-weight", type=float, default=0.0,
                   help="Weight of AngelSpec E2E multi-step expected acceptance TV loss")
    p.add_argument("--confidence-head-weight", type=float, default=0.0,
                   help="Weight of AcceptRatePredictor BCE loss when --enable-confidence-head is set")
    p.add_argument("--confidence-target", choices=["overlap", "greedy"], default="overlap",
                   help="Supervision target for confidence head (when --ar-conf-rollout is off)")
    p.add_argument("--ar-conf-rollout", action="store_true",
                   help="Supervise confidence head from detached autoregressive rollout prefix survival labels")
    p.add_argument("--ar-conf-max-chunks", type=int, default=1,
                   help="Max anchor chunks per active domain per step for --ar-conf-rollout (0=all chunks)")
    p.add_argument("--early-anchor-boost", type=float, default=0.0,
                   help="v2: fraction of anchors drawn from first early-anchor-window response tokens (0=uniform)")
    p.add_argument("--early-anchor-window", type=int, default=256,
                   help="v2: token offset window from first valid anchor treated as early-response")
    p.add_argument("--en-think-hf-id", type=str, default="", help="v2: optional self-generated EN corpus HF ID")
    p.add_argument("--en-own-weight", type=float, default=0.0, help="v2: blend weight for --en-think-hf-id")
    p.add_argument("--en-think-revision", type=str, default="", help="v2: optional HF revision/SHA for --en-think-hf-id")
    p.add_argument("--code-think-hf-id", type=str, default="", help="v2: optional self-generated CODE corpus HF ID")
    p.add_argument("--code-own-weight", type=float, default=0.0, help="v2: blend weight for --code-think-hf-id")
    p.add_argument("--code-think-revision", type=str, default="", help="v2: optional HF revision/SHA for --code-think-hf-id")
    p.add_argument("--math-think-hf-id", type=str, default="", help="v2: optional self-generated MATH corpus HF ID")
    p.add_argument("--math-own-weight", type=float, default=0.0, help="v2: blend weight for --math-think-hf-id")
    p.add_argument("--math-think-revision", type=str, default="", help="v2: optional HF revision/SHA for --math-think-hf-id")
    p.add_argument("--fp8-teacher", action="store_true")
    p.add_argument("--fp8-teacher-granularity", choices=["per_row", "per_tensor"], default="per_row",
                   help="FP8 activation scale granularity for Teacher (per_row isolates padded buckets)")
    p.add_argument("--fp8-drafter", action="store_true")
    p.add_argument("--reinit-mtp-fusion", action="store_true",
                   help="with --init-weights, overwrite inj_* weights from Teacher mtp.* fusion weights")
    p.add_argument("--max-wall-min", type=float, default=0.0,
                   help="optional wall-clock budget in minutes; stops cleanly and saves resume_state.pt when exceeded (0=off)")
    p.add_argument("--compile", action="store_true")
    p.add_argument(
        "--allow-slow-pytorch-fallback",
        action="store_true",
        help="Allow reference PyTorch fallback when fla or causal_conv1d CUDA kernels are unavailable (default: fail fast on CUDA)",
    )
    args = p.parse_args()
    if args.verify_resume_parity is not None:
        res = verify_resume_checkpoint_parity(args.verify_resume_parity, args)
        print(f"[verify-resume-parity] {json.dumps(res)}", flush=True)
        return
    train_online(args)


if __name__ == "__main__":
    main()
