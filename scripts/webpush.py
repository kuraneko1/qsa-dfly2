"""Zero-extra-dependency RFC 8291 (aes128gcm) + RFC 8292 (VAPID ES256) Web Push sender.

Uses only Python stdlib + `cryptography` (preinstalled on Ubuntu) so iOS Safari PWA
push notifications (web.push.apple.com) work out of the box.

CLI usage (trigger notification from any script, e.g. when a GPU is acquired):
  python3 scripts/webpush.py --title "GPU確保完了" --body "Colab A100 80GB で学習開始" --event gpu_ready
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import struct
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

try:
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.hazmat.primitives.asymmetric.utils import decode_dss_signature
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    from cryptography.hazmat.primitives.kdf.hkdf import HKDF

    _HAS_CRYPTO = True
except ImportError:
    _HAS_CRYPTO = False

STATE_DIR = Path.home() / ".cache/qsa-dfly2-webui"
VAPID_PATH = STATE_DIR / "vapid.json"
SUBS_PATH = STATE_DIR / "subscriptions.json"
PREFS_PATH = STATE_DIR / "notify_prefs.json"

DEFAULT_PREFS = {
    "task_queued": True,
    "gpu_ready": True,
    "compile_start": True,
    "first_step": True,
    "train_done": True,
    "train_error": True,
    "checkpoint": False,
}


def b64u_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def b64u_decode(text: str) -> bytes:
    pad = "=" * ((4 - len(text) % 4) % 4)
    return base64.urlsafe_b64decode(text + pad)


def load_or_create_vapid(path: Path = VAPID_PATH) -> dict[str, str]:
    if not _HAS_CRYPTO:
        return {"private_pem": "", "public_b64u": "", "subject": ""}
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    priv = ec.generate_private_key(ec.SECP256R1())
    priv_pem = priv.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    ).decode("ascii")
    pub_raw = priv.public_key().public_bytes(
        serialization.Encoding.X962,
        serialization.PublicFormat.UncompressedPoint,
    )
    data = {
        "private_pem": priv_pem,
        "public_b64u": b64u_encode(pub_raw),
        "subject": os.environ.get("WEBPUSH_SUBJECT", "mailto:admin@example.com"),
    }
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.chmod(path, 0o600)
    return data


def load_prefs(path: Path = PREFS_PATH) -> dict[str, bool]:
    if not path.exists():
        return dict(DEFAULT_PREFS)
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
        out = dict(DEFAULT_PREFS)
        for k in out:
            if k in saved:
                out[k] = bool(saved[k])
        return out
    except Exception:
        return dict(DEFAULT_PREFS)


def save_prefs(prefs: dict[str, Any], path: Path = PREFS_PATH) -> dict[str, bool]:
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = dict(DEFAULT_PREFS)
    for k in clean:
        if k in prefs:
            clean[k] = bool(prefs[k])
    path.write_text(json.dumps(clean, indent=2), encoding="utf-8")
    return clean


def load_subscriptions(path: Path = SUBS_PATH) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return []


def save_subscription(sub: dict[str, Any], path: Path = SUBS_PATH) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    subs = load_subscriptions(path)
    ep = sub.get("endpoint")
    if not ep:
        raise ValueError("Missing subscription endpoint")
    subs = [s for s in subs if s.get("endpoint") != ep]
    sub["updated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    subs.append(sub)
    path.write_text(json.dumps(subs, indent=2), encoding="utf-8")
    os.chmod(path, 0o600)
    return len(subs)


def remove_subscription(endpoint: str, path: Path = SUBS_PATH) -> int:
    subs = [s for s in load_subscriptions(path) if s.get("endpoint") != endpoint]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(subs, indent=2), encoding="utf-8")
    return len(subs)


def clear_all_subscriptions(path: Path = SUBS_PATH) -> int:
    subs = load_subscriptions(path)
    n = len(subs)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("[]\n", encoding="utf-8")
    return n


def _build_vapid_header(endpoint: str, vapid: dict[str, str]) -> str:
    parsed = urllib.parse.urlparse(endpoint)
    aud = f"{parsed.scheme}://{parsed.netloc}"
    header = b64u_encode(json.dumps({"typ": "JWT", "alg": "ES256"}, separators=(",", ":")).encode())
    payload = b64u_encode(
        json.dumps(
            {"aud": aud, "exp": int(time.time()) + 12 * 3600, "sub": vapid["subject"]},
            separators=(",", ":"),
        ).encode()
    )
    signing_input = f"{header}.{payload}".encode("ascii")
    priv = serialization.load_pem_private_key(vapid["private_pem"].encode("ascii"), password=None)
    der_sig = priv.sign(signing_input, ec.ECDSA(hashes.SHA256()))
    r, s = decode_dss_signature(der_sig)
    raw_sig = r.to_bytes(32, "big") + s.to_bytes(32, "big")
    jwt_token = f"{header}.{payload}.{b64u_encode(raw_sig)}"
    return f"vapid t={jwt_token}, k={vapid['public_b64u']}"


def encrypt_aes128gcm(plaintext: bytes, p256dh_b64u: str, auth_b64u: str) -> bytes:
    """Encrypt push payload per RFC 8291 (aes128gcm)."""
    ua_pub_bytes = b64u_decode(p256dh_b64u)
    auth_secret = b64u_decode(auth_b64u)
    ua_pub = ec.EllipticCurvePublicKey.from_encoded_point(ec.SECP256R1(), ua_pub_bytes)

    as_priv = ec.generate_private_key(ec.SECP256R1())
    as_pub_bytes = as_priv.public_key().public_bytes(
        serialization.Encoding.X962,
        serialization.PublicFormat.UncompressedPoint,
    )
    ecdh_secret = as_priv.exchange(ec.ECDH(), ua_pub)

    # RFC 8291 Section 3.3
    key_info = b"WebPush: info\x00" + ua_pub_bytes + as_pub_bytes
    ikm = HKDF(
        algorithm=hashes.SHA256(),
        length=32,
        salt=auth_secret,
        info=key_info,
    ).derive(ecdh_secret)

    salt = os.urandom(16)
    cek = HKDF(
        algorithm=hashes.SHA256(),
        length=16,
        salt=salt,
        info=b"Content-Encoding: aes128gcm\x00",
    ).derive(ikm)
    nonce = HKDF(
        algorithm=hashes.SHA256(),
        length=12,
        salt=salt,
        info=b"Content-Encoding: nonce\x00",
    ).derive(ikm)

    ciphertext = AESGCM(cek).encrypt(nonce, plaintext + b"\x02", None)
    header = salt + struct.pack("!I", 4096) + bytes([len(as_pub_bytes)]) + as_pub_bytes
    return header + ciphertext


def send_web_push(sub: dict[str, Any], payload: dict[str, Any], vapid: dict[str, str] | None = None) -> tuple[bool, int, str]:
    if not _HAS_CRYPTO:
        return False, 0, "cryptography is not installed"
    vapid = vapid or load_or_create_vapid()
    endpoint = sub["endpoint"]
    keys = sub["keys"]
    body = encrypt_aes128gcm(
        json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        keys["p256dh"],
        keys["auth"],
    )
    req = urllib.request.Request(
        endpoint,
        data=body,
        method="POST",
        headers={
            "Authorization": _build_vapid_header(endpoint, vapid),
            "Content-Encoding": "aes128gcm",
            "Content-Type": "application/octet-stream",
            "TTL": "86400",
            "Urgency": "high",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return True, resp.status, "OK"
    except urllib.error.HTTPError as e:
        err_text = e.read().decode("utf-8", errors="ignore")[:200]
        return False, e.code, err_text
    except Exception as e:
        return False, 0, str(e)


def broadcast_push(
    title: str,
    body: str,
    event: str = "test",
    url: str = "/",
    tag: str = "qsa-dfly2",
    force: bool = False,
) -> dict[str, Any]:
    if not _HAS_CRYPTO:
        return {"sent": 0, "failed": 0, "message": "cryptography 未導入のため Push 通知は無効です"}
    prefs = load_prefs()
    if not force and event != "test" and event in prefs and not prefs[event]:
        return {"sent": 0, "failed": 0, "skipped_by_pref": True}

    subs = load_subscriptions()
    if not subs:
        return {"sent": 0, "failed": 0, "message": "購読端末がありません（設定画面から通知を有効にしてください）"}

    vapid = load_or_create_vapid()
    payload = {"title": title, "body": body, "tag": tag, "url": url, "event": event, "ts": int(time.time())}
    sent, failed = 0, 0
    errors = []
    stale = []
    for sub in subs:
        ok, code, msg = send_web_push(sub, payload, vapid)
        if ok:
            sent += 1
        else:
            failed += 1
            errors.append({"code": code, "msg": msg})
            if code in (404, 410):
                stale.append(sub["endpoint"])
    for ep in stale:
        remove_subscription(ep)
    return {"sent": sent, "failed": failed, "removed_stale": len(stale), "errors": errors}


def main() -> None:
    parser = argparse.ArgumentParser(description="Send Web Push notification to registered iOS/PWA devices")
    parser.add_argument("--title", required=True)
    parser.add_argument("--body", required=True)
    parser.add_argument(
        "--event",
        default="test",
        choices=["test", "task_queued", "gpu_ready", "compile_start", "first_step", "train_done", "train_error", "checkpoint"],
    )
    parser.add_argument("--url", default="/")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    res = broadcast_push(args.title, args.body, event=args.event, url=args.url, force=args.force)
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
