# Training Monitor WebUI

JSONL を書くだけで使える、単一ファイル構成の学習モニター WebUI です。

| Overview | Charts | Logs | Settings |
| :---: | :---: | :---: | :---: |
| ![Overview](assets/screenshot-overview.png) | ![Charts](assets/screenshot-charts.png) | ![Logs](assets/screenshot-logs.png) | ![Settings](assets/screenshot-settings.png) |

## 起動

```bash
pip install -r requirements.txt
python3 monitor_webui.py --runs-root ./runs --port 8765
```

起動時にコンソールへ出力される `LOCAL_URL`（`?token=...` 付き）をブラウザで開きます。  
トークンを固定したい場合は環境変数 `WEBUI_TOKEN` を指定します。

```bash
WEBUI_TOKEN=your-secret-token python3 monitor_webui.py --runs-root ./runs --port 8765
```

## 学習スクリプト側の実装例

`runs/<run_name>/` に `run_meta.json`・`metrics.jsonl`・`train.log` を書き出し、安全停止用の `STOP` ファイルを確認するだけです（動作する最小サンプルは [`example_trainer.py`](example_trainer.py) を参照）。

```python
import json, os, time
from pathlib import Path

run_dir = Path("runs/my-run")
run_dir.mkdir(parents=True, exist_ok=True)

# 1. メタ情報（起動時に1回）
(run_dir / "run_meta.json").write_text(json.dumps({
    "title": "My Training Run",
    "steps": 1500,
    "lr": 8e-5,
    "pid": os.getpid(),
}), encoding="utf-8")

t0 = time.time()
for step in range(1, 1501):
    # 2. WebUI の「安全に停止」ボタン検知
    if (run_dir / "STOP").exists():
        break

    # ... train step ...

    # 3. メトリクス追記（metrics.jsonl）
    rec = {
        "phase": "train",          # "train" | "eval" | "done" | "stopped"
        "step": step,
        "total_steps": 1500,
        "loss": 0.2412,
        "mean_tau": 2.654,         # 任意の主要評価指標
        "slot_acc": [0.82, 0.69, 0.56, 0.43, 0.30],  # 任意（棒グラフ）
        "domain_tau": {"math": 2.79, "code": 2.91, "en": 2.58, "ja": 2.53},  # 任意
        "lr": 8e-5,
        "tok_per_sec": 2180.0,
        "vram_gb": 61.2,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with (run_dir / "metrics.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")

    # 4. 任意: train.log にログを追記すると「ログ」タブに表示
    with (run_dir / "train.log").open("a", encoding="utf-8") as f:
        f.write(f"[step {step:05d}/1500] loss={rec['loss']:.4f}\n")
```

### 通知を送る場合（任意）

```bash
python3 webpush.py --event train_done --title "学習完了" --body "step 1500 到達"
```

## デモ実行

```bash
python3 example_trainer.py &
python3 monitor_webui.py --runs-root ./runs --port 8765
```
