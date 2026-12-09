# Credits & Attributions (`qsa-dfly2`)

This repository builds upon and draws technical inspiration from the following open-source projects, models, datasets, and papers.

## Base Model, Sparse Attention & Released Artifacts

- **Qwen3.8-27B ([`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B))** — `Apache-2.0` License
  - Base model weights, tokenizer, and `chat_template.jinja` by the Qwen Team.
  - Multi-Token Prediction (MTP) target head architecture follows DeepSeek-V3 ([`arXiv:2412.19437`](https://arxiv.org/abs/2412.19437)).
- **Qwen Sparse Attention (QSA / Qwen3.8-Next)**
  - Paper: *On the Design of Qwen3.8-Next Architecture: Evaluation, Efficiency, and Training Stability* ([`arXiv:2608.30320`](https://arxiv.org/abs/2608.30320))
  - Community 27B QSA Indexer distillation: [`kuraneko1/qsa-indexer-forge`](https://github.com/kuraneko1/qsa-indexer-forge) (`Apache-2.0`)
- **Released QSA & DFly2 Checkpoints / GGUFs (`Apache-2.0`)**
  - [`higa2515/Qwen3.8-27B-QSA-BF16`](https://huggingface.co/higa2515/Qwen3.8-27B-QSA-BF16) — Qwen3.8-27B with distilled QSA v2 Indexer (BF16 teacher)
  - [`higa2515/Qwen3.8-27B-QSA-GGUF`](https://huggingface.co/higa2515/Qwen3.8-27B-QSA-GGUF) — Merged Qwen3.8-27B QSA GGUF quantizations
  - [`higa2515/Qwen3.8-27B-QSA-DFly2`](https://huggingface.co/higa2515/Qwen3.8-27B-QSA-DFly2) — Phase 6c Step 3100 5-layer DFly2 BF16 checkpoint + 48,128-token shortlist
  - [`higa2515/Qwen3.8-27B-QSA-DFly2-GGUF`](https://huggingface.co/higa2515/Qwen3.8-27B-QSA-DFly2-GGUF) — Sidecar QSA Indexer (`Q8_0` / `F32`) and DFly2 (`Q4_K_M` / `Q8_0` / `BF16`) GGUFs

## Speculative Decoding, Loss Objectives & Training Frameworks

- **DFly2 ([`arXiv:2611.34776`](https://arxiv.org/abs/2611.34776))**
  - Paper: *DFly2: Turbocharging Long-Context Speculative Decoding by Sharing the Target's Sparsity* ([`arXiv:2611.34776`](https://arxiv.org/abs/2611.34776))
- **Tencent AngelSpec ([`Tencent/AngelSpec`](https://github.com/Tencent/AngelSpec))** — `Apache-2.0` License (with third-party component notices)
  - Paper: [`arXiv:2607.25852`](https://arxiv.org/abs/2607.25852) · Repository: [`Tencent/AngelSpec`](https://github.com/Tencent/AngelSpec)
  - Contributions referenced: DFly2 block-parallel drafter design (KV Share, Index Share, Gated Anchor Fusion, Intra-block Attentive/Hidden Correction), online distillation recipe, and Hy4-Flash / DeepSeek-V4.1-Flash / GLM-5.3-Flash reference configs.
- **Related Speculative Decoding & Objective Papers**
  - **DMTP** (Draft Multi-Token Prediction, MTP slot 1 + block drafter slots `2..N`): [`arXiv:2611.37561`](https://arxiv.org/abs/2611.37561)
  - **Hybrid LK Loss** (adaptive KL + Total Variation distillation weighting): [`arXiv:2602.23881`](https://arxiv.org/abs/2602.23881)
  - **D-PACE** (adaptive prefix-survival position weighting): [`arXiv:2605.18810`](https://arxiv.org/abs/2605.18810)
  - **EAGLE-3** (`d2t` draft-to-target vocabulary shortlist mapping): [`arXiv:2503.01840`](https://arxiv.org/abs/2503.01840)
  - **DFlash** (block-parallel speculative decoding driver foundation): [`arXiv:2602.06036`](https://arxiv.org/abs/2602.06036)
  - **DSpark**: [`arXiv:2607.05147`](https://arxiv.org/abs/2607.05147)
- **Tencent Hunyuan Hy4-Flash ([`Tencent-Hunyuan/Hy4-flash`](https://github.com/Tencent-Hunyuan/Hy4-flash)) & Hy4 ([`Tencent-Hunyuan/Hy4`](https://github.com/Tencent-Hunyuan/Hy4))** — Tencent Hy License, Version 1.0 (*architectural reference only; no code or weights copied*)
- **Muon Optimizer & Moonlight RMS Scaling**
  - Keller Jordan et al. Muon orthogonalized Newton-Schulz updates with **Moonlight** RMS scaling ([`arXiv:2502.16982`](https://arxiv.org/abs/2502.16982)) in `src/qsa_dfly2/optim.py`.
- **flash-linear-attention ([`fla-org/flash-linear-attention`](https://github.com/fla-org/flash-linear-attention))** — `MIT` License
- **causal-conv1d ([`Dao-AILab/causal-conv1d`](https://github.com/Dao-AILab/causal-conv1d))** — `BSD-3-Clause` License
- **torchao ([`pytorch/ao`](https://github.com/pytorch/ao))** — `BSD-3-Clause` License

## Inference Engines & Kernel References

- **llama.cpp-qsa-sidecar ([`kuraneko1/llama.cpp-qsa-sidecar`](https://github.com/kuraneko1/llama.cpp-qsa-sidecar))** — `MIT` License (Patches `0001`–`0027` for QSA v2 Indexer & DFly2 sidecar execution)
- **llama.cpp ([`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp))** — `MIT` License
- **Strata ([`Niko1221/Strata`](https://github.com/Niko1221/Strata))** — `MIT` License
- **ninfer-volta ([`drcain1/ninfer-volta`](https://github.com/drcain1/ninfer-volta))** — `Apache-2.0` License
- **Basalt ([`jesdga95/basalt`](https://github.com/jesdga95/basalt))** — `MIT` License
- **vLLM ([`vllm-project/vllm`](https://github.com/vllm-project/vllm))** — `Apache-2.0` License
- **SGLang ([`sgl-project/sglang`](https://github.com/sgl-project/sglang))** — `Apache-2.0` License

## Public Training Datasets

Verify each upstream dataset's license terms before commercial redistribution of derived weights.

### Released On-Policy Qwen3.8-27B Trace Corpora

- [`higa2515/p6-math-qwen38-27b`](https://huggingface.co/datasets/higa2515/p6-math-qwen38-27b) — `9,863` clean rows (`CC-BY-4.0`)
- [`higa2515/p6-code-qwen38-27b`](https://huggingface.co/datasets/higa2515/p6-code-qwen38-27b) — `10,349` clean rows (`CC-BY-4.0`)
- [`higa2515/p6-en-qwen38-27b`](https://huggingface.co/datasets/higa2515/p6-en-qwen38-27b) — `14,333` clean rows (composite `CC-BY-4.0` / `ODC-BY-1.0` / `Apache-2.0` / `MIT` / [Llama 3.1 Community License](https://www.llama.com/llama3_1/license/); *Built with Llama* on `2,028` `magpie-ultra-v0.1` prompts; `0` `CC-BY-NC` rows)
- [`higa2515/p6-ja-qwen38-27b`](https://huggingface.co/datasets/higa2515/p6-ja-qwen38-27b) — `21,766` clean rows (`CC-BY-SA-4.0`)
- [`higa2515/ja-think-qwen38-27b`](https://huggingface.co/datasets/higa2515/ja-think-qwen38-27b) — `5,000` Phase 5 Japanese `<think>` rows (`Apache-2.0`)

### Phase 5 / `data_v2.py` & `build_draft_vocab.py` Streaming Sources

- [`Takenoko12345678/Japanese-SFT-Qwen3.8-27B-10K`](https://huggingface.co/datasets/Takenoko12345678/Japanese-SFT-Qwen3.8-27B-10K) (`Apache-2.0`)
- [`ukisai/Qwen3.8-27B-multi-turn-agent-sft`](https://huggingface.co/datasets/ukisai/Qwen3.8-27B-multi-turn-agent-sft) (`Apache-2.0`)
- [`logic65/whittle-distill-qwen3.8-27b`](https://huggingface.co/datasets/logic65/whittle-distill-qwen3.8-27b) (composite upstream terms)
- [`DaoCloud/Qwen3.8-27B-Drafter-SFT`](https://huggingface.co/datasets/DaoCloud/Qwen3.8-27B-Drafter-SFT) (composite upstream terms)
- [`meromorphic/Qwen3.8-27B-Distillation-40K`](https://huggingface.co/datasets/meromorphic/Qwen3.8-27B-Distillation-40K) (`Apache-2.0`)
- [`JonasLoos/Qwen3.8-27B-thinking-completions`](https://huggingface.co/datasets/JonasLoos/Qwen3.8-27B-thinking-completions) (`CC-BY-SA-4.0`)

### Public Prompt-Pool & Phase 1–6 Datagen Sources (`scripts/build_p6_prompt_pools.py`, `scripts/gen_*_vllm.py`, `scripts/train_dfly2*.py`)

- **`CC-BY-4.0`**: [`nvidia/OpenCodeInstruct`](https://huggingface.co/datasets/nvidia/OpenCodeInstruct), [`nvidia/OpenMathReasoning`](https://huggingface.co/datasets/nvidia/OpenMathReasoning), [`nvidia/Nemotron-Post-Training-Dataset-v1`](https://huggingface.co/datasets/nvidia/Nemotron-Post-Training-Dataset-v1), [`open-r1/codeforces`](https://huggingface.co/datasets/open-r1/codeforces), [`llm-jp/llm-jp-instructions`](https://huggingface.co/datasets/llm-jp/llm-jp-instructions), [`SousiOmine/AceReason-Math-Japanese`](https://huggingface.co/datasets/SousiOmine/AceReason-Math-Japanese)
- **`ODC-BY`**: [`allenai/tulu-3-sft-mixture`](https://huggingface.co/datasets/allenai/tulu-3-sft-mixture), [`HuggingFaceFW/fineweb-edu`](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu), [`HuggingFaceFW/fineweb-2`](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2)
- **`CC-BY-SA-4.0` / `CC-BY-SA-3.0`**: [`p1atdev/ja-stackoverflow`](https://huggingface.co/datasets/p1atdev/ja-stackoverflow) (`CC-BY-SA-4.0`), [`wikimedia/wikipedia`](https://huggingface.co/datasets/wikimedia/wikipedia) (`CC-BY-SA-3.0`)
- **`Llama 3.1 Community License`**: [`argilla/magpie-ultra-v0.1`](https://huggingface.co/datasets/argilla/magpie-ultra-v0.1)
- **`Apache-2.0` / `MIT`**: [`open-r1/OpenR1-Math-220k`](https://huggingface.co/datasets/open-r1/OpenR1-Math-220k), [`ise-uiuc/Magicoder-Evol-Instruct-110K`](https://huggingface.co/datasets/ise-uiuc/Magicoder-Evol-Instruct-110K), [`m-a-p/CodeFeedback-Filtered-Instruction`](https://huggingface.co/datasets/m-a-p/CodeFeedback-Filtered-Instruction), [`llm-jp/magpie-sft-v1.0`](https://huggingface.co/datasets/llm-jp/magpie-sft-v1.0), [`llm-jp/wizardlm8x22b-logical-math-coding-sft-ja`](https://huggingface.co/datasets/llm-jp/wizardlm8x22b-logical-math-coding-sft-ja), [`Kendamarron/magpie-japanese-math-instruction-17k-qwen2.5-bakeneko-32b-instruct`](https://huggingface.co/datasets/Kendamarron/magpie-japanese-math-instruction-17k-qwen2.5-bakeneko-32b-instruct), [`Takenoko12345678/Japanese-Code-Review-OSS`](https://huggingface.co/datasets/Takenoko12345678/Japanese-Code-Review-OSS), [`mlabonne/open-perfectblend`](https://huggingface.co/datasets/mlabonne/open-perfectblend), [`SWE-bench/SWE-smith-trajectories`](https://huggingface.co/datasets/SWE-bench/SWE-smith-trajectories), [`openai/gsm8k`](https://huggingface.co/datasets/openai/gsm8k), [`HuggingFaceH4/ultrachat_200k`](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k), [`ronantakizawa/python-code-instructions-japanese`](https://huggingface.co/datasets/ronantakizawa/python-code-instructions-japanese), [`PrimeIntellect/verifiable-coding-problems`](https://huggingface.co/datasets/PrimeIntellect/verifiable-coding-problems)
