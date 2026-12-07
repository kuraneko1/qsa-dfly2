# Credits & Attributions (`qsa-dfly2`)

This repository builds upon and draws technical inspiration from the following open-source projects, models, and papers.

## Base Model & Sparse Attention

- **Qwen3.8-27B (`Qwen/Qwen3.8-27B`)** — Apache-2.0 License
  - Base model weights and tokenizer/chat template by the Qwen Team ([`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B)).
- **Qwen Sparse Attention (QSA / Qwen3.8-Next)**
  - Paper: *On the Design of Qwen3.8-Next Architecture: Evaluation, Efficiency, and Training Stability* — https://arxiv.org/abs/2608.30320
  - Community 27B QSA Indexer distillation: [`kuraneko1/qsa-indexer-forge`](https://github.com/kuraneko1/qsa-indexer-forge) (Apache-2.0)

## Speculative Decoding & Training Frameworks

- **Tencent DFly2 & AngelSpec (`Tencent/AngelSpec`)** — Apache-2.0 License (with third-party component notices)
  - Paper: *DFly2: Turbocharging Long-Context Speculative Decoding by Sharing the Target's Sparsity* — https://arxiv.org/abs/2611.34776
  - Repository: https://github.com/Tencent/AngelSpec
  - Contributions referenced: DFly2 block-parallel drafter design (KV Share, Index Share, Gated Anchor Fusion, Intra-block Hidden Correction), online distillation recipe, and Hy4-Flash / DeepSeek-V4.1-Flash / GLM-5.3-Flash reference configs.
- **Tencent Hunyuan Hy4-Flash (`Tencent-Hunyuan/Hy4-flash`) & Hy4 (`Tencent-Hunyuan/Hy4`)** — Tencent Hy License, Version 1.0 (*architectural reference only; no code or weights copied*)
  - Repositories: https://github.com/Tencent-Hunyuan/Hy4-flash , https://github.com/Tencent-Hunyuan/Hy4
- **Muon Optimizer** (Keller Jordan et al. / Moonlight RMS scaling) — referenced for orthogonalized Newton-Schulz updates in `src/qsa_dfly2/optim.py`.
- **flash-linear-attention (`fla-org/flash-linear-attention`)** — MIT License
  - URL: https://github.com/fla-org/flash-linear-attention
- **torchao (`pytorch/ao`)** — BSD-3-Clause License
  - URL: https://github.com/pytorch/ao

## Inference Engines & Kernel References

- **llama.cpp (`ggml-org/llama.cpp`)** — MIT License (https://github.com/ggml-org/llama.cpp)
- **Strata (`Niko1221/Strata`)** — MIT License (https://github.com/Niko1221/Strata)
- **ninfer-volta (`drcain1/ninfer-volta`)** — Apache-2.0 License (https://github.com/drcain1/ninfer-volta)
- **Basalt (`jesdga95/basalt`)** — MIT License (https://github.com/jesdga95/basalt)
- **vLLM (`vllm-project/vllm`)** — Apache-2.0 License (https://github.com/vllm-project/vllm)
- **SGLang (`sgl-project/sglang`)** — Apache-2.0 License (https://github.com/sgl-project/sglang)

## Public Training Datasets (`src/qsa_dfly2/data_v2.py`)

When training with public Hugging Face sources, `data_v2.py` streams from the following community datasets (verify each upstream dataset's license terms before commercial redistribution of derived weights):

- `Takenoko12345678/Japanese-SFT-Qwen3.8-27B-10K`
- `Ukisai/Qwen3.8-27B-Japanese-Distill`
- `logic65/whittle-distill-qwen3.8-27b` (composite upstream prompt terms)
- `DaoCloud/Qwen3.8-27B-Drafter-SFT` (composite upstream prompt terms)
- `Mero-AI/Qwen3.8-27B-Distill-SFT`
- `JonasLoos/Qwen3.8-27B-thinking-completions` (`CC-BY-SA-4.0`)
