# Credits & Attributions (`qsa-dfly2` Training & Serving Project)

This repository and its paired native CUDA engine (`Strata-dfly2` / `strata-qsa27b`) build upon and draw technical inspiration from the following open-source projects, inference engines, and papers.

## Speculative Decoding & Training Frameworks

- **Tencent DFly2 & AngelSpec (`Tencent/AngelSpec`)** — Apache-2.0 License
  - Paper: *DFly2: Turbocharging Long-Context Speculative Decoding* — https://arxiv.org/html/2611.34776v1
  - Repository: https://github.com/Tencent/AngelSpec
  - Contributions referenced: DFly2 block-parallel drafter design (KV Share, Index Share, Gated Anchor Fusion, Intra-block Hidden Correction), online distillation recipe, and Hy4-Flash / DeepSeek-V4.1-Flash / GLM-5.3-Flash reference configs.
- **Tencent Hunyuan Hy4-Flash (`Tencent-Hunyuan/Hy4-flash`) & Hy4 (`Tencent-Hunyuan/Hy4`)**
  - Repositories: https://github.com/Tencent-Hunyuan/Hy4-flash , https://github.com/Tencent-Hunyuan/Hy4
  - Contributions referenced: Production DFly2 + sparse attention (`IndexPool` / `IndexCache`) co-design.
- **flash-linear-attention (`fla-org/flash-linear-attention`)** — MIT License
  - URL: https://github.com/fla-org/flash-linear-attention
  - Contributions referenced: Triton `chunk_gated_delta_rule` kernels for fast GDN teacher forward passes during online distillation.
- **torchao (`pytorch/ao`)** — BSD-3-Clause License
  - URL: https://github.com/pytorch/ao
  - Contributions referenced: `Float8DynamicActivationFloat8WeightConfig` (W8A8 FP8) for Blackwell (`sm_120`) teacher/drafter acceleration.

## Inference Engines & Kernel References

- **Strata (`Niko1221/Strata`)** — MIT License
  - URL: https://github.com/Niko1221/Strata
  - Contributions referenced: Base inference engine, Fork F4 Interleaved MMVQ, `gigachat4` (Phases 39–56b), `inkling2`, and native Hy4-Flash DFly2 serving (`hy4_dfly2.hip.h`, `hy4_spec.hip.h`: zero-copy target KV-slot aliasing, positional rollback, cost-model adaptive verify controller + plain-decode exponential back-off).
- **ninfer-volta (`drcain1/ninfer-volta`)**
  - URL: https://github.com/drcain1/ninfer-volta
  - Contributions referenced: Volta (`sm_70`) V100 optimization techniques for Qwen3.8-27B GDN (BF16 linear state, async side-stream GDN commit overlap, `__ldcs` streaming reads, CUDA Graph capture, `HMMA.884` chunked GDN/attention design).
- **Basalt (`jesdga95/basalt`)** — MIT License
  - URL: https://github.com/jesdga95/basalt
  - Contributions referenced: Native Hy4-Flash DFly2 kernels (`dfly.hpp`, `dfly_kernels.hpp`) and Qwen3.8-27B 16-token chunked Tensor-Core GDN prompt prefill (`gdn_prompt.hpp`, `gdn_prompt.cu`).
- **vLLM (`vllm-project/vllm`)** — Apache-2.0 License
  - URL: https://github.com/vllm-project/vllm (`vllm/vllm-openai:hy4-flash`)
  - Contributions referenced: Production `dfly` speculative decoding architecture and KV-aliasing semantics.
- **SGLang (`sgl-project/sglang`)** — Apache-2.0 License
  - URL: https://github.com/sgl-project/sglang (`lmsysorg/sglang:hy4-flash`)
  - Contributions referenced: Production `DFLY` serving and megakernel verify-shard / draft attention seams.
- **llama.cpp (`ggml-org/llama.cpp`)** — MIT License
  - URL: https://github.com/ggml-org/llama.cpp
  - Contributions referenced: GGUF quantization formats and QSA v2 parity/speed baseline.
