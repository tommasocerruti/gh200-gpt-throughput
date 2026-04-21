### Challenge #2: maximize throughput (tokens/sec/GPU) for a fixed model size in Megatron-LM / Megatron-Core

> **Team**: Tommaso Cerruti (doing 2/3 of the work for this proposal), Jonathan Seele (doing 1/3 of the work for this proposal), Dragos Chileban (working on another proposal for challenge #1).

#### Proposal Introduction

Our main idea is to study a small set of practical changes around **attention backends** and **kernel fusion** with the goal of computing attention more efficiently with the goal of improving end-to-end training throughput. In practice, attention backend choice changes which low-level kernels run during training, and these choices may depend on the configuration, such as sequence length, microbatch size, and tensor-parallel setting. Kernel fusion instead means combining several smaller GPU operations into a larger and more efficient one, reducing memory traffic, kernel launch overhead, and tensor-format conversions.

We focus on the **single-node Challenge #2 scenario (~32B, TP=4)**, given that it is a distributed Megatron-style setting where backend selection and attention-side overhead matter (given that we have tensor parallelism), but it avoids the additional pipeline-parallel and inter-node communication complexity of the multi-node setting. ([GitHub][1])

#### Two directions to explore

1. **Training-time attention backend selection and benchmarking.**
   We want to benchmark the actual training loop under different sequence lengths, microbatch sizes, and TP settings, and measure which backend gives the best end-to-end tokens/sec/GPU. This direction is motivated by concrete upstream signals that backend selection is not as transparent as it should be:

   * [Issue #1259](https://github.com/NVIDIA/Megatron-LM/issues/1259) shows that a user can request FlashAttention through a flag and still not get the backend they expected, so backend dispatch is not always transparent from the training script.
   * [Issue #778](https://github.com/NVIDIA/Megatron-LM/issues/778) shows that some combinations of Megatron-Core and attention-related flags were confusing enough that users could not easily tell which implementation would actually run.

   The goal is therefore to understand how backend dispatch actually behaves in the real Megatron training path, and potentially optimize it. This could improve throughput because different backends have different support for different settings, so choosing the best backend for a given regime can reduce attention step time and increase end-to-end tokens/sec/GPU.

   As a stretch goal, if this works well, it could turn into an upstream PR with a cleaner backend-selection policy, or a profiling feature that makes the backend choice more transparent. Helpful links: [attention optimizations doc](https://docs.nvidia.com/nemo/megatron-bridge/0.3.1/training/attention-optimizations.html) and [cuDNN SDPA doc](https://docs.nvidia.com/deeplearning/cudnn/frontend/latest/operations/Attention.html). ([NVIDIA Docs][2])

   As a more out-of-the-box variant within this direction, we could potentially also test whether a Hopper-aware backend policy is worthwhile on GH200 nodes. In particular, FlashAttention-3 is explicitly designed to exploit Hopper features such as Asynchrony, Tensor Memory Accelerators (TMAs), and low-precision execution (FP8 mixed prec.), and reports large gains over FlashAttention-2 on Hopper-class hardware. ([Hugging Face][3])

2. **Reducing overhead around attention: packed QKV, RoPE, and tensor format conversions.**
   A fast attention kernel does not help as much if the tensor-handling steps around it are still inefficient. In the current Megatron Core API the config already includes `fused_single_qkv_rope`, whose purpose is to avoid splitting the packed QKV tensor before applying RoPE and avoid concatenating RoPE gradients later, which suggests that this part of the attention path is already considered performance-sensitive.

    [Issue #1886](https://github.com/NVIDIA/Megatron-LM/issues/1886) shows that when selective activation recomputation is enabled for `core_attn`, the expected memory savings may not appear because the packed `mixed_qkv` tensor seems to stay alive longer than expected. In theory, recomputation is supposed to trade extra compute for lower activation memory, but in this case tensor lifetime management may be preventing that tradeoff from working as intended.

   The goal is therefore to understand how much time and memory are spent in the tensor preparation and post-processing around attention, and then simplify or fuse that path where possible. Concretely, we want to inspect whether packed QKV handling, RoPE application, tensor format conversions, and recomputation boundaries can be reordered or tightened so that tensors computations are more efficient. This could improve throughput by reducing avoidable tensor operations that are paid at every layer of the model.

   As a stretch goal, if this works well, it could turn into an upstream PR that improves the training efficiency by adjusting the tensor lifetime or recomputation behavior without changing the overall training design.

   As a more out-of-the-box variant within this direction, we could potentially try an IO-aware packed-QKV fast path inspired by recent attention-kernel research like *[FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://openreview.net/forum?id=H4DqfPSibmx)*. In our setting, that would mean keeping QKV packed for longer, applying RoPE as locally as possible around the attention call, and avoiding unnecessary layout-related tensor operations.

#### Timeline

**Week 1 (13–19 Apr) [Initial setup and code familiarization]:** Get comfortable with the Gipfelsturm repository, the official Challenge #2 workflow, and the relevant Megatron-Core / Transformer Engine attention codepaths (Tommaso and Jonathan). Run one official throughput experiment and inspect its logs to make sure the environment works end to end (Tommaso). Set up a simple experiment-tracking script so later comparisons are easy to reproduce (Jonathan). 

**Week 2 (20–26 Apr) [Baseline measurements]:** Use the existing throughput setup as the starting point (Tommaso and Jonathan). Define a small baseline matrix over sequence length, microbatch size, and backend choice for the chosen single-node TP-oriented Challenge #2 scenario (Tommaso). Run the baseline experiments and organize the measured tokens/sec/GPU and profiler outputs (Jonathan). 

**Week 3 (27 Apr–3 May) [Attention backend exploration]:** Test the main attention backend paths in the real training loop and inspect how backend selection actually behaves (Tommaso). Run the comparison matrix across sequence lengths, microbatch sizes, and TP settings (Jonathan). Summarize which backend choices look most promising for throughput and which configurations deserve follow-up (Tommaso and Jonathan).

**Week 4 (4–10 May) [Packed-QKV / RoPE / tensor-format exploration]:** Prototype small code changes around packed-QKV handling, RoPE application, and tensor-format conversions near the attention call (Tommaso). Run before/after comparisons and profile the modified versions against the baseline (Jonathan). Keep only the variants that show a throughput/memory benefit (Tommaso).

**Week 5 (11–17 May) [Best variant and bonus idea]:** Refine the strongest result from the first two directions and integrate it cleanly into the experimental setup (Tommaso). Potentially try one of the two bonus variant that still fits the project (Tommaso).

**Week 6 (18–24 May) [Final evaluation and ablations]:** Run the final ablation sweep on the strongest variants (Tommaso). Re-run the best configurations to confirm reproducibility and collect the final measurements (Jonathan). Prepare the main comparison plots, throughput tables, and profiler summaries (Jonathan). Decide which result is technically strongest and most promising as a possible upstream contribution (Tommaso).

**Week 7 (25–29 May) [Write-up and final packaging]:** Write the final report and prepare the final profiling artifacts (Tommaso and Jonathan). Clean and organize the final code changes (Tommaso). Polish the figures, tables, and appendix (Jonathan). Finalize the project narrative around the strongest result and its practical value for Challenge #2 (Tommaso).

[1]: https://github.com/swiss-ai/lsaie-ss26-gipfelsturm "GitHub - swiss-ai/lsaie-ss26-gipfelsturm: The Gipfelsturm repo for the LSAIE class of Spring 2026 · GitHub"

[1]: https://github.com/swiss-ai/lsaie-ss26-gipfelsturm "GitHub - swiss-ai/lsaie-ss26-gipfelsturm: The Gipfelsturm repo for the LSAIE class of Spring 2026 · GitHub"
[2]: https://docs.nvidia.com/nemo/megatron-bridge/0.3.1/training/attention-optimizations.html "Attention Optimizations — Megatron Bridge"
[3]: https://huggingface.co/papers/2407.08608 "Paper page - FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision"
[4]: https://www.swiss-ai.org "Home | Swiss AI"