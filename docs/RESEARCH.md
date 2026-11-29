# Research Notes: Customizing VeRL GRPO on TorchTPU for Grammatical & Writing Alignment

> **TPU Sprint Track**: 3-1 Training, Fine-tuning & RL — Distributed training & fine-tuning with Torch  
> **Deliverables**: Sample Code (`diy-verl-grpo-torchtpu`) + Deep-Dive Blog Tutorial (English & Korean)

---

## 1. Real 2026 TorchTPU + VeRL GRPO Stack Architecture

Based on direct inspection of `verl-project/verl` (`examples/tpu/grpo`), `verl-project/verl-hardware-plugin`, `vllm-project/vllm-torchtpu`, and `google-pytorch/torchtitan`, the native PyTorch-on-TPU GRPO stack consists of five cleanly separated layers:

| Layer | Package / Repo | Role in GRPO Loop | Key Pin / Note |
|---|---|---|---|
| **Backend Runtime** | `torch-tpu==0.2.0` + `libtpu==0.0.50` + `torch==2.13.0+cpu` | Registers `torch.device("tpu")` and `tpu_dist` collective backend over PJRT | Must use CPU build of PyTorch (never CUDA) |
| **RL Orchestrator** | `verl-project/verl` + `verl-hardware-plugin` | HybridFlow PPO/GRPO loop, Ray scheduling, `PlatformTPU` abstraction | Activated via `VERL_PLATFORM=tpu` + `VERL_USE_EXTERNAL_MODULES=verl_hardware_plugin` |
| **Policy Trainer** | `google-pytorch/torchtitan` (`TorchTitanTPUEngineWithLMHead`) | SimpleFSDP / FSDP2 distributed training, Splash Attention, fused QKV, optional `TpuGraphTrainer` whole-step compilation | `actor_rollout_ref.actor.strategy=torchtitan` |
| **Rollout Sampler** | `vllm-project/vllm-torchtpu` + `vllm v0.32.0` | High-throughput text generation using `torch.compile(backend="tpu")` + Pallas Ragged Paged Attention | Out-of-tree vLLM plugin; `enable_sleep_mode=False` |
| **Weight Sync** | `tpu-sync-torch` (`tpu-sync`) or `ray-plasma-store` | Peer-to-peer resharded weight transfer from TorchTitan FSDP ranks directly to vLLM TP workers | Eliminates Ray object-store round trip; supports `verify_parity=norm\|exact` |

### Critical Architectural Constraint on Cloud TPU

Unlike NVIDIA GPUs where VeRL's `hybrid_engine=True` can colocate actor training and vLLM rollout on the same device using sleep mode + IPC, **Cloud TPU PJRT binds each chip exclusively to a single process**:

- `PlatformTPU.is_ipc_supported() == False`
- `PlatformTPU.supports_colocated_worker_groups() == False`
- Therefore, **`actor_rollout_ref.hybrid_engine=False` is mandatory**, and **Trainer and Rollout MUST run on separate TPU slices/nodes** (e.g., 1 trainer `v6e-1` + 1 rollout `v6e-1` for `Qwen3-0.6B`, or `2 × v6e-4` for `Qwen3-1.7B`/`4B`).

This makes a **2-VM TPU Flex-Start Ray cluster** (`diy-grpo-trainer` + `diy-grpo-rollout`) dramatically cheaper and simpler for a tutorial than spinning up a full GKE KubeRay cluster with an extra `n2-standard-16` head node!

---

## 2. TPU v6e Flex-Start Cost & Scaling Matrix

Flex-Start (Dynamic Workload Scheduler) bills TPU v6e (Trillium, 32 GiB HBM/chip) at **$1.35 per chip-hour** (50% off the ~$2.70 On-Demand rate), with automatic termination via `--max-run-duration` (up to `7d`).

| Preset | Model | Trainer Slice | Rollout Slice | Total Chips | Flex-Start $/hr | 24h Max Cap | KL Loss | Notes |
|---|---|---|---|---|---|---|---|---|
| **Smoke / Dev** | `Qwen3-0.6B` | `1 × v6e-1` (FSDP1) | `1 × v6e-1` (TP1) | **2** | **$2.70/hr** | **$64.80** | `True` | ~2 s/step after XLA warmup; ideal for reward iteration |
| **Mid-Scale** | `Qwen3-1.7B` / `4B` | `1 × v6e-4` (FSDP4) | `1 × v6e-4` (TP4) | **8** | **$10.80/hr** | **$259.20** | `True` | ~22 s/step on 4B; strong bilingual writing baseline |
| **Full-Scale** | `Qwen3-8B` | `1 × v6e-8` (FSDP8) | `1 × v6e-8` (TP8) | **16** | **$21.60/hr** | **$518.40** | `False` | Fits 32 GiB HBM by disabling reference copy |

> **Credit-Safety Strategy**: Develop, debug reward curves, and validate `tpu-sync` parity on **`2 × v6e-1` ($2.70/hr)** with `--max-run-duration=24h`. Only scale up to `2 × v6e-4` for the final 100-step `Qwen3-4B` benchmark run for the blog post (~37 minutes of training ≈ $6.70!).

---

## 3. Going Beyond Math/Code: Multi-Objective Writing Alignment Reward

Standard GRPO tutorials rely on binary verifiable rewards (GSM8K exact answer match or unit-test pass/fail). Writing alignment has **no single binary ground truth** and is notoriously vulnerable to **reward hacking**:

- Optimize grammar only → the policy outputs trivial 4-word sentences ("The code works well.") and deletes nuance.
- Optimize fluency/conciseness only → the policy drops numbers, URLs, or technical constraints.
- Optimize reference similarity only → the policy collapses into SFT memorization and loses stylistic diversity.

### Our 4-Axis Composite Reward (`rewards/writing_reward.py`)

We decompose the scalar GRPO reward $R(x, y, y^*)$ into four orthogonal, fast, deterministic CPU-side signals (zero extra GPU/TPU inference overhead during rollout):

$$
R(x, y, y^*) = 0.35\, R_{\text{grammar}}(y) + 0.25\, R_{\text{fluency}}(y) + 0.30\, R_{\text{preserve}}(x, y, y^*) + 0.10\, R_{\text{format}}(y)
$$

subject to a **hard anti-hacking safety gate**: if $R_{\text{preserve}} < 0.25$, then $R \leftarrow \min(R, R_{\text{preserve}})$.

1. **Grammatical & Syntactic Accuracy ($R_{\text{grammar}}$)**:
   - Deterministic EN/KR detectors: subject-verb agreement errors, `a`/`an` article errors, doubled words, common spelling typos, malformed punctuation spacing, unbalanced delimiters/quotes, sentence capitalization.
   - Exponential decay on defect density: $\exp(-0.55 \cdot \text{defects} / \max(\text{words}/10, 1))$.
   - Pluggable optional `language_tool_python` backend (`VERL_WRITING_USE_LANGUAGETOOL=1`) for full grammatical rule coverage in ablations.
2. **Stylistic Fluency & Anti-Slop ($R_{\text{fluency}}$)**:
   - Incorporates deterministic prose diagnostics inspired by [`natural-writing-harness`](https://github.com/KennethanCeyer/natural-writing-harness):
     - LLM boilerplate openers/closers (`"Certainly!"`, `"I hope this helps"`, `"물론입니다"`, `"도움이 되었기를 바랍니다"`).
     - Sycophantic praise (`"Great question"`, `"훌륭한 질문"`).
     - Overused contrast clichés (`"not just X, but also Y"`, `"단순히 ... 아니라"`).
     - AI buzzwords (`"delve"`, `"tapestry"`, `"paramount"`) & Korean translationese (`"할 수 있습니다"`, `"통해"`, `"보장합니다"`).
     - Lexical diversity (Type-Token Ratio), repetitive sentence openings, and sentence-length rhythm variance.
3. **Factual & Semantic Preservation ($R_{\text{preserve}}$)**:
   - Exact preservation of numbers, percentages, inline `` `code` ``, and URLs from the source text.
   - Length ratio guard (`[0.65, 1.45]` optimal band with smooth exponential falloff outside).
   - Reference alignment combining token-level F1 and character-level `SequenceMatcher` ratio against `ground_truth`.
   - Anti-copy penalty when the model returns an unedited copy of a defective source sentence.
4. **Format Adherence ($R_{\text{format}}$)**:
   - Rewards clean `<think>...</think><revised>...</revised>` structure so reasoning never leaks into the final prose.

### Planned Ablation Experiments for the Blog Tutorial

1. **Single-Objective vs. Multi-Objective GRPO**: Show how grammar-only reward hacks length/meaning, while our gated 4-axis reward improves both grammar error rate and fluency simultaneously.
2. **Compilation & XLA Static-Shape Efficiency on TorchTPU**: Measure step time with `seq_bucket_size=512` vs. unbucketed sequences, and `TpuGraphTrainer` (`trainer_mode=graph_trainer`) vs. per-block `torch.compile` — tying directly back to Sungmin's previous TorchTPU 0.2.0 `SingleTraceTrainer` 3.4× benchmark!
3. **Weight Sync Latency**: Compare `ray-plasma-store` vs. `tpu-sync` using `VERL_TPU_TIMELINE=1` HTML timeline + HBM profiler reports.

---

## 4. Proposed Bilingual Blog Tutorial Outline (EN & KR)

1. **Why RL for Writing Alignment, and Why TorchTPU?**
   - Connecting the previous TorchTPU 0.2.0 `SingleTraceTrainer` benchmark to post-training RL.
   - Moving beyond verifiable math/code tasks into grammatical + stylistic writing alignment.
2. **Anatomy of VeRL GRPO on Cloud TPU v6e**
   - Why TPU PJRT requires disaggregated Trainer (TorchTitan) + Rollout (vLLM-TorchTPU) slices.
   - How `tpu-sync` reshards FSDP trainer weights directly into vLLM TP rollout workers.
3. **Credit-Friendly Provisioning with TPU Flex-Start**
   - Spinning up `2 × v6e-1` ($2.70/hr) in `asia-northeast1-b` and building a lightweight 2-VM Ray cluster.
4. **Designing a Hack-Proof Multi-Objective Writing Reward**
   - Walkthrough of `rewards/writing_reward.py` (EN & KR detectors, preservation gate, VeRL `compute_score` hook).
   - Preparing CoEdIT + bilingual seed Parquet datasets (`data/prepare_writing_dataset.py`).
5. **Running GRPO & Profiling the TPU Timeline**
   - Step-by-step execution of `configs/grpo_writing_v6e.sh`.
   - Analyzing `VERL_TPU_TIMELINE=1` spans, HBM curves, reward progression, and before/after writing samples.
6. **Scaling to Qwen3-4B (`2 × v6e-4`) & Lessons Learned**
   - Static-shape bucketing, `PROMOTE_F32`, `verify_parity=norm`, and common TorchTPU gotchas.
