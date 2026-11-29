<h1 align="center">DIY Kit | VeRL GRPO on TorchTPU</h1>
<p align="center">
  <img width="140" src="./assets/diy.png" />
</p>

<p align="center">
  Grammatical and writing alignment with VeRL GRPO on Google Cloud TPU v6e (TorchTPU 0.2.0)<br/>
  TorchTitan Trainer + vLLM-TorchTPU Rollout + <code>tpu-sync</code> + Rule &amp; Neural Judge Rewards
</p>

---

Reproducible code, native Gemma 3 TorchTitan TPU plugin, rule and neural-judge reward modules, bilingual dataset builder, and canonical GEC evaluation suite for the Google TorchTPU Sprint project.

- Tutorials: [English](https://blog.sungmin.me/en/posts/verl-grpo-torchtpu-writing-alignment) | [Korean](https://blog.sungmin.me/ko/posts/verl-grpo-torchtpu-writing-alignment)
- Track: `3-1 Training, Fine-tuning & RL: Distributed training & fine-tuning with Torch`

---

## Results on Cloud TPU v6e

### 2-Chip Experiments: Gemma 3 1B-IT (`2 x v6e-1`, `$7.04` total)

Evaluated with deterministic `vLLM-TorchTPU` greedy decoding (`temperature=0.0`) across three disjoint splits (`n=250` each): unseen **JFLEG test**, unseen **BEA-2019 W&I+LOCNESS**, and held-out **CoEdIT validation**.

| Policy | JFLEG GLEU | JFLEG Edit-F0.5 | JFLEG Slop | W&I GLEU | W&I Edit-F0.5 | W&I CoLA | CoEdIT CoLA | W&I E5 Sim |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Base (`gemma-3-1b-it`) | 17.41 | 14.66 | 2.4% | 18.33 | 8.86 | 90.4% | 84.8% | 86.5% |
| Grammar-Only GRPO | 16.12 | 13.26 | 1.2% | 15.41 | 5.37 | 90.8% | 87.7% | 85.2% |
| Verifiable Gated GRPO | 44.88 | 39.16 | 4.0% | 42.85 | 24.73 | 83.2% | 66.5% | 93.7% |
| Multi-Objective Rule GRPO | **47.63** | **43.64** | 0.4% | **45.03** | **27.52** | 79.8% | 62.4% | **94.9%** |
| Rules + Neural Judges GRPO | 45.80 | 39.84 | **0.0%** | 41.71 | 24.24 | **85.4%** | **75.1%** | 93.1% |

### 8-Chip Multi-Chip Scaling: Qwen3-4B Bilingual (`2 x v6e-4`, `$28.24` total)

Scaled to `SimpleFSDP (DP=4)` trainer + `vLLM-TorchTPU (TP=4)` rollout over 8 TPU v6e chips (256 GiB HBM), trained for 150 steps (`38,400` trajectories each) on a 6,265-prompt English + Korean curriculum, and evaluated on the full official test splits (`n=747` each across JFLEG, W&I+LOCNESS, and CoEdIT + `n=20` held-out Korean items = **2,261 sentences**).

| Policy | JFLEG GLEU (`747`) | JFLEG Edit-F0.5 | W&I GLEU (`747`) | W&I CoLA | CoEdIT GLEU (`747`) | CoEdIT CoLA | Korean GLEU (`20`) | Korean Slop |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Base (`thinking`) | 26.92 | 25.52 | 26.57 | 80.7% | 20.69 | 71.2% | 2.30 | 75.0% |
| Base (`no-think`, fair baseline) | 49.72 | 41.66 | 47.87 | **90.5%** | 48.01 | 78.8% | 16.74 | 40.0% |
| Multi-Objective Rule GRPO | 56.86 | **59.38** | 58.94 | 85.4% | 48.40 | 68.3% | 16.84 | 40.0% |
| Rules + Neural Judges GRPO | **57.67** | 54.03 | **61.44** | 90.0% | **51.58** | **79.9%** | **18.60** | **15.0%** |

At 4B scale, **Rules + Neural Judges** wins GLEU across all four benchmarks (`p = 0.001` vs. `Base no-think` across JFLEG, W&I+LOCNESS, and CoEdIT; `p = 0.001` vs. pure rules on W&I+LOCNESS and CoEdIT) while cutting Korean slop from `40.0%` down to `15.0%`.

### TorchTPU 0.2.0 Systems & Multi-Chip Scaling

| Metric (Steady-State Median) | 1B `ray-plasma-store` (`2 x v6e-1`) | 1B `tpu-sync` (`2 x v6e-1`) | 4B `tpu-sync` Rules (`2 x v6e-4`) | 4B `tpu-sync` Judges (`2 x v6e-4`) |
| :--- | :---: | :---: | :---: | :---: |
| Weight Sync / Step | 18.89 s | 1.67 s (`11.3x` faster) | **1.64 s** (4x larger model) | **1.66 s** (flat across 4x scale) |
| Total Step Time | 20.81 s | 3.47 s (`6.0x` faster) | 15.09 s (`32 x 8` batch) | 15.11 s (`+0.02 s` CPU judge) |
| Peak HBM (Trainer / Rollout) | 26.63 / 22.05 GiB | 26.79 / 22.45 GiB | 27.54 / 21.85 GiB | 27.54 / 21.85 GiB |
| Trainer-Rollout `ppl_ratio` | 1.0045 | 1.0052 | 1.0011 | 1.0011 |

---

## Repository Layout

```text
.
├── configs/grpo_writing_v6e.sh           # VeRL V1 GRPO recipe (1B on 2x v6e-1, 4B on 2x v6e-4)
├── data/prepare_writing_dataset.py       # seed, coedit, curated_multi, and curated_bilingual (EN + KO)
├── eval/
│   ├── metrics.py                        # GLEU-4, Edit-Span F0.5, SARI, chrF++, paired bootstrap
│   └── run_benchmark.py                  # vLLM-TorchTPU evaluator (TP=1/4, JFLEG, W&I, CoEdIT, Korean)
├── plugins/gemma3_torchtitan_tpu.py      # Native Gemma 3 TorchTitan TPU plugin (100% top-1 HF parity)
├── rewards/
│   ├── writing_reward.py                 # Rule-based multi-objective & verifiable rewards + dual gates
│   └── neural_reward.py                  # RoBERTa-CoLA + Multilingual-E5 + verifiable safety gates
├── results/                              # Parsed experiment_summary.json, 1B & 4B eval summaries
├── scripts/                              # TPU lifecycle, Ray setup, DCP->HF export, charts, quality gate
└── tests/                                # Unit tests (>97% coverage across core modules)
```

---

## Usage

### Local Verification

```bash
uv run python scripts/quality_gate.py --stage code
uv run python scripts/quality_gate.py --stage experiment
```

### Cloud TPU v6e Run

```bash
# 1. Provision 2 x v6e-1 (1B) or 2 x v6e-4 (4B) Flex-Start VMs
./scripts/tpu_up.sh && ./scripts/tpu_status.sh

# 2. Sync repository and install TorchTPU 0.2.0 stack on both VMs
./scripts/bootstrap_remote.sh
# On each VM: scripts/install_torchtpu_stack.sh & scripts/sync_data_and_model.sh

# 3. Build bilingual EN+KO curriculum on both VMs
python3 data/prepare_writing_dataset.py --mode curated_bilingual --max-train 6500 --max-val 300 \
  --output-dir data/generated/curated_bilingual

# 4. Start 2-VM Ray cluster (Trainer=head, Rollout=worker)
ROLE=head TPU_CHIPS=4 ./scripts/setup_ray_cluster.sh
ROLE=worker HEAD_IP=<TRAINER_INTERNAL_IP> TPU_CHIPS=4 ./scripts/setup_ray_cluster.sh

# 5. Train GRPO with Rules + Neural Judges (150 steps on 8 chips)
MODEL_SIZE=4B VERL_REWARD_MODE=neural_hybrid \
  DATA_DIR=~/diy-verl-grpo-torchtpu/data/generated/curated_bilingual \
  TOTAL_STEPS=150 SAVE_FREQ=150 TEST_FREQ=30 bash configs/grpo_writing_v6e.sh

# 6. Export DCP checkpoint to Hugging Face safetensors and tear down VMs
python3 scripts/export_dcp_to_hf.py --dcp-dir <DCP_DIR> --base-model-dir <BASE_DIR> --output-dir <OUT_DIR>
./scripts/tpu_down.sh
```
