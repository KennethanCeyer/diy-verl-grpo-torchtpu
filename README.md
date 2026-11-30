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

## Architecture & Reward Design

Because Cloud TPU's PJRT runtime binds each physical chip to a single process, rollout generation (`vLLM-TorchTPU`) and policy training (`TorchTitan` with `SimpleFSDP` and Pallas Splash Attention) run on separate TPU slices linked via `tpu-sync`. Host CPU workers score each group of `G=8` candidate edits across four weighted axes (`RoBERTa-CoLA`, `Multilingual-E5`, `GLEU-4 / Edit-Span F0.5`, and anti-slop / `<revised>` formatting) with two safeguards that cap fact loss and penalize lazy copying.

<table>
  <tr>
    <td align="center" width="50%">
      <img src="./assets/charts/disaggregated-architecture-en.png" width="440" alt="Disaggregated TorchTPU Architecture" /><br/>
      <sub>Disaggregated Rollout / Trainer TPU Slices + CPU Reward Engine</sub>
    </td>
    <td align="center" width="50%">
      <img src="./assets/charts/reward-pipeline-en.png" width="440" alt="Four-Axis Reward Pipeline" /><br/>
      <sub>4-Axis Weighted Reward + Dual Safeguards</sub>
    </td>
  </tr>
</table>

---

## Results on Cloud TPU v6e

### 2-Chip Experiments: Gemma 3 1B-IT (`2 x v6e-1`, `$7.04` total)

Evaluated with deterministic `vLLM-TorchTPU` greedy decoding (`temperature=0.0`) across three disjoint splits (`n=250` each): unseen **JFLEG test**, unseen **BEA-2019 W&I+LOCNESS**, and held-out **CoEdIT validation**. Grammar-only RL hacks the reward by shortening sentences (dropping GLEU below base), while multi-objective rules and neural judges lift unseen JFLEG GLEU by nearly +30 points (`p = 0.001`) and cut slop to `0.0%`.

<p align="center">
  <img src="./assets/charts/canonical-eval-benchmark-en.png" width="520" alt="Gemma 3 1B Canonical Benchmark Comparison" />
</p>

| Policy | JFLEG GLEU | JFLEG Edit-F0.5 | JFLEG Slop | W&I GLEU | W&I Edit-F0.5 | W&I CoLA | CoEdIT CoLA | W&I E5 Sim |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Base (`gemma-3-1b-it`) | 17.41 | 14.66 | 2.4% | 18.33 | 8.86 | 90.4% | 84.8% | 86.5% |
| Grammar-Only GRPO | 16.12 | 13.26 | 1.2% | 15.41 | 5.37 | 90.8% | 87.7% | 85.2% |
| Edit Rules GRPO | 44.88 | 39.16 | 4.0% | 42.85 | 24.73 | 83.2% | 66.5% | 93.7% |
| Multi-Objective Rules GRPO | **47.63** | **43.64** | 0.4% | **45.03** | **27.52** | 79.8% | 62.4% | **94.9%** |
| Rules + Neural Judges GRPO | 45.80 | 39.84 | **0.0%** | 41.71 | 24.24 | **85.4%** | **75.1%** | 93.1% |

### 8-Chip Multi-Chip Scaling: Qwen3-4B Bilingual (`2 x v6e-4`, `$28.24` total)

Scaled to `SimpleFSDP (DP=4)` trainer + `vLLM-TorchTPU (TP=4)` rollout over 8 TPU v6e chips (256 GiB HBM), trained for 150 steps (`38,400` trajectories each) on a 6,265-prompt EN+KO curriculum, and evaluated on the full official splits (`n=747` each across JFLEG, W&I+LOCNESS, and CoEdIT + `n=20` held-out Korean items = **2,261 sentences**). At 4B scale, **Rules + Neural Judges** leads GLEU across all four benchmarks (`p = 0.001`) while cutting Korean slop from `40.0%` down to `15.0%`.

<p align="center">
  <img src="./assets/charts/multichip-scaling-en.png" width="520" alt="8-Chip Qwen3-4B Benchmark and tpu-sync Scaling" />
</p>

| Policy | JFLEG GLEU (`747`) | JFLEG Edit-F0.5 | W&I GLEU (`747`) | W&I CoLA | CoEdIT GLEU (`747`) | CoEdIT CoLA | Korean GLEU (`20`) | Korean Slop |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Base (`thinking`) | 26.92 | 25.52 | 26.57 | 80.7% | 20.69 | 71.2% | 2.30 | 75.0% |
| Base (`no-think`, fair baseline) | 49.72 | 41.66 | 47.87 | **90.5%** | 48.01 | 78.8% | 16.74 | 40.0% |
| Multi-Objective Rules GRPO | 56.86 | **59.38** | 58.94 | 85.4% | 48.40 | 68.3% | 16.84 | 40.0% |
| Rules + Neural Judges GRPO | **57.67** | 54.03 | **61.44** | 90.0% | **51.58** | **79.9%** | **18.60** | **15.0%** |

### 16-Chip Long-Horizon Scaling: Qwen3-8B Bilingual (`2 x v6e-8`, 1,000 steps / 512,000 trajectories)

Scaled to `SimpleFSDP (DP=8)` trainer + `vLLM-TorchTPU (TP=8)` rollout across 16 TPU v6e chips (512 GiB HBM), trained for **1,000 cumulative steps (`512,000` trajectories)** on a 32,083-prompt EN+KO curriculum, and evaluated on all **2,261 sentences** every 250 steps. Scores climb steadily through **Step 750** (`p = 0.001` across all 3 English sets; Korean Edit-F0.5 doubled and slop halved), then plateau between Steps 750 and 1,000.

<p align="center">
  <img src="./assets/charts/long-horizon-8b-en.png" width="520" alt="16-Chip Qwen3-8B Long-Horizon Progression" />
</p>

| Stage (Cumulative Trajectories) | JFLEG GLEU / F0.5 (`747`) | W&I GLEU / F0.5 / CoLA (`747`) | CoEdIT GLEU / F0.5 / CoLA (`747`) | Korean GLEU / F0.5 / Slop (`20`) |
| :--- | :---: | :---: | :---: | :---: |
| Base (`no-think`, step 0) | 54.08 / 47.54 | 51.05 / 27.44 / 90.7% | 49.93 / 26.00 / 82.7% | 20.85 / 10.73 / 30.0% |
| Stage 1 (step 250, 128K) | 59.57 / 58.82 | 63.16 / 42.88 / 90.8% | 54.13 / 30.98 / 82.5% | 20.16 / 14.52 / 35.0% |
| Stage 2 (step 500, 256K) | **60.80** / 60.43 | 63.94 / 44.59 / 91.3% | 54.23 / 31.37 / 83.0% | 23.95 / 21.74 / 20.0% |
| **Stage 3 (step 750, 384K)** | 60.30 / **60.51** | 64.71 / **45.97** / 91.3% | **54.44** / **32.35** / **83.7%** | **24.53** / **21.83** / **15.0%** |
| Stage 4 (step 1,000, 512K) | 59.98 / 59.41 | **64.73** / 45.26 / **91.6%** | 54.14 / 31.88 / 82.9% | 23.83 / 18.37 / 20.0% |

### TorchTPU 0.2.0 Systems & Weight Sync Scaling

Switching from `ray-plasma-store` to `tpu-sync` cut per-step weight synchronization by `11.3x` (`18.89 s` to `1.67 s`) on `2 x v6e-1`, and scaling weights `8x` (`2 GB` on 1B to `16 GB` on 8B across 16 chips) held sync latency at `2.13 s/step`.

<p align="center">
  <img src="./assets/charts/weight-sync-comparison-en.png" width="520" alt="tpu-sync vs ray-plasma-store Speedup" />
</p>

| Metric (Steady-State Median) | 1B `ray-plasma-store` (`2 x v6e-1`) | 1B `tpu-sync` (`2 x v6e-1`) | 4B `tpu-sync` (`2 x v6e-4`) | 8B `tpu-sync` (`2 x v6e-8`) |
| :--- | :---: | :---: | :---: | :---: |
| Weight Sync / Step | 18.89 s (2 GB) | 1.67 s (`11.3x` faster) | **1.66 s** (8 GB, flat at 4x) | **2.13 s** (16 GB, 8->8 chips) |
| Total Step Time | 20.81 s | 3.47 s (`6.0x` faster) | 15.11 s (`32 x 8` batch) | 34.23 s (`64 x 8` = 512/step) |
| Peak HBM (Trainer / Rollout) | 26.63 / 22.05 GiB | 26.79 / 22.45 GiB | 27.54 / 21.85 GiB | 30.22 / 21.51 GiB |
| Trainer-Rollout `ppl_ratio` | 1.0045 | 1.0052 | 1.0011 | 1.0014 |

---

## Repository Layout

```text
.
├── assets/charts/                        # Verified architecture & evaluation PNG figures
├── configs/grpo_writing_v6e.sh           # VeRL V1 GRPO recipe (1B on 2x v6e-1, 4B on 2x v6e-4, 8B on 2x v6e-8)
├── data/prepare_writing_dataset.py       # seed, coedit, curated_multi, and curated_bilingual (EN + KO)
├── eval/
│   ├── metrics.py                        # GLEU-4, Edit-Span F0.5, SARI, chrF++, paired bootstrap
│   └── run_benchmark.py                  # vLLM-TorchTPU evaluator (TP=1/4/8, JFLEG, W&I, CoEdIT, Korean)
├── plugins/gemma3_torchtitan_tpu.py      # Native Gemma 3 TorchTitan TPU plugin (100% top-1 HF parity)
├── rewards/
│   ├── writing_reward.py                 # Rule-based multi-objective & edit-rule rewards + dual safeguards
│   └── neural_reward.py                  # RoBERTa-CoLA + Multilingual-E5 + dual safeguards
├── results/                              # Parsed experiment_summary.json, 1B / 4B / 8B eval summaries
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
# 1. Provision 2 x v6e-1 (1B), 2 x v6e-4 (4B), or 2 x v6e-8 (8B) Flex-Start VMs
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
