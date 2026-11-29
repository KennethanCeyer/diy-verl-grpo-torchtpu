<h1 align="center">DIY Kit | VeRL GRPO on TorchTPU</h1>
<p align="center">
  <img width="140" src="./assets/diy.png" />
</p>

<p align="center">
  Grammatical and writing alignment with VeRL GRPO on Google Cloud TPU v6e (TorchTPU 0.2.0)<br/>
  Native Gemma 3 TorchTitan Trainer + vLLM-TorchTPU Rollout + <code>tpu-sync</code> + Neural-Hybrid Reward
</p>

---

Reproducible code, native Gemma 3 TorchTitan TPU plugin, rule and neural-hybrid reward modules, multi-corpus dataset builder, and canonical GEC evaluation suite for the TorchTPU Sprint project.

- Tutorials: [English](https://blog.sungmin.me/en/posts/verl-grpo-torchtpu-writing-alignment) | [Korean](https://blog.sungmin.me/ko/posts/verl-grpo-torchtpu-writing-alignment)
- Track: `3-1 Training, Fine-tuning & RL: Distributed training & fine-tuning with Torch`

---

## Results on Cloud TPU v6e

All models start from **Gemma 3 1B-IT** (`unsloth/gemma-3-1b-it`) and run on `2 x v6e-1` Flex-Start slices (`$2.70/hr`, total compute across v1 and v2 experiments `$7.04`). Evaluation uses deterministic vLLM-TorchTPU greedy decoding (`temperature=0.0`) on 3 disjoint sets (`n=250` each): unseen **JFLEG test** (4 human references), unseen **BEA-2019 W&I+LOCNESS** held-out tail (`train[35000:]`), and held-out **CoEdIT validation**.

### 5-Policy Evaluation

| Policy | JFLEG GLEU | JFLEG Edit-F0.5 | JFLEG Slop | W&I GLEU | W&I Edit-F0.5 | W&I CoLA | CoEdIT CoLA | W&I E5 Sim |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Base (`gemma-3-1b-it`) | 17.41 | 14.66 | 2.4% | 18.33 | 8.86 | 90.4% | 84.8% | 86.5% |
| Grammar-Only GRPO | 16.12 | 13.26 | 1.2% | 15.41 | 5.37 | 90.8% | 87.7% | 85.2% |
| Verifiable Gated GRPO | 44.88 | 39.16 | 4.0% | 42.85 | 24.73 | 83.2% | 66.5% | 93.7% |
| Multi-Objective Gated (Rule) | **47.63** | **43.64** | 0.4% | **45.03** | **27.52** | 79.8% | 62.4% | **94.9%** |
| Neural-Hybrid Multi-Corpus | 45.80 | 39.84 | **0.0%** | 41.71 | 24.24 | **85.4%** | **75.1%** | 93.1% |

- `Grammar-Only` maximizes syntactic fluency (`CoLA 90.8%`) while abandoning source meaning (`E5 85.2%`, `W&I Edit-F0.5 5.37`).
- Rule-based `Multi-Objective Gated` leads token-overlap metrics (`JFLEG GLEU 47.63`, `W&I GLEU 45.03`, `p=0.001` vs. Base) via conservative edits, at the cost of lower syntactic acceptability (`CoEdIT CoLA 62.4%`).
- `Neural-Hybrid` (`RoBERTa-CoLA` + `Multilingual-E5-Small` + 3-corpus curriculum) restores syntactic acceptability (`+5.6%p` on W&I+LOCNESS, `+12.7%p` on CoEdIT), reaches `0.0%` JFLEG slop, and holds `+28.39` JFLEG GLEU over Base (`p=0.001`).

### TorchTPU 0.2.0 Profiling (`2 x v6e-1`)

| Metric (Steady-State Median) | `ray-plasma-store` | `tpu-sync` (Rule) | `tpu-sync` (Neural-Hybrid) |
| :--- | :---: | :---: | :---: |
| Weight Sync / Step | 18.89 s | 1.67 s (`11.29x` faster) | 1.68 s |
| Total Step Time | 20.81 s | 3.47 s (`5.99x` faster) | 3.68 s |
| Throughput | 240.6 tok/s | 1,587.2 tok/s (`6.60x`) | 1,720.9 tok/s |
| Peak HBM (Trainer / Rollout, cap 31.24 GiB) | 26.63 / 22.05 GiB | 26.79 / 22.45 GiB | 26.96 / 21.42 GiB |
| Trainer-Rollout `ppl_ratio` | 1.0045 | 1.0052 | 1.0031 |

---

## Repository Layout

```text
.
├── configs/grpo_writing_v6e.sh           # VeRL V1 GRPO recipe (separate_async, TorchTitan + vLLM)
├── data/prepare_writing_dataset.py       # seed, coedit, and curated_multi (CoEdIT + C4_200M + W&I)
├── eval/
│   ├── metrics.py                        # GLEU-4, Edit-Span F0.5, SARI, chrF++, paired bootstrap
│   └── run_benchmark.py                  # vLLM-TorchTPU evaluator (JFLEG, W&I+LOCNESS, CoEdIT, CoLA/E5)
├── plugins/gemma3_torchtitan_tpu.py      # Native Gemma 3 TorchTitan TPU plugin (100% top-1 HF parity)
├── rewards/
│   ├── writing_reward.py                 # Rule-based multi-objective & verifiable rewards + dual gates
│   └── neural_reward.py                  # Neural-hybrid reward (RoBERTa-CoLA + Multilingual-E5 + gates)
├── results/                              # Parsed experiment_summary.json, eval summaries, audits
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
# 1. Provision 2 x v6e-1 Flex-Start VMs ($2.70/hr, 24h auto-stop)
./scripts/tpu_up.sh && ./scripts/tpu_status.sh

# 2. Sync repository and install TorchTPU 0.2.0 stack on both VMs
./scripts/bootstrap_remote.sh
# On each VM: scripts/install_torchtpu_stack.sh & scripts/sync_data_and_model.sh

# 3. Build 3-corpus dataset on both VMs
python3 data/prepare_writing_dataset.py --mode curated_multi --max-train 6000 --max-val 300 \
  --output-dir data/generated/curated_multi

# 4. Start 2-VM Ray cluster (Trainer=head, Rollout=worker)
ROLE=head TPU_CHIPS=1 ./scripts/setup_ray_cluster.sh
ROLE=worker HEAD_IP=<TRAINER_INTERNAL_IP> TPU_CHIPS=1 ./scripts/setup_ray_cluster.sh

# 5. Train Neural-Hybrid GRPO (100 steps)
MODEL_SIZE=gemma3-1b VERL_REWARD_MODE=neural_hybrid \
  DATA_DIR=~/diy-verl-grpo-torchtpu/data/generated/curated_multi \
  TOTAL_STEPS=100 SAVE_FREQ=100 TEST_FREQ=20 bash configs/grpo_writing_v6e.sh

# 6. Tear down VMs immediately after exporting and backing up checkpoints
./scripts/tpu_down.sh
```
