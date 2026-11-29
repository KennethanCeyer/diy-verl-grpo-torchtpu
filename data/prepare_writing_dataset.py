"""Prepare VeRL-compatible Parquet datasets for grammatical & writing alignment.

Supports two modes:
1. ``--mode seed`` (default): Builds a deterministic bilingual (English + Korean)
   grammatical error correction & stylistic refinement dataset with zero external
   downloads — ideal for verifying the end-to-end VeRL GRPO TorchTPU pipeline.
2. ``--mode coedit``: Loads ``grammarly/coedit`` from Hugging Face Datasets and
   maps GEC / Clarity / Coherence / Neutralization tasks into the VeRL schema.

Usage:
    python data/prepare_writing_dataset.py --mode seed --output-dir data/generated/writing_seed
    python data/prepare_writing_dataset.py --mode coedit --max-train 4000 --max-val 256 --output-dir data/generated/coedit
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

import pandas as pd

SYSTEM_PROMPT_EN = (
    "You are a precise editor. Fix grammatical and syntactic errors and improve "
    "stylistic fluency while strictly preserving all facts, numbers, code, and "
    "technical meaning. Avoid boilerplate openers or filler. Put your brief "
    "reasoning inside <think>...</think> and ONLY the final revised text inside "
    "<revised>...</revised>."
)

SYSTEM_PROMPT_KO = (
    "당신은 정확한 문장 교정 및 윤문 전문가입니다. 문법·맞춤법 오류와 번역투 표현을 "
    "자연스럽게 고치되, 사실관계·숫자·코드·기술 용어는 반드시 보존하세요. 불필요한 "
    "인사말이나 군더더기는 넣지 말고, 짧은 판단은 <think>...</think>에, 최종 교정문만 "
    "<revised>...</revised> 안에 출력하세요."
)

SEED_EXAMPLES: list[dict[str, str]] = [
    # English grammatical & stylistic pairs
    {
        "language": "en",
        "task": "grammar_and_style",
        "source": "The distributed trainer have a optimized kernel that run on 8 chips, and it achieve a 3.4x speedup.",
        "target": "The distributed trainer uses an optimized kernel across 8 chips, achieving a 3.4x speedup.",
    },
    {
        "language": "en",
        "task": "grammar_and_style",
        "source": "He don't know why the compilation graph recompile everytime the batch size change from 16 to 32.",
        "target": "He does not know why the compilation graph recompiles every time the batch size changes from 16 to 32.",
    },
    {
        "language": "en",
        "task": "grammar_and_style",
        "source": "There is many reasons why reinforcement learning need a stable rollout engine and a accurate reward model.",
        "target": "There are many reasons why reinforcement learning needs a stable rollout engine and an accurate reward model.",
    },
    {
        "language": "en",
        "task": "grammar_and_style",
        "source": "Our team recieve the checkpoint from `gs://tpu-sprint/ckpt-400` and deploy it untill Friday without downtime.",
        "target": "Our team received the checkpoint from `gs://tpu-sprint/ckpt-400` and deployed it before Friday without downtime.",
    },
    {
        "language": "en",
        "task": "fluency_and_conciseness",
        "source": "Certainly! It is not just a faster backend, but also a game-changer that delve into the realm of TPU training with 32 GB HBM. I hope this helps!",
        "target": "This backend accelerates TPU training within 32 GB of HBM.",
    },
    {
        "language": "en",
        "task": "grammar_and_style",
        "source": "They was trying to sync the weights between trainer and rollout ,but the network buffer overflowed after 120 steps.",
        "target": "They were trying to sync the weights between the trainer and rollout, but the network buffer overflowed after 120 steps.",
    },
    {
        "language": "en",
        "task": "grammar_and_style",
        "source": "Each worker process should to bind an single TPU chip so that memory fragmentation stay below 5%.",
        "target": "Each worker process should bind a single TPU chip so that memory fragmentation stays below 5%.",
    },
    {
        "language": "en",
        "task": "grammar_and_style",
        "source": "In this tutorial we explain how GRPO compute group advantages without needing an separate critic network.",
        "target": "In this tutorial, we explain how GRPO computes group advantages without needing a separate critic network.",
    },
    {
        "language": "en",
        "task": "grammar_and_style",
        "source": "Because of the the static shape requirement, padding sequences to multiples of 512 prevent XLA recompilation.",
        "target": "Because of the static shape requirement, padding sequences to multiples of 512 prevents XLA recompilation.",
    },
    {
        "language": "en",
        "task": "fluency_and_conciseness",
        "source": "Furthermore, our benchmark ran on TPU v6e. Furthermore, latency dropped by 42%. Furthermore, cost decreased by 50%.",
        "target": "On TPU v6e, our benchmark cut latency by 42% and reduced cost by 50%.",
    },
    {
        "language": "en",
        "task": "grammar_and_style",
        "source": "The researcher wrote an paper about syntactic alignment and share the code at https://github.com/verl-project/verl .",
        "target": "The researcher wrote a paper on syntactic alignment and shared the code at https://github.com/verl-project/verl.",
    },
    {
        "language": "en",
        "task": "grammar_and_style",
        "source": "When the gradient norm spike above 1.5, clipping keep the policy update inside a safe trust region.",
        "target": "When the gradient norm spikes above 1.5, clipping keeps the policy update inside a safe trust region.",
    },
    # Korean grammatical & translationese refinement pairs
    {
        "language": "ko",
        "task": "ko_fluency_and_grammar",
        "source": "물론입니다! 이 아키텍처를 통해 우리는 TPU v6e에서 3.4배 빠른 학습 속도를 달성할 수 있습니다. 또한 안정적인 수렴을 보장합니다.",
        "target": "이 아키텍처는 TPU v6e에서 3.4배 빠른 학습 속도와 안정적인 수렴을 이끌어 냅니다.",
    },
    {
        "language": "ko",
        "task": "ko_fluency_and_grammar",
        "source": "단순히 문법 오류를 수정하는 것뿐만 아니라 문장의 리듬과 가독성을 높이는 데 기여합니다. 도움이 되었기를 바랍니다!",
        "target": "문법 오류를 바로잡고 문장의 리듬과 가독성까지 함께 높입니다.",
    },
    {
        "language": "ko",
        "task": "ko_fluency_and_grammar",
        "source": "GRPO 알고리즘은 별도의 Critic 모델 없이 그룹 내 8개 응답의 상대 보상을 계산할 수 있습니다. 이를 통해 HBM 사용량을 줄이는 것입니다.",
        "target": "GRPO 알고리즘은 별도의 Critic 모델 없이 그룹 내 8개 응답의 상대 보상을 계산해 HBM 사용량을 줄입니다.",
    },
    {
        "language": "ko",
        "task": "ko_fluency_and_grammar",
        "source": "vLLM TorchTPU 백엔드는 Pallas 커널을 통해 높은 처리량을 제공합니다. 그리고 `tpu-sync`를 통해 가중치를 전송합니다.",
        "target": "vLLM TorchTPU 백엔드는 Pallas 커널로 높은 처리량을 내며, `tpu-sync`로 가중치를 직접 전송합니다.",
    },
]


def build_verl_record(
    idx: int,
    source: str,
    target: str,
    language: str,
    task: str,
    split: str,
    data_source: str,
) -> dict[str, Any]:
    system_prompt = SYSTEM_PROMPT_KO if language == "ko" else SYSTEM_PROMPT_EN
    user_prompt = (
        f"다음 문장을 문법과 문체 면에서 자연스럽게 교정하세요:\n\n{source}"
        if language == "ko"
        else f"Revise the following text for grammatical accuracy and stylistic fluency:\n\n{source}"
    )

    return {
        "data_source": data_source,
        "prompt": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "ability": "writing_alignment",
        "reward_model": {
            "style": "rule",
            "ground_truth": target,
        },
        "extra_info": {
            "split": split,
            "index": idx,
            "language": language,
            "task": task,
            "source_text": source,
        },
    }


def prepare_seed_dataset(output_dir: Path, repeat_train: int = 8) -> tuple[Path, Path]:
    """Create deterministic train/val Parquet files from bilingual seed pairs."""
    val_items = SEED_EXAMPLES[:4] + SEED_EXAMPLES[-2:]
    train_items = SEED_EXAMPLES * repeat_train

    train_records = [
        build_verl_record(
            idx=i,
            source=item["source"],
            target=item["target"],
            language=item["language"],
            task=item["task"],
            split="train",
            data_source="diy_writing_alignment_seed",
        )
        for i, item in enumerate(train_items)
    ]
    val_records = [
        build_verl_record(
            idx=i,
            source=item["source"],
            target=item["target"],
            language=item["language"],
            task=item["task"],
            split="val",
            data_source="diy_writing_alignment_seed",
        )
        for i, item in enumerate(val_items)
    ]

    output_dir.mkdir(parents=True, exist_ok=True)
    train_path = output_dir / "train.parquet"
    val_path = output_dir / "test.parquet"

    pd.DataFrame(train_records).to_parquet(train_path, index=False)
    pd.DataFrame(val_records).to_parquet(val_path, index=False)
    return train_path, val_path


def prepare_coedit_dataset(
    output_dir: Path,
    max_train: int = 4000,
    max_val: int = 256,
) -> tuple[Path, Path]:
    """Download and preprocess ``grammarly/coedit`` into VeRL Parquet schema."""
    from datasets import load_dataset

    ds = load_dataset("grammarly/coedit")
    allowed_tasks = {"gec", "clarity", "coherence", "neutralize"}

    def convert_split(hf_split: Any, split_name: str, limit: int) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        for row in hf_split:
            task = str(row.get("task", "gec")).lower()
            if task not in allowed_tasks:
                continue
            raw_src = str(row["src"]).strip()
            # CoEdIT prefixes prompts with instruction + ": <text>"
            source_text = raw_src.split(":", 1)[1].strip() if ":" in raw_src else raw_src
            target_text = str(row["tgt"]).strip()
            if not source_text or not target_text:
                continue
            records.append(
                build_verl_record(
                    idx=len(records),
                    source=source_text,
                    target=target_text,
                    language="en",
                    task=task,
                    split=split_name,
                    data_source="grammarly_coedit",
                )
            )
            if len(records) >= limit:
                break
        return records

    train_records = convert_split(ds["train"], "train", max_train)
    val_records = convert_split(ds["validation"], "val", max_val)

    output_dir.mkdir(parents=True, exist_ok=True)
    train_path = output_dir / "train.parquet"
    val_path = output_dir / "test.parquet"

    pd.DataFrame(train_records).to_parquet(train_path, index=False)
    pd.DataFrame(val_records).to_parquet(val_path, index=False)
    return train_path, val_path


def _is_quality_writing_pair(source: str, target: str, *, allow_noop: bool = False) -> bool:
    """Filter out trivial, malformed, or overly long noisy web sentences."""
    src_words = source.split()
    tgt_words = target.split()
    if not (6 <= len(src_words) <= 90 and 6 <= len(tgt_words) <= 95):
        return False
    ratio = len(tgt_words) / max(len(src_words), 1)
    if not (0.55 <= ratio <= 1.55):
        return False
    if not allow_noop and source.strip() == target.strip():
        return False
    return True


def prepare_curated_multi_dataset(
    output_dir: Path,
    max_train: int = 6000,
    max_val: int = 300,
    seed: int = 42,
) -> tuple[Path, Path]:
    """Build a curated, deduplicated 3-corpus writing alignment curriculum.

    Combines three peer-reviewed corpora with quality & length filtering:
      - 45% ``grammarly/coedit`` (EMNLP 2023: GEC, clarity, coherence, neutralize)
      - 35% ``hafidikhsan/c4_200m-gec-train100k-test25k`` (ACL 2021 C4_200M GEC)
      - 20% ``512duncanl/wi_locness_detokenized`` (BEA-2019 W&I+LOCNESS essays,
            strictly ``train[:35000]`` so ``train[35000:]`` remains unseen test data)
    """
    import random

    from datasets import load_dataset

    rng = random.Random(seed)
    seen_sources: set[str] = set()

    def _collect_pairs(
        raw_iter: Any,
        extractor: Any,
        target_count: int,
        data_source: str,
        default_task: str,
        split_name: str,
        noop_fraction: float = 0.08,
    ) -> list[dict[str, Any]]:
        edits: list[dict[str, Any]] = []
        noops: list[dict[str, Any]] = []
        max_noops = int(target_count * noop_fraction)
        max_edits = target_count - max_noops

        for row in raw_iter:
            extracted = extractor(row)
            if extracted is None:
                continue
            src, tgt, task = extracted
            norm_key = src.strip().lower()
            if norm_key in seen_sources:
                continue
            is_noop = src.strip() == tgt.strip()
            if is_noop:
                if len(noops) >= max_noops or not _is_quality_writing_pair(src, tgt, allow_noop=True):
                    continue
                seen_sources.add(norm_key)
                noops.append(build_verl_record(len(noops), src, tgt, "en", f"{task}_clean", split_name, data_source))
            else:
                if len(edits) >= max_edits or not _is_quality_writing_pair(src, tgt, allow_noop=False):
                    continue
                seen_sources.add(norm_key)
                edits.append(build_verl_record(len(edits), src, tgt, "en", task or default_task, split_name, data_source))
            if len(edits) >= max_edits and len(noops) >= max_noops:
                break
        return edits + noops

    allowed_coedit = {"gec", "clarity", "coherence", "neutralize"}

    def _extract_coedit(row: dict[str, Any]) -> tuple[str, str, str] | None:
        task = str(row.get("task", "gec")).lower()
        if task not in allowed_coedit:
            return None
        raw_src = str(row["src"]).strip()
        src = raw_src.split(":", 1)[1].strip() if ":" in raw_src else raw_src
        tgt = str(row["tgt"]).strip()
        return (src, tgt, task) if src and tgt else None

    def _extract_io(row: dict[str, Any]) -> tuple[str, str, str] | None:
        src = str(row.get("input", "")).strip()
        tgt = str(row.get("output", "")).strip()
        return (src, tgt, "gec") if src and tgt else None

    coedit_ds = load_dataset("grammarly/coedit")
    c4_ds = load_dataset("hafidikhsan/c4_200m-gec-train100k-test25k")
    wi_ds = load_dataset("512duncanl/wi_locness_detokenized", split="train")

    # Strictly partition W&I+LOCNESS: [:35000] for training, [35000:] held out for unseen test
    wi_train_pool = wi_ds.select(range(min(35000, len(wi_ds))))

    n_coedit = int(max_train * 0.45)
    n_c4 = int(max_train * 0.35)
    n_wi = max_train - n_coedit - n_c4

    train_records = (
        _collect_pairs(coedit_ds["train"], _extract_coedit, n_coedit, "grammarly_coedit", "gec", "train")
        + _collect_pairs(c4_ds["train"], _extract_io, n_c4, "c4_200m_gec", "gec_fluency", "train")
        + _collect_pairs(wi_train_pool, _extract_io, n_wi, "bea2019_wi_locness", "essay_gec", "train")
    )
    rng.shuffle(train_records)
    for idx, rec in enumerate(train_records):
        rec["extra_info"]["index"] = idx

    val_coedit = int(max_val * 0.5)
    val_c4 = max_val - val_coedit
    val_records = (
        _collect_pairs(coedit_ds["validation"], _extract_coedit, val_coedit, "grammarly_coedit", "gec", "val")
        + _collect_pairs(c4_ds["test"], _extract_io, val_c4, "c4_200m_gec", "gec_fluency", "val")
    )
    for idx, rec in enumerate(val_records):
        rec["extra_info"]["index"] = idx

    output_dir.mkdir(parents=True, exist_ok=True)
    train_path = output_dir / "train.parquet"
    val_path = output_dir / "test.parquet"

    pd.DataFrame(train_records).to_parquet(train_path, index=False)
    pd.DataFrame(val_records).to_parquet(val_path, index=False)
    return train_path, val_path


KOREAN_CURATED_TRAIN_PAIRS: list[dict[str, str]] = [
    {
        "task": "ko_translationese",
        "source": "이 방법을 통해 우리는 메모리 사용량을 35% 줄이는 것이 가능합니다.",
        "target": "이 방법으로 메모리 사용량을 35% 줄일 수 있습니다.",
    },
    {
        "task": "ko_translationese",
        "source": "해당 설정은 XLA 컴파일러에 의해 자동으로 최적화되어집니다.",
        "target": "해당 설정은 XLA 컴파일러가 자동으로 최적화합니다.",
    },
    {
        "task": "ko_anti_slop",
        "source": "좋은 질문입니다! 분산 학습은 단순히 속도를 높이는 것뿐만 아니라 확장성을 제공하는 게임 체인저입니다. 도움이 되었기를 바랍니다!",
        "target": "분산 학습은 학습 속도와 모델 확장성을 함께 높입니다.",
    },
    {
        "task": "ko_grammar_spelling",
        "source": "배치 크기가 달라질때마다 그래프가 다시 컴파일되서 학습속도가 느려진다.",
        "target": "배치 크기가 달라질 때마다 그래프가 다시 컴파일돼 학습 속도가 느려진다.",
    },
    {
        "task": "ko_grammar_spelling",
        "source": "어제 서버에 배포한 모델이 예상과 다르게 동작해가지고 로그를 전부 확인햇다.",
        "target": "어제 서버에 배포한 모델이 예상과 다르게 동작해 로그를 전부 확인했다.",
    },
    {
        "task": "ko_technical_fluency",
        "source": "체크포인트 파일은 `gs://sprint-bucket/step-200` 경로에 저장되어지며, 이후 평가 단계에서 불러와 사용되어집니다.",
        "target": "체크포인트 파일은 `gs://sprint-bucket/step-200` 경로에 저장되며, 이후 평가 단계에서 불러옵니다.",
    },
    {
        "task": "ko_anti_slop",
        "source": "물론입니다! 아래의 코드는 4개의 TPU 칩을 활용하여 128 GiB HBM을 효율적으로 관리하는 혁신적인 파이프라인을 보여줍니다.",
        "target": "아래 코드는 TPU 칩 4개에서 128 GiB HBM을 관리하는 파이프라인입니다.",
    },
    {
        "task": "ko_translationese",
        "source": "규칙 기반 보상 함수는 정규표현식에 의존하기 때문에 미묘한 문맥 오류를 탐지하는 데 있어 한계를 가지고 있습니다.",
        "target": "규칙 기반 보상 함수는 정규표현식에 의존해 미묘한 문맥 오류를 잡기 어렵습니다.",
    },
    {
        "task": "ko_grammar_spelling",
        "source": "회의에서 결정된 일정은 11월 29일 오후 6시까지 이며 모든 팀원이 꼭 참석 해야한다.",
        "target": "회의에서 결정된 일정은 11월 29일 오후 6시까지이며, 모든 팀원이 참석해야 한다.",
    },
    {
        "task": "ko_technical_fluency",
        "source": "네트워크 대역폭이 부족한 환경에서는 가중치 동기화 시간이 전체 스텝의 80% 이상을 차지하게 되는 현상이 발생합니다.",
        "target": "네트워크 대역폭이 부족한 환경에서는 가중치 동기화 시간이 전체 스텝의 80% 이상을 차지합니다.",
    },
    {
        "task": "ko_anti_slop",
        "source": "결론적으로 말하자면, 이 접근 방식은 기존의 한계를 넘어 새로운 패러다임을 제시하는 핵심적인 돌파구라고 할 수 있습니다.",
        "target": "이 접근 방식은 기존 방식의 제약을 줄이는 실용적인 대안입니다.",
    },
    {
        "task": "ko_grammar_spelling",
        "source": "데이터셋에서 중복된 문장을 제거하지 안으면 검증 점수가 과대평가 될수 있다.",
        "target": "데이터셋에서 중복 문장을 제거하지 않으면 검증 점수가 과대평가될 수 있다.",
    },
    {
        "task": "ko_translationese",
        "source": "사용자에 의해 입력된 프롬프트는 토크나이저를 거쳐 512 토큰 단위로 패딩 처리가 수행됩니다.",
        "target": "사용자가 입력한 프롬프트는 토크나이저를 거쳐 512 토큰 단위로 패딩됩니다.",
    },
    {
        "task": "ko_technical_fluency",
        "source": "학습률을 `2e-6`으로 낮추고 코사인 감쇠를 적용한 결과, 150스텝 동안 KL 발산이 `0.50` 이하로 안정적으로 유지되는 것을 확인할 수 있었습니다.",
        "target": "학습률을 `2e-6`으로 낮추고 코사인 감쇠를 적용하자 150스텝 동안 KL 발산이 `0.50` 이하로 유지되었습니다.",
    },
    {
        "task": "ko_grammar_spelling",
        "source": "실험 결과가 기대보다 낮게 나와서 원인을 분석해보니 전처리 스크립트에 오타가 있엇다.",
        "target": "실험 결과가 기대보다 낮게 나와 원인을 분석해 보니 전처리 스크립트에 오타가 있었다.",
    },
    {
        "task": "ko_clean",
        "source": "TPU v6e 4칩 환경에서 SimpleFSDP를 적용하면 칩당 메모리 사용량이 18 GiB 수준으로 줄어든다.",
        "target": "TPU v6e 4칩 환경에서 SimpleFSDP를 적용하면 칩당 메모리 사용량이 18 GiB 수준으로 줄어든다.",
    },
]


def prepare_curated_bilingual_dataset(
    output_dir: Path,
    max_train: int = 6000,
    max_val: int = 300,
    ko_repeat: int = 30,
    seed: int = 42,
) -> tuple[Path, Path]:
    """Build a curated bilingual (EN 3-corpus + KO writing alignment) curriculum."""
    import random

    train_p, val_p = prepare_curated_multi_dataset(output_dir, max_train=max_train, max_val=max_val, seed=seed)
    tr_df = pd.read_parquet(train_p)
    va_df = pd.read_parquet(val_p)

    ko_train_recs = [
        build_verl_record(
            idx=i,
            source=item["source"],
            target=item["target"],
            language="ko",
            task=item["task"],
            split="train",
            data_source="ko_writing_curated",
        )
        for i, item in enumerate(KOREAN_CURATED_TRAIN_PAIRS * ko_repeat)
    ]
    ko_val_recs = [
        build_verl_record(
            idx=i,
            source=item["source"],
            target=item["target"],
            language="ko",
            task=item["task"],
            split="val",
            data_source="ko_writing_curated",
        )
        for i, item in enumerate(SEED_EXAMPLES[-4:])
    ]

    rng = random.Random(seed)
    combined_train = tr_df.to_dict(orient="records") + ko_train_recs
    rng.shuffle(combined_train)
    for idx, rec in enumerate(combined_train):
        rec["extra_info"]["index"] = idx

    combined_val = va_df.to_dict(orient="records") + ko_val_recs
    for idx, rec in enumerate(combined_val):
        rec["extra_info"]["index"] = idx

    pd.DataFrame(combined_train).to_parquet(train_p, index=False)
    pd.DataFrame(combined_val).to_parquet(val_p, index=False)
    return train_p, val_p


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare VeRL writing alignment Parquet datasets.")
    parser.add_argument("--mode", choices=["seed", "coedit", "curated_multi", "curated_bilingual"], default="seed")
    parser.add_argument("--output-dir", type=Path, default=Path("data/generated/writing_seed"))
    parser.add_argument("--repeat-train", type=int, default=8, help="Repeat factor for seed train split")
    parser.add_argument("--max-train", type=int, default=4000, help="Max train examples")
    parser.add_argument("--max-val", type=int, default=256, help="Max val examples")
    parser.add_argument("--ko-repeat", type=int, default=30, help="Repeat factor for Korean curated train split")
    args = parser.parse_args()

    if args.mode == "seed":
        train_path, val_path = prepare_seed_dataset(args.output_dir, repeat_train=args.repeat_train)
    elif args.mode == "curated_multi":
        train_path, val_path = prepare_curated_multi_dataset(
            args.output_dir, max_train=args.max_train, max_val=args.max_val
        )
    elif args.mode == "curated_bilingual":
        train_path, val_path = prepare_curated_bilingual_dataset(
            args.output_dir, max_train=args.max_train, max_val=args.max_val, ko_repeat=args.ko_repeat
        )
    else:
        train_path, val_path = prepare_coedit_dataset(
            args.output_dir, max_train=args.max_train, max_val=args.max_val
        )

    train_rows = len(pd.read_parquet(train_path))
    val_rows = len(pd.read_parquet(val_path))
    print(f"Wrote {train_rows} train rows -> {os.fspath(train_path)}")
    print(f"Wrote {val_rows} val rows   -> {os.fspath(val_path)}")


if __name__ == "__main__":
    main()
