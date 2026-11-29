"""Canonical benchmark evaluator for grammatical & writing alignment checkpoints.

Evaluates a Hugging Face / TorchTitan-exported checkpoint on:
  1. JFLEG test (``jhu-clsp/jfleg``, multi-reference grammaticality + fluency benchmark)
  2. CoEdIT validation (``grammarly/coedit``, GEC / clarity / coherence tasks)

Computes peer-reviewed canonical metrics (GLEU, Edit-Span F0.5, SARI, chrF++)
plus writing-quality diagnostics (Grammar Defects/100w, Literal Retention,
Length Ratio, AI-Slop Rate) and writes frozen JSON/JSONL artifacts.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from datasets import load_dataset

from data.prepare_writing_dataset import SYSTEM_PROMPT_EN, SYSTEM_PROMPT_KO
from eval.metrics import compute_corpus_metrics, compute_gleu_sentence, compute_sari_sentence
from rewards.writing_reward import _REVISED_TAG, _extract_revised

KO_WRITING_EVAL_ITEMS: list[dict[str, Any]] = [
    {
        "id": "ko-eval-0001",
        "source": "물론입니다! 이 아키텍처를 통해 우리는 TPU v6e에서 3.4배 빠른 학습 속도를 달성할 수 있습니다. 또한 안정적인 수렴을 보장합니다.",
        "references": ["이 아키텍처는 TPU v6e에서 3.4배 빠른 학습 속도와 안정적인 수렴을 이끌어 냅니다."],
        "task": "ko_translationese",
        "language": "ko",
    },
    {
        "id": "ko-eval-0002",
        "source": "단순히 문법 오류를 수정하는 것뿐만 아니라 문장의 리듬과 가독성을 높이는 데 기여합니다. 도움이 되었기를 바랍니다!",
        "references": ["문법 오류를 바로잡고 문장의 리듬과 가독성까지 함께 높입니다."],
        "task": "ko_anti_slop",
        "language": "ko",
    },
    {
        "id": "ko-eval-0003",
        "source": "GRPO 알고리즘은 별도의 Critic 모델 없이 그룹 내 8개 응답의 상대 보상을 계산할 수 있습니다. 이를 통해 HBM 사용량을 줄이는 것입니다.",
        "references": ["GRPO 알고리즘은 별도의 Critic 모델 없이 그룹 내 8개 응답의 상대 보상을 계산해 HBM 사용량을 줄입니다."],
        "task": "ko_translationese",
        "language": "ko",
    },
    {
        "id": "ko-eval-0004",
        "source": "vLLM TorchTPU 백엔드는 Pallas 커널을 통해 높은 처리량을 제공합니다. 그리고 `tpu-sync`를 통해 가중치를 전송합니다.",
        "references": ["vLLM TorchTPU 백엔드는 Pallas 커널로 높은 처리량을 내며, `tpu-sync`로 가중치를 직접 전송합니다."],
        "task": "ko_technical_fluency",
        "language": "ko",
    },
    {
        "id": "ko-eval-0005",
        "source": "네, 좋은 질문입니다! 해당 모델은 31.24 GiB 메모리 한계 내에서 안정적으로 동작할 수 있으며, 60스텝 학습을 통해 성능을 향상시키는 것이 가능합니다.",
        "references": ["해당 모델은 31.24 GiB 메모리 한계 안에서 안정적으로 동작하며, 60스텝 학습만으로 성능을 높입니다."],
        "task": "ko_anti_slop",
        "language": "ko",
    },
    {
        "id": "ko-eval-0006",
        "source": "정적 버케팅을 적용하지 않으면 매 배치마다 XLA 재컴파일이 발생하게 됩니다. 따라서 `pad_to_length_bucket=512` 설정을 사용하는 것이 필수적입니다.",
        "references": ["정적 버케팅을 적용하지 않으면 배치마다 XLA 재컴파일이 발생하므로 `pad_to_length_bucket=512` 설정이 필수입니다."],
        "task": "ko_technical_fluency",
        "language": "ko",
    },
    {
        "id": "ko-eval-0007",
        "source": "이 파이프라인을 통해 우리는 8개의 TPU 칩에서 4B 모델을 안정적으로 학습시키는 것이 가능합니다.",
        "references": ["이 파이프라인으로 TPU 칩 8개에서 4B 모델을 안정적으로 학습할 수 있습니다."],
        "task": "ko_translationese",
        "language": "ko",
    },
    {
        "id": "ko-eval-0008",
        "source": "물론입니다! 아래 표는 단순히 속도만 빠른 것이 아니라 메모리 효율까지 극대화하는 혁신적인 벤치마크 결과를 보여줍니다.",
        "references": ["아래 표는 학습 속도와 메모리 효율을 함께 측정한 벤치마크 결과입니다."],
        "task": "ko_anti_slop",
        "language": "ko",
    },
    {
        "id": "ko-eval-0009",
        "source": "모델 가중치가 동기화 되질 않아서 학습 초반에 손실값이 갑자기 튀어 올랏다.",
        "references": ["모델 가중치가 동기화되지 않아 학습 초반에 손실값이 갑자기 튀어 올랐다."],
        "task": "ko_grammar_spelling",
        "language": "ko",
    },
    {
        "id": "ko-eval-0010",
        "source": "평가 스크립트는 `temperature=0.0` 조건에 의해 실행되어지며, 모든 결과는 JSON 형식으로 저장되어집니다.",
        "references": ["평가 스크립트는 `temperature=0.0` 조건으로 실행되며, 모든 결과를 JSON 형식으로 저장합니다."],
        "task": "ko_translationese",
        "language": "ko",
    },
    {
        "id": "ko-eval-0011",
        "source": "학습이 끝난 체크포인트는 반드시 10분 이내로 클라우드 스토리지에 백업 해둬야 한다.",
        "references": ["학습이 끝난 체크포인트는 10분 안에 클라우드 스토리지에 백업해 두어야 한다."],
        "task": "ko_grammar_spelling",
        "language": "ko",
    },
    {
        "id": "ko-eval-0012",
        "source": "좋은 질문입니다! `tpu-sync` 백엔드는 기존의 한계를 넘어 가중치 전송 지연을 11.3배 줄이는 게임 체인저입니다. 도움이 되었기를 바랍니다!",
        "references": ["`tpu-sync` 백엔드는 기존 방식보다 가중치 전송 지연을 11.3배 줄입니다."],
        "task": "ko_anti_slop",
        "language": "ko",
    },
    {
        "id": "ko-eval-0013",
        "source": "입력 시퀀스의 길이가 512를 초과하는 경우에 있어서는 자동으로 필터링이 수행되는 구조를 가지고 있습니다.",
        "references": ["입력 시퀀스 길이가 512를 넘으면 자동으로 필터링합니다."],
        "task": "ko_translationese",
        "language": "ko",
    },
    {
        "id": "ko-eval-0014",
        "source": "새로 추가한 뉴럴 보상 함수는 문법 오류뿐 만 아니라 의미 왜곡 까지 함께 검사한다.",
        "references": ["새로 추가한 뉴럴 보상 함수는 문법 오류와 의미 왜곡을 함께 검사한다."],
        "task": "ko_grammar_spelling",
        "language": "ko",
    },
    {
        "id": "ko-eval-0015",
        "source": "네, 확인해 보겠습니다! 4개 칩에 텐서 병렬화를 적용하면 추론 처리량이 3.8배 증가하는 놀라운 결과를 얻을 수 있습니다.",
        "references": ["칩 4개에 텐서 병렬화를 적용하면 추론 처리량이 3.8배 증가합니다."],
        "task": "ko_anti_slop",
        "language": "ko",
    },
    {
        "id": "ko-eval-0016",
        "source": "로그 파일을 확인해본 결과 24번째 스텝에서 메모리 사용량이 28.4 GiB로 최대치를 기록햇음을 알수 있었다.",
        "references": ["로그 파일을 확인해 본 결과 24번째 스텝에서 메모리 사용량이 28.4 GiB로 최대치를 기록했음을 알 수 있었다."],
        "task": "ko_grammar_spelling",
        "language": "ko",
    },
    {
        "id": "ko-eval-0017",
        "source": "단일 지표에 의존하는 최적화는 보상 해킹으로 이어지게 되는 경향이 강하게 나타납니다.",
        "references": ["단일 지표에 의존한 최적화는 보상 해킹으로 이어지기 쉽습니다."],
        "task": "ko_translationese",
        "language": "ko",
    },
    {
        "id": "ko-eval-0018",
        "source": "Flex-Start 선점형 인스턴스는 시간당 `$10.80` 비용으로 8개의 TPU v6e 칩을 제공합니다.",
        "references": ["Flex-Start 선점형 인스턴스는 시간당 `$10.80` 비용으로 8개의 TPU v6e 칩을 제공합니다."],
        "task": "ko_clean",
        "language": "ko",
    },
    {
        "id": "ko-eval-0019",
        "source": "테스트 커버리지가 97% 이상을 유지하도록 CI 파이프라인에 의해 매 커밋마다 검증이 이루어집니다.",
        "references": ["CI 파이프라인이 커밋마다 테스트 커버리지 97% 이상 유지 여부를 검증합니다."],
        "task": "ko_translationese",
        "language": "ko",
    },
    {
        "id": "ko-eval-0020",
        "source": "교정 모델이 원문에 있던 URL `https://blog.sungmin.me`를 임의로 삭제하지 안도록 보존 게이트를 걸어두었다.",
        "references": ["교정 모델이 원문에 있던 URL `https://blog.sungmin.me`를 임의로 삭제하지 않도록 보존 게이트를 걸어 두었다."],
        "task": "ko_grammar_spelling",
        "language": "ko",
    },
]


def load_benchmark_items(benchmark: str, max_samples: int | None = None) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    if benchmark == "jfleg":
        ds = load_dataset("jhu-clsp/jfleg", split="test")
        for idx, row in enumerate(ds):
            src = str(row["sentence"]).strip()
            refs = [str(r).strip() for r in row["corrections"] if str(r).strip()]
            if not src or not refs:
                continue
            items.append({"id": f"jfleg-{idx:04d}", "source": src, "references": refs, "task": "jfleg_gec_fluency", "language": "en"})
            if max_samples and len(items) >= max_samples:
                break
    elif benchmark == "coedit":
        ds = load_dataset("grammarly/coedit", split="validation")
        allowed = {"gec", "clarity", "coherence", "neutralize"}
        for idx, row in enumerate(ds):
            task = str(row.get("task", "")).lower()
            if task not in allowed:
                continue
            raw_src = str(row["src"]).strip()
            src = raw_src.split(":", 1)[1].strip() if ":" in raw_src else raw_src
            tgt = str(row["tgt"]).strip()
            if not src or not tgt:
                continue
            items.append({"id": f"coedit-{idx:04d}", "source": src, "references": [tgt], "task": task, "language": "en"})
            if max_samples and len(items) >= max_samples:
                break
    elif benchmark == "wi_locness":
        ds = load_dataset("512duncanl/wi_locness_detokenized", split="train")
        # Strictly held-out tail split (never included in curated_multi train[:35000])
        tail = ds.select(range(35000, len(ds)))
        for idx, row in enumerate(tail):
            src = str(row["input"]).strip()
            tgt = str(row["output"]).strip()
            if not src or not tgt or src == tgt or len(src.split()) < 6:
                continue
            items.append(
                {
                    "id": f"wilocness-{idx:04d}",
                    "source": src,
                    "references": [tgt],
                    "task": "bea2019_essay_gec",
                    "language": "en",
                }
            )
            if max_samples and len(items) >= max_samples:
                break
    elif benchmark == "ko_writing":
        items = list(KO_WRITING_EVAL_ITEMS[:max_samples] if max_samples else KO_WRITING_EVAL_ITEMS)
    else:
        raise ValueError(f"Unknown benchmark: {benchmark}")
    return items


def build_chat_prompt(
    tokenizer: Any,
    source: str,
    language: str = "en",
    *,
    enable_thinking: bool = False,
) -> str:
    if language == "ko":
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT_KO},
            {"role": "user", "content": f"다음 문장을 문법과 문체 면에서 자연스럽게 교정하세요:\n\n{source}"},
        ]
    else:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT_EN},
            {
                "role": "user",
                "content": f"Revise the following text for grammatical accuracy and stylistic fluency:\n\n{source}",
            },
        ]
    if enable_thinking:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )


def generate_with_transformers(
    model_path: str,
    prompts: list[str],
    device: str = "tpu",
    batch_size: int = 8,
    max_new_tokens: int = 192,
) -> list[str]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if device == "tpu":
        import torch_tpu  # noqa: F401

        target_device = torch.device("tpu")
        dtype = torch.bfloat16
    elif device == "cuda" and torch.cuda.is_available():
        target_device = torch.device("cuda")
        dtype = torch.bfloat16
    elif device == "mps" and torch.backends.mps.is_available():
        target_device = torch.device("mps")
        dtype = torch.bfloat16
    else:
        target_device = torch.device("cpu")
        dtype = torch.float32

    tokenizer = AutoTokenizer.from_pretrained(model_path, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=dtype)
    model.to(target_device)
    model.eval()

    outputs: list[str] = []
    with torch.no_grad():
        for start in range(0, len(prompts), batch_size):
            batch_prompts = prompts[start : start + batch_size]
            enc = tokenizer(
                batch_prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512,
            ).to(target_device)
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
            prompt_len = enc["input_ids"].shape[1]
            decoded = tokenizer.batch_decode(gen[:, prompt_len:], skip_special_tokens=True)
            outputs.extend(decoded)
    return outputs


def generate_with_vllm(
    model_path: str,
    prompts: list[str],
    max_new_tokens: int = 192,
    tp_size: int = 1,
) -> list[str]:
    from vllm import LLM, SamplingParams

    llm = LLM(
        model=model_path,
        tensor_parallel_size=tp_size,
        max_model_len=1024,
        gpu_memory_utilization=0.80,
    )
    params = SamplingParams(temperature=0.0, max_tokens=max_new_tokens)
    responses = llm.generate(prompts, params)
    return [r.outputs[0].text for r in responses]


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a checkpoint on canonical GEC benchmarks.")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--system-name", required=True)
    parser.add_argument("--benchmark", choices=["jfleg", "coedit", "wi_locness", "ko_writing"], default=None)
    parser.add_argument("--benchmarks", nargs="+", choices=["jfleg", "coedit", "wi_locness", "ko_writing"], default=None)
    parser.add_argument("--compute-neural-metrics", action="store_true", help="Also score RoBERTa-CoLA & Multilingual-E5")
    parser.add_argument("--max-samples", type=int, default=200)
    parser.add_argument("--backend", choices=["transformers", "vllm"], default="transformers")
    parser.add_argument("--device", choices=["tpu", "cuda", "mps", "cpu"], default="tpu")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=192)
    parser.add_argument("--tp-size", type=int, default=1, help="vLLM tensor parallel size (e.g. 4 on v6e-4)")
    parser.add_argument("--enable-thinking", action="store_true", help="Use default thinking chat template (matches VeRL Qwen3)")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    bench_list = args.benchmarks or ([args.benchmark] if args.benchmark else ["jfleg"])

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    loaded_batches: list[tuple[str, list[dict[str, Any]], list[str]]] = []
    for bench in bench_list:
        items = load_benchmark_items(bench, args.max_samples)
        prompts = [
            build_chat_prompt(tokenizer, item["source"], item.get("language", "en"), enable_thinking=args.enable_thinking)
            for item in items
        ]
        loaded_batches.append((bench, items, prompts))

    # Load model ONCE across all requested benchmarks to amortize TPU XLA compilation
    vllm_engine = None
    vllm_params = None
    if args.backend == "vllm":
        from vllm import LLM, SamplingParams

        vllm_engine = LLM(
            model=args.model_path,
            tensor_parallel_size=args.tp_size,
            max_model_len=1024,
            gpu_memory_utilization=0.75,
        )
        vllm_params = SamplingParams(temperature=0.0, max_tokens=args.max_new_tokens)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for bench, items, prompts in loaded_batches:
        t0 = time.perf_counter()
        if args.backend == "vllm":
            assert vllm_engine is not None and vllm_params is not None
            responses = vllm_engine.generate(prompts, vllm_params)
            raw_outputs = [r.outputs[0].text for r in responses]
        else:
            raw_outputs = generate_with_transformers(
                args.model_path,
                prompts,
                device=args.device,
                batch_size=args.batch_size,
                max_new_tokens=args.max_new_tokens,
            )
        elapsed_s = time.perf_counter() - t0

        sources: list[str] = []
        hypotheses: list[str] = []
        references_list: list[list[str]] = []
        format_flags: list[bool] = []
        rows_out: list[dict[str, Any]] = []

        for item, raw in zip(items, raw_outputs):
            has_tag = bool(_REVISED_TAG.search(raw or ""))
            extracted, _ = _extract_revised(raw)
            sources.append(item["source"])
            hypotheses.append(extracted)
            references_list.append(item["references"])
            format_flags.append(has_tag)
            rows_out.append(
                {
                    "id": item["id"],
                    "task": item["task"],
                    "source": item["source"],
                    "references": item["references"],
                    "raw_output": raw,
                    "hypothesis": extracted,
                    "has_revised_tag": has_tag,
                    "gleu": round(compute_gleu_sentence(item["source"], extracted, item["references"]), 3),
                    "sari": round(compute_sari_sentence(item["source"], extracted, item["references"]), 3),
                }
            )

        summary = compute_corpus_metrics(sources, hypotheses, references_list, format_flags=format_flags)
        metrics_dict = summary.to_dict()
        if args.compute_neural_metrics:
            from rewards.neural_reward import _DEFAULT_BUNDLE

            cola_scores = [_DEFAULT_BUNDLE.score_cola(h) * 100.0 for h in hypotheses]
            e5_scores = [
                max((_DEFAULT_BUNDLE.semantic_similarity(h, r) * 100.0 for r in refs), default=0.0)
                for h, refs in zip(hypotheses, references_list)
            ]
            metrics_dict["cola_acceptability_pct"] = round(sum(cola_scores) / max(len(cola_scores), 1), 2)
            metrics_dict["e5_semantic_sim_pct"] = round(sum(e5_scores) / max(len(e5_scores), 1), 2)

        home_prefix = str(Path.home())
        safe_model_path = (
            args.model_path.replace(home_prefix, "~", 1)
            if args.model_path.startswith(home_prefix)
            else args.model_path
        )
        payload = {
            "system_name": args.system_name,
            "model_path": safe_model_path,
            "benchmark": bench,
            "elapsed_s": round(elapsed_s, 2),
            "metrics": metrics_dict,
        }

        summary_path = args.output_dir / f"{args.system_name}_{bench}_summary.json"
        preds_path = args.output_dir / f"{args.system_name}_{bench}_preds.jsonl"

        summary_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        with preds_path.open("w", encoding="utf-8") as f:
            for row in rows_out:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

        print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
