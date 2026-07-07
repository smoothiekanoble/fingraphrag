#!/usr/bin/env python3
"""
Answer-level RAG evaluation over retrieved MultiHop evidence contexts.

This script keeps the generator fixed and swaps only the retrieval context:
text-only RAG, hybrid graph-seeded RAG, and the KG-linked oracle ceiling. The
primary metrics are answerability proxies over the retrieved context: whether
reference-answer content words, numbers, and benchmark entities are present in
the context a small generator would receive. Optional generation is included for
local open models, but the context metrics are the robust evidence signal.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "has",
    "have",
    "how",
    "in",
    "is",
    "it",
    "its",
    "of",
    "on",
    "or",
    "that",
    "the",
    "their",
    "this",
    "to",
    "was",
    "were",
    "what",
    "when",
    "which",
    "who",
    "with",
}
K_VALUES = (3, 5, 10, 20)
SYSTEMS = ("text_only", "hybrid_graph_seeded", "kg_linked_oracle")


def git_capture(cwd: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    try:
        out["branch"] = subprocess.check_output(
            ["git", "branch", "--show-current"],
            cwd=str(cwd),
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        out["branch"] = None
    try:
        out["status_short"] = subprocess.check_output(
            ["git", "status", "--short"],
            cwd=str(cwd),
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        out["status_short"] = None
    return out


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise SystemExit(f"Missing retrieval JSONL: {path}")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "").lower()).strip()


def word_tokens(text: str, keep_stopwords: bool = False) -> list[str]:
    toks = re.findall(r"[A-Za-z][A-Za-z0-9&'.-]*|\d+(?:[.,]\d+)*(?:%)?", normalize_text(text))
    if keep_stopwords:
        return toks
    return [t for t in toks if t not in STOPWORDS and len(t) > 1]


def token_recall(reference: str, candidate: str) -> float:
    ref = word_tokens(reference)
    if not ref:
        return 0.0
    cand = set(word_tokens(candidate))
    return sum(1 for t in ref if t in cand) / len(ref)


def token_f1(reference: str, candidate: str) -> float:
    ref = word_tokens(reference)
    cand = word_tokens(candidate)
    if not ref or not cand:
        return 0.0
    ref_counts = Counter(ref)
    cand_counts = Counter(cand)
    overlap = sum((ref_counts & cand_counts).values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(cand)
    recall = overlap / len(ref)
    return 2 * precision * recall / (precision + recall)


NUMBER_RE = re.compile(
    r"(?:\$|\b)(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?|\b\d+(?:\.\d+)?\s*(?:million|billion|percentage points?|%)",
    re.I,
)


def normalize_number(s: str) -> str:
    out = normalize_text(s)
    out = out.replace("$", "").replace(",", "")
    out = re.sub(r"\s+", " ", out)
    return out


def extract_numbers(text: str) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for m in NUMBER_RE.finditer(str(text or "")):
        n = normalize_number(m.group(0))
        if n and n not in seen:
            seen.add(n)
            out.append(n)
    return out


def fuzzy_number_present(number: str, text: str) -> bool:
    n = normalize_number(number)
    t = normalize_number(text)
    if not n:
        return False
    if n in t:
        return True
    digits = re.sub(r"[^0-9.]", "", n)
    return bool(digits and digits in re.sub(r"[^0-9.]", "", t))


def number_recall(reference: str, candidate: str) -> float:
    nums = extract_numbers(reference)
    if not nums:
        return float("nan")
    return sum(1 for n in nums if fuzzy_number_present(n, candidate)) / len(nums)


def parse_jsonish(raw: Any) -> Any:
    if raw is None:
        return None
    if isinstance(raw, str):
        if not raw.strip():
            return None
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return None
    return raw


def entity_values(raw: Any) -> list[str]:
    parsed = parse_jsonish(raw)
    vals: list[Any]
    if isinstance(parsed, dict):
        vals = list(parsed.values())
    elif isinstance(parsed, list):
        vals = parsed
    else:
        vals = []
    out: list[str] = []
    for v in vals:
        s = str(v).strip()
        if s and s.lower() not in {"none", "nan"}:
            out.append(s)
    return out


def entity_recall(entities: list[str], candidate: str) -> float:
    entities = [e for e in entities if len(e.strip()) > 1]
    if not entities:
        return float("nan")
    cand = normalize_text(candidate)
    return sum(1 for e in entities if normalize_text(e) in cand) / len(entities)


def approx_tokens(text: str) -> int:
    return len(str(text or "").split())


def retrieval_items(record: dict[str, Any], system: str) -> list[dict[str, Any]]:
    if system == "kg_linked_oracle":
        return list(record.get("oracle_evidence_deduped") or [])
    return list(record.get("retrieval_top_20") or [])


def context_for_k(
    record: dict[str, Any],
    system: str,
    k: int,
    chunk_by_key: dict[str, dict[str, Any]],
) -> tuple[str, list[str], int]:
    keys: list[str] = []
    texts: list[str] = []
    for item in retrieval_items(record, system)[:k]:
        key = str(item.get("source_page_chunk_key") or "")
        if not key:
            continue
        keys.append(key)
        row = chunk_by_key.get(key)
        if row is not None:
            texts.append(str(row.get("chunk_text") or ""))
        else:
            texts.append(str(item.get("snippet") or ""))
    ctx = "\n\n".join(texts)
    return ctx, keys, approx_tokens(ctx)


def paired_bootstrap(delta: np.ndarray, seed: int = 689, n_boot: int = 10000) -> dict[str, Any]:
    if len(delta) == 0:
        return {}
    rng = np.random.default_rng(seed)
    boot = rng.choice(delta, size=(n_boot, len(delta)), replace=True).mean(axis=1)
    return {
        "mean_delta": float(delta.mean()),
        "median_delta": float(np.median(delta)),
        "ci95_low": float(np.quantile(boot, 0.025)),
        "ci95_high": float(np.quantile(boot, 0.975)),
        "hybrid_better": int((delta > 0).sum()),
        "equal": int((delta == 0).sum()),
        "text_only_better": int((delta < 0).sum()),
    }


def load_generator(model_name: str, model_kind: str) -> tuple[Any, Any, str]:
    try:
        from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("transformers is required for --generate") from exc

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if model_kind == "causal":
        model = AutoModelForCausalLM.from_pretrained(model_name)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
    elif model_kind == "seq2seq":
        model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    else:
        raise SystemExit("--model-kind must be causal or seq2seq")
    return tokenizer, model, model_kind


def generate_answer(
    tokenizer: Any,
    model: Any,
    model_kind: str,
    question: str,
    context: str,
    max_input_tokens: int,
    max_new_tokens: int,
) -> str:
    clipped_context = " ".join(str(context or "").split()[:max_input_tokens])
    if model_kind == "seq2seq":
        prompt = (
            "Generate a concise answer using only the financial evidence. "
            "If the evidence is insufficient, say insufficient evidence.\n"
            f"Evidence:\n{clipped_context}\nQuestion:\n{question}\nAnswer:"
        )
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=max_input_tokens)
        output = model.generate(**inputs, max_new_tokens=max_new_tokens, num_beams=4, length_penalty=0.8)
        return tokenizer.decode(output[0], skip_special_tokens=True).strip()

    prompt = (
        "Financial evidence:\n"
        f"{clipped_context}\n\nQuestion: {question}\nA concise answer from the evidence is:"
    )
    if getattr(tokenizer, "chat_template", None):
        messages = [
            {
                "role": "system",
                "content": "Answer financial questions concisely using only the provided evidence.",
            },
            {
                "role": "user",
                "content": f"Evidence:\n{clipped_context}\n\nQuestion: {question}\nAnswer:",
            },
        ]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=max_input_tokens)
    output = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        repetition_penalty=1.25,
        no_repeat_ngram_size=3,
        pad_token_id=tokenizer.eos_token_id,
    )
    return tokenizer.decode(output[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", type=Path, default=root / "data/processed/multihopqa_corpus/chunks_full555.parquet")
    ap.add_argument("--eval-subset", type=Path, default=root / "data/processed/multihopqa_corpus/evidence_eval_subset.parquet")
    ap.add_argument("--text-results", type=Path, default=root / "artifacts/retrieval/text_only_results.jsonl")
    ap.add_argument("--hybrid-results", type=Path, default=root / "artifacts/retrieval/hybrid_graph_seeded_results.jsonl")
    ap.add_argument("--oracle-results", type=Path, default=root / "artifacts/retrieval/kg_linked_oracle_results.jsonl")
    ap.add_argument("--out-csv", type=Path, default=root / "artifacts/results/rag_answerability_metrics.csv")
    ap.add_argument("--out-json", type=Path, default=root / "artifacts/reports/rag_answerability_report.json")
    ap.add_argument("--out-md", type=Path, default=root / "artifacts/reports/rag_answerability_report.md")
    ap.add_argument("--generate", action="store_true", help="Also run local open-model generation traces.")
    ap.add_argument("--model-name", default="google/flan-t5-base")
    ap.add_argument("--model-kind", choices=("seq2seq", "causal"), default="seq2seq")
    ap.add_argument("--generation-limit", type=int, default=12)
    ap.add_argument("--generation-k", type=int, default=5)
    ap.add_argument("--max-input-tokens", type=int, default=900)
    ap.add_argument("--max-new-tokens", type=int, default=96)
    args = ap.parse_args()

    for path in (args.corpus, args.eval_subset, args.text_results, args.hybrid_results, args.oracle_results):
        if not path.is_file():
            raise SystemExit(f"Missing input: {path}")

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)

    df_c = pd.read_parquet(args.corpus)
    df_e = pd.read_parquet(args.eval_subset)
    chunk_by_key = {
        str(row["source_page_chunk_key"]): row.to_dict()
        for _, row in df_c.iterrows()
    }
    eval_by_id = {row["local_evidence_eval_id"]: row.to_dict() for _, row in df_e.iterrows()}
    retrieval_by_system = {
        "text_only": {r["local_evidence_eval_id"]: r for r in load_jsonl(args.text_results)},
        "hybrid_graph_seeded": {r["local_evidence_eval_id"]: r for r in load_jsonl(args.hybrid_results)},
        "kg_linked_oracle": {r["local_evidence_eval_id"]: r for r in load_jsonl(args.oracle_results)},
    }

    rows: list[dict[str, Any]] = []
    generation_rows: list[dict[str, Any]] = []
    tokenizer = model = model_kind = None
    generation_ids = list(eval_by_id)[: max(0, args.generation_limit)]
    if args.generate:
        tokenizer, model, model_kind = load_generator(args.model_name, args.model_kind)

    for local_id, eval_row in eval_by_id.items():
        answer = str(eval_row.get("answer") or "")
        question = str(eval_row.get("question") or "")
        entities = entity_values(eval_row.get("entities"))
        for system in SYSTEMS:
            rec = retrieval_by_system[system].get(local_id)
            if rec is None:
                continue
            for k in K_VALUES:
                context, keys, token_count = context_for_k(rec, system, k, chunk_by_key)
                row = {
                    "local_evidence_eval_id": local_id,
                    "original_question_id": eval_row.get("original_question_id"),
                    "system": system,
                    "k": k,
                    "hop_count": eval_row.get("hop_count"),
                    "document_relationship": eval_row.get("document_relationship"),
                    "answer_token_recall_in_context": token_recall(answer, context),
                    "answer_token_f1_in_context": token_f1(answer, context),
                    "answer_number_recall_in_context": number_recall(answer, context),
                    "entity_recall_in_context": entity_recall(entities, context),
                    "context_approx_tokens": token_count,
                    "retrieved_key_count": len(keys),
                }
                rows.append(row)

            if args.generate and local_id in generation_ids and system in {"text_only", "hybrid_graph_seeded"}:
                context, keys, token_count = context_for_k(rec, system, args.generation_k, chunk_by_key)
                generated = generate_answer(
                    tokenizer,
                    model,
                    model_kind,
                    question,
                    context,
                    args.max_input_tokens,
                    args.max_new_tokens,
                )
                generation_rows.append(
                    {
                        "local_evidence_eval_id": local_id,
                        "system": system,
                        "k": args.generation_k,
                        "question": question,
                        "reference_answer": answer,
                        "generated_answer": generated,
                        "generated_token_f1": token_f1(answer, generated),
                        "generated_token_recall": token_recall(answer, generated),
                        "generated_number_recall": number_recall(answer, generated),
                        "generated_entity_recall": entity_recall(entities, generated),
                        "context_approx_tokens": token_count,
                    }
                )

    df = pd.DataFrame(rows)
    df.to_csv(args.out_csv, index=False)

    metric_names = [
        "answer_token_recall_in_context",
        "answer_token_f1_in_context",
        "answer_number_recall_in_context",
        "entity_recall_in_context",
        "context_approx_tokens",
    ]
    aggregate: dict[str, Any] = {}
    for system in SYSTEMS:
        aggregate[system] = {}
        for k in K_VALUES:
            sub = df[(df["system"] == system) & (df["k"] == k)]
            aggregate[system][str(k)] = {
                name: float(sub[name].mean(skipna=True)) if len(sub) else float("nan")
                for name in metric_names
            }

    paired: dict[str, Any] = {}
    for k in K_VALUES:
        left = df[(df["system"] == "text_only") & (df["k"] == k)].set_index("local_evidence_eval_id")
        right = df[(df["system"] == "hybrid_graph_seeded") & (df["k"] == k)].set_index("local_evidence_eval_id")
        joined = left.join(right, lsuffix="_text", rsuffix="_hybrid", how="inner")
        paired[str(k)] = {}
        for metric in metric_names:
            if metric == "context_approx_tokens":
                continue
            delta = joined[f"{metric}_hybrid"].to_numpy(dtype=float) - joined[f"{metric}_text"].to_numpy(dtype=float)
            delta = delta[~np.isnan(delta)]
            paired[str(k)][metric] = paired_bootstrap(delta)

    generation_aggregate: dict[str, Any] | None = None
    if generation_rows:
        df_g = pd.DataFrame(generation_rows)
        gen_path = args.out_csv.with_name(f"{args.out_csv.stem}_generation_traces.csv")
        df_g.to_csv(gen_path, index=False)
        generation_aggregate = {}
        for system in ("text_only", "hybrid_graph_seeded"):
            sub = df_g[df_g["system"] == system]
            generation_aggregate[system] = {
                "n": int(len(sub)),
                "generated_token_f1": float(sub["generated_token_f1"].mean(skipna=True)),
                "generated_token_recall": float(sub["generated_token_recall"].mean(skipna=True)),
                "generated_number_recall": float(sub["generated_number_recall"].mean(skipna=True)),
                "generated_entity_recall": float(sub["generated_entity_recall"].mean(skipna=True)),
            }
    else:
        gen_path = None

    git_info = git_capture(root)
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "task": "RAG answerability over MultiHop financial QA",
        "primary_interpretation": (
            "Context answerability measures whether each retriever supplies the answer-bearing numbers, "
            "entities, and content words to a downstream generator. Optional generation traces are secondary "
            "because small open generators can fail even when evidence is present."
        ),
        "inputs": {
            "corpus": str(args.corpus),
            "eval_subset": str(args.eval_subset),
            "text_results": str(args.text_results),
            "hybrid_results": str(args.hybrid_results),
            "oracle_results": str(args.oracle_results),
        },
        "outputs": {
            "metrics_csv": str(args.out_csv),
            "report_json": str(args.out_json),
            "report_md": str(args.out_md),
            "generation_traces_csv": str(gen_path) if gen_path else None,
        },
        "systems": {
            "text_only": "conventional RAG context from question-only TF-IDF retrieval",
            "hybrid_graph_seeded": "GraphRAG-style context from entity/path-seeded TF-IDF plus non-oracle reranking",
            "kg_linked_oracle": "gold path evidence ceiling; not deployable",
        },
        "k_values": list(K_VALUES),
        "eval_question_count": len(eval_by_id),
        "aggregate_mean_metrics_by_system_k": aggregate,
        "paired_hybrid_minus_text_only": paired,
        "generation": {
            "enabled": bool(args.generate),
            "model_name": args.model_name if args.generate else None,
            "model_kind": args.model_kind if args.generate else None,
            "generation_k": args.generation_k if args.generate else None,
            "generation_limit": args.generation_limit if args.generate else None,
            "aggregate": generation_aggregate,
        },
        "limitations": [
            "Answerability metrics are lexical proxies, not human judging.",
            "The corpus is the 826-chunk benchmark-aligned corpus, not full SEC search.",
            "The oracle uses gold evidence and is only a ceiling.",
            "Small open generators may not synthesize financial answers reliably even with good context.",
        ],
        "git_branch": git_info.get("branch"),
        "git_status_short": git_info.get("status_short"),
    }
    args.out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=True) + "\n", encoding="utf-8")

    def fmt(system: str, k: int) -> str:
        m = aggregate[system][str(k)]
        return (
            f"| {system} | {m['answer_token_recall_in_context']:.4f} | "
            f"{m['answer_token_f1_in_context']:.4f} | "
            f"{m['answer_number_recall_in_context']:.4f} | "
            f"{m['entity_recall_in_context']:.4f} | "
            f"{m['context_approx_tokens']:.1f} |"
        )

    md = [
        "# RAG answerability report",
        "",
        f"- Generated (UTC): `{report['generated_at_utc']}`",
        f"- Eval questions: **{len(eval_by_id)}**",
        "",
        "## Framing",
        "",
        report["primary_interpretation"],
        "",
        "## Aggregate context-answerability metrics",
        "",
        "Metrics compare the reference answer against the retrieved context, not against model generations.",
        "",
    ]
    for k in K_VALUES:
        md.extend(
            [
                f"### k = {k}",
                "",
                "| system | answer token recall | answer token F1 | number recall | entity recall | context tokens |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for system in SYSTEMS:
            md.append(fmt(system, k))
        md.append("")

    md.extend(
        [
            "## Paired hybrid minus text-only",
            "",
            "| k | metric | mean delta | 95% bootstrap CI | hybrid better / equal / text better |",
            "|---:|---|---:|---:|---:|",
        ]
    )
    for k in K_VALUES:
        for metric in (
            "answer_token_recall_in_context",
            "answer_number_recall_in_context",
            "entity_recall_in_context",
        ):
            stat = paired[str(k)].get(metric)
            if not stat:
                continue
            md.append(
                f"| {k} | {metric} | {stat['mean_delta']:.4f} | "
                f"[{stat['ci95_low']:.4f}, {stat['ci95_high']:.4f}] | "
                f"{stat['hybrid_better']} / {stat['equal']} / {stat['text_only_better']} |"
            )

    if generation_aggregate is not None:
        md.extend(
            [
                "",
                "## Optional generation traces",
                "",
                f"Model: `{args.model_name}`; k={args.generation_k}; n={args.generation_limit}. "
                "These traces are secondary because the small generator may fail to synthesize even with answer-bearing evidence.",
                "",
                "| system | n | generated token F1 | generated token recall | generated number recall | generated entity recall |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for system in ("text_only", "hybrid_graph_seeded"):
            m = generation_aggregate[system]
            md.append(
                f"| {system} | {m['n']} | {m['generated_token_f1']:.4f} | "
                f"{m['generated_token_recall']:.4f} | {m['generated_number_recall']:.4f} | "
                f"{m['generated_entity_recall']:.4f} |"
            )

    md.extend(["", "## Limitations", ""])
    md.extend(f"- {x}" for x in report["limitations"])
    args.out_md.write_text("\n".join(md) + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "aggregate_k20": {s: aggregate[s]["20"] for s in SYSTEMS},
                "paired_k20": paired["20"],
                "generation": generation_aggregate,
                "outputs": report["outputs"],
            },
            indent=2,
            allow_nan=True,
        )
    )


if __name__ == "__main__":
    main()
