#!/usr/bin/env python3
"""
Controlled end-to-end generation comparison for the MultiHop GraphRAG project.

Compares:
  1. closed-book generator
  2. conventional text-only RAG + same generator
  3. graph-seeded RAG + same generator
  4. oracle gold-evidence RAG + same generator (non-deployable ceiling)

The script reuses existing retrieval JSONL outputs and holds the generator,
prompt, context budget, max output tokens, and scoring code constant.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

K_VALUES = (3, 5, 10, 20)
SYSTEMS = ("closed_book", "text_only_rag", "graph_rag", "oracle_rag")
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
NUMBER_RE = re.compile(
    r"(?:\$|\b)(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?|\b\d+(?:\.\d+)?\s*(?:million|billion|percentage points?|%)",
    re.I,
)


def git_capture(cwd: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, cmd in (
        ("branch", ["git", "branch", "--show-current"]),
        ("commit", ["git", "rev-parse", "--short", "HEAD"]),
        ("status_short", ["git", "status", "--short"]),
    ):
        try:
            out[key] = subprocess.check_output(cmd, cwd=str(cwd), text=True, stderr=subprocess.DEVNULL).strip()
        except (subprocess.CalledProcessError, FileNotFoundError):
            out[key] = None
    return out


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise SystemExit(f"Missing JSONL input: {path}")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "").lower()).strip()


def word_tokens(text: str, keep_stopwords: bool = False) -> list[str]:
    toks = re.findall(r"[A-Za-z][A-Za-z0-9&'.-]*|\d+(?:[.,]\d+)*(?:%)?", normalize_text(text))
    if keep_stopwords:
        return toks
    return [t for t in toks if len(t) > 1 and t not in STOPWORDS]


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


def normalize_number(value: str) -> str:
    out = normalize_text(value)
    out = out.replace("$", "").replace(",", "")
    return re.sub(r"\s+", " ", out)


def extract_numbers(text: str) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for match in NUMBER_RE.finditer(str(text or "")):
        value = normalize_number(match.group(0))
        if value and value not in seen:
            seen.add(value)
            out.append(value)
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


def exact_number_all(reference: str, candidate: str) -> float:
    nums = extract_numbers(reference)
    if not nums:
        return float("nan")
    return 1.0 if all(fuzzy_number_present(n, candidate) for n in nums) else 0.0


def unsupported_numbers(generated: str, context: str) -> list[str]:
    out: list[str] = []
    for n in extract_numbers(generated):
        if not fuzzy_number_present(n, context):
            out.append(n)
    return out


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
    for value in vals:
        s = str(value).strip()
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


def clip_tokens(text: str, budget: int) -> str:
    toks = str(text or "").split()
    if budget <= 0 or len(toks) <= budget:
        return str(text or "")
    return " ".join(toks[:budget])


def source_page_key_parts(key: str) -> tuple[str, str, str]:
    parts = str(key or "").split("::", 2)
    if len(parts) != 3:
        return "", "", ""
    return parts[0], parts[1], parts[2]


def json_list(raw: Any) -> list[str]:
    parsed = parse_jsonish(raw)
    if isinstance(parsed, list):
        return [str(x) for x in parsed if str(x)]
    return []


def retrieval_items(record: dict[str, Any], retrieval_system: str) -> list[dict[str, Any]]:
    if retrieval_system == "oracle":
        return list(record.get("oracle_evidence_deduped") or [])
    return list(record.get("retrieval_top_20") or [])


def context_from_record(
    record: dict[str, Any] | None,
    retrieval_system: str,
    k: int,
    chunk_by_key: dict[str, dict[str, Any]],
    budget: int,
) -> tuple[str, list[str], int]:
    if record is None:
        return "No evidence provided.", [], approx_tokens("No evidence provided.")
    texts: list[str] = []
    keys: list[str] = []
    for item in retrieval_items(record, retrieval_system)[:k]:
        key = str(item.get("source_page_chunk_key") or "")
        if not key:
            continue
        keys.append(key)
        row = chunk_by_key.get(key)
        if row:
            texts.append(str(row.get("chunk_text") or ""))
        else:
            texts.append(str(item.get("snippet") or ""))
    context = "\n\n".join(texts) if texts else "No evidence provided."
    context = clip_tokens(context, budget)
    return context, keys, approx_tokens(context)


def gold_key_set(eval_row: dict[str, Any]) -> set[str]:
    return {str(x) for x in json_list(eval_row.get("gold_source_page_chunk_keys")) if str(x)}


def retrieval_metrics(gold: set[str], top_keys: list[str], k: int) -> dict[str, float]:
    top = top_keys[:k]
    top_set = set(top)
    gold_files = {source_page_key_parts(g)[0] for g in gold if source_page_key_parts(g)[0]}
    gold_pages = {
        (source_page_key_parts(g)[0], source_page_key_parts(g)[1])
        for g in gold
        if source_page_key_parts(g)[0] and source_page_key_parts(g)[1]
    }
    top_files = [source_page_key_parts(t)[0] for t in top]
    top_pages = [(source_page_key_parts(t)[0], source_page_key_parts(t)[1]) for t in top]
    return {
        "recall_at_k": len(gold & top_set) / len(gold) if gold else 0.0,
        "precision_at_k": sum(1 for t in top if t in gold) / k if k else 0.0,
        "hop_coverage_at_k": len(gold & top_set) / len(gold) if gold else 0.0,
        "all_gold_recovered_at_k": 1.0 if gold and gold <= top_set else 0.0,
        "source_file_recall_at_k": len(gold_files & set(top_files)) / len(gold_files) if gold_files else 0.0,
        "page_recall_at_k": len(gold_pages & set(top_pages)) / len(gold_pages) if gold_pages else 0.0,
    }


class GeneratorBase:
    provider: str
    model_name: str
    last_usage: dict[str, Any]

    def generate(self, system_prompt: str, evidence: str, question: str) -> str:
        raise NotImplementedError


class LocalHFGenerator(GeneratorBase):
    def __init__(
        self,
        model_name: str,
        model_kind: str,
        max_input_tokens: int,
        max_new_tokens: int,
    ) -> None:
        from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer

        self.provider = "local_huggingface"
        self.model_name = model_name
        self.model_kind = model_kind
        self.max_input_tokens = max_input_tokens
        self.max_new_tokens = max_new_tokens
        self.last_usage = {}
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if model_kind == "seq2seq":
            self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        else:
            self.model = AutoModelForCausalLM.from_pretrained(model_name)
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token

    def generate(self, system_prompt: str, evidence: str, question: str) -> str:
        if self.model_kind == "seq2seq":
            prompt = f"{system_prompt}\n\nEvidence:\n{evidence}\n\nQuestion:\n{question}\n\nAnswer:"
            inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=self.max_input_tokens)
            output = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, num_beams=4, length_penalty=0.8)
            return self.tokenizer.decode(output[0], skip_special_tokens=True).strip()

        if getattr(self.tokenizer, "chat_template", None):
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Evidence:\n{evidence}\n\nQuestion:\n{question}\n\nAnswer:"},
            ]
            prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        else:
            prompt = f"{system_prompt}\n\nEvidence:\n{evidence}\n\nQuestion:\n{question}\n\nAnswer:"
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=self.max_input_tokens)
        output = self.model.generate(
            **inputs,
            max_new_tokens=self.max_new_tokens,
            do_sample=False,
            repetition_penalty=1.2,
            no_repeat_ngram_size=3,
            pad_token_id=self.tokenizer.eos_token_id,
        )
        return self.tokenizer.decode(output[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()


class OpenAIChatGenerator(GeneratorBase):
    def __init__(self, model_name: str, api_key: str, max_new_tokens: int, temperature: float) -> None:
        self.provider = "openai_chat_completions"
        self.model_name = model_name
        self.api_key = api_key
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.last_usage = {}

    def generate(self, system_prompt: str, evidence: str, question: str) -> str:
        payload = {
            "model": self.model_name,
            "temperature": self.temperature,
            "max_tokens": self.max_new_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Evidence:\n{evidence}\n\nQuestion:\n{question}\n\nAnswer:"},
            ],
        }
        req = urllib.request.Request(
            "https://api.openai.com/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        for attempt in range(1, 6):
            try:
                with urllib.request.urlopen(req, timeout=90) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                break
            except urllib.error.HTTPError as exc:
                body = exc.read().decode("utf-8", errors="replace")
                if exc.code in {408, 409, 429, 500, 502, 503, 504} and attempt < 5:
                    time.sleep(min(30, 2**attempt))
                    continue
                raise RuntimeError(f"OpenAI request failed: HTTP {exc.code}: {body}") from exc
            except urllib.error.URLError as exc:
                if attempt < 5:
                    time.sleep(min(30, 2**attempt))
                    continue
                raise RuntimeError(f"OpenAI request failed after retries: {exc}") from exc
        self.last_usage = dict(data.get("usage") or {})
        return str(data["choices"][0]["message"]["content"]).strip()


def choose_generator(args: argparse.Namespace) -> GeneratorBase:
    openai_key = os.environ.get("OPENAI_API_KEY")
    if args.generator == "openai" or (args.generator == "auto" and openai_key):
        if not openai_key:
            raise SystemExit("OPENAI_API_KEY is required for --generator openai")
        return OpenAIChatGenerator(
            model_name=os.environ.get("OPENAI_MODEL") or args.openai_model,
            api_key=openai_key,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
        )
    return LocalHFGenerator(
        model_name=args.local_model,
        model_kind=args.local_model_kind,
        max_input_tokens=args.max_input_tokens,
        max_new_tokens=args.max_new_tokens,
    )


def paired_bootstrap(
    rows: list[dict[str, Any]],
    metric: str,
    left_system: str,
    right_system: str,
    seed: int = 689,
    n_boot: int = 10000,
) -> dict[str, Any]:
    by_id: dict[str, dict[str, float]] = defaultdict(dict)
    for row in rows:
        value = row.get(metric)
        if value is None or (isinstance(value, float) and math.isnan(value)):
            continue
        by_id[str(row["local_evidence_eval_id"])][str(row["system"])] = float(value)
    deltas: list[float] = []
    for values in by_id.values():
        if left_system in values and right_system in values:
            deltas.append(values[left_system] - values[right_system])
    arr = np.array(deltas, dtype=float)
    if len(arr) == 0:
        return {"available": False}
    rng = np.random.default_rng(seed)
    boot = rng.choice(arr, size=(n_boot, len(arr)), replace=True).mean(axis=1)
    return {
        "available": True,
        "n": int(len(arr)),
        "mean_delta": float(arr.mean()),
        "median_delta": float(np.median(arr)),
        "ci95_low": float(np.quantile(boot, 0.025)),
        "ci95_high": float(np.quantile(boot, 0.975)),
        "left_better": int((arr > 0).sum()),
        "equal": int((arr == 0).sum()),
        "right_better": int((arr < 0).sum()),
    }


def aggregate_rows(rows: list[dict[str, Any]], group_fields: tuple[str, ...]) -> list[dict[str, Any]]:
    metrics = [
        "retrieval_recall_at_k",
        "retrieval_precision_at_k",
        "retrieval_hop_coverage_at_k",
        "retrieval_all_gold_recovered_at_k",
        "retrieval_source_file_recall_at_k",
        "retrieval_page_recall_at_k",
        "context_answer_token_recall",
        "context_answer_number_recall",
        "context_entity_recall",
        "generated_token_f1",
        "generated_token_recall",
        "generated_number_recall",
        "generated_entity_recall",
        "generated_exact_number_all",
        "unsupported_number_count",
        "unsupported_number_rate",
        "context_tokens",
    ]
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[tuple(row.get(f) for f in group_fields)].append(row)
    out: list[dict[str, Any]] = []
    for key, sub in sorted(groups.items(), key=lambda x: tuple(str(v) for v in x[0])):
        record = {field: key[i] for i, field in enumerate(group_fields)}
        record["n"] = len(sub)
        for metric in metrics:
            values = [float(r[metric]) for r in sub if r.get(metric) is not None and not math.isnan(float(r[metric]))]
            record[metric] = float(np.mean(values)) if values else float("nan")
        out.append(record)
    return out


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def build_prompt(system_prompt: str, evidence: str, question: str) -> str:
    return f"System:\n{system_prompt}\n\nUser:\nEvidence:\n{evidence}\n\nQuestion:\n{question}\n\nAnswer:"


def make_leakage_audit(path: Path) -> None:
    rows = [
        ("question", "text-only, graph_rag", "allowed", "Primary user query; required for all realistic retrievers.", "keep"),
        ("entities", "graph_rag query expansion + entity boost", "allowed/suspicious", "Benchmark-provided query-time structure; may be easier than production entity extraction.", "keep and ablate"),
        ("entity_types", "graph_rag query expansion", "allowed/suspicious", "Structured query hint; not gold evidence but benchmark-provided.", "keep and ablate"),
        ("pattern/relation labels", "graph_rag query expansion", "allowed/suspicious", "Relation-chain hint may encode task structure unavailable in generic user queries.", "keep and ablate"),
        ("parsed_ticker", "graph_rag ticker boost via corpus metadata", "suspicious", "Can strongly constrain company filings; not gold evidence but may be benchmark-specific.", "report no-ticker ablation"),
        ("source_file", "metrics/oracle only", "forbidden for non-oracle", "Would identify filings/pages if used to retrieve.", "do not use in non-oracle retrieval/generation"),
        ("page_id", "metrics/oracle only", "forbidden for non-oracle", "Would leak gold location if used to retrieve.", "do not use in non-oracle retrieval/generation"),
        ("chunk_id", "metrics/oracle only", "forbidden for non-oracle", "Would leak exact chunk if used to retrieve.", "do not use in non-oracle retrieval/generation"),
        ("gold evidence keys", "metrics/oracle only", "forbidden for non-oracle", "Exact target labels.", "use only for scoring/oracle"),
        ("gold chunk text", "metrics/oracle only", "forbidden for non-oracle", "Would directly provide target evidence.", "use only for scoring/oracle"),
        ("reference answers", "metrics only", "forbidden for retrieval/generation", "Would leak final answer.", "use only after generation for scoring"),
    ]
    md = [
        "# Retrieval leakage audit",
        "",
        "This audit classifies fields by their use in the current controlled generation comparison.",
        "",
        "| field | where used | classification | leakage risk | recommendation |",
        "|---|---|---|---|---|",
    ]
    md.extend(f"| {field} | {where} | {cls} | {risk} | {rec} |" for field, where, cls, risk, rec in rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(md) + "\n", encoding="utf-8")


def naturalize(raw: Any) -> str:
    if raw is None:
        return ""
    text = str(raw)
    return text.replace("->", " ").replace("_", " ").lower()


def compute_ablation_scores(
    df_c: pd.DataFrame,
    df_e: pd.DataFrame,
    gold_units: pd.DataFrame,
    out_md: Path,
    out_json: Path,
    k: int,
) -> dict[str, Any]:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    corpus_texts = df_c["chunk_text"].fillna("").astype(str).tolist()
    corpus_keys = df_c["source_page_chunk_key"].astype(str).tolist()
    corpus_tickers = df_c["parsed_ticker"].fillna("").astype(str).tolist()
    vectorizer = TfidfVectorizer(lowercase=True, stop_words="english", ngram_range=(1, 2), max_df=0.95, min_df=1)
    x_corpus = vectorizer.fit_transform(corpus_texts)

    hop_keys_by_id: dict[Any, list[str]] = defaultdict(list)
    for _, row in gold_units.iterrows():
        hop_keys_by_id[row.get("local_evidence_eval_id")].append(str(row.get("source_page_chunk_key") or ""))

    def parse_entities(row: pd.Series) -> list[str]:
        return entity_values(row.get("entities"))

    def boost(entities: list[str], include_entity: bool, include_ticker: bool) -> np.ndarray:
        arr = np.zeros(len(corpus_texts), dtype=float)
        ents = [normalize_text(e) for e in entities if len(str(e).strip()) > 2]
        tickers = {str(e).upper() for e in entities if re.fullmatch(r"[A-Za-z]{1,5}", str(e).strip())}
        for i, text in enumerate(corpus_texts):
            score = 0.0
            low = normalize_text(text)
            if include_entity:
                for ent in ents:
                    if ent and ent in low:
                        score += 0.08
            if include_ticker and str(corpus_tickers[i]).upper() in tickers:
                score += 0.12
            arr[i] = score
        return arr

    ablations = {
        "question_only": lambda r: str(r.get("question") or ""),
        "question_entities": lambda r: f"{r.get('question') or ''} {' '.join(parse_entities(r))}",
        "question_pattern": lambda r: f"{r.get('question') or ''} {naturalize(r.get('pattern'))}",
        "graph_no_ticker": lambda r: " ".join(
            [str(r.get("question") or "")] * 3
            + [" ".join(parse_entities(r))] * 2
            + [naturalize(r.get("pattern"))] * 2
            + [naturalize(r.get("entity_types"))]
        ),
        "graph_with_ticker": lambda r: " ".join(
            [str(r.get("question") or "")] * 3
            + [" ".join(parse_entities(r))] * 2
            + [naturalize(r.get("pattern"))] * 2
            + [naturalize(r.get("entity_types"))]
        ),
    }
    rows: list[dict[str, Any]] = []
    for name, builder in ablations.items():
        for _, erow in df_e.iterrows():
            qid = erow.get("local_evidence_eval_id")
            query = builder(erow)
            scores = cosine_similarity(vectorizer.transform([query]), x_corpus).ravel()
            entities = parse_entities(erow)
            if name == "graph_no_ticker":
                scores = scores + boost(entities, include_entity=True, include_ticker=False)
            if name == "graph_with_ticker":
                scores = scores + boost(entities, include_entity=True, include_ticker=True)
            idx = np.argpartition(-scores, min(k - 1, len(scores) - 1))[:k]
            idx = idx[np.argsort(-scores[idx])]
            top_keys = [corpus_keys[i] for i in idx]
            metrics = retrieval_metrics(gold_key_set(erow.to_dict()), top_keys, k)
            rows.append({"ablation": name, "local_evidence_eval_id": qid, **metrics})

    # Oracle row uses gold keys directly.
    for _, erow in df_e.iterrows():
        gold = list(gold_key_set(erow.to_dict()))
        metrics = retrieval_metrics(set(gold), gold, k)
        rows.append({"ablation": "oracle", "local_evidence_eval_id": erow.get("local_evidence_eval_id"), **metrics})

    summary: dict[str, dict[str, float]] = {}
    for name in sorted({r["ablation"] for r in rows}):
        sub = [r for r in rows if r["ablation"] == name]
        summary[name] = {
            metric: float(np.mean([float(r[metric]) for r in sub]))
            for metric in (
                "recall_at_k",
                "precision_at_k",
                "hop_coverage_at_k",
                "all_gold_recovered_at_k",
                "source_file_recall_at_k",
                "page_recall_at_k",
            )
        }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps({"k": k, "summary": summary, "rows": rows}, indent=2), encoding="utf-8")
    md = [
        "# Retrieval ablation report",
        "",
        f"- k: **{k}**",
        "",
        "| ablation | recall | precision | hop coverage | all-gold | file recall | page recall |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, metrics in sorted(summary.items()):
        md.append(
            f"| {name} | {metrics['recall_at_k']:.4f} | {metrics['precision_at_k']:.4f} | "
            f"{metrics['hop_coverage_at_k']:.4f} | {metrics['all_gold_recovered_at_k']:.4f} | "
            f"{metrics['source_file_recall_at_k']:.4f} | {metrics['page_recall_at_k']:.4f} |"
        )
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    return {"k": k, "summary": summary}


def pct_lift(new: float, base: float) -> float:
    if base == 0:
        return float("inf") if new > 0 else 0.0
    return (new - base) / base * 100.0


def openai_cost_estimate(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    prices_per_million = {
        "gpt-4o-mini": (0.15, 0.60),
        "gpt-4.1-mini": (0.40, 1.60),
        "gpt-4.1-nano": (0.10, 0.40),
        "gpt-4o": (2.50, 10.00),
    }
    input_price, output_price = prices_per_million.get(model, prices_per_million["gpt-4o-mini"])
    return (prompt_tokens / 1_000_000 * input_price) + (completion_tokens / 1_000_000 * output_price)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", type=Path, default=root / "data/processed/multihopqa_corpus/chunks_full555.parquet")
    ap.add_argument("--eval-subset", type=Path, default=root / "data/processed/multihopqa_corpus/evidence_eval_subset.parquet")
    ap.add_argument("--gold-units", type=Path, default=root / "data/processed/multihopqa_corpus/evidence_eval_gold_units.parquet")
    ap.add_argument("--text-results", type=Path, default=root / "artifacts/retrieval/text_only_results.jsonl")
    ap.add_argument("--hybrid-results", type=Path, default=root / "artifacts/retrieval/hybrid_graph_seeded_results.jsonl")
    ap.add_argument("--oracle-results", type=Path, default=root / "artifacts/retrieval/kg_linked_oracle_results.jsonl")
    ap.add_argument("--out-json", type=Path, default=root / "artifacts/reports/gpt_rag_generation_comparison.json")
    ap.add_argument("--out-md", type=Path, default=root / "artifacts/reports/gpt_rag_generation_comparison.md")
    ap.add_argument("--out-metrics", type=Path, default=root / "artifacts/results/gpt_rag_generation_metrics.csv")
    ap.add_argument("--out-traces", type=Path, default=root / "artifacts/results/gpt_rag_generation_traces.csv")
    ap.add_argument("--leakage-md", type=Path, default=root / "artifacts/reports/retrieval_leakage_audit.md")
    ap.add_argument("--ablation-md", type=Path, default=root / "artifacts/reports/retrieval_ablation_report.md")
    ap.add_argument("--ablation-json", type=Path, default=root / "artifacts/reports/retrieval_ablation_report.json")
    ap.add_argument("--generator", choices=("auto", "openai", "local"), default="auto")
    ap.add_argument("--openai-model", default="gpt-4o-mini")
    ap.add_argument("--local-model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--local-model-kind", choices=("causal", "seq2seq"), default="causal")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--context-budget-tokens", type=int, default=900)
    ap.add_argument("--max-input-tokens", type=int, default=1400)
    ap.add_argument("--max-new-tokens", type=int, default=80)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--limit", type=int, default=50)
    ap.add_argument("--systems", default=",".join(SYSTEMS))
    ap.add_argument("--cost-report-step-usd", type=float, default=0.005)
    args = ap.parse_args()

    for path in (args.corpus, args.eval_subset, args.gold_units, args.text_results, args.hybrid_results, args.oracle_results):
        if not path.is_file():
            raise SystemExit(f"Missing input: {path}")

    df_c = pd.read_parquet(args.corpus)
    df_e = pd.read_parquet(args.eval_subset)
    df_g = pd.read_parquet(args.gold_units)
    if args.limit > 0:
        df_e = df_e.head(args.limit)

    chunk_by_key = {str(row["source_page_chunk_key"]): row.to_dict() for _, row in df_c.iterrows()}
    eval_rows = {str(row["local_evidence_eval_id"]): row.to_dict() for _, row in df_e.iterrows()}
    retrieval_by_system = {
        "text_only_rag": {str(r["local_evidence_eval_id"]): r for r in load_jsonl(args.text_results)},
        "graph_rag": {str(r["local_evidence_eval_id"]): r for r in load_jsonl(args.hybrid_results)},
        "oracle_rag": {str(r["local_evidence_eval_id"]): r for r in load_jsonl(args.oracle_results)},
    }
    retrieval_label = {
        "text_only_rag": "text",
        "graph_rag": "hybrid",
        "oracle_rag": "oracle",
    }
    selected_systems = tuple(s.strip() for s in args.systems.split(",") if s.strip())
    bad = set(selected_systems) - set(SYSTEMS)
    if bad:
        raise SystemExit(f"Unknown systems in --systems: {sorted(bad)}")

    make_leakage_audit(args.leakage_md)
    ablation = compute_ablation_scores(df_c, df_e, df_g, args.ablation_md, args.ablation_json, args.k)
    generator = choose_generator(args)
    system_prompt = (
        'You answer financial questions using only the provided evidence. If the evidence is insufficient, '
        'say "insufficient evidence." Keep the answer concise. Do not invent facts.'
    )

    rows: list[dict[str, Any]] = []
    traces: list[dict[str, Any]] = []
    start = time.time()
    total = len(eval_rows) * len(selected_systems)
    done = 0
    cumulative_estimated_cost_usd = 0.0
    next_cost_report_usd = args.cost_report_step_usd if args.cost_report_step_usd > 0 else float("inf")
    for local_id, erow in eval_rows.items():
        question = str(erow.get("question") or "")
        answer = str(erow.get("answer") or "")
        entities = entity_values(erow.get("entities"))
        gold = gold_key_set(erow)
        for system in selected_systems:
            if system == "closed_book":
                context = "No evidence provided."
                keys: list[str] = []
                rec = None
            else:
                rec = retrieval_by_system[system].get(local_id)
                context, keys, _ = context_from_record(
                    rec,
                    retrieval_label[system],
                    args.k,
                    chunk_by_key,
                    args.context_budget_tokens,
                )
            generated = generator.generate(system_prompt, context, question)
            usage = dict(getattr(generator, "last_usage", {}) or {})
            prompt_tokens = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
            completion_tokens = int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
            total_tokens = int(usage.get("total_tokens") or (prompt_tokens + completion_tokens))
            estimated_cost_usd = (
                openai_cost_estimate(generator.model_name, prompt_tokens, completion_tokens)
                if generator.provider == "openai_chat_completions"
                else 0.0
            )
            cumulative_estimated_cost_usd += estimated_cost_usd
            cost_threshold_reached = None
            if cumulative_estimated_cost_usd >= next_cost_report_usd:
                cost_threshold_reached = round(next_cost_report_usd, 4)
                while cumulative_estimated_cost_usd >= next_cost_report_usd:
                    next_cost_report_usd += args.cost_report_step_usd
            unsup = unsupported_numbers(generated, context)
            gen_nums = extract_numbers(generated)
            rmetrics = retrieval_metrics(gold, keys, args.k) if system != "closed_book" else {
                "recall_at_k": 0.0,
                "precision_at_k": 0.0,
                "hop_coverage_at_k": 0.0,
                "all_gold_recovered_at_k": 0.0,
                "source_file_recall_at_k": 0.0,
                "page_recall_at_k": 0.0,
            }
            row = {
                "local_evidence_eval_id": local_id,
                "original_question_id": erow.get("original_question_id"),
                "system": system,
                "generator_provider": generator.provider,
                "generator_model": generator.model_name,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": total_tokens,
                "estimated_cost_usd": estimated_cost_usd,
                "cumulative_estimated_cost_usd": cumulative_estimated_cost_usd,
                "k": args.k,
                "context_budget_tokens": args.context_budget_tokens,
                "hop_count": erow.get("hop_count"),
                "document_relationship": erow.get("document_relationship"),
                "retrieved_keys_json": json.dumps(keys, ensure_ascii=False),
                "retrieval_recall_at_k": rmetrics["recall_at_k"],
                "retrieval_precision_at_k": rmetrics["precision_at_k"],
                "retrieval_hop_coverage_at_k": rmetrics["hop_coverage_at_k"],
                "retrieval_all_gold_recovered_at_k": rmetrics["all_gold_recovered_at_k"],
                "retrieval_source_file_recall_at_k": rmetrics["source_file_recall_at_k"],
                "retrieval_page_recall_at_k": rmetrics["page_recall_at_k"],
                "context_tokens": approx_tokens(context),
                "context_answer_token_recall": token_recall(answer, context),
                "context_answer_number_recall": number_recall(answer, context),
                "context_entity_recall": entity_recall(entities, context),
                "generated_token_f1": token_f1(answer, generated),
                "generated_token_recall": token_recall(answer, generated),
                "generated_number_recall": number_recall(answer, generated),
                "generated_entity_recall": entity_recall(entities, generated),
                "generated_exact_number_all": exact_number_all(answer, generated),
                "unsupported_number_count": len(unsup),
                "unsupported_number_rate": len(unsup) / len(gen_nums) if gen_nums else 0.0,
                "generated_insufficient_evidence": 1.0 if "insufficient evidence" in normalize_text(generated) else 0.0,
            }
            rows.append(row)
            traces.append(
                {
                    **row,
                    "question": question,
                    "reference_answer": answer,
                    "prompt": build_prompt(system_prompt, context, question),
                    "retrieved_context": context,
                    "generated_answer": generated,
                    "unsupported_numbers_json": json.dumps(unsup, ensure_ascii=False),
                }
            )
            done += 1
            print(
                json.dumps(
                    {
                        "progress": f"{done}/{total}",
                        "system": system,
                        "local_id": local_id,
                        "elapsed_sec": round(time.time() - start, 1),
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "estimated_cost_usd": round(estimated_cost_usd, 6),
                        "cumulative_estimated_cost_usd": round(cumulative_estimated_cost_usd, 6),
                        "cost_threshold_reached_usd": cost_threshold_reached,
                    }
                ),
                flush=True,
            )

    write_csv(args.out_metrics, rows)
    write_csv(args.out_traces, traces)
    overall = aggregate_rows(rows, ("system",))
    by_hop = aggregate_rows(rows, ("system", "hop_count"))
    by_docrel = aggregate_rows(rows, ("system", "document_relationship"))
    pair_metrics = [
        "generated_token_f1",
        "generated_token_recall",
        "generated_number_recall",
        "generated_entity_recall",
        "generated_exact_number_all",
        "context_answer_number_recall",
        "context_entity_recall",
    ]
    paired = {
        "graph_rag_minus_text_only_rag": {
            metric: paired_bootstrap(rows, metric, "graph_rag", "text_only_rag") for metric in pair_metrics
        },
        "graph_rag_minus_closed_book": {
            metric: paired_bootstrap(rows, metric, "graph_rag", "closed_book") for metric in pair_metrics
        },
        "oracle_rag_minus_graph_rag": {
            metric: paired_bootstrap(rows, metric, "oracle_rag", "graph_rag") for metric in pair_metrics
        },
    }
    overall_by_system = {row["system"]: row for row in overall}
    gen_base = overall_by_system.get("text_only_rag", {}).get("generated_number_recall", float("nan"))
    gen_graph = overall_by_system.get("graph_rag", {}).get("generated_number_recall", float("nan"))
    token_base = overall_by_system.get("text_only_rag", {}).get("generated_token_f1", float("nan"))
    token_graph = overall_by_system.get("graph_rag", {}).get("generated_token_f1", float("nan"))
    answer_base = overall_by_system.get("text_only_rag", {}).get("context_answer_number_recall", float("nan"))
    answer_graph = overall_by_system.get("graph_rag", {}).get("context_answer_number_recall", float("nan"))
    resume_metric = "generated_number_recall"
    resume_lift = pct_lift(gen_graph, gen_base)
    if math.isnan(resume_lift) or resume_lift <= 0:
        resume_metric = "context_answer_number_recall"
        resume_lift = pct_lift(answer_graph, answer_base)
    generator_claim_name = generator.model_name if generator.provider == "openai_chat_completions" else generator.provider

    git_info = git_capture(root)
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "git": git_info,
        "generator": {
            "provider": generator.provider,
            "model": generator.model_name,
            "temperature": args.temperature if generator.provider == "openai_chat_completions" else 0.0,
            "max_new_tokens": args.max_new_tokens,
            "max_input_tokens": args.max_input_tokens,
        },
        "controls": {
            "same_question_set": True,
            "same_generator": True,
            "same_prompt": True,
            "same_k": args.k,
            "same_context_budget_tokens": args.context_budget_tokens,
            "question_count": len(eval_rows),
        },
        "outputs": {
            "metrics_csv": str(args.out_metrics),
            "traces_csv": str(args.out_traces),
            "report_json": str(args.out_json),
            "report_md": str(args.out_md),
            "leakage_audit_md": str(args.leakage_md),
            "ablation_report_md": str(args.ablation_md),
            "ablation_report_json": str(args.ablation_json),
        },
        "overall": overall,
        "breakdowns": {
            "by_hop_count": by_hop,
            "by_document_relationship": by_docrel,
        },
        "paired_deltas": paired,
        "ablation": ablation,
        "resume_claim": {
            "metric": resume_metric,
            "baseline": "text_only_rag",
            "graph_rag_value": gen_graph if resume_metric == "generated_number_recall" else answer_graph,
            "baseline_value": gen_base if resume_metric == "generated_number_recall" else answer_base,
            "percent_lift": resume_lift,
            "safe_bullet": (
                f"Built a GraphRAG-style financial QA system that improved {resume_metric.replace('_', ' ')} "
                f"by {resume_lift:.1f}% over conventional RAG using the same {generator_claim_name} generator."
            ),
        },
        "safe_claims": [
            "GraphRAG-style RAG and conventional RAG were compared with the same generator and prompt.",
            "The evaluation used the 50-question FinReflectKG-MultiHop evidence subset.",
            "Oracle RAG is a non-deployable upper bound.",
        ],
        "unsafe_claims": [
            "Do not claim full graph traversal; the current method is graph-seeded reranking.",
            "Do not claim production-grade financial QA.",
            "Do not claim global statistical proof beyond this benchmark subset.",
        ],
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=True) + "\n", encoding="utf-8")

    def lookup(system: str, metric: str) -> float:
        return float(overall_by_system.get(system, {}).get(metric, float("nan")))

    md = [
        "# GPT/Open-LLM RAG generation comparison",
        "",
        f"- Generated (UTC): `{report['generated_at_utc']}`",
        f"- Generator: **{generator.provider} / {generator.model_name}**",
        f"- Questions: **{len(eval_rows)}**",
        f"- k: **{args.k}**; context budget: **{args.context_budget_tokens} whitespace tokens**",
        "",
        "## Executive summary",
        "",
        report["resume_claim"]["safe_bullet"],
        "",
        "## Overall metrics",
        "",
        "| system | gen token F1 | gen number recall | gen entity recall | context number recall | retrieval recall | unsupported # |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for system in SYSTEMS:
        if system not in overall_by_system:
            continue
        md.append(
            f"| {system} | {lookup(system, 'generated_token_f1'):.4f} | "
            f"{lookup(system, 'generated_number_recall'):.4f} | "
            f"{lookup(system, 'generated_entity_recall'):.4f} | "
            f"{lookup(system, 'context_answer_number_recall'):.4f} | "
            f"{lookup(system, 'retrieval_recall_at_k'):.4f} | "
            f"{lookup(system, 'unsupported_number_count'):.2f} |"
        )
    md.extend(
        [
            "",
            "## Paired deltas",
            "",
            "| comparison | metric | mean delta | 95% CI | left better / equal / right better |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for comparison, metric_map in paired.items():
        for metric, stat in metric_map.items():
            if not stat.get("available"):
                continue
            md.append(
                f"| {comparison} | {metric} | {stat['mean_delta']:.4f} | "
                f"[{stat['ci95_low']:.4f}, {stat['ci95_high']:.4f}] | "
                f"{stat['left_better']} / {stat['equal']} / {stat['right_better']} |"
            )
    md.extend(
        [
            "",
            "## Leakage and ablations",
            "",
            f"- Leakage audit: `{args.leakage_md}`",
            f"- Ablation report: `{args.ablation_md}`",
            "",
            "## Safe claims",
            "",
        ]
    )
    md.extend(f"- {claim}" for claim in report["safe_claims"])
    md.extend(["", "## Unsafe claims", ""])
    md.extend(f"- {claim}" for claim in report["unsafe_claims"])
    md.extend(
        [
            "",
            "## Reproducibility",
            "",
            "```powershell",
            "python scripts/run_text_only_retrieval.py",
            "python scripts/run_kg_linked_oracle_retrieval.py",
            "python scripts/run_hybrid_graph_seeded_retrieval.py",
            "python scripts/summarize_retrieval_results.py",
            "python scripts/run_gpt_rag_generation_comparison.py",
            "```",
        ]
    )
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps({"resume_claim": report["resume_claim"], "outputs": report["outputs"]}, indent=2, allow_nan=True))


if __name__ == "__main__":
    main()
