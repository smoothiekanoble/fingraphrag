#!/usr/bin/env python3
"""
FinReflectKG-MultiHop–inspired two-stage pilot QA workflow (2024 slice).

Stage 1 — build prompt packets for external LLM generation (no LLM call here):
    python scripts/generate_pilot_questions_2024.py --mode build-prompt-packets

Stage 2 — after you create artifacts/eval/pilot_questions_generated_raw.json from those packets:
    python scripts/generate_pilot_questions_2024.py --mode validate-generated

Constraints: 2-hop only, intra_source_file / intra_ticker only; no cross_ticker, no 3-hop.
Does not modify raw candidate_paths_*.parquet. Does not run retrieval, embeddings, or eval.

See PROJECT_CHARTER.md (Pilot QA generation) for workflow notes.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

def _require(name: str):
    try:
        return __import__(name)
    except ImportError as exc:
        raise SystemExit(f"Missing dependency '{name}'. Install and re-run.") from exc


duckdb = _require("duckdb")

# --- Shared heuristics (pilot selection only; not raw KG mutations) ---

NOISY_RELATIONS = frozenset(
    {"us", "face", "include", "record", "served_at", "regulates", "introduces", "increase"}
)

GENERIC_MIDDLE_SUBSTRINGS = [
    "corporate",
    "operating revenue",
    "operating revenues",
    "aoci",
    "accumulated other comprehensive",
    "level 2",
    "level 3",
    "cybersecurity",
    "kpmg",
    "deloitte",
    "ernst",
    "pwc",
    "registrant",
    "our customers",
    "supplier",
    "suppliers",
    "distributor",
    "distributors",
    "the company",
    "management",
    "table of contents",
    "consumer",
    "technology",
    "international",
    "u.s. government",
    "chief information",
]

PREFERRED_PATTERNS = frozenset(
    {
        "depends_on|impacted_by",
        "depends_on|subject_to",
        "operates_in|subject_to",
        "has_stake_in|acquires",
        "has_stake_in|issues",
        "has_stake_in|issue",
        "impacted_by|negatively_impacts",
    }
)

MIN_CHUNK_CHARS = 80
MIN_PACKETS = 20
MAX_PACKETS = 30
TARGET_ACCEPT = 10
ADVICE_BAN = re.compile(
    r"\b(buy|sell|short|long\s+the\s+stock|invest\s+now|strong\s+buy|"
    r"recommend\s+(buying|selling)|portfolio\s+allocation|"
    r"you\s+should\s+invest)\b",
    re.I,
)
KG_LEAK = re.compile(
    r"\b(subject_to|impacted_by|depends_on|has_stake_in|negatively_impacts|positively_impacts|"
    r"operates_in|complies_with)\b",
    re.I,
)


def sql_path(p: Path) -> str:
    return str(p.resolve()).replace("\\", "/")


def fetch_all(conn: Any, sql: str) -> list[dict[str, Any]]:
    cur = conn.execute(sql)
    cols = [d[0] for d in cur.description]
    return [{cols[i]: row[i] for i in range(len(cols))} for row in cur.fetchall()]


def fetch_one(conn: Any, sql: str) -> Any:
    rows = conn.execute(sql).fetchall()
    return rows[0][0] if rows else None


def normalize_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def norm_mentions_answer(answer: str, text1: str, text2: str) -> bool:
    comb = normalize_ws(text1) + " " + normalize_ws(text2)
    if not answer or not comb.strip():
        return False
    a = normalize_ws(answer)
    if len(a) <= 2:
        return a in comb
    toks = [t for t in re.split(r"[^a-z0-9.%]+", a) if len(t) >= 3 or re.search(r"\d", t)]
    if not toks:
        return a in comb
    return all(t in comb for t in toks)


def looks_table_like(text: str) -> bool:
    if not text or len(text) < 200:
        return False
    if text.count("|") >= 8:
        return True
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) < 6:
        return False
    short_num = sum(1 for ln in lines if len(ln) <= 40 and re.search(r"\d", ln))
    return short_num / max(len(lines), 1) > 0.55


def extract_snippet(text: str, needles: list[str], limit: int = 420) -> str:
    t = text or ""
    if not t.strip():
        return ""
    low = t.lower()
    best_i = 0
    for nd in needles:
        if not nd:
            continue
        i = low.find(nd.lower())
        if i != -1:
            best_i = max(0, i - 80)
            break
    return t[best_i : best_i + limit].strip() or t[:limit].strip()


def generic_middle_hit(name: str | None) -> bool:
    if not name:
        return True
    s = str(name).lower()
    return any(g in s for g in GENERIC_MIDDLE_SUBSTRINGS)


def is_trivial_loop(node_a: str, node_b: str, node_c: str, rel_1: str, rel_2: str) -> bool:
    def norm(x: str) -> str:
        return re.sub(r"[^a-z0-9]+", "", (x or "").lower())

    if norm(node_a) == norm(node_c) and norm(node_a):
        return True
    if norm(node_a) == norm(node_b) == norm(node_c):
        return True
    if rel_1 == "has_stake_in" and rel_2 == "has_stake_in":
        return True
    return False


def disclose_noise(pattern: str, rel_1: str, rel_2: str) -> bool:
    p = (pattern or "").lower()
    if p.count("discloses") >= 2:
        return True
    if "discloses" in (rel_1 or "").lower() or "discloses" in (rel_2 or "").lower():
        return True
    return False


def document_relationship(path_scope: str, sf1: str | None, sf2: str | None) -> str:
    if path_scope == "intra_source_file":
        return "intra_document"
    s1, s2 = (sf1 or "").strip(), (sf2 or "").strip()
    if s1 and s2 and s1 != s2:
        return "inter_document_same_company"
    return "intra_document"


def path_quality_sort_key(row: dict[str, Any]) -> tuple:
    bucket = row.get("qa_filter_bucket") or ""
    br = 0 if bucket == "strong_candidate" else 1
    pat = row.get("relationship_pattern") or ""
    pref = 0 if pat in PREFERRED_PATTERNS else 1
    gen_mid = int(row.get("generic_middle_hit") or 0)
    score = float(row.get("qa_candidate_score") or 0.0)
    mid_deg = row.get("middle_node_degree_joined")
    mid_pen = float(mid_deg) if mid_deg is not None else 9999.0
    return (br, pref, gen_mid, -score, mid_pen, str(row.get("path_id") or ""))


def path_support_notes(row: dict[str, Any]) -> str:
    """Why this path may support a multi-hop question (for LLM context; may cite internal relations)."""
    na, nb, nc = row.get("node_a"), row.get("node_b"), row.get("node_c")
    r1, r2 = row.get("rel_1"), row.get("rel_2")
    pat = row.get("relationship_pattern")
    scope = row.get("path_scope")
    return (
        f"Two-hop chain ({scope}): `{na}` —[{r1}]→ `{nb}` —[{r2}]→ `{nc}`. "
        f"Pattern `{pat}`. Evidence snippets come from two aligned chunks; the bridge `{nb}` "
        f"appears in both. A good question should require combining both passages (not answerable from one hop alone). "
        f"Prefer analyst-style prose; do not surface raw relation tokens like `{r1}`/`{r2}` in the final question."
    )


def build_evidence_pack(row: dict[str, Any], ct1: str, ct2: str) -> dict[str, Any]:
    node_a = str(row.get("node_a") or "").strip()
    node_b = str(row.get("node_b") or "").strip()
    node_c = str(row.get("node_c") or "").strip()
    rel_1 = str(row.get("rel_1") or "").strip()
    rel_2 = str(row.get("rel_2") or "").strip()
    ticker = str(row.get("ticker_e1") or row.get("tickers") or "").strip()
    year = int(row.get("year_e1") or 2024)
    sf1 = str(row.get("source_file_e1") or "")
    sf2 = str(row.get("source_file_e2") or "")

    sn1 = extract_snippet(ct1, [node_a, node_b])
    sn2 = extract_snippet(ct2, [node_b, node_c])

    hops = [
        {
            "hop_index": 1,
            "node_a": node_a,
            "relationship": rel_1,
            "node_b": node_b,
            "ticker": str(row.get("ticker_e1") or ticker),
            "year": int(row.get("year_e1") or year),
            "source_file": sf1,
            "page_id": str(row.get("page_id_e1") or ""),
            "chunk_id": str(row.get("chunk_id_e1") or ""),
            "triplet_id": str(row.get("triplet_id_1") or ""),
            "edge_id": str(row.get("edge_id_1") or ""),
            "chunk_key": str(row.get("chunk_key_1") or ""),
            "evidence_snippet": sn1,
        },
        {
            "hop_index": 2,
            "node_a": node_b,
            "relationship": rel_2,
            "node_b": node_c,
            "ticker": str(row.get("ticker_e2") or ticker),
            "year": int(row.get("year_e2") or year),
            "source_file": sf2,
            "page_id": str(row.get("page_id_e2") or ""),
            "chunk_id": str(row.get("chunk_id_e2") or ""),
            "triplet_id": str(row.get("triplet_id_2") or ""),
            "edge_id": str(row.get("edge_id_2") or ""),
            "chunk_key": str(row.get("chunk_key_2") or ""),
            "evidence_snippet": sn2,
        },
    ]

    return {
        "node_a": node_a,
        "rel_1": rel_1,
        "node_b": node_b,
        "rel_2": rel_2,
        "node_c": node_c,
        "relationship_pattern": str(row.get("relationship_pattern") or ""),
        "path_scope": str(row.get("path_scope") or ""),
        "candidate_answer": node_c,
        "hops": hops,
        "path_notes": path_support_notes(row),
    }


def build_generation_prompt(packet_id: str, pack: dict[str, Any]) -> str:
    schema = """{
  "packet_id": "<copy from this task>",
  "question": "<string>",
  "answer": "<string>",
  "reasoning_chain_summary": "<string>",
  "supporting_hops": ["<short strings explaining each hop in plain English>"],
  "why_multihop": "<string>",
  "grounding_notes": "<string>",
  "reject_if_not_good": false,
  "rejection_reason": ""
}"""
    pack_json = json.dumps(pack, indent=2, ensure_ascii=False)
    return f"""You are assisting with research QA over SEC 10-K filing excerpts aligned to FinReflectKG-style entity paths.

Task packet_id: {packet_id}

Evidence pack (JSON, grounded in filing chunks only):
{pack_json}

Instructions:
- Return EXACTLY ONE JSON object matching this shape (no markdown fences, no extra keys):
{schema}
- Write a natural, human-readable question in the voice of a financial analyst reviewing disclosures (not a graph engineer).
- Do NOT include raw knowledge-graph predicate tokens like subject_to, impacted_by, depends_on, has_stake_in unless they read naturally in ordinary English (prefer plain language).
- Do NOT leak the answer or near-verbatim answer phrases in the question.
- The question MUST require BOTH hops: answering from only one excerpt should be insufficient.
- The answer MUST be specific and directly supported by the combined evidence snippets only. No outside knowledge.
- If the path is too trivial, table-like, generic, incoherent, or unsupported by the snippets, set reject_if_not_good to true and explain in rejection_reason.
- Do NOT provide investment advice, trading recommendations, or stock pitches.
- Keep reasoning_chain_summary concise but explicitly tied to the two evidence snippets.

Output only the JSON object."""


def eligible_row(row: dict[str, Any], ct1: str, ct2: str) -> tuple[bool, str | None]:
    rel_1 = str(row.get("rel_1") or "").strip().lower()
    rel_2 = str(row.get("rel_2") or "").strip().lower()
    if rel_1 in NOISY_RELATIONS or rel_2 in NOISY_RELATIONS:
        return False, "noisy_relation"
    pat = str(row.get("relationship_pattern") or "")
    if disclose_noise(pat, rel_1, rel_2):
        return False, "disclose_pattern"
    if row.get("disclose_heavy_pattern") or row.get("has_noisy_relation"):
        return False, "filter_flag_noisy_or_disclose"

    node_a = str(row.get("node_a") or "").strip()
    node_b = str(row.get("node_b") or "").strip()
    node_c = str(row.get("node_c") or "").strip()
    if len(node_b) < 3:
        return False, "middle_too_short"
    if generic_middle_hit(node_b):
        return False, "generic_middle"
    if int(row.get("generic_middle_hit") or 0) != 0:
        return False, "generic_middle_flag"
    if is_trivial_loop(node_a, node_b, node_c, rel_1, rel_2):
        return False, "trivial_or_loop"

    if len(ct1.strip()) < MIN_CHUNK_CHARS or len(ct2.strip()) < MIN_CHUNK_CHARS:
        return False, "short_chunk"
    if looks_table_like(ct1) or looks_table_like(ct2):
        return False, "table_like_evidence"
    if not norm_mentions_answer(node_c, ct1, ct2):
        return False, "answer_not_in_evidence"

    nb = normalize_ws(node_b)
    if nb and (nb not in normalize_ws(ct1) or nb not in normalize_ws(ct2)):
        return False, "bridge_not_in_both_chunks"
    return True, None


def select_diverse_packets(
    scored_rows: list[tuple[tuple, dict[str, Any], str, str]],
    target: int,
) -> list[tuple[dict[str, Any], str, str]]:
    """Return up to `target` (row, ct1, ct2) with ticker/pattern diversity."""
    scored_rows = sorted(scored_rows, key=lambda x: x[0])
    picked: list[tuple[dict[str, Any], str, str]] = []
    ticker_counts: Counter[str] = Counter()
    seen_path: set[str] = set()
    seen_pat_tick: set[tuple[str, str]] = set()

    def key_ticker(r: dict[str, Any]) -> str:
        return str(r.get("ticker_e1") or r.get("tickers") or "UNK").strip()

    for _, row, ct1, ct2 in scored_rows:
        if len(picked) >= target:
            break
        ok, _ = eligible_row(row, ct1, ct2)
        if not ok:
            continue
        pid = str(row.get("path_id") or "")
        if not pid or pid in seen_path:
            continue
        t = key_ticker(row)
        if ticker_counts[t] >= 2 and len(picked) < max(MIN_PACKETS - 2, target - 3):
            continue
        pat = str(row.get("relationship_pattern") or "")
        if (pat, t) in seen_pat_tick and len(picked) < max(12, target - 5):
            continue
        seen_path.add(pid)
        ticker_counts[t] += 1
        seen_pat_tick.add((pat, t))
        picked.append((row, ct1, ct2))

    if len(picked) < target:
        for _, row, ct1, ct2 in scored_rows:
            if len(picked) >= target:
                break
            ok, _ = eligible_row(row, ct1, ct2)
            if not ok:
                continue
            pid = str(row.get("path_id") or "")
            if pid in seen_path:
                continue
            seen_path.add(pid)
            picked.append((row, ct1, ct2))
    return picked


def load_candidate_rows(candidates_pq: Path, chunks_pq: Path) -> list[dict[str, Any]]:
    pq_c, pq_h = sql_path(candidates_pq), sql_path(chunks_pq)
    conn = duckdb.connect()
    sql = f"""
    SELECT p.*, c1.chunk_text AS ct1, c2.chunk_text AS ct2
    FROM read_parquet('{pq_c}') p
    INNER JOIN read_parquet('{pq_h}') c1 ON p.chunk_key_1 = c1.chunk_key
    INNER JOIN read_parquet('{pq_h}') c2 ON p.chunk_key_2 = c2.chunk_key
    WHERE p.hop_count = 2
      AND p.path_scope IN ('intra_source_file', 'intra_ticker')
      AND p.path_scope IS DISTINCT FROM 'cross_ticker'
    """
    return fetch_all(conn, sql)


def git_project_meta(root: Path) -> dict[str, Any]:
    out: dict[str, Any] = {"branch": None, "toplevel": None, "error": None}
    try:
        out["branch"] = subprocess.check_output(
            ["git", "branch", "--show-current"], cwd=str(root), text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        out["error"] = str(e)
    try:
        out["toplevel"] = subprocess.check_output(
            ["git", "rev-parse", "--show-toplevel"], cwd=str(root), text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        pass
    return out


def is_yes_no_question(question: str) -> bool:
    q = (question or "").strip()
    if "?" not in q:
        return False
    stem = q.split("?", 1)[0].strip()
    return bool(
        re.match(
            r"^(Is|Are|Was|Were|Do|Does|Did|Will|Would|Can|Could|Should|Has|Have|If)\b",
            stem,
            re.I,
        )
    )


def reasoning_covers_both_hops(summary: str, pack: dict[str, Any]) -> bool:
    s = normalize_ws(summary or "")
    if len(s) < 25:
        return False
    terms = [
        normalize_ws(str(pack.get("node_a") or ""))[:24],
        normalize_ws(str(pack.get("node_b") or ""))[:24],
        normalize_ws(str(pack.get("node_c") or ""))[:24],
    ]
    terms = [t for t in terms if len(t) >= 3]
    hits = sum(1 for t in terms if t in s)
    if hits >= 2:
        return True
    if "first" in s and "second" in s:
        return True
    if "hop" in s and len(s) > 40:
        return True
    return False


def answer_not_leaked_in_question(question: str, answer: str) -> bool:
    qn = normalize_ws(question)
    an = normalize_ws(answer)
    if not an:
        return False
    if len(an) >= 4 and an in qn:
        return False
    # significant answer tokens
    toks = [t for t in re.split(r"[^a-z0-9.%]+", an) if len(t) >= 4]
    if len(toks) >= 2 and all(t in qn for t in toks):
        return False
    return True


def heuristic_rubric(
    question: str,
    answer: str,
    reasoning: str,
    grounding: str,
    pack: dict[str, Any],
    evidence1: str,
    evidence2: str,
) -> tuple[int, dict[str, int]]:
    """Score 0-50 with five 0-10 sub-scores."""
    q, a = question.strip(), answer.strip()
    rb: dict[str, int] = {}

    # financial_analyst_like
    fa = 5
    ql = q.lower()
    if any(x in ql for x in ("10-k", "10k", "filing", "annual", "sec", "disclosure", "report")):
        fa += 3
    if 60 <= len(q) <= 520:
        fa += 2
    if KG_LEAK.search(q):
        fa = max(0, fa - 6)
    rb["financial_analyst_like"] = max(0, min(10, fa))

    # multihop_fidelity
    mh = 4
    if reasoning_covers_both_hops(reasoning, pack):
        mh += 4
    if len(reasoning) > 50:
        mh += 2
    rb["multihop_fidelity"] = max(0, min(10, mh))

    # groundedness
    gr = 3
    if norm_mentions_answer(a, evidence1, evidence2):
        gr += 4
    if grounding and len(grounding.strip()) > 20:
        gr += 2
    if not norm_mentions_answer(a, evidence1, evidence2):
        gr = min(gr, 4)
    rb["groundedness"] = max(0, min(10, gr))

    # relevance_specificity
    rs = 4
    if len(a) >= 3 and len(a) < 200:
        rs += 3
    if a.lower() not in ("yes", "no", "n/a", "none"):
        rs += 2
    else:
        rs -= 4
    rb["relevance_specificity"] = max(0, min(10, rs))

    # clarity_naturalness
    cn = 5
    if "?" in q and q[0].isupper():
        cn += 2
    wc = len(q.split())
    if 12 <= wc <= 120:
        cn += 2
    if KG_LEAK.search(q):
        cn = max(0, cn - 5)
    rb["clarity_naturalness"] = max(0, min(10, cn))

    total = sum(rb.values())
    return total, rb


def build_path_data_from_pack(pack: dict[str, Any]) -> list[dict[str, Any]]:
    out = []
    for h in pack.get("hops") or []:
        idx = int(h.get("hop_index") or 0)
        if idx == 1:
            src, rel, tgt = h.get("node_a"), h.get("relationship"), h.get("node_b")
        else:
            src, rel, tgt = h.get("node_a"), h.get("relationship"), h.get("node_b")
        out.append(
            {
                "hop_index": idx,
                "source_node": src,
                "relationship": rel,
                "target_node": tgt,
                "triplet_id": h.get("triplet_id"),
                "edge_id": h.get("edge_id"),
                "chunk_key": h.get("chunk_key"),
                "ticker": h.get("ticker"),
                "year": h.get("year"),
                "source_file": h.get("source_file"),
                "page_id": h.get("page_id"),
                "chunk_id": h.get("chunk_id"),
                "evidence_snippet": h.get("evidence_snippet"),
            }
        )
    return out


def parse_generated_raw(path: Path) -> list[dict[str, Any]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and "items" in raw:
        return list(raw["items"])
    if isinstance(raw, list):
        return raw
    raise SystemExit(f"Unsupported JSON shape in {path}: expected list or {{'items': [...]}}")


def load_prompt_packets(path: Path) -> dict[str, dict[str, Any]]:
    by_id: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        pid = str(obj.get("packet_id") or "")
        if pid:
            by_id[pid] = obj
    return by_id


def cmd_build_prompt_packets(args: argparse.Namespace, root: Path) -> None:
    rows = load_candidate_rows(args.candidates, args.chunks)
    n_in = len(rows)
    skip_reasons: Counter[str] = Counter()
    scored: list[tuple[tuple, dict[str, Any], str, str]] = []
    for row in rows:
        ct1, ct2 = str(row.get("ct1") or ""), str(row.get("ct2") or "")
        ok, reason = eligible_row(row, ct1, ct2)
        if not ok:
            skip_reasons[reason or "unknown"] += 1
            continue
        scored.append((path_quality_sort_key(row), row, ct1, ct2))

    target = max(MIN_PACKETS, min(MAX_PACKETS, args.packet_count))
    selected = select_diverse_packets(scored, target)
    if len(selected) < MIN_PACKETS:
        print(
            f"WARNING: only {len(selected)} packets selected (goal {MIN_PACKETS}-{MAX_PACKETS}). "
            "Pool may be tight for downstream acceptance."
        )

    args.out_packets.parent.mkdir(parents=True, exist_ok=True)
    filter_ref = None
    if args.filter_report.is_file():
        try:
            filter_ref = json.loads(args.filter_report.read_text(encoding="utf-8")).get("generated_at_utc")
        except json.JSONDecodeError:
            filter_ref = "unreadable"

    lines_out = []
    for i, (row, ct1, ct2) in enumerate(selected, start=1):
        packet_id = f"pp_2024_{i:03d}_{uuid.uuid4().hex[:8]}"
        pack = build_evidence_pack(row, ct1, ct2)
        if filter_ref:
            pack["filter_report_ref_utc"] = filter_ref
        prompt = build_generation_prompt(packet_id, pack)
        rec = {"packet_id": packet_id, "path_id": str(row.get("path_id") or ""), "evidence_pack": pack, "generation_prompt": prompt}
        lines_out.append(json.dumps(rec, ensure_ascii=False) + "\n")

    args.out_packets.write_text("".join(lines_out), encoding="utf-8")

    git_m = git_project_meta(root)
    porcel = None
    try:
        porcel = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=str(root), text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        porcel = None
    meta = {
        "mode": "build-prompt-packets",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_branch": git_m.get("branch"),
        "git_toplevel": git_m.get("toplevel"),
        "working_tree_porcelain": porcel,
        "working_tree_clean": not porcel,
        "selection_criteria": (
            "2-hop only; path_scope intra_source_file or intra_ticker; chunk join; non-empty evidence; "
            "bridge in both snippets; answer tokens in combined evidence; diversity by ticker/pattern; "
            "20–30 packets (default 25)."
        ),
        "candidates_rows_joined": n_in,
        "eligible_after_heuristics": len(scored),
        "packets_written": len(selected),
        "packet_target": target,
        "skip_reasons": dict(skip_reasons.most_common()),
        "output_jsonl": str(args.out_packets),
    }
    print(json.dumps(meta, indent=2))
    print(f"Wrote {args.out_packets} ({len(selected)} packets)")


def cmd_validate_generated(args: argparse.Namespace, root: Path) -> None:
    if not args.generated_raw.is_file():
        raise SystemExit(f"Missing {args.generated_raw}. Produce it externally from prompt packets.")
    if not args.prompt_packets.is_file():
        raise SystemExit(f"Missing {args.prompt_packets}.")

    packets_by_line = load_prompt_packets(args.prompt_packets)
    path_by_packet = {pid: rec.get("path_id") for pid, rec in packets_by_line.items()}
    pack_evidence = {pid: rec.get("evidence_pack") for pid, rec in packets_by_line.items()}

    generated = parse_generated_raw(args.generated_raw)
    git_m = git_project_meta(root)

    validated: list[dict[str, Any]] = []
    rejection_counter: Counter[str] = Counter()
    summary_rows: list[dict[str, Any]] = []

    for g in generated:
        packet_id = str(g.get("packet_id") or "")
        pack = pack_evidence.get(packet_id)
        if not pack:
            rejection_counter["unknown_packet_id"] += 1
            summary_rows.append(
                {"packet_id": packet_id, "accepted": False, "reason": "unknown_packet_id", "score": None}
            )
            validated.append(
                {
                    "packet_id": packet_id,
                    "accepted": False,
                    "reason": "unknown_packet_id",
                    "heuristic_rubric_score": None,
                }
            )
            continue

        hops = pack.get("hops") or []
        ev1 = (hops[0].get("evidence_snippet") if len(hops) > 0 else "") or ""
        ev2 = (hops[1].get("evidence_snippet") if len(hops) > 1 else "") or ""

        question = str(g.get("question") or "").strip()
        answer = str(g.get("answer") or "").strip()
        reasoning = str(g.get("reasoning_chain_summary") or "").strip()
        grounding = str(g.get("grounding_notes") or "").strip()
        reject_flag = bool(g.get("reject_if_not_good"))

        hard_fail = None
        if reject_flag:
            hard_fail = "model_rejected"
        elif not question or not answer:
            hard_fail = "empty_q_or_a"
        elif not answer_not_leaked_in_question(question, answer):
            hard_fail = "answer_leaked_in_question"
        elif not norm_mentions_answer(answer, ev1, ev2):
            hard_fail = "answer_not_in_evidence"
        elif normalize_ws(str(pack.get("node_b") or "")) not in normalize_ws(ev1) or normalize_ws(
            str(pack.get("node_b") or "")
        ) not in normalize_ws(ev2):
            hard_fail = "bridge_missing_in_evidence"
        elif not reasoning_covers_both_hops(reasoning, pack):
            hard_fail = "reasoning_not_multihop"
        elif ADVICE_BAN.search(question) or ADVICE_BAN.search(answer) or ADVICE_BAN.search(reasoning):
            hard_fail = "investment_advice_tone"
        elif is_yes_no_question(question):
            hard_fail = "yes_no_question"

        score, breakdown = heuristic_rubric(question, answer, reasoning, grounding, pack, ev1, ev2)

        if hard_fail:
            rejection_counter[hard_fail] += 1
            summary_rows.append(
                {
                    "packet_id": packet_id,
                    "accepted": False,
                    "reason": hard_fail,
                    "heuristic_rubric_score": score,
                }
            )
            validated.append(
                {
                    "packet_id": packet_id,
                    "accepted": False,
                    "reason": hard_fail,
                    "heuristic_rubric_score": score,
                    "rubric_breakdown": breakdown,
                }
            )
            continue

        if score < 40:
            rejection_counter["rubric_below_40"] += 1
            summary_rows.append(
                {
                    "packet_id": packet_id,
                    "accepted": False,
                    "reason": "rubric_below_40",
                    "heuristic_rubric_score": score,
                }
            )
            validated.append(
                {
                    "packet_id": packet_id,
                    "accepted": False,
                    "reason": "rubric_below_40",
                    "heuristic_rubric_score": score,
                    "rubric_breakdown": breakdown,
                }
            )
            continue

        summary_rows.append(
            {
                "packet_id": packet_id,
                "accepted": True,
                "reason": None,
                "heuristic_rubric_score": score,
            }
        )
        validated.append(
            {
                "packet_id": packet_id,
                "accepted": True,
                "reason": None,
                "heuristic_rubric_score": score,
                "rubric_breakdown": breakdown,
                "gen": g,
                "pack": pack,
            }
        )

    accepted_rows = [v for v in validated if v.get("accepted")]
    accepted_rows.sort(key=lambda x: (-x["heuristic_rubric_score"], x["packet_id"]))
    final = accepted_rows[:TARGET_ACCEPT]

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_report_json.parent.mkdir(parents=True, exist_ok=True)

    items: list[dict[str, Any]] = []
    for i, row in enumerate(final, start=1):
        g = row["gen"]
        pack = row["pack"]
        path_id = path_by_packet.get(row["packet_id"], "")
        hops = pack.get("hops") or []
        sf = []
        for h in hops:
            s = h.get("source_file")
            if s and s not in sf:
                sf.append(s)
        doc_rel = document_relationship(
            str(pack.get("path_scope") or ""),
            str(hops[0].get("source_file") if hops else ""),
            str(hops[1].get("source_file") if len(hops) > 1 else ""),
        )
        tid = [str(h.get("triplet_id") or "") for h in hops]
        eid = [str(h.get("edge_id") or "") for h in hops]
        cks = [str(h.get("chunk_key") or "") for h in hops]

        items.append(
            {
                "question_id": f"pilot_2024_{i:03d}",
                "packet_id": row["packet_id"],
                "path_id": path_id,
                "question": g.get("question"),
                "answer": g.get("answer"),
                "hop_count": 2,
                "document_relationship": doc_rel,
                "path_scope": pack.get("path_scope"),
                "relationship_pattern": pack.get("relationship_pattern"),
                "path_data": build_path_data_from_pack(pack),
                "gold_triplet_ids": tid,
                "gold_edge_ids": eid,
                "gold_chunk_keys": cks,
                "gold_source_files": sf,
                "reasoning_chain_summary": g.get("reasoning_chain_summary"),
                "why_multihop": g.get("why_multihop"),
                "grounding_notes": g.get("grounding_notes"),
                "heuristic_rubric_score": row["heuristic_rubric_score"],
                "rubric_breakdown": row["rubric_breakdown"],
                "needs_manual_review": True,
            }
        )

    payload = {
        "pilot_version": "0.2-multihop-style",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "workflow": "prompt_packets_then_validated",
        "git_branch": git_m.get("branch"),
        "items": items,
    }
    args.out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    csv_fields = [
        "question_id",
        "packet_id",
        "path_id",
        "question",
        "answer",
        "hop_count",
        "document_relationship",
        "path_scope",
        "relationship_pattern",
        "path_data",
        "gold_triplet_ids",
        "gold_edge_ids",
        "gold_chunk_keys",
        "gold_source_files",
        "reasoning_chain_summary",
        "why_multihop",
        "grounding_notes",
        "heuristic_rubric_score",
        "rubric_breakdown",
        "needs_manual_review",
        "manual_quality_label",
        "manual_answer_supported",
        "manual_topic_continuity",
        "manual_requires_multihop",
        "manual_is_too_trivial",
        "manual_notes",
    ]
    with args.out_review_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=csv_fields)
        w.writeheader()
        for it in items:
            row: dict[str, Any] = {}
            for k in csv_fields:
                if k.startswith("manual_"):
                    row[k] = ""
                    continue
                v = it.get(k)
                if k in ("path_data", "gold_triplet_ids", "gold_edge_ids", "gold_chunk_keys", "gold_source_files", "rubric_breakdown"):
                    row[k] = json.dumps(v, ensure_ascii=False) if v is not None else ""
                elif k == "needs_manual_review":
                    row[k] = "true" if v else "false"
                else:
                    row[k] = v if v is not None else ""
            w.writerow(row)

    # Reports
    n_gen = len(generated)
    n_acc = sum(1 for v in validated if v.get("accepted"))
    n_final = len(items)

    porcel = None
    try:
        porcel = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=str(root), text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        porcel = None

    report = {
        "generated_at_utc": payload["generated_at_utc"],
        "git_branch": git_m.get("branch"),
        "git_toplevel": git_m.get("toplevel"),
        "working_tree_porcelain": porcel,
        "working_tree_clean": not porcel,
        "working_tree_note": (
            "Tracked modifications: none if porcelain empty. "
            "Untracked sources may still be present before first commit. "
            "`data/processed/`, `artifacts/reports/`, and `artifacts/eval/` are gitignored."
        ),
        "mode": "validate-generated",
        "prompt_packets_read": len(packets_by_line),
        "generated_raw_candidates": n_gen,
        "accepted_after_rubric": n_acc,
        "final_pilot_count": n_final,
        "target_accept": TARGET_ACCEPT,
        "rejection_counts": dict(rejection_counter.most_common()),
        "validation_summary": summary_rows,
        "accepted_examples": [{"question_id": it["question_id"], "question": it["question"]} for it in items],
        "methodology_note": (
            "FinReflectKG-MultiHop–inspired two-stage process: (1) structured prompt packets from filtered 2-hop paths, "
            "(2) deterministic validation + heuristic rubric on externally generated JSON (no LLM in-repo)."
        ),
        "non_goals_confirmed": {
            "retrieval_built": False,
            "vector_indexes_built": False,
            "answer_evaluation_ran": False,
            "three_hop_used": False,
            "cross_ticker_used": False,
            "full_benchmark_generated": False,
            "raw_candidate_parquets_modified": False,
        },
    }
    args.out_report_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    md = [
        "# Pilot question generation report (MultiHop-style workflow)",
        "",
        f"- Generated (UTC): `{report['generated_at_utc']}`",
        f"- Git branch: `{report.get('git_branch')}`",
        f"- Prompt packets available: **{len(packets_by_line)}**",
        f"- Raw generated candidates read: **{n_gen}**",
        f"- Accepted by validator (rubric ≥ 40, hard checks): **{n_acc}**",
        f"- Final pilot items written: **{n_final}** (target {TARGET_ACCEPT}; fewer if insufficient pass)",
        "",
        "## Methodology",
        "",
        "Two stages: **prompt packets** (`build-prompt-packets`) then **external LLM JSON** "
        "(`pilot_questions_generated_raw.json`) and **validate-generated** with a heuristic rubric (not final quality).",
        "",
        "## Accepted questions",
        "",
    ]
    for it in items:
        md.append(f"- `{it['question_id']}`: {it['question']}")
    md.extend(
        [
            "",
            "## Non-goals",
            "",
            "No retrieval, vector indexing, answer evaluation, 3-hop, cross_ticker, or full 40–60 benchmark in this step.",
            "",
        ]
    )
    args.out_report_md.write_text("\n".join(md) + "\n", encoding="utf-8")

    print(f"Wrote {args.out_json} ({n_final} items)")
    print(f"Wrote {args.out_review_csv}")
    print(f"Wrote {args.out_report_json}")
    print(f"Wrote {args.out_report_md}")


def parse_args(root: Path) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="MultiHop-style pilot generation: prompt packets or validate LLM output.")
    ap.add_argument(
        "--mode",
        choices=("build-prompt-packets", "validate-generated"),
        default="build-prompt-packets",
    )
    ap.add_argument(
        "--candidates",
        type=Path,
        default=root / "data/processed/finreflectkg_2024/question_candidate_paths_2024.parquet",
    )
    ap.add_argument(
        "--chunks",
        type=Path,
        default=root / "data/processed/finreflectkg_2024/chunks_2024.parquet",
    )
    ap.add_argument(
        "--filter-report",
        type=Path,
        default=root / "artifacts/reports/question_candidate_filter_report.json",
    )
    ap.add_argument(
        "--packet-count",
        type=int,
        default=25,
        help=f"Target number of prompt packets ({MIN_PACKETS}-{MAX_PACKETS}).",
    )
    ap.add_argument(
        "--out-packets",
        type=Path,
        default=root / "artifacts/eval/pilot_question_prompt_packets_2024.jsonl",
    )
    ap.add_argument(
        "--prompt-packets",
        type=Path,
        default=root / "artifacts/eval/pilot_question_prompt_packets_2024.jsonl",
        help="Input JSONL for validate-generated.",
    )
    ap.add_argument(
        "--generated-raw",
        type=Path,
        default=root / "artifacts/eval/pilot_questions_generated_raw.json",
    )
    ap.add_argument("--out-json", type=Path, default=root / "artifacts/eval/pilot_questions_2024.json")
    ap.add_argument(
        "--out-review-csv",
        type=Path,
        default=root / "artifacts/eval/pilot_questions_2024_review.csv",
    )
    ap.add_argument(
        "--out-report-json",
        type=Path,
        default=root / "artifacts/reports/pilot_question_generation_report.json",
    )
    ap.add_argument(
        "--out-report-md",
        type=Path,
        default=root / "artifacts/reports/pilot_question_generation_report.md",
    )
    ns = ap.parse_args()
    pc = max(MIN_PACKETS, min(MAX_PACKETS, ns.packet_count))
    ns.packet_count = pc
    return ns


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    args = parse_args(root)
    if args.mode == "build-prompt-packets":
        cmd_build_prompt_packets(args, root)
    else:
        cmd_validate_generated(args, root)


if __name__ == "__main__":
    main()
