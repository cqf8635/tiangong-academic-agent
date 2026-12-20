"""Task-driven retrieval planning, separate from intent classification."""

from __future__ import annotations

import json
import os
import re
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Literal

from openai import OpenAI
from pydantic import BaseModel, Field

from config_utils import get_default_llm_model, get_llm_max_tokens, get_llm_timeout, resolve_retrieval_time_constraint
from prompts import TASK_COVERAGE_GUIDANCE, EVIDENCE_GUIDANCE


class RetrievalQuery(BaseModel):
    query: str
    english_query: str = ""


class TaskAlignment(BaseModel):
    status: Literal["matched", "corrected", "unresolved"]
    issues: List[str] = Field(default_factory=list)
    corrected_fields: Dict[str, Any] = Field(default_factory=dict)


class RetrievalPlan(BaseModel):
    requires_evidence: bool = Field(default=True, description="当前任务是否需要超出用户明确前提的可追溯专业资料依据")
    local_search: bool = Field(default=False, description="是否需要检索本地文件或已索引知识库")
    online_search: bool = Field(default=False, description="是否需要检索外部或最新在线资料")
    include_github: bool = Field(default=False, description="是否需要检索代码仓库与工程实现")
    include_web: bool = Field(default=False, description="是否需要检索通用网页、机构网站、技术标准或官方文档")
    include_datasets: bool = Field(default=False, description="是否需要检索公开数据集与基准测试")
    parallel_search: bool = Field(default=False, description="本地检索与在线检索是否互补且适合并行执行")
    selected_shared_item_ids: List[str] = Field(default_factory=list, description="共享池中可直接服务于当前任务的资料记录 ID 列表")
    queries: List[RetrievalQuery] = Field(default_factory=list, description="精简互补的可执行检索词列表；合并同义任务视角")
    reasoning: str = Field(default="", description="检索渠道与执行策略的简要中文说明")
    is_resolved: bool = Field(default=True, description="检索需求与渠道选择是否已明确解析")
    task_alignment: TaskAlignment | None = None


class RetrievalGap(BaseModel):
    query: str
    rationale: str = ""
    sources: List[str] = Field(default_factory=list)
    requirement: str = ""
    strategy: str = ""


class CoverageCheck(BaseModel):
    requirement: str
    task_ids: List[int] = Field(default_factory=list)
    status: Literal["supported", "partial", "missing"] = "missing"
    evidence_ids: List[int] = Field(default_factory=list)
    note: str = ""
    supported_facts: List[str] = Field(default_factory=list)


class IrrelevantEvidence(BaseModel):
    evidence_id: int
    reason: str
    basis: Any = Field(default_factory=list)


class RetrievalCoverage(BaseModel):
    sufficient: bool = False
    gaps: List[RetrievalGap] = Field(default_factory=list)
    unresolved: List[str] = Field(default_factory=list)
    summary: str = ""
    task_checks: List[CoverageCheck] = Field(default_factory=list)
    irrelevant_evidence: List[IrrelevantEvidence] = Field(default_factory=list)


def _normalize_coverage_payload(raw: Any) -> Dict[str, Any]:
    """Coerce common LLM JSON schema drift before validating RetrievalCoverage."""
    if not isinstance(raw, dict):
        return {"sufficient": False, "summary": str(raw or "").strip()}

    def _to_int_list(value: Any) -> List[int]:
        if value is None:
            return []
        items = value if isinstance(value, list) else [value]
        out: List[int] = []
        for item in items:
            if isinstance(item, bool):
                continue
            if isinstance(item, int):
                out.append(item)
            elif isinstance(item, str):
                m = re.search(r"\d+", item)
                if m:
                    out.append(int(m.group(0)))
        return out

    def _to_str_list(value: Any) -> List[str]:
        if value is None:
            return []
        items = value if isinstance(value, list) else [value]
        out: List[str] = []
        for item in items:
            if isinstance(item, str):
                s = item.strip()
                if s:
                    out.append(s)
            elif isinstance(item, dict):
                s = str(item.get("text") or item.get("fact") or item.get("reason") or item.get("note") or "").strip()
                if s:
                    out.append(s)
            elif item is not None:
                s = str(item).strip()
                if s:
                    out.append(s)
        return out

    status_map = {
        "supported": "supported", "met": "supported", "covered": "supported",
        "pass": "supported", "sufficient": "supported", "complete": "supported",
        "partial": "partial", "partially_supported": "partial", "incomplete": "partial",
        "weak": "partial", "limited": "partial",
        "missing": "missing", "unsupported": "missing", "not_supported": "missing",
        "insufficient": "missing", "unmet": "missing", "none": "missing",
    }

    norm_checks: List[Dict[str, Any]] = []
    for item in (raw.get("task_checks") if isinstance(raw.get("task_checks"), list) else []):
        if not isinstance(item, dict):
            continue
        req = str(item.get("requirement") or item.get("task") or item.get("description") or "").strip()
        if not req:
            continue
        raw_status = str(item.get("status") or item.get("result") or "missing").strip().lower()
        norm_checks.append({
            "requirement": req,
            "task_ids": _to_int_list(item.get("task_ids")),
            "status": status_map.get(raw_status, "missing"),
            "evidence_ids": _to_int_list(item.get("evidence_ids")),
            "note": str(item.get("note") or item.get("reason") or "").strip(),
            "supported_facts": _to_str_list(item.get("supported_facts")),
        })

    norm_gaps: List[Dict[str, Any]] = []
    for item in (raw.get("gaps") if isinstance(raw.get("gaps"), list) else []):
        if isinstance(item, str) and item.strip():
            norm_gaps.append({"query": item.strip()})
        elif isinstance(item, dict):
            q = str(item.get("query") or item.get("search_query") or "").strip()
            if not q:
                continue
            norm_gaps.append({
                "query": q,
                "rationale": str(item.get("rationale") or item.get("reason") or "").strip(),
                "sources": _to_str_list(item.get("sources")),
                "requirement": str(item.get("requirement") or "").strip(),
                "strategy": str(item.get("strategy") or "").strip(),
            })

    norm_irrel: List[Dict[str, Any]] = []
    for item in (raw.get("irrelevant_evidence") if isinstance(raw.get("irrelevant_evidence"), list) else []):
        if not isinstance(item, dict):
            continue
        eid_list = _to_int_list(item.get("evidence_id"))
        reason = str(item.get("reason") or "").strip()
        if not eid_list or not reason:
            continue
        basis = item.get("basis")
        norm_irrel.append({
            "evidence_id": eid_list[0],
            "reason": reason,
            "basis": basis if isinstance(basis, list) else [],
        })

    suff = raw.get("sufficient")
    if isinstance(suff, str):
        suff = suff.strip().lower() in {"true", "1", "yes"}
    else:
        suff = bool(suff)

    return {
        "sufficient": suff,
        "gaps": norm_gaps,
        "unresolved": _to_str_list(raw.get("unresolved")),
        "summary": str(raw.get("summary") or "").strip(),
        "task_checks": norm_checks,
        "irrelevant_evidence": norm_irrel,
    }


def apply_evidence_relevance(evidence, exclusions, user_query="", visual_context=""):
    """Locate both sides of a proposed mismatch; uncertain exclusions retain data.

    Quotation checks establish provenance, not semantic correctness. No extra
    model calls or delivery gates are introduced.
    """
    decisions = {}
    normalize = lambda value: re.sub(r"\s+", " ", str(value or "")).strip()
    normalize_loose = lambda value: re.sub(r"[\s\W_]+", "", str(value or "").casefold())
    for item in exclusions or []:
        item = item.model_dump() if isinstance(item, BaseModel) else item
        if not isinstance(item, dict):
            continue
        idx, reason = item.get("evidence_id"), str(item.get("reason") or "").strip()
        if type(idx) is not int or not 1 <= idx <= len(evidence) or not reason:
            continue
        record, basis = evidence[idx - 1], []
        for ref in item.get("basis") if isinstance(item.get("basis"), list) else []:
            if not isinstance(ref, dict):
                continue
            source, quote = ref.get("source"), normalize(ref.get("quote"))
            if source == "request":
                content = user_query
            elif source in {"visual_context", "attachment"}:
                content = visual_context
            elif source == "evidence" and type(ref.get("evidence_id")) is int and ref["evidence_id"] == idx:
                content = "\n".join(str(record.get(k) or "") for k in ("doc_name", "title", "text", "summary"))
            else:
                continue
            loose_q = normalize_loose(quote)
            if quote and (
                quote in normalize(content)
                or (len(loose_q) >= 4 and loose_q in normalize_loose(content))
            ):
                basis.append(dict(ref))
        located = (any(ref["source"] in {"request", "visual_context", "attachment"} for ref in basis)
                   and any(ref["source"] == "evidence" for ref in basis))
        decisions[idx] = {"reason": reason, "basis": basis,
                          "basis_status": "located" if located else "unverified"}
    result = []
    for idx, item in enumerate(evidence, 1):
        record = dict(item)
        if idx in decisions:
            record["relevance_review"] = decisions[idx]
            if decisions[idx]["basis_status"] == "located":
                record["excluded_as_irrelevant"] = decisions[idx]["reason"]
        result.append(record)
    return result


def filter_irrelevant_candidates(candidates, evidence):
    rejected_titles = {str(e.get("doc_name") or e.get("title") or "").strip().casefold()
                       for e in evidence if e.get("excluded_as_irrelevant")}
    rejected_titles.discard("")
    # An irrelevant page does not disqualify the other useful pages of a document.
    rejected_titles -= {str(e.get("doc_name") or e.get("title") or "").strip().casefold()
                        for e in evidence if not e.get("excluded_as_irrelevant")}
    return [c for c in candidates
            if str(c.get("title") or "").strip().casefold() not in rejected_titles]


def _extract_distinctive_terms(title: str) -> List[str]:
    """Extract distinctive proper nouns, acronyms, and multi-word framework names from a paper title."""
    t = str(title or "").strip()
    if not t:
        return []
    candidates: List[str] = []
    # Multi-word capitalized phrases (2-4 words, e.g. "Dual Domain Framework", "Planck Core Framework")
    for m in re.finditer(r"\b([A-Z][A-Za-z0-9\-]*(?:[\s\-]+[A-Z][A-Za-z0-9\-]*){1,3})\b", t):
        phrase = re.sub(r"\s+", " ", m.group(1)).strip()
        if len(phrase) >= 6:
            candidates.append(phrase)
    # Distinctive acronyms / CamelCase tokens (e.g. StochAXtic, HyperGraphRAG, QGEM)
    for m in re.finditer(r"\b([A-Z][A-Za-z0-9]*[A-Z][A-Za-z0-9]*)\b", t):
        tok = m.group(1)
        if len(tok) >= 4:
            candidates.append(tok)
    return candidates


def _norm_anchor_key(text: str) -> str:
    return re.sub(r"[\s\-–—]+", " ", str(text or "").casefold()).strip()


def _repair_drifted_citations(text: str, ev_list: List[Dict[str, Any]]) -> str:
    """Repair drifted [n] citations when a unique framework/paper name is bound to a mismatched index."""
    if not text or not ev_list:
        return text

    ev_blobs: List[str] = []
    title_terms_by_idx: Dict[int, List[str]] = {}
    for idx, ev in enumerate(ev_list, 1):
        title = str(ev.get("title") or ev.get("doc_name") or "").strip()
        blob = _norm_anchor_key(
            f"{title} {ev.get('summary') or ''} {ev.get('text') or ''}"
        )
        ev_blobs.append(blob)
        terms = _extract_distinctive_terms(title)
        title_terms_by_idx[idx] = terms

    # Also harvest distinctive terms explicitly paired with [n] in empirical table / bold headings
    # when that term actually appears in ev_list[n-1]
    for m in re.finditer(r"(?:\*\*|\"|（|\()([A-Z][A-Za-z0-9\-\s]{3,40}?)(?:\*\*|\"|）|\))\s*\[(\d+)\]", text):
        term = re.sub(r"\s+", " ", m.group(1)).strip()
        idx = int(m.group(2))
        if 1 <= idx <= len(ev_list) and len(term) >= 4:
            if _norm_anchor_key(term) in ev_blobs[idx - 1]:
                title_terms_by_idx.setdefault(idx, []).append(term)

    # Keep only terms that uniquely identify a single evidence item across the entire pool
    anchor_map: Dict[str, int] = {}
    term_hits: Dict[str, set[int]] = {}
    for idx, terms in title_terms_by_idx.items():
        for term in terms:
            norm = _norm_anchor_key(term)
            if len(norm) < 4:
                continue
            for j, blob in enumerate(ev_blobs, 1):
                if norm in blob:
                    term_hits.setdefault(norm, set()).add(j)
    for norm, hit_indices in term_hits.items():
        if len(hit_indices) == 1:
            anchor_map[norm] = next(iter(hit_indices))

    if not anchor_map:
        return text

    # Sort anchors longest-first so specific phrases match before shorter sub-phrases
    sorted_anchors = sorted(anchor_map.items(), key=lambda kv: len(kv[0]), reverse=True)

    def _repair_line(line: str) -> str:
        if "[" not in line or re.match(r"^\s*-\s*\*\*\[\d+\]\*\*", line):
            return line

        def _replace_bracket(m: re.Match[str]) -> str:
            raw_nums = [int(x.strip()) for x in m.group(1).split(",") if x.strip().isdigit()]
            if not raw_nums or any(n < 1 or n > len(ev_list) for n in raw_nums):
                return m.group(0)
            # Local span before this citation bracket (stop at previous citation, pipe, quote, or clause break)
            prefix = line[:m.start()]
            span_start = max(
                prefix.rfind("]"),
                prefix.rfind("|"),
                prefix.rfind("。"),
                prefix.rfind("；"),
                prefix.rfind("\""),
                0,
            )
            local_ctx = _norm_anchor_key(prefix[span_start:])
            if not local_ctx:
                return m.group(0)

            matched_anchors: List[tuple[str, int]] = []
            for norm_term, true_idx in sorted_anchors:
                if norm_term in local_ctx and true_idx not in [x[1] for x in matched_anchors]:
                    matched_anchors.append((norm_term, true_idx))
            if not matched_anchors:
                return m.group(0)

            updated = list(raw_nums)
            local_terms = [t for t, _ in matched_anchors]
            # Extract extra non-trivial tokens (>3 chars) from local_ctx to avoid dropping legitimate co-citations
            extra_tokens = [
                tok for tok in re.findall(r"[a-z0-9]{4,}|[\u4e00-\u9fff]{2,}", local_ctx)
                if tok not in {"framework", "model", "method", "based", "using", "with", "from"}
            ]
            for norm_term, true_idx in matched_anchors:
                if true_idx in updated:
                    continue
                replaced = False
                for pos, cur_idx in enumerate(list(updated)):
                    cur_blob = ev_blobs[cur_idx - 1]
                    if not any(lt in cur_blob for lt in local_terms):
                        # Replace if this cited item also has no extra token overlap, or if we haven't placed true_idx yet
                        if not any(et in cur_blob for et in extra_tokens) or not replaced:
                            updated[pos] = true_idx
                            replaced = True
                            if len(matched_anchors) > 1:
                                break

            # Deduplicate while preserving order
            deduped: List[int] = []
            for n in updated:
                if n not in deduped:
                    deduped.append(n)
            return "[" + ", ".join(str(n) for n in deduped) + "]"

        return re.sub(r"\[(\d+(?:\s*,\s*\d+)*)\](?!\()", _replace_bracket, line)

    return "\n".join(_repair_line(line) for line in text.splitlines())


def build_citation_renumber_map(
    answer: str,
    evidence: List[Dict[str, Any]] | None = None,
) -> tuple[str, List[Dict[str, Any]], Dict[int, int]]:
    """Repair drifted citations, compute a bijective old->new [n] map, and reorder evidence."""
    text = str(answer or "")
    ev_list = [item for item in (evidence or []) if isinstance(item, dict)]
    if not text or not ev_list:
        return text, list(evidence or []), {}

    # Protect math blocks so intervals like [0, 1] inside LaTeX are never treated as citations
    math_placeholders: List[str] = []

    def _stash_math(m: re.Match[str]) -> str:
        tok = f"@@CITE_MATH_{len(math_placeholders)}@@"
        math_placeholders.append(m.group(0))
        return tok

    text = re.sub(r"\$\$[\s\S]*?\$\$|\\\[[\s\S]*?\\\]|\\\([\s\S]*?\\\)|(?<!\\)\$[^\$\n]+?(?<!\\)\$", _stash_math, text)

    text = _repair_drifted_citations(text, ev_list)

    # Expand comma-separated citation brackets like [7, 9] -> [7], [9] outside math
    def _expand_multi_cites(line: str) -> str:
        return re.sub(
            r"\[(\d+(?:\s*,\s*\d+)+)\](?!\()",
            lambda m: ", ".join(f"[{x.strip()}]" for x in m.group(1).split(",") if x.strip()),
            line,
        )

    text = "\n".join(_expand_multi_cites(line) for line in text.splitlines())

    cited_order: List[int] = []
    seen = set()
    for m in re.finditer(r"\[(\d+)\](?!\()", text):
        idx = int(m.group(1))
        if 1 <= idx <= len(ev_list) and idx not in seen and not ev_list[idx - 1].get("excluded_as_irrelevant"):
            seen.add(idx)
            cited_order.append(idx)

    if not cited_order:
        for i, orig_math in enumerate(math_placeholders):
            text = text.replace(f"@@CITE_MATH_{i}@@", orig_math)
        return text, list(evidence or []), {}

    remaining = [i for i in range(1, len(ev_list) + 1) if i not in seen]
    full_order = cited_order + remaining
    mapping = {old_idx: new_idx for new_idx, old_idx in enumerate(full_order, 1)}
    renumbered_text = re.sub(
        r"\[(\d+)\](?!\()",
        lambda m: f"[{mapping[int(m.group(1))]}]" if int(m.group(1)) in mapping else m.group(0),
        text,
    )
    for i, orig_math in enumerate(math_placeholders):
        renumbered_text = renumbered_text.replace(f"@@CITE_MATH_{i}@@", orig_math)
    reordered_evidence = [ev_list[i - 1] for i in full_order]
    return renumbered_text, reordered_evidence, mapping


def renumber_citations_and_evidence(
    answer: str,
    evidence: List[Dict[str, Any]] | None = None,
) -> tuple[str, List[Dict[str, Any]]]:
    """Repair drifted citations, renumber [n] markers to contiguous 1..K order, and reorder evidence."""
    renumbered_text, reordered_evidence, _ = build_citation_renumber_map(answer, evidence)
    return renumbered_text, reordered_evidence


def remap_citations_in_text(text: str, mapping: Dict[int, int]) -> str:
    """Remap [n] citation brackets in prose using a precomputed old->new index map."""
    if not text or not mapping:
        return text
    math_placeholders: List[str] = []

    def _stash_math(m: re.Match[str]) -> str:
        tok = f"@@REMAP_MATH_{len(math_placeholders)}@@"
        math_placeholders.append(m.group(0))
        return tok

    work = re.sub(r"\$\$[\s\S]*?\$\$|\\\[[\s\S]*?\\\]|\\\([\s\S]*?\\\)|(?<!\\)\$[^\$\n]+?(?<!\\)\$", _stash_math, text)
    work = re.sub(
        r"\[(\d+)\](?!\()",
        lambda m: f"[{mapping[int(m.group(1))]}]" if int(m.group(1)) in mapping else m.group(0),
        work,
    )
    for i, orig_math in enumerate(math_placeholders):
        work = work.replace(f"@@REMAP_MATH_{i}@@", orig_math)
    return work


def remap_review_citations(obj: Any, mapping: Dict[int, int]) -> Any:
    """Remap citation [n] references inside review_verdict / review_checks without touching task/check IDs."""
    if not mapping or obj is None:
        return obj
    if isinstance(obj, str):
        return remap_citations_in_text(obj, mapping)
    if isinstance(obj, list):
        return [remap_review_citations(item, mapping) for item in obj]
    if isinstance(obj, dict):
        out: Dict[str, Any] = {}
        for k, v in obj.items():
            if k in {"task_ids", "check_ids", "stage", "verdict", "evidence_status", "severity", "kind", "check_id", "needs_revision", "basis"}:
                out[k] = v
            elif k == "evidence_id" and isinstance(v, int):
                out[k] = mapping.get(v, v)
            elif k == "evidence_ids" and isinstance(v, list):
                out[k] = [mapping.get(x, x) if isinstance(x, int) else x for x in v]
            else:
                out[k] = remap_review_citations(v, mapping)
        return out
    return obj


def remap_evidence_slate_markdown(slate: str | None, mapping: Dict[int, int]) -> str | None:
    """Remap [n] markers in synthesized_evidence_slate and re-sort its markdown evidence table rows."""
    if not slate or not mapping or not isinstance(slate, str):
        return slate
    remapped = remap_citations_in_text(slate, mapping)
    lines = remapped.splitlines()
    out_lines: List[str] = []
    i = 0
    row_re = re.compile(r"^\|\s*\[(\d+)\]\s*\|")
    while i < len(lines):
        if row_re.match(lines[i]):
            block: List[tuple[int, str]] = []
            while i < len(lines) and row_re.match(lines[i]):
                idx = int(row_re.match(lines[i]).group(1))
                block.append((idx, lines[i]))
                i += 1
            block.sort(key=lambda pair: pair[0])
            out_lines.extend(line for _, line in block)
        else:
            out_lines.append(lines[i])
            i += 1
    return "\n".join(out_lines)


def finalize_answer_markdown(
    answer: str,
    evidence: List[Dict[str, Any]] | None = None,
    candidates: List[Dict[str, Any]] | None = None,
) -> str:
    """Fix glued Markdown headings and append clickable reference links for cited [n] sources."""
    text = (answer or "").strip()
    if not text:
        return text
    text = re.sub(r"([。！？.!?:：])\s*(#{1,6}\s+)", r"\1\n\n\2", text)
    if re.search(r"^#{1,6}\s*参考资料(?:链接)?", text, re.M):
        return text
    pool = [item for item in (evidence or candidates or []) if isinstance(item, dict)]
    if not pool:
        return text
    cited_indices: List[int] = []
    seen_idx = set()
    for m in re.finditer(r"\[(\d+)\]", text):
        idx = int(m.group(1))
        if 1 <= idx <= len(pool) and idx not in seen_idx:
            seen_idx.add(idx)
            cited_indices.append(idx)
    ref_lines: List[str] = []
    for idx in sorted(cited_indices):
        item = pool[idx - 1]
        if item.get("excluded_as_irrelevant"):
            continue
        url = str(item.get("url") or item.get("pdf_url") or "").strip()
        if not url.startswith(("http://", "https://")):
            continue
        title = str(item.get("title") or item.get("doc_name") or f"资料 {idx}").strip()
        year = item.get("year") or (item.get("provenance") or {}).get("year")
        year_suffix = f" ({year})" if year else ""
        ref_lines.append(f"- **[{idx}]** [{title}]({url}){year_suffix}")
    if ref_lines:
        text = text.rstrip() + "\n\n---\n\n### 参考资料链接\n" + "\n".join(ref_lines)
    return text


def is_executable_retrieval_query(query: str) -> bool:
    """Reject unresolved templates and clarification requests before source calls."""
    query = str(query or "").strip()
    if not query:
        return False
    if re.search(r"[\[【<{][^\]】>}]*(?:confirmed|待确认|确认后|待填|placeholder|占位|full\s+title|paper\s+title|论文标题|完整标题)[^\]】>}]*[\]】>}]", query, re.I):
        return False
    return not re.search(
        r"^(?:(?:请|麻烦)(?:(?:用户|您|你)\s*)?(?:提供|补充|告知)|please\s+(?:provide|supply|clarify)|ask\s+(?:the\s+)?user\b)",
        query, re.I,
    )


def build_retrieval_probes(user_query: str, intent: Dict[str, Any]) -> List[Dict[str, str]]:
    """Keep raw and parsed query views as task-linked probes; none replaces the user's wording."""
    variants: List[Dict[str, str]] = []
    for segment in intent.get("task_segments") or []:
        if isinstance(segment, dict):
            q = str(segment.get("retrieval_query") or "").strip()
            if q:
                variants.append({"query": q, "english_query": ""})

    for subquery in intent.get("sub_queries") or []:
        if isinstance(subquery, dict):
            q = str(subquery.get("query") or "").strip()
            if q:
                variants.append({"query": q, "english_query": str(subquery.get("english_query") or "").strip()})

    summary_query = str(intent.get("search_query") or "").strip()
    if summary_query:
        variants.append({"query": summary_query, "english_query": str(intent.get("online_search_query") or "").strip()})
    raw_query = str(user_query or "").strip()
    if raw_query:
        variants.append({"query": raw_query, "english_query": ""})

    deduped: List[Dict[str, str]] = []
    seen: Dict[str, Dict[str, str]] = {}
    for item in variants:
        q = item["query"]
        key = re.sub(r"\s+", " ", q).casefold()
        if key in seen:
            if item["english_query"] and not seen[key]["english_query"]:
                seen[key]["english_query"] = item["english_query"]
        else:
            seen[key] = item
            deduped.append(item)
    return deduped


def build_retrieval_queries(user_query: str, intent: Dict[str, Any]) -> List[str]:
    return [probe["query"] for probe in build_retrieval_probes(user_query, intent)]


def retrieval_query_key(query: str) -> str:
    if not isinstance(query, str):
        return ""
    return " ".join(sorted(re.findall(r"[\w]+", query.casefold())))


def filter_probes_by_semantic_alignment(
    probes: List[Dict[str, str]],
    user_query: str,
    intent: Dict[str, Any] | None = None,
    scorer: Any = None,
    min_cosine: float = 0.48,
    cosine_drop_gap: float = 0.28,
    min_rerank_prob: float = 0.40,
    allow_fallback: bool = True,
) -> tuple[List[Dict[str, str]], List[Dict[str, str]]]:
    """Match retrieval probes against the active task via semantic scorer and strip off-topic drift."""
    if not probes or scorer is None:
        return probes, []

    intent = intent or {}
    task_parts = [
        str(user_query or "").strip(),
        str(intent.get("intent") or "").strip(),
        str(intent.get("subject_entity") or intent.get("target_topic") or "").strip(),
    ]
    task_text = " | ".join(p for p in task_parts if p)
    if not task_text:
        return probes, []

    probe_texts = [
        " / ".join(p for p in (str(item.get("query") or "").strip(), str(item.get("english_query") or "").strip()) if p)
        for item in probes
    ]
    scores: List[float] = []
    mode = "cosine"
    try:
        if callable(scorer):
            scores = [float(s) for s in scorer(task_text, probe_texts)]
        elif getattr(scorer, "embedding_model", None) is not None and hasattr(scorer.embedding_model, "encode"):
            t_vec = scorer.embedding_model.encode([task_text], normalize_embeddings=True)[0]
            p_vecs = scorer.embedding_model.encode(probe_texts, normalize_embeddings=True)
            scores = [float(sum(a * b for a, b in zip(t_vec, pv))) for pv in p_vecs]
        elif getattr(scorer, "reranker", None) is not None and hasattr(scorer.reranker, "predict"):
            mode = "rerank"
            pairs = [[task_text, pt] for pt in probe_texts]
            raw = scorer.reranker.predict(pairs)
            scores = [float(x) for x in raw]
        else:
            return probes, []
    except Exception:
        return probes, []

    if len(scores) != len(probes) or not scores:
        return probes, []

    best = max(scores)
    is_prob_rerank = mode == "rerank" and all(0.0 <= s <= 1.0 for s in scores)
    kept: List[Dict[str, str]] = []
    dropped: List[Dict[str, str]] = []
    for item, score in zip(probes, scores):
        if mode == "rerank":
            if is_prob_rerank:
                is_off = (score < min_rerank_prob) or (len(probes) > 1 and score < best - 0.35 and score < 0.55)
            else:
                is_off = (score < -4.0) or (len(probes) > 1 and score < best - 4.5 and score < -1.0)
        else:
            is_off = (score < min_cosine) or (len(probes) > 1 and score < best - cosine_drop_gap and score < 0.52)
        if is_off:
            dropped.append(item)
        else:
            kept.append(item)

    if not kept and allow_fallback:
        fallback_q = str(intent.get("search_query") or user_query or "").strip()
        fallback_en = str(intent.get("online_search_query") or "").strip()
        if fallback_q:
            kept = [{"query": fallback_q, "english_query": fallback_en}]
        else:
            kept = [probes[0]]
    return kept, dropped


def select_retrieval_probes(user_query: str, intent: Dict[str, Any], plan: RetrievalPlan) -> List[Dict[str, str]]:
    """Execute a small plan, not every alternative wording produced by intent parsing."""
    probes = [item.model_dump() for item in plan.queries if item.query.strip()]
    if not probes and not plan.queries:
        # Legacy plans use one task summary; genuine cross-domain tasks may use
        # their distinct subqueries. Raw wording remains in the full intent context.
        subqueries = intent.get("sub_queries") or []
        if intent.get("is_cross_disciplinary") and subqueries:
            probes = [{"query": str(item.get("query") or ""),
                       "english_query": str(item.get("english_query") or "")}
                      for item in subqueries if isinstance(item, dict) and not item.get("is_umbrella_generic")]
        if not probes:
            probes = [{"query": str(intent.get("search_query") or user_query),
                       "english_query": str(intent.get("online_search_query") or "")}]
    selected = []
    seen = set()
    for probe in probes:
        key = retrieval_query_key(probe["query"])
        if (key and key not in seen and is_executable_retrieval_query(probe["query"])
                and (not probe["english_query"] or is_executable_retrieval_query(probe["english_query"]))):
            seen.add(key)
            selected.append({k: probe[k].strip() for k in ("query", "english_query")})
    return selected


class RetrievalPlannerAgent:
    """围绕当前任务独立规划检索需求，不依赖意图分类器的固定渠道标签。"""

    SYSTEM_PROMPT = """请围绕【主体是什么 -> 任务是什么 -> 要做什么】独立规划本轮任务的资料检索方案，不受分类器标签限制，所有说明字段（reasoning、issues、summary、note 等）统一使用中文。
1. 忠实原话与共享任务：优先依据用户原话和 shared_task；若存在 evidence_gap（补证缺口），仅针对该具体缺口选择检索渠道与可复用记录，绝不替换原任务或重新发起宽泛普查。历史记录仅用于辅助理解上下文，不得覆盖当前请求；已被替代的旧记录（superseded_by）仅在用户明确要求历史对比时选用。
2. 原话对齐核验（极重要）：当 verify_task_against_original=true 时，检查 proposed_intent 是否符合用户原话的核心意图：
   - 【默认判为 matched】：只要 proposed_intent 的学科方向、核心主体与用户原话一致（即使 proposed_intent 对宽泛课题合理拆解了细分子方向或补充了常规检索词），必须返回 task_alignment: {"status": "matched", "issues": [], "corrected_fields": {}}！切勿吹毛求疵将正常的子方向展开判为偏差。
   - 【仅在严重跑偏时判为 corrected】：仅当 proposed_intent 完全认错学科主体、捏造了用户未要求的编程/证明前置条件、或遗漏了原话明确排除项时，才返回 status="corrected"。此时 corrected_fields 的 JSON 键名必须严格使用 proposed_intent 原有的英文属性名（仅限 domain, intent, subject_entity, target_topic, sub_topic, search_query, online_search_query, negative_constraints, task_segments，严禁自造“主体”“任务动作”等中文键名）。
3. 渠道能力按需选择：local_search（检索本地文档/知识库）、online_search（外部学术检索）、include_github（代码仓库与工程实现）、include_web（机构官网/技术规范/通用网页）、include_datasets（数据集与基准）。通过 selected_shared_item_ids 独立勾选可直接复用的共享池记录；当本地与在线检索互补时可开启 parallel_search。
4. 专业任务全面检索原则：凡属学术研究、领域探讨、理论推导、方法剖析、方案对比或实证分析等专业任务，一律设 requires_evidence=true、is_resolved=true。只要用户未明确限制“仅使用本地文档”且共享池现有证据尚未完全覆盖当前问题，均应开启 online_search=true 检索外部学术文献（不得仅限含“最新/近期”字眼才检索；若 local_material_available=true，可同时开启 local_search=true 与 parallel_search=true 实现本地与在线互补检索，切勿因 local_material_available=true 而关闭 online_search）。仅对纯日常寒暄、纯文本改写或完全基于用户给定前提的推演，设 requires_evidence=false。
5. 优先复用与遵循约束：优先勾选可服务于当前任务的共享池证据（selected_shared_item_ids），当共享池证据不足以完整支撑本轮验证命题与实证分析时，主动通过在线与本地渠道检索补充。严格遵守用户指定的来源、文档、时间或排除限制；若已查看证据已充分覆盖任务，不再重复检索。
6. 精简检索词与主题对焦（极重要）：
   - 聚焦问题（用户已明确具体方法、对象或交叉维度）：合并同义子任务视角，生成 1～2 条精炼互补的可执行查询（绝不把同一主题拆成 5～6 条冗余查询）。
   - 宽泛全景/前沿综述问题（如仅问“最近有哪些新研究/新进展/综述”且未限定单一子方向）：允许拆成 3～4 条互补的具体子方向查询，避免退化成单纯的 `<主题> survey` / `<主题> overview` 过泛大词（以免被冷门垂直应用淹没）。
   - 强制主题对焦：每一条 query 和 english_query 都必须显式锚定当前核心主体（subject_entity / target_topic），只在该主体内部展开子方向，严禁借子方向扩展引入无关学科或偏离核心主体的修饰语/子句。
   - 格式规范：query 使用中文核心学术词；english_query 仅供底层国际论文 API（arXiv/OpenAlex）检索使用，应使用 1～5 个目标学科国际文献常用的规范英文学术术语（保留必要场景词，若存在特定方法或专有对象名可单独成词或用分号与方向词并列，严禁中文逐字直译空泛词或生造拼接词，严禁 site: 语法、布尔 OR 长链或超过 6 个词的英文长句）。绝不使用未解析的标题/DOI 占位符。
7. 严格返回 JSON：requires_evidence, local_search, online_search, include_github, include_web, include_datasets, parallel_search, selected_shared_item_ids, queries [{query,english_query}], reasoning（中文）, is_resolved，以及按需返回 task_alignment。
""" + TASK_COVERAGE_GUIDANCE + "\n" + EVIDENCE_GUIDANCE

    def __init__(self):
        api_key = os.getenv("OPENAI_API_KEY")
        base_url = os.getenv("OPENAI_BASE_URL")
        if not api_key or not base_url:
            raise ValueError("Missing model API configuration for retrieval planning")
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model = get_default_llm_model()

    @staticmethod
    def _extract_json_dict(raw_text: str) -> Dict[str, Any]:
        """Extract a JSON object from LLM output, tolerating think tags, code fences, prose, or trailing commas."""
        text = (raw_text or "").strip()
        text = re.sub(r"<think>[\s\S]*?</think>", "", text, flags=re.IGNORECASE).strip()
        if text.startswith("```"):
            text = re.sub(r"^```[a-zA-Z]*\n?", "", text)
            text = re.sub(r"\n?```$", "", text).strip()
        if not text:
            raise ValueError("Empty JSON response from retrieval planner")
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

        decoder = json.JSONDecoder()
        start = text.find("{")
        if start != -1:
            candidate = text[start:]
            for attempt_text in (candidate, re.sub(r",\s*([}\]])", r"\1", candidate)):
                try:
                    parsed, _ = decoder.raw_decode(attempt_text)
                    if isinstance(parsed, dict):
                        return parsed
                except json.JSONDecodeError:
                    continue
        raise json.JSONDecodeError("Expecting JSON object in retrieval planner response", text, 0)

    def _chat_json(self, messages: List[Dict[str, str]], max_retries: int = 3) -> Dict[str, Any]:
        """Call chat completions for JSON output with retry and fallback model support."""
        primary_model = getattr(self, "model", None) or get_default_llm_model()
        fallback_model = os.getenv("OPENAI_FALLBACK_MODEL", "").strip()
        last_err: Exception | None = None
        for attempt in range(1, max_retries + 1):
            active_model = (
                fallback_model
                if (attempt >= 2 and fallback_model and fallback_model != primary_model)
                else primary_model
            )
            try:
                response = self.client.chat.completions.create(
                    model=active_model,
                    messages=messages,
                    response_format={"type": "json_object"},
                    temperature=0,
                    max_tokens=get_llm_max_tokens(8192),
                    timeout=get_llm_timeout(120.0),
                )
                choice = response.choices[0]
                content = (choice.message.content or "").strip()
                if not content:
                    finish_reason = getattr(choice, "finish_reason", None)
                    raise RuntimeError(f"Empty response from {active_model} (finish_reason={finish_reason})")
                return self._extract_json_dict(content)
            except Exception as exc:
                last_err = exc
                if attempt < max_retries:
                    time.sleep(0.5 * attempt)
        assert last_err is not None
        raise last_err

    def plan(
        self,
        user_query: str,
        intent: Dict[str, Any],
        state_context: Dict[str, Any] | None = None,
    ) -> RetrievalPlan:
        # Deliberately exclude required_data_sources, need_online_paper_search,
        # target_agent and intent category fields from this independent decision.
        now = time.time()
        shared_resources = []
        shared_pool = (state_context or {}).get("shared_pool") or []
        recent_candidates = (state_context or {}).get("recent_paper_candidates") or []
        pool_ids = {item.get("item_id") for item in shared_pool if isinstance(item, dict)}
        raw_resources = list(shared_pool)
        raw_resources.extend(
            candidate for candidate in recent_candidates
            if isinstance(candidate, dict) and candidate.get("shared_item_id") not in pool_ids
        )
        if not raw_resources:
            raw_resources = (state_context or {}).get("shared_resources") or []
        # Deduplicate paired evidence + candidate:<id> records before passing to the planner LLM.
        deduped_by_base: Dict[str, Dict[str, Any]] = {}
        all_resources: List[Dict[str, Any]] = []
        for item in raw_resources:
            if not isinstance(item, dict) or item.get("excluded_as_irrelevant"):
                continue
            iid = str(item.get("item_id") or item.get("shared_item_id") or item.get("resource_id") or "")
            if not iid:
                all_resources.append(item)
                continue
            base_id = iid[len("candidate:"):] if iid.startswith("candidate:") else iid
            existing = deduped_by_base.get(base_id)
            if existing is None:
                copy_item = dict(item)
                deduped_by_base[base_id] = copy_item
                all_resources.append(copy_item)
            else:
                # Prefer evidence item_id as primary selectable id, enrich missing year/url from candidate.
                if str(existing.get("item_id") or "").startswith("candidate:") and not iid.startswith("candidate:"):
                    existing["item_id"] = iid
                    existing["kind"] = item.get("kind", existing.get("kind", "evidence"))
                for field in ("year", "evidence_level", "superseded_by", "source"):
                    if not existing.get(field) and item.get(field):
                        existing[field] = item[field]
        for item in all_resources:
            if not isinstance(item, dict):
                continue
            fetched_at = item.get("last_fetched_at") or item.get("updated_at")
            try:
                age_hours = max(0.0, (now - float(fetched_at)) / 3600.0) if fetched_at else None
            except (TypeError, ValueError):
                age_hours = None
            shared_resources.append({
                "item_id": item.get("item_id") or item.get("shared_item_id") or item.get("resource_id"),
                "kind": item.get("kind", "evidence"),
                "title": item.get("title") or item.get("doc_name"),
                "task": item.get("task"),
                "source": item.get("source") or item.get("doc_type"),
                "year": item.get("year"),
                "age_hours_since_fetch": round(age_hours, 1) if age_hours is not None else None,
                "evidence_level": item.get("evidence_level"),
                "superseded_by": item.get("superseded_by"),
                "entities": item.get("entities", []),
            })
        task_context = {
            "shared_task": (state_context or {}).get("shared_task"),
            "evidence_gap": (state_context or {}).get("evidence_gap"),
            "current_utc": datetime.now(timezone.utc).isoformat(),
            "user_query": user_query,
            "task_description": intent.get("intent", ""),
            "task_segments": intent.get("task_segments", []),
            "query_views": build_retrieval_probes(user_query, intent),
            "constraints": intent.get("negative_constraints", []),
            "time_requirement": resolve_retrieval_time_constraint(intent.get("time_constraint")),
            "time_requirement_note": intent.get("time_constraint_note"),
            "active_subject": (state_context or {}).get("active_subject"),
            "active_doc": (state_context or {}).get("active_doc"),
            "local_material_available": bool((state_context or {}).get("local_material_available", False)),
            "available_shared_resources": shared_resources,
            "search_history": (state_context or {}).get("search_history") or [],
            "retrieved_evidence": (state_context or {}).get("retrieved_evidence") or [],
        }
        verify_task = bool((state_context or {}).get("verify_task_against_original"))
        if verify_task:
            task_context.update(
                verify_task_against_original=True,
                proposed_intent={key: value for key, value in intent.items()
                                 if key not in {"required_data_sources", "need_online_paper_search", "target_agent"}},
                previous_subject=(state_context or {}).get("previous_subject"),
                history_context=(state_context or {}).get("history_context") or "",
            )
        data = self._chat_json([
            {"role": "system", "content": self.SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(task_context, ensure_ascii=False)},
        ])
        plan = RetrievalPlan(**data)
        if verify_task:
            alignment = plan.task_alignment
            if alignment is not None and isinstance(alignment.corrected_fields, dict) and alignment.corrected_fields:
                zh_rubric_keys = {"主体", "任务", "任务动作", "要做什么", "研究对象", "期望产出", "限定条件", "要验证什么", "实证分析", "得到什么结论"}
                if alignment.status in {"corrected", "matched"} and set(alignment.corrected_fields).issubset(zh_rubric_keys):
                    # 模型将中文核对维度名称当成了 corrected_fields 键名，说明并非实质 schema 字段冲突，自动归一为 matched
                    alignment = TaskAlignment(status="matched", issues=[], corrected_fields={})
                    plan.task_alignment = alignment
                    plan.is_resolved = True
            if alignment is None or alignment.status == "unresolved" or (
                    alignment.status == "corrected" and not alignment.corrected_fields) or (
                    alignment.status == "matched" and alignment.corrected_fields):
                plan.task_alignment = TaskAlignment(status="unresolved", issues=(alignment.issues if alignment else [])
                                                   or ["未返回有效的原话对照结果"])
                plan.is_resolved = False
                plan.reasoning = "主体与任务对照原始内容尚未完成，未执行检索。"
        available_record_ids = {
            str(item.get("item_id") or item.get("shared_item_id") or item.get("resource_id"))
            for item in all_resources if isinstance(item, dict)
            and (item.get("item_id") or item.get("shared_item_id") or item.get("resource_id"))
        }
        plan.selected_shared_item_ids = list(dict.fromkeys(
            item_id for item_id in plan.selected_shared_item_ids if item_id in available_record_ids))
        available_evidence_ids = {
            str(item.get("item_id") or item.get("shared_item_id") or item.get("resource_id"))
            for item in all_resources
            if isinstance(item, dict) and item.get("kind", "evidence") in {"evidence", "candidate"}
            and (item.get("item_id") or item.get("shared_item_id") or item.get("resource_id"))
        }
        if (
            plan.is_resolved and plan.requires_evidence
            and not (plan.local_search or plan.online_search)
            and not available_evidence_ids.intersection(plan.selected_shared_item_ids)
        ):
            # Do not accept model confidence or a previous answer as a source.
            if task_context["local_material_available"]:
                plan.local_search = True
            else:
                plan.is_resolved = False
                plan.reasoning = "专业任务尚无可追溯资料依据；未选择可用证据或允许的检索渠道。"
        if not plan.is_resolved:
            plan.local_search = False
            plan.online_search = False
            plan.include_github = False
            plan.include_web = False
            plan.include_datasets = False
            plan.parallel_search = False
            plan.selected_shared_item_ids = []
            plan.queries = []
        if not plan.online_search:
            plan.include_github = False
            plan.include_web = False
            plan.include_datasets = False
        if not (plan.local_search and plan.online_search):
            plan.parallel_search = False
        return plan

    def assess_coverage(self, user_query: str, intent: Dict[str, Any], evidence: List[Dict[str, Any]],
                        search_history: List[Dict[str, Any]] | None = None) -> RetrievalCoverage:
        """Assess actual returned evidence and propose only concrete missing pieces."""
        request_text = (intent.get("shared_task") or {}).get("original_user_query", user_query)
        payload = {
            "shared_task": intent.get("shared_task"),
            "user_query": request_text,
            "task_segments": intent.get("task_segments") or [],
            "required_tasks": [{"task_id": idx, "task": task}
                               for idx, task in enumerate(intent.get("task_segments") or [], 1)],
            "constraints": intent.get("negative_constraints") or [],
            "time_requirement": intent.get("time_constraint"),
            "time_requirement_note": intent.get("time_constraint_note"),
            "search_history": search_history or [],
            "evidence": [
                {"evidence_id": idx, **{k: item.get(k) for k in ("doc_name", "doc_type", "location_label", "text", "summary", "url", "evidence_level", "provenance")}}
                for idx, item in enumerate(evidence, 1) if isinstance(item, dict)
            ],
            "instructions": (
                "请对照已检索资料，逐项评估用户的每项明确任务要求（Evaluate EVERY explicit task requirement），包括任务范围、来源限制与时间要求；所有说明字段（summary、note、rationale、strategy、reason）统一使用中文。"
                "任务解析仅供理解原话参考，不得额外增加用户未提出的验收条件。"
                "返回与 required_tasks 通过 task_ids 关联的 task_checks，保持 requirement 表述稳定，标注 status (supported|partial|missing)、evidence_ids、简明已核实的 supported_facts 及具体中文说明 note。"
                "【核心准则】：本学科公认的基础理论、数学公式推导与标准算法机理不需要外部论文逐句背书；只要相应任务已有相关论文摘要或本地教材片段支撑，即应判定为 status='supported'，并返回 sufficient=true、gaps=[]。"
                "先检查 search_history；仅当用户明确要求的子任务完全缺乏相关资料，且存在实质不同的检索策略（materially different strategy）时，才提出补充检索。"
                "绝不要仅仅为了给已有摘要索取全文、或为了穷尽整个学科综述而追加 gap 查询。"
                "对于 irrelevant_evidence（明确无关资料），仅当资料与本轮全部任务要求及交叉学科视角均毫无关联时（例如单学科提问时本地向量库强行召回的非相关书籍、或关键词偶合的无关学科综述），才必须列入 irrelevant_evidence 并给出具体的主题不匹配中文原因，同时在 basis 中分别引用 request/visual_context 原句与目标资料（标题或正文）原句；若当前为跨学科/交叉研究问题，服务于任一子学科或交叉背景的资料均应保留，不得仅因属于另一学科而排除；主题相关但细节不确定或缺少全文时也应保留。"
                "返回 JSON：sufficient, task_checks [{requirement,task_ids,status,evidence_ids,supported_facts,note}], "
                "irrelevant_evidence [{evidence_id,reason,basis:[{source,quote,evidence_id}]}], gaps [{query,rationale,sources,requirement,strategy}], unresolved, summary。"
                "sources 可选用 local,academic,web,github,datasets 或留空。"
                + TASK_COVERAGE_GUIDANCE + "\n" + EVIDENCE_GUIDANCE
            ),
        }
        raw_coverage = self._chat_json([
            {"role": "system", "content": "你是学术检索证据覆盖度评估专家。请严格基于已检出资料与学科理论边界进行评估，统一使用中文说明，绝不捏造事实。"},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ])
        coverage = RetrievalCoverage(**_normalize_coverage_payload(raw_coverage))
        inspected_evidence = apply_evidence_relevance(evidence, coverage.irrelevant_evidence,
            request_text, (intent.get("shared_task") or {}).get("visual_context", ""))
        available_ids = {idx for idx, item in enumerate(evidence, 1) if isinstance(item, dict)
                         and (item.get("text") or item.get("summary"))
                         and not inspected_evidence[idx - 1].get("excluded_as_irrelevant")}
        for check in coverage.task_checks:
            check.evidence_ids = [idx for idx in check.evidence_ids if idx in available_ids]
            if not check.evidence_ids:
                check.supported_facts = []
            if check.status != "missing" and not check.evidence_ids:
                check.status = "missing"
                check.note = check.note or "未定位到实际资料支持"
        checked_tasks = {task_id for check in coverage.task_checks for task_id in check.task_ids}
        missing_tasks = {task["task_id"] for task in payload["required_tasks"]} - checked_tasks
        coverage.unresolved.extend(f"任务 {task_id} 尚未完成证据覆盖核验" for task_id in sorted(missing_tasks))
        for task in payload["required_tasks"]:
            if task["task_id"] not in missing_tasks:
                continue
            detail = task["task"]
            query = str(detail.get("retrieval_query") or detail.get("query") or detail.get("task")
                        or detail.get("object") or "") if isinstance(detail, dict) else str(detail)
            if query.strip() and not any(retrieval_query_key(gap.query) == retrieval_query_key(query) for gap in coverage.gaps):
                coverage.gaps.append(RetrievalGap(
                    query=query, requirement=f"任务 {task['task_id']}",
                    rationale="用户明确要求的子任务尚未核验资料覆盖",
                    strategy="检索遗漏子任务的直接依据",
                ))
        if (not coverage.task_checks or coverage.gaps or coverage.unresolved
                or any(check.status != "supported" for check in coverage.task_checks)):
            coverage.sufficient = False
        return coverage
