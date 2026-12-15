#!/usr/bin/env python3
"""
竹知静思（0815）· 0 Token 确定性工程基准评测套件
运行方式：
    PYTHONPATH=. python eval/run_deterministic_benchmark.py

完全本地运行、零外部 API / Token 消耗，自动生成可复现量化报告 eval/benchmark_report.md。
"""

from __future__ import annotations

import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from retrieval_planner import apply_evidence_relevance, renumber_citations_and_evidence
from subject_memory import transition_subject_state
from workflow_contracts import append_answer, citation_integrity, merge_evidence


def bench_subject_memory() -> Dict[str, Any]:
    """1. 确定性主体状态机：多轮 INIT / INHERIT / APPEND / REPLACE 与空继承防护"""
    t0 = time.perf_counter()
    passed = 0
    total = 0

    def check(cond: bool):
        nonlocal passed, total
        total += 1
        if cond:
            passed += 1

    # Case 1: Empty INHERIT must NOT hallucinate a topic
    s0 = transition_subject_state({}, "INHERIT", "那它的边界条件呢？", subject_entity="")
    check(not (s0.get("subject") or "").strip())

    # Case 2: INIT sets primary subject
    s1 = transition_subject_state({}, "INIT", "推导 2D Yang-Mills 瞬子", subject_entity="2D Yang-Mills Instantons")
    check("2D Yang-Mills" in (s1.get("subject") or ""))

    # Case 3: INHERIT preserves primary subject on short pronoun follow-up
    s2 = transition_subject_state(s1, "INHERIT", "这里面场的设计原则是什么？", subject_entity="")
    check(s2.get("subject") == s1.get("subject"))

    # Case 4: APPEND extends without losing original subject
    s3 = transition_subject_state(s2, "APPEND", "对比 Polyakov 拓扑刚性弦", subject_entity="Polyakov Rigid String")
    subj3 = str(s3.get("subject") or "")
    check("2D Yang-Mills" in subj3 and "Polyakov" in subj3)

    # Case 5: REPLACE resets to new subject cleanly (no stale subject bleed)
    s4 = transition_subject_state(s3, "REPLACE", "换个话题，讲一下 Flow Matching", subject_entity="Flow Matching")
    check("Flow Matching" in str(s4.get("subject") or ""))
    check("2D Yang-Mills" not in str(s4.get("subject") or "") and len(s3.get("evolution_path") or []) >= 2)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "name": "确定性主体状态机 (subject_memory)",
        "passed": passed,
        "total": total,
        "rate": passed / total if total else 0.0,
        "elapsed_ms": round(elapsed_ms, 2),
    }


def bench_citation_and_math_protection() -> Dict[str, Any]:
    """2. 引用漂移纠偏、合并括号展开、连续重排与 LaTeX 数学区间零误伤"""
    t0 = time.perf_counter()
    passed = 0
    total = 0

    base_ev = [
        {"title": "AlphaNet: Scalable Graph Reasoning", "content": "AlphaNet achieves 92% on graph tasks."},
        {"title": "BetaFormer: Sparse Attention for Physics", "content": "BetaFormer reduces complexity to O(N log N)."},
        {"title": "GammaDiffusion: Flow Matching Fields", "content": "GammaDiffusion uses optimal transport."},
    ]

    cases = [
        # (draft, expected_must_contain, expected_must_not_contain)
        (
            "在区间 $[0, 1]$ 上，BetaFormer 提出稀疏注意力 [2, 3]，而 AlphaNet 用于图推理 [1]。",
            ["$[0, 1]$", "[1]", "[2]", "[3]"],
            ["[2, 3]"],
        ),
        (
            "考虑闭区间 $x \\in [1, 2]$ 与公式 \\[f(x) = [0, 1]\\]，GammaDiffusion 给出最优传输解 [3]。",
            ["$x \\in [1, 2]$", "\\[f(x) = [0, 1]\\]", "[1]"],
            ["[3]"],
        ),
        (
            "行内公式 \\(y \\in [2, 3]\\) 不应被改写；AlphaNet 的结论见 [1]，GammaDiffusion 见 [3]。",
            ["\\(y \\in [2, 3]\\)", "[1]", "[2]"],
            ["[3]"],
        ),
        (
            "合并引用 [1, 2, 3] 应展开为连续单点引用，且矩阵 $A_{[1,2]}$ 保持原样。",
            ["$A_{[1,2]}$", "[1]", "[2]", "[3]"],
            ["[1, 2, 3]"],
        ),
    ]

    for draft, must_have, must_not in cases:
        out_md, out_ev = renumber_citations_and_evidence(draft, [dict(e) for e in base_ev])
        total += 1
        ok = all(s in out_md for s in must_have) and all(s not in out_md for s in must_not)
        # Also verify contiguous numbering 1..K outside math
        diag = citation_integrity(out_md, out_ev)
        ok = ok and (not diag["unknown_ids"])
        if ok:
            passed += 1

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "name": "引用重排与 LaTeX 数学零误伤 (retrieval_planner)",
        "passed": passed,
        "total": total,
        "rate": passed / total if total else 0.0,
        "elapsed_ms": round(elapsed_ms, 2),
    }


def bench_bilateral_quote_exclusion() -> Dict[str, Any]:
    """3. 双边逐字引文证据排除核验 (apply_evidence_relevance)"""
    t0 = time.perf_counter()
    passed = 0
    total = 0

    ev = [
        {"title": "4-bit LoRA Quantization Study", "text": "We apply 4-bit quantization and LoRA adapters to LLMs."},
        {"title": "Sparse MoE Routing", "text": "Mixture-of-Experts routing improves inference throughput without quantization."},
    ]
    user_q = "请评估推理加速方案，但严格排除 4-bit 量化压缩。"

    # Case 1: Valid bilateral quotes -> must exclude item 1
    total += 1
    res1 = apply_evidence_relevance(
        [dict(e) for e in ev],
        [{
            "evidence_id": 1,
            "reason": "用户排除 4-bit 量化压缩",
            "basis": [
                {"source": "request", "quote": "排除 4-bit 量化压缩"},
                {"source": "evidence", "evidence_id": 1, "quote": "4-bit quantization"},
            ],
        }],
        user_query=user_q,
    )
    if bool(res1[0].get("excluded_as_irrelevant")) and not res1[1].get("excluded_as_irrelevant"):
        passed += 1

    # Case 2: Hallucinated/mismatched quote -> must NOT exclude item 2
    total += 1
    res2 = apply_evidence_relevance(
        [dict(e) for e in ev],
        [{
            "evidence_id": 2,
            "reason": "幻觉排除",
            "basis": [
                {"source": "request", "quote": "排除 MoE"},
                {"source": "evidence", "evidence_id": 2, "quote": "Mixture-of-Experts"},
            ],
        }],
        user_query=user_q,
    )
    if not res2[1].get("excluded_as_irrelevant"):
        passed += 1

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "name": "双边逐字引文证据排除核验 (apply_evidence_relevance)",
        "passed": passed,
        "total": total,
        "rate": passed / total if total else 0.0,
        "elapsed_ms": round(elapsed_ms, 2),
    }


def bench_immutable_append_and_merge() -> Dict[str, Any]:
    """4. 不可变正文增量追加 + 稳定编号证据合并 (workflow_contracts)"""
    t0 = time.perf_counter()
    passed = 0
    total = 0

    orig = "### 主研定稿\n根据 D1-膜计算，配分函数复现二次 Maxwell 作用量 [1]。"
    addition = "补充核验：Aharony et al. (2024) 给出零耦合极限对照 [2]。"
    merged_ans, preserved = append_answer(orig, addition)
    total += 1
    if preserved and merged_ans.startswith(orig) and addition in merged_ans:
        passed += 1

    # Stable-index merge across arXiv v1 & v2 alias
    e1 = [{"title": "Instantons in 2D YM", "arxiv_id": "2612.17330v1", "text": "Section 1 abstract.", "evidence_level": "abstract"}]
    e2 = [
        {"title": "Instantons in 2D YM", "arxiv_id": "2612.17330v2", "text": "Section 3 disc amplitude derivation.", "evidence_level": "full_text"},
        {"title": "Polyakov Rigid String", "doi": "10.1007/jhep07(2024)063", "text": "Zero coupling limit.", "evidence_level": "abstract"},
    ]
    merged_ev, delta = merge_evidence(e1, e2)
    total += 1
    if len(merged_ev) == 2 and "Section 3" in str(merged_ev[0].get("text", "")) and len(delta) == 2:
        passed += 1

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "name": "不可变正文追加与稳定编号合并 (workflow_contracts)",
        "passed": passed,
        "total": total,
        "rate": passed / total if total else 0.0,
        "elapsed_ms": round(elapsed_ms, 2),
    }


def bench_library_auto_classify() -> Dict[str, Any]:
    """5. 藏书阁零 API 自动归类准确率与吞吐 (backend_api._auto_classify_library_book)"""
    # Parse rules directly from backend_api without booting ChromaDB/LLM
    import ast
    src = (ROOT / "backend_api.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    ns: Dict[str, Any] = {"re": re, "Path": Path, "Optional": Any, "Tuple": Tuple, "List": List}
    for node in tree.body:
        if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", "") == "_LIBRARY_AUTO_CLASSIFY_RULES":
            exec(compile(ast.Module(body=[node], type_ignores=[]), "<rules>", "exec"), ns)
        elif isinstance(node, ast.FunctionDef) and node.name == "_auto_classify_library_book":
            exec(compile(ast.Module(body=[node], type_ignores=[]), "<fn>", "exec"), ns)
    classify = ns["_auto_classify_library_book"]

    samples = [
        ("Peskin_Schroeder_Quantum_Field_Theory.pdf", "01_PHYSICS_物理学/06_高能与粒子物理_hep"),
        ("Gravitation_and_Cosmology_Weinberg.pdf", "01_PHYSICS_物理学/08_广义相对论与引力_gr-qc"),
        ("Sakurai_Modern_Quantum_Mechanics.pdf", "01_PHYSICS_物理学/03_量子物理与量子信息_quant-ph"),
        ("Condensed_Matter_Field_Theory_Altland.pdf", "01_PHYSICS_物理学/04_凝聚态与统计物理_cond-mat"),
        ("2612.19001_astro-ph_galaxy.pdf", "01_PHYSICS_物理学/09_天体物理与宇宙学_astro-ph"),
        ("Nonlinear_Dynamics_and_Chaos_Strogatz.pdf", "01_PHYSICS_物理学/05_非线性与复杂系统_nlin"),
        ("深度学习_Goodfellow.pdf", "02_CS_计算机科学/01_人工智能与机器学习_cs-ai"),
        ("Attention_Is_All_You_Need_Transformer_LLM.pdf", "02_CS_计算机科学/02_大语言模型_NLP与多模态_cs-cl-cv"),
        ("LangGraph_Multi_Agent_Reinforcement_Learning.md", "02_CS_计算机科学/03_智能体与强化学习_agents-rl"),
        ("Operating_System_Concepts_Linux_Kernel.pdf", "02_CS_计算机科学/04_计算机系统与编程_cs-sys"),
        ("Introduction_to_Algorithms_CLRS.pdf", "02_CS_计算机科学/05_理论计算机与算法_cs-theory"),
        ("Convex_Optimization_Boyd.pdf", "03_MATH_数学/05_计算数学与最优化"),
        ("Linear_Algebra_Done_Right_Strang.pdf", "03_MATH_数学/02_代数与数论_math-algebra"),
        ("Algebraic_Topology_Hatcher.pdf", "03_MATH_数学/03_几何与拓扑_math-geom-topo"),
        ("随机过程与概率论.pdf", "03_MATH_数学/04_概率_组合与逻辑_math-prob-logic"),
        ("Digital_Signal_Processing_Oppenheim.pdf", "04_EESS_电气与系统科学/01_信号与图像处理_eess-sp-iv"),
        ("MATLAB数值仿真与数学建模.pdf", "04_EESS_电气与系统科学/03_数值仿真与MATLAB工程"),
        ("Bayesian_Data_Analysis_Statistical_Inference.pdf", "05_STAT_统计学/01_数理统计与概率模型_stat-th"),
        ("AlphaFold_Protein_Folding_Bioinformatics.pdf", "06_Q-BIO_定量生物学/01_计算生物与生物信息_q-bio"),
        ("Options_Futures_Quantitative_Finance_Hull.pdf", "07_Q-FIN_量化金融/01_金融数学与量化交易_q-fin"),
        ("Microeconomics_Econometrics_Wooldridge.pdf", "08_ECON_经济学/01_经济学与计量经济_econ"),
        # Ambiguous generic filenames MUST safely fall back to inbox
        ("document_001.pdf", "_00_待分拣收件箱"),
        ("notes_2026.md", "_00_待分拣收件箱"),
        ("scan_untitled.pdf", "_00_待分拣收件箱"),
    ]

    t0 = time.perf_counter()
    passed = 0
    misses = []
    for fname, expected_dir in samples:
        got_dir, _, _ = classify(fname, None, "_00_待分拣收件箱")
        if got_dir == expected_dir:
            passed += 1
        else:
            misses.append((fname, expected_dir, got_dir))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "name": "藏书阁零 API 自动归类与安全兜底 (_auto_classify)",
        "passed": passed,
        "total": len(samples),
        "rate": passed / len(samples),
        "elapsed_ms": round(elapsed_ms, 2),
        "misses": misses,
    }


def bench_security_and_contracts() -> Dict[str, Any]:
    """6. 关键安全与接口契约静态/代码级回归核验"""
    t0 = time.perf_counter()
    passed = 0
    total = 0

    def check(cond: bool):
        nonlocal passed, total
        total += 1
        if cond:
            passed += 1

    backend_src = (ROOT / "backend_api.py").read_text(encoding="utf-8")
    rag_src = (ROOT / "document_rag_engine.py").read_text(encoding="utf-8")
    mcp_src = (ROOT / "mcp_server.py").read_text(encoding="utf-8")
    app_js = (ROOT / "static/js/app.js").read_text(encoding="utf-8")

    # 1. /api/audio/{filename} no longer falls back to BASE_DIR / filename
    audio_block = backend_src.split("async def get_tts_audio_by_name")[1][:900]
    check("BASE_DIR / filename" not in audio_block and "allowed_audio_exts" in audio_block)
    # 2. /api/chat runs in asyncio.to_thread
    chat_block = backend_src.split("async def chat_endpoint")[1][:300]
    check("asyncio.to_thread(_execute_chat_workflow" in chat_block)
    # 3. import_folder & export/obsidian enforce _require_localhost
    import_block = backend_src.split("async def import_library_folder")[1][:350]
    obsidian_block = backend_src.split("async def export_to_obsidian")[1][:350]
    check("_require_localhost(request)" in import_block and "_require_localhost(request)" in obsidian_block)
    # 4. MCP get_ingested_manifest exists & stdio banner goes to stderr
    check("def get_ingested_manifest(self)" in rag_src)
    check("stderr" in mcp_src.split('if __name__ == "__main__":')[1])
    # 5. Mermaid strict mode & no broken \(...\] regex in app.js
    check("securityLevel: 'strict'" in app_js)
    check(r"\\\([\s\S]*?\\\]" not in app_js)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "name": "安全边界与关键回归契约核验",
        "passed": passed,
        "total": total,
        "rate": passed / total if total else 0.0,
        "elapsed_ms": round(elapsed_ms, 2),
    }


def main():
    results = [
        bench_subject_memory(),
        bench_citation_and_math_protection(),
        bench_bilateral_quote_exclusion(),
        bench_immutable_append_and_merge(),
        bench_library_auto_classify(),
        bench_security_and_contracts(),
    ]

    total_passed = sum(r["passed"] for r in results)
    total_cases = sum(r["total"] for r in results)
    total_ms = sum(r["elapsed_ms"] for r in results)

    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        "# 竹知静思（0815）确定性工程基准评测报告",
        "",
        f"> 生成时间：{now_str} · LLM Token 消耗：**0** · 总耗时：**{total_ms:.2f} ms** · 总通过率：**{total_passed}/{total_cases} ({(total_passed/total_cases)*100:.1f}%)**",
        "",
        "| 评测模块 | 通过 / 总数 | 通过率 | 耗时 (ms) |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for r in results:
        lines.append(f"| {r['name']} | {r['passed']} / {r['total']} | {r['rate']*100:.1f}% | {r['elapsed_ms']:.2f} |")
    lines.append("")
    lines.append("## 复现命令")
    lines.append("```bash")
    lines.append("PYTHONPATH=. python eval/run_deterministic_benchmark.py")
    lines.append("```")

    report_path = ROOT / "eval" / "benchmark_report.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\n".join(lines))
    for r in results:
        if r.get("misses"):
            print("Misses:", r["misses"])
    sys.exit(0 if total_passed == total_cases else 1)


if __name__ == "__main__":
    main()
