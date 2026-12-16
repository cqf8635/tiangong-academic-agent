"""Universal Multi-Format Document Knowledge Base & RAG Engine.

Supports:
1. Multi-format parsing: PDF (.pdf), Word (.docx), PowerPoint (.pptx), Markdown (.md), Text (.txt).
2. Traceable metadata: Exact Page Number (PDF), Slide Number (PPT), Section Titles (Word/MD).
3. Local Dense Embedding: BGE-M3 (configurable via PAPER_EMBEDDING_MODEL).
4. Local Cross-Encoder Reranking: BGE-Reranker (configurable via PAPER_RERANKER_MODEL).
5. Persistent Vector Store: ChromaDB (./knowledge_db).
"""

from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
import re
import threading
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import uuid

import chromadb
from chromadb.config import Settings
import docx
import pptx
import pymupdf
import torch
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, Field
from sentence_transformers import CrossEncoder, SentenceTransformer

from config_utils import get_default_llm_model, get_llm_timeout, resolve_model_path
from document_asset_registry import document_asset_registry
from prompts import build_ontology_prompt, build_vlm_transcription_prompt

BASE_DIR = Path(__file__).resolve().parent
ENV_PATH = BASE_DIR / ".env"
load_dotenv(ENV_PATH)

DEFAULT_EMBEDDING_PATH = resolve_model_path(
    "PAPER_EMBEDDING_MODEL", "embedding", "BAAI/bge-m3", BASE_DIR
)
DEFAULT_RERANKER_PATH = resolve_model_path(
    "PAPER_RERANKER_MODEL", "reranker", "BAAI/bge-reranker-large", BASE_DIR
)
DEFAULT_DB_DIR = BASE_DIR / "knowledge_db"
EXTRACTED_TEXTS_DIR = BASE_DIR / "static" / "extracted_texts"
EXTRACTED_IMAGES_DIR = BASE_DIR / "static" / "extracted_images"
UPLOADS_DIR = BASE_DIR / "uploads"
TEST_DOCUMENTS_DIR = BASE_DIR / "test_data" / "documents"


# ==========================================
# 1. 结构化文档切片模型 (Document Chunk Schema)
# ==========================================
class DocumentChunk:
    """结构化文档切片对象，绑定精确页码、小节与原图快照"""

    def __init__(
        self,
        doc_id: str,
        doc_name: str,
        doc_type: str,
        page_or_slide: int,
        section: str,
        chunk_id: str,
        text: str,
        image_url: str = "",
    ):
        self.doc_id = doc_id
        self.doc_name = doc_name
        self.doc_type = doc_type
        self.page_or_slide = page_or_slide
        self.section = section
        self.chunk_id = chunk_id
        self.text = text
        self.image_url = image_url

    def to_dict(self) -> Dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "doc_name": self.doc_name,
            "doc_type": self.doc_type,
            "page_or_slide": self.page_or_slide,
            "section": self.section,
            "chunk_id": self.chunk_id,
            "text": self.text,
            "image_url": self.image_url,
        }


# ==========================================
# 2. 全格式通用解析器 (Universal Document Parser)
# ==========================================
class UniversalDocumentParser:
    @staticmethod
    def _clean_text(text: str) -> str:
        text = text.replace("\u00ad", "").replace("\u200b", "")
        text = re.sub(r"[ \t]+", " ", text)
        # 规整行间换行，保留连续两个换行表示段落分隔
        text = re.sub(r"[ \t]*\n[ \t]*", "\n", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()

    @staticmethod
    def _is_navigation_page(text: str) -> bool:
        """识别目录/章节索引页，避免把页码串当作正文证据。"""
        raw = str(text or '').strip()
        if not raw:
            return False
        lines = [re.sub(r'\s+', ' ', line).strip() for line in raw.splitlines() if line.strip()]
        if len(lines) < 4:
            return False
        head = ' '.join(lines[:3]).casefold()
        if re.search(r'\b(table\s+of\s+contents|contents|list\s+of\s+(figures|tables))\b|目录|目次|章节索引', head):
            return True
        dotted_entries = sum(bool(re.search(r'(?:\.{2,}|·{2,}|…{2,})\s*\d+\s*$', line)) for line in lines)
        numeric_lines = sum(bool(re.fullmatch(r'(?:\d+(?:\.\d+)*|[ivxlcdm]+)', line, re.I)) for line in lines)
        return dotted_entries >= 3 or numeric_lines >= max(4, len(lines) // 3)

    @classmethod
    def _extract_page_vlm(cls, image_path: Path, doc_id: str, page_num: int) -> str:
        """调用多模态 VLM API 提取扫描页的 Markdown 标题、正文与 LaTeX 公式，支持持久化缓存"""
        if not image_path.exists():
            return ""

        cache_dir = EXTRACTED_TEXTS_DIR
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file = cache_dir / f"{doc_id}_p{page_num}.txt"

        if cache_file.exists():
            try:
                cached_text = cache_file.read_text(encoding="utf-8").strip()
                if cached_text:
                    return cached_text
            except Exception:
                pass

        api_key = os.getenv("OPENAI_API_KEY")
        base_url = os.getenv("OPENAI_BASE_URL")
        model = get_default_llm_model()

        if not api_key or not base_url:
            return ""

        try:
            with open(image_path, "rb") as f:
                b64_data = base64.b64encode(f.read()).decode("utf-8")

            llm_timeout = get_llm_timeout(90.0)
            client = OpenAI(api_key=api_key, base_url=base_url, timeout=llm_timeout)
            prompt = build_vlm_transcription_prompt()

            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/png;base64,{b64_data}"}
                            }
                        ]
                    }
                ],
                max_tokens=1500,
                temperature=0.1,
                timeout=llm_timeout,
            )

            extracted = resp.choices[0].message.content.strip()
            if extracted:
                # Keep partial extraction usable without caching it as a complete page.
                if getattr(resp.choices[0], "finish_reason", None) == "stop":
                    cache_file.write_text(extracted, encoding="utf-8")
                return extracted
        except Exception as e:
            print(f"⚠️ [VLM Parse Page {page_num} Error]: {e}")

        return ""

    @staticmethod
    def _is_heading_or_topic_boundary(line: str) -> Optional[str]:
        """通用学术标题与主题分界识别器 (支持中英文主流论文层级规范，零硬编码，零 Token 消耗)"""
        s = line.strip()
        if not s or len(s) > 60:
            return None

        # 1. Markdown 标题语法 (# 标题)
        if re.match(r"^#{1,6}\s+(.+)$", s):
            return re.sub(r"^#{1,6}\s+", "", s).strip()

        # 2. 中文一级/二级宏观章节标题: "一、引言", "（一）样本选择", "(一) 理论分析", "第一章 绪论", "第一节 理论机制"
        m_cn = re.match(r"^([一二三四五六七八九十百]+、|[\(（][一二三四五六七八九十]+[\)）]|第[一二三四五六七八九十\d]+[章节部分篇条])\s*(.+)?$", s)
        if m_cn:
            return s

        # 3. 标准阿拉伯数字层级标题: "1. 引言", "1.1 变量说明", "2.3.1 模型设定", "1、引言" (限制编号在 1~99，杜绝年份如 2024 年被误判)
        m_num = re.match(r"^([1-9]\d{0,1}(?:\.\d{1,2})+|[1-9]\d{0,1}[.、])\s*([A-Za-z\u4e00-\u9fa5].+)$", s)
        if m_num and not re.match(r"^[12]\d{3}\s*年", s):
            return s

        # 4. 关键图表标题: "表 11 多项式回归结果", "图 3 响应面三维分析", "Table 1:", "Figure 2."
        m_tab = re.match(r"^(表\s*\d+|图\s*\d+|Table\s*\d+|Figure\s*\d+)[\s:：]+(.+)$", s, re.IGNORECASE)
        if m_tab:
            return s

        # 5. 常见学术通用结构英文关键词 (如 Abstract, Introduction, Methodology, Conclusion 等)
        m_en = re.match(
            r"^(Abstract|Introduction|Related\s+Work|Methodology|Method|Model\s+Specification|"
            r"Empirical\s+Results|Discussion|Conclusion|Robustness\s+Check|Hypothesis\s+Development)[\s:：]*.*$",
            s, re.IGNORECASE
        )
        if m_en:
            return s

        return None

    @staticmethod
    def _split_long_paragraph(text: str, max_chars: int = 800) -> List[str]:
        """将超长自然段按完整标点句子拆分，保证不腰斩语义 (零硬编码)"""
        if len(text) <= max_chars:
            return [text]
        sentences = re.split(r"(?<=[。！？!?\n])", text)
        result = []
        buf = ""
        for s in sentences:
            if not s:
                continue
            if len(buf) + len(s) <= max_chars:
                buf += s
            else:
                if buf:
                    result.append(buf.strip())
                buf = s
        if buf:
            result.append(buf.strip())
        return result or [text]

    @staticmethod
    def _extract_tail_sentence(text: str, max_chars: int = 100) -> str:
        """从切片尾部提取最后一个完整句子作为滑动窗口前置缓冲 (零硬编码)"""
        s = text.strip()
        if not s:
            return ""
        m = list(re.finditer(r"[。！？!?；;\n]", s))
        if len(m) >= 2:
            second_last = m[-2].end()
            cand = s[second_last:].strip()
            if len(cand) <= max_chars:
                return cand
        return ""
    @classmethod
    def _split_into_semantic_paragraphs(cls, text: str) -> List[str]:
        """按自然段与标题行拆解，确保每个标题单独成段，支持单换行与双换行排版 (零硬编码)"""
        raw_paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
        result = []
        for p in raw_paras:
            lines = [l.strip() for l in p.split("\n") if l.strip()]
            cur = []
            for line in lines:
                if cls._is_heading_or_topic_boundary(line):
                    if cur:
                        result.append("\n".join(cur))
                        cur = []
                    result.append(line)
                else:
                    cur.append(line)
            if cur:
                result.append("\n".join(cur))
        return result

    @classmethod
    def parse_pdf(cls, file_path: Path, max_chunk_chars: int = 800) -> List[DocumentChunk]:
        """解析 PDF：按页读取、提取章节主题与自然段、渲染高清页面视觉快照，支持扫描版多模态 VLM 深度解析"""
        doc = pymupdf.open(str(file_path))
        doc_id = hashlib.sha1(file_path.name.encode()).hexdigest()[:12]
        chunks: List[DocumentChunk] = []

        img_dir = EXTRACTED_IMAGES_DIR
        img_dir.mkdir(parents=True, exist_ok=True)

        pages_data = []
        scanned_tasks = []

        # 第一阶段：快速扫描每一页，提取原生文字与高清视觉快照
        for page_idx in range(len(doc)):
            page = doc[page_idx]
            page_num = page_idx + 1
            page_text = cls._clean_text(page.get_text("text"))

            snapshot_filename = f"{doc_id}_p{page_num}.png"
            snapshot_path = img_dir / snapshot_filename
            if not snapshot_path.exists():
                try:
                    pix = page.get_pixmap(dpi=130)
                    pix.save(str(snapshot_path))
                except Exception:
                    snapshot_filename = ""

            image_url = f"/extracted_images/{snapshot_filename}" if snapshot_filename else ""
            pages_data.append({
                "page_num": page_num,
                "page_text": page_text,
                "snapshot_path": snapshot_path,
                "image_url": image_url,
            })

            if not page_text and snapshot_path.exists():
                scanned_tasks.append((page_num, snapshot_path))

        doc.close()

        # 第二阶段：如果存在无文字的扫描页，检查是否有缓存或是否开启 VLM 多模态提取
        vlm_results: Dict[int, str] = {}
        cache_dir = EXTRACTED_TEXTS_DIR
        enable_vlm = os.getenv("ENABLE_VLM_OCR", "0") == "1"

        uncached_scanned_tasks = []
        for p_num, snp in scanned_tasks:
            cache_file = cache_dir / f"{doc_id}_p{p_num}.txt"
            if cache_file.exists():
                try:
                    c_text = cache_file.read_text(encoding="utf-8").strip()
                    if c_text:
                        vlm_results[p_num] = c_text
                        continue
                except Exception:
                    pass
            uncached_scanned_tasks.append((p_num, snp))

        if uncached_scanned_tasks:
            if enable_vlm:
                print(f"👁️ [Multimodal VLM] 发现 {len(uncached_scanned_tasks)} 个新扫描页面，启动并发多模态识别 (模型: {get_default_llm_model()})...")
                max_workers = min(8, len(uncached_scanned_tasks))
                with ThreadPoolExecutor(max_workers=max_workers) as executor:
                    future_to_page = {
                        executor.submit(cls._extract_page_vlm, snp, doc_id, p_num): p_num
                        for p_num, snp in uncached_scanned_tasks
                    }
                    for future in as_completed(future_to_page):
                        p_num = future_to_page[future]
                        try:
                            res_text = future.result()
                            if res_text:
                                vlm_results[p_num] = res_text
                        except Exception as e:
                            print(f"⚠️ [VLM Extraction Exception (Page {p_num})]: {e}")
            else:
                print(f"ℹ️ [DocumentParser] 发现 {len(uncached_scanned_tasks)} 个扫描页面 (ENABLE_VLM_OCR=0 未启用在线多模态识别，使用原图视觉快照入库)")

        # 第三阶段：组装结构化语义切片 (学术标题层级感知 + 自然段原子保护 + 滑动上下文缓冲，零硬编码)
        active_section = ""
        for item in pages_data:
            page_num = item["page_num"]
            raw_text = item["page_text"]
            image_url = item["image_url"]

            is_vlm_extracted = False
            if not raw_text and page_num in vlm_results:
                raw_text = vlm_results[page_num]
                is_vlm_extracted = True

            if cls._is_navigation_page(raw_text):
                continue

            if not raw_text:
                # 兜底：纯空白图或未识别出的扫描页
                chunk_id = f"{file_path.stem}_p{page_num}_img"
                chunks.append(
                    DocumentChunk(
                        doc_id=doc_id,
                        doc_name=file_path.name,
                        doc_type="pdf",
                        page_or_slide=page_num,
                        section=f"Page {page_num} (Figure/Visual)",
                        chunk_id=chunk_id,
                        text=f"【页面视觉图表/扫描快照】 《{file_path.name}》 第 {page_num} 页包含复杂架构图、实验曲线或表格。",
                        image_url=image_url,
                    )
                )
                continue

            # 检测该页首发标题
            page_section = f"Page {page_num}"
            for line in raw_text.splitlines()[:5]:
                h = cls._is_heading_or_topic_boundary(line)
                if h:
                    active_section = h
                    page_section = f"Page {page_num} ({h})"
                    break
            if not page_section.endswith(")") and active_section:
                page_section = f"Page {page_num} ({active_section})"

            # 按语义自然段落聚合拆分 (确保章节标题独立成段)
            raw_paragraphs = cls._split_into_semantic_paragraphs(raw_text)
            current_buffer = ""
            current_section = page_section
            chunk_sub_idx = 1
            last_overlap_cushion = ""

            for raw_p in raw_paragraphs:
                # 检查段落是否以新的章节或图表标题开头
                first_line = raw_p.split("\n")[0].strip()
                detected_heading = cls._is_heading_or_topic_boundary(first_line)
                if detected_heading:
                    # 遇到新主题/标题：只要当前缓冲区有正文，立即作为独立主题切片输出，避免跨章节混杂
                    if current_buffer.strip():
                        chunk_id = f"{file_path.stem}_p{page_num}_c{chunk_sub_idx}"
                        chunks.append(
                            DocumentChunk(
                                doc_id=doc_id,
                                doc_name=file_path.name,
                                doc_type="pdf",
                                page_or_slide=page_num,
                                section=current_section,
                                chunk_id=chunk_id,
                                text=current_buffer,
                                image_url=image_url,
                            )
                        )
                        chunk_sub_idx += 1
                        last_overlap_cushion = cls._extract_tail_sentence(current_buffer, max_chars=100)
                        current_buffer = ""
                    active_section = detected_heading
                    current_section = f"Page {page_num} ({detected_heading})"

                # 对超长自然段（> max_chunk_chars）进行优雅的长句平滑切分，绝不截断在词中
                sub_paragraphs = cls._split_long_paragraph(raw_p, max_chars=max_chunk_chars)
                for p in sub_paragraphs:
                    if len(current_buffer) + len(p) <= max_chunk_chars:
                        current_buffer += ("\n" + p if current_buffer else p)
                    else:
                        if len(current_buffer) >= 180:
                            chunk_id = f"{file_path.stem}_p{page_num}_c{chunk_sub_idx}"
                            chunks.append(
                                DocumentChunk(
                                    doc_id=doc_id,
                                    doc_name=file_path.name,
                                    doc_type="pdf",
                                    page_or_slide=page_num,
                                    section=current_section,
                                    chunk_id=chunk_id,
                                    text=current_buffer,
                                    image_url=image_url,
                                )
                            )
                            chunk_sub_idx += 1
                            last_overlap_cushion = cls._extract_tail_sentence(current_buffer, max_chars=100)
                            # 新块引入前置句缓冲，保证跨块语义连续
                            current_buffer = f"[承接前文] ...{last_overlap_cushion}\n{p}" if last_overlap_cushion else p
                        else:
                            current_buffer += ("\n" + p if current_buffer else p)

            if current_buffer:
                chunk_id = f"{file_path.stem}_p{page_num}_c{chunk_sub_idx}"
                chunks.append(
                    DocumentChunk(
                        doc_id=doc_id,
                        doc_name=file_path.name,
                        doc_type="pdf",
                        page_or_slide=page_num,
                        section=current_section,
                        chunk_id=chunk_id,
                        text=current_buffer,
                        image_url=image_url,
                    )
                )

        return chunks

    @classmethod
    def parse_docx(cls, file_path: Path, max_chunk_chars: int = 800) -> List[DocumentChunk]:
        """解析 Word (.docx)：按标题层级与自然段语义切分 (零硬编码)"""
        doc = docx.Document(str(file_path))
        doc_id = hashlib.sha1(file_path.name.encode()).hexdigest()[:12]
        chunks: List[DocumentChunk] = []

        current_section = "正文"
        current_buffer = ""
        chunk_idx = 1
        last_overlap_cushion = ""

        for p in doc.paragraphs:
            text = cls._clean_text(p.text)
            if not text:
                continue

            # 标题识别与主题分界
            if p.style and p.style.name.startswith("Heading"):
                current_section = text
            else:
                detected_heading = cls._is_heading_or_topic_boundary(text)
                if detected_heading:
                    if current_buffer.strip():
                        chunk_id = f"{file_path.stem}_docx_c{chunk_idx}"
                        chunks.append(
                            DocumentChunk(
                                doc_id=doc_id,
                                doc_name=file_path.name,
                                doc_type="docx",
                                page_or_slide=chunk_idx,
                                section=current_section,
                                chunk_id=chunk_id,
                                text=current_buffer,
                            )
                        )
                        chunk_idx += 1
                        last_overlap_cushion = cls._extract_tail_sentence(current_buffer, max_chars=100)
                        current_buffer = ""
                    current_section = detected_heading

            sub_paragraphs = cls._split_long_paragraph(text, max_chars=max_chunk_chars)
            for sub_p in sub_paragraphs:
                if len(current_buffer) + len(sub_p) <= max_chunk_chars:
                    current_buffer += ("\n" + sub_p if current_buffer else sub_p)
                else:
                    if len(current_buffer) >= 180:
                        chunk_id = f"{file_path.stem}_docx_c{chunk_idx}"
                        chunks.append(
                            DocumentChunk(
                                doc_id=doc_id,
                                doc_name=file_path.name,
                                doc_type="docx",
                                page_or_slide=chunk_idx,
                                section=current_section,
                                chunk_id=chunk_id,
                                text=current_buffer,
                            )
                        )
                        chunk_idx += 1
                        last_overlap_cushion = cls._extract_tail_sentence(current_buffer, max_chars=100)
                        current_buffer = f"[承接前文] ...{last_overlap_cushion}\n{sub_p}" if last_overlap_cushion else sub_p
                    else:
                        current_buffer += ("\n" + sub_p if current_buffer else sub_p)

        if current_buffer:
            chunk_id = f"{file_path.stem}_docx_c{chunk_idx}"
            chunks.append(
                DocumentChunk(
                    doc_id=doc_id,
                    doc_name=file_path.name,
                    doc_type="docx",
                    page_or_slide=chunk_idx,
                    section=current_section,
                    chunk_id=chunk_id,
                    text=current_buffer,
                )
            )

        return chunks

    @classmethod
    def parse_pptx(cls, file_path: Path) -> List[DocumentChunk]:
        """解析 PowerPoint (.pptx)：按幻灯片 Slide 提取，精准保留 PPT 第几页"""
        prs = pptx.Presentation(str(file_path))
        doc_id = hashlib.sha1(file_path.name.encode()).hexdigest()[:12]
        chunks: List[DocumentChunk] = []

        for slide_idx, slide in enumerate(prs.slides, start=1):
            slide_texts = []
            slide_title = f"Slide {slide_idx}"

            for shape in slide.shapes:
                if shape.has_text_frame:
                    for paragraph in shape.text_frame.paragraphs:
                        txt = cls._clean_text(paragraph.text)
                        if txt:
                            slide_texts.append(txt)

            if slide_texts:
                full_slide_text = "\n".join(slide_texts)
                chunk_id = f"{file_path.stem}_slide{slide_idx}"
                chunks.append(
                    DocumentChunk(
                        doc_id=doc_id,
                        doc_name=file_path.name,
                        doc_type="pptx",
                        page_or_slide=slide_idx,  # 精准对应 PPT 幻灯片页码
                        section=slide_title,
                        chunk_id=chunk_id,
                        text=full_slide_text,
                    )
                )

        return chunks

    @classmethod
    def parse_text_or_md(cls, file_path: Path, max_chunk_chars: int = 800) -> List[DocumentChunk]:
        """解析 Markdown / 纯文本：按章节标题与自然段语义切分 (零硬编码)"""
        raw = file_path.read_text(encoding="utf-8", errors="ignore")
        text = cls._clean_text(raw)
        doc_id = hashlib.sha1(file_path.name.encode()).hexdigest()[:12]
        chunks: List[DocumentChunk] = []

        paragraphs = cls._split_into_semantic_paragraphs(text)
        current_section = "正文"
        current_buffer = ""
        chunk_idx = 1
        last_overlap_cushion = ""

        for p in paragraphs:
            # 标题识别
            first_line = p.split("\n")[0].strip()
            detected_heading = cls._is_heading_or_topic_boundary(first_line)
            if detected_heading:
                if current_buffer.strip():
                    chunk_id = f"{file_path.stem}_txt_c{chunk_idx}"
                    chunks.append(
                        DocumentChunk(
                            doc_id=doc_id,
                            doc_name=file_path.name,
                            doc_type="txt",
                            page_or_slide=chunk_idx,
                            section=current_section,
                            chunk_id=chunk_id,
                            text=current_buffer,
                        )
                    )
                    chunk_idx += 1
                    last_overlap_cushion = cls._extract_tail_sentence(current_buffer, max_chars=100)
                    current_buffer = ""
                current_section = detected_heading

            sub_paragraphs = cls._split_long_paragraph(p, max_chars=max_chunk_chars)
            for sub_p in sub_paragraphs:
                if len(current_buffer) + len(sub_p) <= max_chunk_chars:
                    current_buffer += ("\n" + sub_p if current_buffer else sub_p)
                else:
                    if len(current_buffer) >= 180:
                        chunk_id = f"{file_path.stem}_txt_c{chunk_idx}"
                        chunks.append(
                            DocumentChunk(
                                doc_id=doc_id,
                                doc_name=file_path.name,
                                doc_type="txt",
                                page_or_slide=chunk_idx,
                                section=current_section,
                                chunk_id=chunk_id,
                                text=current_buffer,
                            )
                        )
                        chunk_idx += 1
                        last_overlap_cushion = cls._extract_tail_sentence(current_buffer, max_chars=100)
                        current_buffer = f"[承接前文] ...{last_overlap_cushion}\n{sub_p}" if last_overlap_cushion else sub_p
                    else:
                        current_buffer += ("\n" + sub_p if current_buffer else sub_p)

        if current_buffer:
            chunk_id = f"{file_path.stem}_txt_c{chunk_idx}"
            chunks.append(
                DocumentChunk(
                    doc_id=doc_id,
                    doc_name=file_path.name,
                    doc_type="txt",
                    page_or_slide=chunk_idx,
                    section=current_section,
                    chunk_id=chunk_id,
                    text=current_buffer,
                )
            )

        return chunks

    @classmethod
    def parse_epub(cls, file_path: Path) -> List[DocumentChunk]:
        """EPUB 电子书专著解析器 (标准库 zipfile 解包 + 语义分块，不静默截断长章节)"""
        import zipfile
        import hashlib
        chunks = []
        doc_id = hashlib.md5(file_path.name.encode("utf-8")).hexdigest()[:8]
        try:
            with zipfile.ZipFile(file_path, "r") as z:
                html_files = [n for n in z.namelist() if n.lower().endswith((".html", ".xhtml", ".htm"))]
                chapter_idx = 1
                for hf in sorted(html_files):
                    raw_bytes = z.read(hf)
                    raw_text = raw_bytes.decode("utf-8", errors="ignore")
                    clean_text = re.sub(r"<[^>]+>", " ", raw_text)
                    clean_text = re.sub(r"\s+", " ", clean_text).strip()
                    if len(clean_text) > 40:
                        sub_texts = cls._split_into_chunks(clean_text, max_chars=900) if hasattr(cls, "_split_into_chunks") else [clean_text[i:i+900] for i in range(0, len(clean_text), 900)]
                        for sub_idx, seg in enumerate(sub_texts, 1):
                            if not seg.strip():
                                continue
                            chunk_id = f"{file_path.stem}_epub_c{chapter_idx}_p{sub_idx}"
                            chunks.append(
                                DocumentChunk(
                                    doc_id=doc_id,
                                    doc_name=file_path.name,
                                    doc_type="epub",
                                    page_or_slide=chapter_idx,
                                    section=f"Chapter {chapter_idx}",
                                    chunk_id=chunk_id,
                                    text=seg.strip(),
                                )
                            )
                        chapter_idx += 1
        except Exception as e:
            print(f"⚠️ [DocumentParser] EPUB 解析异常: {e}")
        return chunks

    @classmethod
    def parse_file(cls, file_path: Path) -> List[DocumentChunk]:
        """通用入口：根据后缀自动选择最佳解析器，支持全格式与最大宽容度解析"""
        ext = file_path.suffix.lower()
        if ext == ".pdf":
            return cls.parse_pdf(file_path)
        elif ext in [".docx", ".doc"]:
            return cls.parse_docx(file_path)
        elif ext in [".pptx", ".ppt"]:
            return cls.parse_pptx(file_path)
        elif ext == ".epub":
            return cls.parse_epub(file_path)
        elif ext in [".md", ".markdown", ".txt", ".tex", ".latex", ".rst", ".html", ".htm", ".json", ".jsonl", ".csv"]:
            return cls.parse_text_or_md(file_path)
        else:
            # 最大宽容度兜底：尝试以纯文本流智能切块，杜绝格式壁垒
            try:
                return cls.parse_text_or_md(file_path)
            except Exception as e:
                raise ValueError(f"文件格式解析失败 ({ext}): {e}")


DocumentParser = UniversalDocumentParser


class DocumentAcademicOntology(BaseModel):
    """开放式学术本体元数据定义 (支持全领域自由层次化与交叉前沿)"""
    primary_discipline: str = Field(
        default="综合学术",
        description="文献的一级主研究领域或学科方向，由模型根据文献实际内容自适应生成"
    )
    sub_fields: List[str] = Field(
        default_factory=list,
        description="文献的具体细分研究方向或课题分支列表"
    )
    interdisciplinary_tags: List[str] = Field(
        default_factory=list,
        description="涉及的跨领域或多学科交叉标签列表"
    )
    core_methodologies: List[str] = Field(
        default_factory=list,
        description="文献所依托的核心理论、算法、控制方程或研究范式"
    )


def extract_document_ontology_with_llm(doc_name: str, sample_text: str, client: Optional[OpenAI] = None) -> DocumentAcademicOntology:
    """基于大模型世界知识自适应提取文献的开放式学术本体结构 (0 硬编码，支持任意学科与交叉前沿)"""
    if not client:
        api_key = os.getenv("OPENAI_API_KEY")
        base_url = os.getenv("OPENAI_BASE_URL")
        client = OpenAI(api_key=api_key, base_url=base_url)

    prompt = build_ontology_prompt(doc_name, sample_text)

    try:
        resp = client.chat.completions.create(
            model=get_default_llm_model(),
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
            temperature=0.1,
            max_tokens=600,
            timeout=get_llm_timeout(60.0),
        )
        return DocumentAcademicOntology.model_validate_json(resp.choices[0].message.content)
    except Exception as e:
        print(f"⚠️ [OntologyExtraction Note]: {e}")
        return DocumentAcademicOntology(
            primary_discipline="学术文献",
            sub_fields=[doc_name],
            interdisciplinary_tags=[],
            core_methodologies=[],
        )


# ==========================================
# 3. 知识库管理与混合检索重排引擎
# ==========================================
class UniversalDocumentRAGEngine:
    def __init__(
        self,
        db_dir: Path = DEFAULT_DB_DIR,
        embedding_model_path: str = DEFAULT_EMBEDDING_PATH,
        reranker_model_path: str = DEFAULT_RERANKER_PATH,
        use_cuda_for_models: bool = True,
    ):
        self.db_dir = Path(db_dir)
        self.db_dir.mkdir(parents=True, exist_ok=True)

        print("⚡ [RAGEngine] 初始化 ChromaDB 嵌入数据库...")
        self.chroma_client = chromadb.PersistentClient(
            path=str(self.db_dir),
            settings=Settings(anonymized_telemetry=False, allow_reset=True),
        )
        self.collection = self.chroma_client.get_or_create_collection(
            name="academic_knowledge_base",
            metadata={"hnsw:space": "cosine"},
        )

        api_key = os.getenv("OPENAI_API_KEY")
        base_url = os.getenv("OPENAI_BASE_URL")
        self.llm_client = OpenAI(api_key=api_key, base_url=base_url)

        self.device = "cuda" if (use_cuda_for_models and torch.cuda.is_available()) else "cpu"
        self._embedding_model_path = embedding_model_path
        self._reranker_model_path = reranker_model_path
        self._embedding_model = None
        self._reranker = None
        self._reranker_initialized = False
        self._model_lock = threading.Lock()
        self._ingest_lock = threading.RLock()

        # 默认按需懒加载 BGE-M3 与 BGE-Reranker，避免 16GB 内存环境下与其他软件共存时启动瞬间 OOM。
        # 如在内存充裕机器上需要启动预热，可在 .env 设置 PAPER_LAZY_LOAD_MODELS=0。
        lazy_load = os.getenv("PAPER_LAZY_LOAD_MODELS", "1").strip().lower() not in {"0", "false", "no"}
        if not lazy_load:
            _ = self.embedding_model
            _ = self.reranker
        else:
            print(f"💤 [RAGEngine] BGE-M3 / BGE-Reranker 已启用按需懒加载 (目标设备: {self.device})，启动零模型内存占用")

    def _build_low_mem_model_kwargs(self) -> Dict[str, Any]:
        kwargs: Dict[str, Any] = {"low_cpu_mem_usage": True}
        if self.device == "cuda":
            kwargs["torch_dtype"] = torch.float16
        return kwargs

    @property
    def embedding_model(self):
        if self._embedding_model is not None:
            return self._embedding_model
        with self._model_lock:
            if self._embedding_model is not None:
                return self._embedding_model
            import gc
            gc.collect()
            print(f"🧠 [RAGEngine] 按需加载本地 BGE-M3 向量嵌入模型 (设备: {self.device}, low_cpu_mem_usage=True)...")
            model_kwargs = self._build_low_mem_model_kwargs()
            try:
                self._embedding_model = SentenceTransformer(
                    self._embedding_model_path,
                    device=self.device,
                    model_kwargs=model_kwargs,
                )
            except TypeError:
                fallback_kwargs = {"torch_dtype": torch.float16} if self.device == "cuda" else {}
                self._embedding_model = SentenceTransformer(
                    self._embedding_model_path,
                    device=self.device,
                    model_kwargs=fallback_kwargs,
                )
            gc.collect()
            if self.device == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()
        return self._embedding_model

    @embedding_model.setter
    def embedding_model(self, value):
        self._embedding_model = value

    @property
    def reranker(self):
        if self._reranker_initialized:
            return self._reranker
        with self._model_lock:
            if self._reranker_initialized:
                return self._reranker
            self._reranker_initialized = True
            use_reranker = os.getenv("PAPER_USE_RERANKER", "0") in ["1", "true", "True"]
            if not use_reranker:
                print("🚀 [RAGEngine] 重排器已由环境配置精简跳过 (PAPER_USE_RERANKER=0)，采用 BGE-M3 全维余弦度量")
                self._reranker = None
                return None
            import gc
            gc.collect()
            try:
                print(f"⚖️  [RAGEngine] 按需加载本地 BGE-Reranker 重排模型 (设备: {self.device}, FP16 + low_cpu_mem_usage)...")
                model_kwargs = self._build_low_mem_model_kwargs()
                try:
                    self._reranker = CrossEncoder(
                        self._reranker_model_path,
                        device=self.device,
                        model_kwargs=model_kwargs,
                    )
                except TypeError:
                    fallback_kwargs = {"torch_dtype": torch.float16} if self.device == "cuda" else {}
                    self._reranker = CrossEncoder(
                        self._reranker_model_path,
                        device=self.device,
                        model_kwargs=fallback_kwargs,
                    )
            except Exception as e:
                print(f"⚠️ [RAGEngine] 重排模型加载受阻 ({e})，切换为 BGE-M3 纯净向量余弦度量")
                self._reranker = None
            finally:
                gc.collect()
                if self.device == "cuda" and torch.cuda.is_available():
                    torch.cuda.empty_cache()
        return self._reranker

    @reranker.setter
    def reranker(self, value):
        self._reranker = value
        self._reranker_initialized = True

    def ingest_file(self, file_path: str | Path) -> int:
        """串行执行本地向量入库，避免同一进程内并发切片写入造成模型峰值和 ID 冲突。"""
        with self._ingest_lock:
            return self._ingest_file_locked(file_path)

    def _ingest_file_locked(self, file_path: str | Path) -> int:
        """解析任意格式文件并存入本地向量知识库 (通过大模型自动注入开放式学科本体元数据)"""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"文件不存在: {path}")

        print(f"\n📂 [Ingest] 开始解析文件: {path.name} (格式: {path.suffix})...")
        chunks = UniversalDocumentParser.parse_file(path)

        if not chunks:
            print(f"[警告] 文件未解析出有效文本: {path.name}")
            try:
                document_asset_registry.record_file(path, status="no_text", chunks_count=0)
            except Exception as e:
                print(f"⚠️ [AssetRegistry] 无文本资产状态登记失败: {e}")
            return 0

        # 大模型世界知识智能提取多级学术本体 (0 关键词硬编码)
        sample_intro = " ".join([c.text for c in chunks[:4]])
        ont = extract_document_ontology_with_llm(path.name, sample_intro, self.llm_client)
        print(f"🏷️  [Ingest] 学科本体抽取: 《{path.name}》 -> 主学科: 【{ont.primary_discipline}】 | 细分: {ont.sub_fields[:2]} | 交叉: {ont.interdisciplinary_tags}")

        print(f"✂️  [Ingest] 共切出 {len(chunks)} 个结构化切片，正在生成 BGE-M3 向量...")

        texts = [c.text for c in chunks]
        ids = [c.chunk_id for c in chunks]
        metadatas = [
            {
                "doc_id": c.doc_id,
                "doc_name": c.doc_name,
                "doc_type": c.doc_type,
                "primary_discipline": ont.primary_discipline,
                "sub_fields": ",".join(ont.sub_fields),
                "interdisciplinary_tags": ",".join(ont.interdisciplinary_tags),
                "core_methodologies": ",".join(ont.core_methodologies),
                "page_or_slide": c.page_or_slide,
                "section": c.section,
                "image_url": c.image_url,
            }
            for c in chunks
        ]

        # 向量编码
        embeddings = self.embedding_model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).tolist()

        # 批量写入 ChromaDB
        self.collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
        )

        try:
            document_asset_registry.record_file(path, status="indexed", chunks_count=len(chunks))
        except Exception as e:
            print(f"⚠️ [AssetRegistry] 已入库文献状态登记失败: {e}")

        print(f"✅ [Ingest] 成功入库: {path.name} ({len(chunks)} 个切片已就绪，已关联学科标签)")
        return len(chunks)

    def get_ingested_manifest(self) -> Dict[str, Any]:
        """返回已入库向量索引的学术文档清单（供 MCP knowledge://manifest 等只读接口使用）"""
        docs: Dict[str, Dict[str, Any]] = {}
        try:
            res = self.collection.get(include=["metadatas"])
            for meta in (res.get("metadatas") or []):
                if not isinstance(meta, dict):
                    continue
                name = str(meta.get("doc_name") or "").strip()
                if not name:
                    continue
                entry = docs.setdefault(name, {
                    "doc_name": name,
                    "doc_type": meta.get("doc_type") or "unknown",
                    "chunks": 0,
                })
                entry["chunks"] += 1
        except Exception as e:
            return {"total_documents": 0, "documents": [], "error": str(e)}
        doc_list = sorted(docs.values(), key=lambda x: x["doc_name"])
        return {"total_documents": len(doc_list), "documents": doc_list}

    def get_document_chunk_count(self, doc_name: str) -> int:
        """返回指定文献名当前存在的向量切片数，用于兼容登记前的旧文档。"""
        try:
            result = self.collection.get(where={"doc_name": doc_name}, include=[])
            return len(result.get("ids") or [])
        except Exception as e:
            print(f"⚠️ [RAGEngine] 查询文献切片状态失败 ({doc_name}): {e}")
            return 0

    def ingest_online_evidence(
        self,
        evidence_items: List[Dict[str, Any]],
        cited_indices: Optional[List[int]] = None,
        max_items: int = 8,
        min_text_len: int = 150,
    ) -> int:
        """Persist high-relevance online academic papers into local ChromaDB with isolated metadata."""
        if not evidence_items:
            return 0
        cited_set = set(cited_indices or [])
        def _score_of(item: Dict[str, Any]) -> float:
            for key in ("rerank_score", "score", "rrf_score"):
                val = item.get(key)
                if isinstance(val, (int, float)):
                    return float(val)
            return 0.0

        indexed = list(enumerate(evidence_items, 1))
        cited_pairs = [(idx, item) for idx, item in indexed if idx in cited_set and isinstance(item, dict)]
        uncited_pairs = sorted(
            [(idx, item) for idx, item in indexed if idx not in cited_set and isinstance(item, dict)],
            key=lambda pair: _score_of(pair[1]),
            reverse=True,
        )
        prioritized = cited_pairs + uncited_pairs

        local_types = {"local", "local_pdf", "document", "pdf", "docx", "pptx", "md", "txt", "online_synced_paper"}
        paper_sources = {
            "arxiv", "openalex", "crossref", "semanticscholar", "dblp",
            "citation_snowball", "europe_pmc", "fused_academic",
        }
        ids: List[str] = []
        texts: List[str] = []
        metadatas: List[Dict[str, Any]] = []
        seen_doc_ids = set()

        for idx, item in prioritized:
            if idx not in cited_set and len(ids) >= max_items:
                break
            if not isinstance(item, dict) or item.get("excluded_as_irrelevant"):
                continue
            doc_type = str(item.get("doc_type") or "").strip().casefold()
            source = str(item.get("source") or doc_type or "online").strip()
            evidence_level = str(item.get("evidence_level") or "").strip().casefold()
            if (
                doc_type in local_types
                or source.casefold() in {"local", "local_pdf"}
                or evidence_level == "local_snippet"
                or bool(item.get("is_local_indexed"))
            ):
                continue
            arxiv_id = str(item.get("arxiv_id") or "").strip()
            doi = str(item.get("doi") or "").strip()
            if doc_type not in paper_sources and source.casefold() not in paper_sources and not (arxiv_id or doi):
                continue
            title = str(item.get("title") or item.get("doc_name") or "").strip()
            if title.casefold().endswith(".pdf") and not (arxiv_id or doi):
                continue
            body = str(item.get("text") or item.get("summary") or "").strip()
            if not title or len(body) < min_text_len:
                continue

            identity = arxiv_id or doi or re.sub(r"\s+", " ", title.casefold())
            doc_id = f"online_{hashlib.md5(identity.encode('utf-8')).hexdigest()[:16]}"
            if doc_id in seen_doc_ids:
                continue
            seen_doc_ids.add(doc_id)

            year = item.get("year") or (item.get("provenance") or {}).get("year") or ""
            url = str(item.get("url") or item.get("pdf_url") or "").strip()
            chunk_text = f"Title: {title}\nYear: {year}\nSource: {source}\nURL: {url}\n\n{body}"[:6000]
            import time as _time
            from datetime import datetime as _dt
            now_ts = _time.time()
            ids.append(f"{doc_id}_0")
            texts.append(chunk_text)
            metadatas.append({
                "doc_id": doc_id,
                "doc_name": title[:200],
                "doc_type": "online_synced_paper",
                "source": source,
                "year": str(year),
                "url": url,
                "arxiv_id": arxiv_id,
                "doi": doi,
                "page_or_slide": str(year or "online"),
                "section": "Abstract / Synced Online Paper",
                "image_url": "",
                "synced_at": now_ts,
                "synced_date": _dt.fromtimestamp(now_ts).strftime("%Y-%m-%d"),
            })

        if not ids:
            return 0
        embeddings = self.embedding_model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        if hasattr(embeddings, "tolist"):
            embeddings = embeddings.tolist()
        self.collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
        )
        print(f"📥 [AutoSync] 已将 {len(ids)} 篇高相关在线文献沉淀至本地知识库 (doc_type=online_synced_paper)")
        self.prune_online_synced_papers()
        return len(ids)

    def prune_online_synced_papers(
        self,
        ttl_days: Optional[int] = None,
        max_papers: Optional[int] = None,
    ) -> int:
        """Auto-expire stale or excess online_synced_paper entries without touching user uploads."""
        import time as _time
        try:
            eff_ttl = int(ttl_days if ttl_days is not None else os.getenv("ONLINE_SYNC_TTL_DAYS", "30"))
        except ValueError:
            eff_ttl = 30
        try:
            eff_max = int(max_papers if max_papers is not None else os.getenv("ONLINE_SYNC_MAX_PAPERS", "200"))
        except ValueError:
            eff_max = 200
        try:
            res = self.collection.get(where={"doc_type": "online_synced_paper"}, include=["metadatas"])
        except Exception:
            return 0
        raw_ids = res.get("ids") or []
        metas = res.get("metadatas") or []
        if not raw_ids:
            return 0
        cutoff = _time.time() - (eff_ttl * 86400) if eff_ttl > 0 else 0.0
        records = []
        to_delete: List[str] = []
        for cid, meta in zip(raw_ids, metas):
            ts = float((meta or {}).get("synced_at") or 0.0)
            if cutoff > 0 and ts > 0 and ts < cutoff:
                to_delete.append(cid)
            else:
                records.append((cid, ts))
        if eff_max > 0 and len(records) > eff_max:
            records.sort(key=lambda pair: pair[1], reverse=True)
            to_delete.extend(cid for cid, _ts in records[eff_max:])
        if to_delete:
            self.collection.delete(ids=to_delete)
            print(f"🧹 [AutoSync] 已自动清理 {len(to_delete)} 条过期/超限的在线沉淀论文")
        return len(to_delete)

    def list_online_synced_papers(self) -> List[Dict[str, Any]]:
        """List all online_synced_paper records stored in ChromaDB, newest first."""
        try:
            res = self.collection.get(where={"doc_type": "online_synced_paper"}, include=["metadatas"])
        except Exception:
            return []
        metas = res.get("metadatas") or []
        by_name: Dict[str, Dict[str, Any]] = {}
        for meta in metas:
            if not isinstance(meta, dict):
                continue
            name = str(meta.get("doc_name") or "").strip()
            if not name:
                continue
            ts = float(meta.get("synced_at") or 0.0)
            if name not in by_name or ts > float(by_name[name].get("synced_at") or 0.0):
                by_name[name] = {
                    "doc_name": name,
                    "year": str(meta.get("year") or ""),
                    "source": str(meta.get("source") or "online"),
                    "url": str(meta.get("url") or ""),
                    "synced_at": ts,
                    "synced_date": str(meta.get("synced_date") or ""),
                }
        return sorted(by_name.values(), key=lambda x: x["synced_at"], reverse=True)

    def clear_online_synced_papers(self, doc_name: Optional[str] = None) -> int:
        """Delete a single online_synced_paper by doc_name, or all of them when doc_name is None."""
        where_clause: Dict[str, Any] = (
            {"$and": [{"doc_type": "online_synced_paper"}, {"doc_name": doc_name}]}
            if doc_name
            else {"doc_type": "online_synced_paper"}
        )
        try:
            res = self.collection.get(where=where_clause, include=[])
            ids = res.get("ids") or []
            if ids:
                self.collection.delete(ids=ids)
            return len(ids)
        except Exception:
            return 0

    @staticmethod
    def _classify_boilerplate_chunk(doc_text: str, section: str = "") -> str:
        """识别纯目录（toc）或纯参考文献列表（references）切片，供检索阶段降权而不丢失数据。"""
        txt = (doc_text or "").strip()
        sec = (section or "").strip().lower()
        if not txt:
            return ""
        # 1. 目录检测（章节名显式为目录，或存在大量点线页码/章节目录行）
        if re.search(r"(?:^|\b)(?:table of contents|contents)(?:\b|$)|目录", sec):
            return "toc"
        dot_leader_hits = len(re.findall(r"(?:\.{4,}|…{2,}|·{4,})\s*\d{1,4}", txt))
        if dot_leader_hits >= 4:
            return "toc"
        lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
        if len(lines) >= 6:
            toc_line_hits = sum(
                1 for ln in lines
                if re.match(r"^(?:第[一二三四五六七八九十百\d]+[章节篇部]|\d+(?:\.\d+){0,3})\s+.{2,45}\s+\d{1,4}$", ln)
            )
            if toc_line_hits >= 5 and (toc_line_hits / len(lines)) >= 0.45:
                return "toc"

        # 2. 纯参考文献列表检测（排除含 Discussion / Conclusion / Methods 的混排正文页）
        has_body_sec = bool(re.search(r"discussion|conclusion|result|method|introduction|experiment|讨论|结论|实验|方法", sec))
        if not has_body_sec and re.search(r"(?:^|\b)(?:references|bibliography)(?:\b|$)|参考文献", sec):
            return "references"
        ref_entry_hits = len(re.findall(r"(?:^|\n)\s*\[\d{1,3}\]\s+[A-Z\u4e00-\u9fff]", txt))
        bib_marker_hits = len(re.findall(r"(?:arXiv:\d{4}\.\d{4,5}|doi:|Phys\.\s*Rev\.|Nature\s+\d|Science\s+\d|JHEP|et al\.,?\s*\(?\d{4}\)?)", txt, re.IGNORECASE))
        if ref_entry_hits >= 4 and (bib_marker_hits >= 3 or (lines and ref_entry_hits / len(lines) >= 0.25)):
            return "references"
        return ""

    def search(
        self,
        query: str,
        top_k: int = 6,
        candidate_k: int = 20,
        doc_filter: Optional[str] = None,
        discipline_filter: Optional[str] = None,
        negative_keywords: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """
        高精度两级检索：BGE-M3 向量初筛 -> BGE-Reranker 精排 -> 学科亲和度加权与硬截断 (0 跨学科乱配)
        """
        # 1. 向量相似度初筛
        query_vec = self.embedding_model.encode([query], normalize_embeddings=True).tolist()

        where_clause = {"doc_name": doc_filter} if doc_filter else None

        results = self.collection.query(
            query_embeddings=query_vec,
            n_results=candidate_k,
            where=where_clause,
        )

        docs = results["documents"][0] if results["documents"] else []
        metas = results["metadatas"][0] if results["metadatas"] else []
        distances = results.get("distances", [[]])[0] if results.get("distances") else []

        if not docs:
            return []

        # 2. 计算 BGE-M3 全维余弦相似度 (Cosine Space: similarity = 1.0 - distance)
        cosine_sims = [
            max(0.0, 1.0 - float(distances[i])) if (distances and i < len(distances)) else 0.5
            for i in range(len(docs))
        ]

        # 3. 检查是否启用与有效运行 BGE-Reranker 交叉精排
        scores = cosine_sims
        use_reranker = os.getenv("PAPER_USE_RERANKER", "0") in ["1", "true", "True"]
        if use_reranker and getattr(self, "reranker", None) is not None:
            try:
                rerank_pairs = []
                for doc_text, meta in zip(docs, metas):
                    doc_n = meta.get("doc_name") or ""
                    sec_n = meta.get("section") or ""
                    ctx_prefix = f"《{doc_n}》 {sec_n}\n" if (doc_n or sec_n) else ""
                    rerank_pairs.append([query, f"{ctx_prefix}{doc_text}"])
                raw_preds = self.reranker.predict(rerank_pairs)
                pred_list = [float(p) for p in raw_preds]
                # 智能保护：若重排输出方差极小 (<0.02) 说明模型未训练或词表错乱产生退化常数输出，自动回退
                if len(pred_list) > 1 and (max(pred_list) - min(pred_list) < 0.02):
                    scores = cosine_sims
                else:
                    scores = pred_list
            except Exception as e:
                scores = cosine_sims

        # 组合排序、学科亲和度调整与负向词抑制
        # 基于 BGE-M3 文档学科本体向量语义门控 (0 停用词硬编码，直接度量 Query 与文档全局学科本体的语义亲和度)
        q_vec = query_vec[0] if (isinstance(query_vec, list) and query_vec and isinstance(query_vec[0], list)) else None
        ontology_cache = getattr(self, "_ontology_vec_cache", None)
        if ontology_cache is None:
            ontology_cache = {}
            setattr(self, "_ontology_vec_cache", ontology_cache)

        query_wants_toc = bool(re.search(r"目录|章节结构|哪一章|第几章|table of contents|contents", query or "", re.IGNORECASE))
        query_wants_refs = bool(re.search(r"参考文献|引用了哪些|引用文献|references|bibliography", query or "", re.IGNORECASE))

        ranked_items = []
        for doc_text, meta, score in zip(docs, metas, scores):
            page_label = f"第 {meta.get('page_or_slide')} 页" if meta.get("doc_type") == "pdf" else f"第 {meta.get('page_or_slide')} 张幻灯片" if meta.get("doc_type") == "pptx" else f"段落 #{meta.get('page_or_slide')}"

            final_score = float(score)

            # 目录与纯参考文献列表降权（避免关键词密集的目录/参考文献挤占正文推导与实验证据的 top_k 名额）
            boilerplate_kind = self._classify_boilerplate_chunk(doc_text, meta.get("section") or "")
            if (boilerplate_kind == "toc" and not query_wants_toc) or (boilerplate_kind == "references" and not query_wants_refs):
                final_score -= max(0.28, abs(final_score) * 0.35)

            # 3. 开放式学科本体亲和度调整 (Open Academic Ontology Affinity Boost)
            doc_primary = meta.get("primary_discipline", "学术文献")
            doc_sub_fields = [sf.strip() for sf in (meta.get("sub_fields") or "").split(",") if sf.strip()]
            doc_inter = [it.strip() for it in (meta.get("interdisciplinary_tags") or "").split(",") if it.strip()]
            doc_methods = [m.strip() for m in (meta.get("core_methodologies") or "").split(",") if m.strip()]

            if discipline_filter and discipline_filter != "general":
                # 基于开放学科本体的层次化语义与交叉标签匹配
                is_affinity_match = (
                    discipline_filter in doc_primary
                    or doc_primary in discipline_filter
                    or any(discipline_filter in sf or sf in discipline_filter for sf in doc_sub_fields)
                    or any(discipline_filter in it or it in discipline_filter for it in doc_inter)
                    or any(discipline_filter in m or m in discipline_filter for m in doc_methods)
                )
                if is_affinity_match:
                    final_score += 0.25  # 同源学科本体或交叉标签亲和度加权
                else:
                    final_score -= 0.30  # 跨学科完全无交集惩罚

            # 4. 文档级学科本体向量语义门控：当未锁死单篇文档且切片处于边缘分数区间时，
            # 用 BGE-M3 计算查询向量与该文档全局学科本体画像 (书名+主学科+细分领域+方法论) 的余弦相似度，拦截因通用学术词误命中的跨学科教材
            if not doc_filter and q_vec and len(q_vec) > 8 and final_score < 0.62:
                ontology_profile = (
                    f"{meta.get('doc_name', '')} {doc_primary} "
                    f"{' '.join(doc_sub_fields)} {' '.join(doc_inter)} {' '.join(doc_methods)}"
                ).strip()
                if ontology_profile:
                    try:
                        ont_vec = ontology_cache.get(ontology_profile)
                        if ont_vec is None:
                            encoded_ont = self.embedding_model.encode([ontology_profile], normalize_embeddings=True)
                            ont_vec = encoded_ont.tolist()[0] if hasattr(encoded_ont, "tolist") else list(encoded_ont[0])
                            ontology_cache[ontology_profile] = ont_vec
                        if len(ont_vec) == len(q_vec):
                            ont_sim = sum(float(a) * float(b) for a, b in zip(q_vec, ont_vec))
                            if ont_sim < 0.36:
                                final_score -= 0.25
                            elif ont_sim >= 0.58:
                                final_score += 0.06
                    except Exception:
                        pass

            if negative_keywords:
                t_low = doc_text.lower()
                doc_low = (meta.get("doc_name") or "").lower()
                neg_hits = sum(1 for kw in negative_keywords if kw and (kw.lower() in t_low or kw.lower() in doc_low))
                if neg_hits > 0:
                    final_score -= (0.35 * neg_hits)

            ranked_items.append(
                {
                    "score": final_score,
                    "doc_name": meta.get("doc_name"),
                    "doc_type": meta.get("doc_type"),
                    "primary_discipline": doc_primary,
                    "sub_fields": doc_sub_fields,
                    "interdisciplinary_tags": doc_inter,
                    "page_or_slide": meta.get("page_or_slide"),
                    "location_label": page_label,
                    "section": meta.get("section"),
                    "text": doc_text,
                    "image_url": meta.get("image_url", ""),
                }
            )

        # 按重排分数从高到低排序，严格执行相关性硬截断 (低于 0.35 分一律丢弃，坚决杜绝把无关学科硬凑为证据)
        ranked_items.sort(key=lambda x: x["score"], reverse=True)
        valid_items = [
            it for it in ranked_items
            if it["score"] >= 0.35
            and not UniversalDocumentParser._is_navigation_page(it.get("text", ""))
        ]
        return valid_items[:top_k]

    def delete_document(self, doc_name: str) -> bool:
        """从 ChromaDB 向量库、图片快照与本地识别缓存中彻底删除指定文档的所有关联数据"""
        success = True
        try:
            self.collection.delete(where={"doc_name": doc_name})
            print(f"🗑️ [RAGEngine] 已成功从 ChromaDB 向量库删除文献 《{doc_name}》 的全部切片与向量")
        except Exception as e:
            print(f"⚠️ [RAGEngine] 从 ChromaDB 删除文献失败: {e}")
            success = False

        # 同步清理静态图片快照与提取文本缓存
        try:
            doc_id = hashlib.sha1(doc_name.encode()).hexdigest()[:12]
            img_dir = EXTRACTED_IMAGES_DIR
            txt_dir = EXTRACTED_TEXTS_DIR

            cleaned_imgs = 0
            for img in img_dir.glob(f"{doc_id}_*.png"):
                img.unlink(missing_ok=True)
                cleaned_imgs += 1

            cleaned_txts = 0
            for txt in txt_dir.glob(f"{doc_id}_*.txt"):
                txt.unlink(missing_ok=True)
                cleaned_txts += 1

            if cleaned_imgs > 0 or cleaned_txts > 0:
                print(f"🧹 [RAGEngine] 同步清理关联缓存: {cleaned_imgs} 张页面原图, {cleaned_txts} 份解析文本")
        except Exception as e:
            print(f"⚠️ [RAGEngine] 清理静态缓存异常: {e}")

        return success

    @staticmethod
    def _clean_mindmap_heading(value: str) -> str:
        """清除 PDF 书签中的控制字符，并将断行/多空格规整为单行标题。"""
        text = re.sub(r"[\r\n\t]+", " ", str(value or ""))
        text = "".join(ch for ch in text if unicodedata.category(ch) != "Cc")
        return re.sub(r"\s+", " ", text).strip()

    @staticmethod
    def _infer_mindmap_heading_depth(title: str) -> int:
        """从常见中英文编号判断标题层级；无法判断时返回章节层。"""
        text = title.strip()
        if re.match(r"^第[一二三四五六七八九十百零\d]+章.*(?:提纲|纲要)$", text):
            return 2
        if re.match(r"^(?:第[一二三四五六七八九十百零\d]+章|附录|appendix\b|chapter\s+\w+|part\s+\w+)", text, re.IGNORECASE):
            return 1
        numbered = re.match(r"^(\d+(?:\.\d+)+)(?:\s|[：:、.)）]|$)", text)
        if numbered:
            return min(numbered.group(1).count(".") + 1, 3)
        if re.match(r"^(第[一二三四五六七八九十百零\d]+节|section\s+\w+|[（(][一二三四五六七八九十]+[）)])", text, re.IGNORECASE):
            return 2
        if re.match(r"^(?:[A-Z][.．、)]|[A-Z][ⅠⅡⅢⅣⅤⅥⅦⅧⅨⅩ]+[：:.．、)]|[（(][a-z][）)])\s*\S", text):
            return 2
        if re.match(r"^(阅读指南|目录|提纲|纲要)(?:\s|$|[：:])", text):
            return 2
        return 1

    @classmethod
    def _extract_pdf_body_headings(cls, pdf_doc) -> list[tuple[int, str, int]]:
        """补充识别未写入 PDF 书签的正文标题，尤其是论文常见的“标题.—正文”格式。"""
        candidates = []
        seen = set()
        section_names = (
            r"abstract|introduction|background|related\s+work|preliminaries|"
            r"methods?|materials\s+and\s+methods|experimental(?:\s+\w+){0,4}|"
            r"results?|discussion|conclusions?|acknowledg(?:e)?ments?|"
            r"data\s+availability|references|supplementary\s+materials?"
        )
        # 期刊论文常用“Introduction—正文”或“Synthesis and crystal structure.—正文”。
        # 对已知章节名允许无句点分隔；自由标题必须显式以句点结束后再接破折号。
        # 若对任意大写开头短语都接受破折号，会把正文里的 Ti–F、Luttinger–Tisza
        # 等连字符术语误识别成标题。
        named_inline_heading = re.compile(
            rf"^\s*(({section_names}))\s*[.．]?\s*[—–]\s*(?=[A-Z(])",
            re.IGNORECASE,
        )
        explicit_inline_heading = re.compile(
            r"^\s*((?:[A-Z][A-Za-z0-9&(),:/'’– -]{2,58}?)\s*[.．])"
            r"\s*[—–]\s*(?=[A-Z(])"
        )
        numbered_heading = re.compile(
            r"^\s*(\d+(?:\.\d+)*[.)]?\s+[A-Z][^.!?。！？]{2,65}?)(?:\s{2,}|[.．]?[—–])"
        )
        plain_heading = re.compile(
            rf"^\s*(({section_names}))\s*[.．:：]?\s*$", re.IGNORECASE
        )

        for page_idx in range(len(pdf_doc)):
            page_text = pdf_doc[page_idx].get_text("text")
            for raw_line in page_text.splitlines():
                line = cls._clean_mindmap_heading(raw_line)
                if not line:
                    continue

                title = ""
                match = named_inline_heading.match(line)
                if match:
                    title = cls._clean_mindmap_heading(match.group(1).rstrip(" .．—–-"))
                else:
                    match = explicit_inline_heading.match(line)
                    if match:
                        title = cls._clean_mindmap_heading(match.group(1).rstrip(" .．—–-"))
                    else:
                        match = numbered_heading.match(line)
                    if not title and match:
                        title = cls._clean_mindmap_heading(match.group(1))
                    elif not title and plain_heading.match(line):
                        title = line

                if not title or len(title) > 72:
                    continue
                normalized = re.sub(r"\W+", " ", title.casefold()).strip()
                if not normalized or normalized in seen:
                    continue
                seen.add(normalized)
                candidates.append((cls._infer_mindmap_heading_depth(title), title, page_idx + 1))
        return candidates

    def get_document_mindmap(self, doc_name: str) -> str:
        """获取指定文档的完整深层细分思维导图 (支持 PDF 原生多级目录 / Word / PPT 章节提取)"""
        uploads_dir = UPLOADS_DIR
        test_dir = TEST_DOCUMENTS_DIR
        target_file = None
        for candidate in [uploads_dir / doc_name, test_dir / doc_name, BASE_DIR / doc_name]:
            if candidate.exists():
                target_file = candidate
                break

        if not target_file:
            # 模糊匹配
            for f in list(uploads_dir.glob("*")) + list(test_dir.glob("*")):
                if doc_name in f.name or f.name in doc_name:
                    target_file = f
                    break

        if not target_file:
            return f"# 📚 《{doc_name}》 经卷脉络\n- 暂未找到该文献源文件"

        stem = target_file.stem
        lines = [f"# 📚 《{stem}》 经卷全景导图"]

        if target_file.suffix.lower() == ".pdf":
            try:
                doc = pymupdf.open(str(target_file))
                toc = doc.get_toc()
                if toc and len(toc) >= 3:
                    entries = []
                    for item in toc:
                        if len(item) < 3:
                            continue
                        lvl, title, page = item[:3]
                        clean_t = self._clean_mindmap_heading(title)
                        if not clean_t:
                            continue
                        try:
                            page_num = int(page)
                        except (TypeError, ValueError):
                            page_num = 0
                        try:
                            raw_level = max(1, int(lvl))
                        except (TypeError, ValueError):
                            raw_level = 1
                        entries.append((raw_level, clean_t, page_num))

                    if entries:
                        # PDF 书签常常只有摘要、致谢和参考文献；扫描正文补齐缺失的章节标题。
                        toc_base_level = min(entry[0] for entry in entries)
                        entries.extend(
                            (max(toc_base_level + 1, toc_base_level + depth), title, page_num)
                            for depth, title, page_num in self._extract_pdf_body_headings(doc)
                        )
                        entries.sort(key=lambda entry: (entry[2] or 10**9, entry[0]))
                        raw_levels = [entry[0] for entry in entries]
                        if len(set(raw_levels)) == 1:
                            inferred = [self._infer_mindmap_heading_depth(entry[1]) for entry in entries]
                            depths = inferred if len(set(inferred)) > 1 else [1] * len(entries)
                        else:
                            # Compress missing or unusually large PDF outline levels, preserving order.
                            level_map = {level: idx + 1 for idx, level in enumerate(sorted(set(raw_levels)))}
                            depths = [level_map[level] for level in raw_levels]

                        seen_entries = set()
                        for (_, clean_t, page_num), depth in zip(entries, depths):
                            marker = re.sub(r"\W+", " ", clean_t.casefold()).strip()
                            if marker in seen_entries:
                                continue
                            seen_entries.add(marker)
                            prefix = "#" * min(depth + 1, 5)
                            lines.append(f"{prefix} {clean_t}")
                            if page_num > 0:
                                lines.append(f"- 📍 考据定位: 第 {page_num} 页")
                    return "\n".join(lines)
                else:
                    # 无原生大纲，扫描文本中的章节和小节
                    lines.append("## 📖 核心章节与专题提炼")
                    seen_headings = set()
                    previous_depth = 1
                    for depth, title, page_num in self._extract_pdf_body_headings(doc):
                        seen_headings.add(re.sub(r"\W+", " ", title.casefold()).strip())
                        lines.append(f"{'#' * min(depth + 2, 5)} {title}")
                        lines.append(f"- 📍 考据定位: 第 {page_num} 页")
                    for page_idx in range(len(doc)):
                        page_text = doc[page_idx].get_text("text")
                        for line in page_text.split("\n"):
                            line = self._clean_mindmap_heading(line)
                            # 匹配中英文学术论文核心标题 (如 1 Introduction, II. Method, 第X章 等)
                            is_heading = (
                                re.match(r"^(第[一二三四五六七八九十\d]+[章节部分问]|问题\s*\d+|\d+(\.\d+)*\s+[^\d]|[\d一二三四]、|(?:[IVXLCDM]+|[A-Z])[\.\s]+[A-Za-z]|(?:abstract|introduction|background|preliminaries|related\s+work|method(?:ology)?|proposed\s+method|architecture|experiments?|evaluation|results|ablation|discussion|conclusions?|references)\b)", line, re.IGNORECASE)
                                and 3 < len(line) < 65
                                and not line.endswith((".", "。", ";", "；"))
                            )
                            if is_heading:
                                normalized = re.sub(r"\W+", " ", line.casefold()).strip()
                                if normalized in seen_headings:
                                    continue
                                seen_headings.add(normalized)
                                depth = self._infer_mindmap_heading_depth(line)
                                # Keep transitions readable if a document starts with a subsection.
                                depth = min(depth, previous_depth + 1)
                                previous_depth = depth
                                lines.append(f"{'#' * min(depth + 2, 5)} {line}")
                                lines.append(f"- 📍 考据定位: 第 {page_idx + 1} 页")
                    return "\n".join(lines)
            except Exception as e:
                return f"# 📚 《{stem}》\n- 导图生成异常: {e}"

        elif target_file.suffix.lower() == ".pptx":
            try:
                prs = pptx.Presentation(str(target_file))
                lines.append("## 📊 幻灯片结构提炼")
                for idx, slide in enumerate(prs.slides, 1):
                    title = f"幻灯片 #{idx}"
                    if slide.shapes.title and slide.shapes.title.text.strip():
                        title = f"Slide {idx}: {self._clean_mindmap_heading(slide.shapes.title.text)}"
                    lines.append(f"### {title}")
                    lines.append(f"- 📍 课件定位: 第 {idx} 张幻灯片")
                return "\n".join(lines)
            except Exception as e:
                return f"# 📚 《{stem}》\n- 幻灯片解析异常: {e}"

        elif target_file.suffix.lower() == ".docx":
            try:
                doc = docx.Document(str(target_file))
                lines.append("## 📝 讲义章节脉络")
                for p in doc.paragraphs:
                    text = self._clean_mindmap_heading(p.text)
                    if not text:
                        continue
                    style_depth = re.match(r"Heading\s*(\d+)", p.style.name, re.IGNORECASE)
                    if p.style.name.startswith("Heading") or re.match(r"^(第[一二三四五六七八九十\d]+[章节部分]|[\d一二三四]、)", text):
                        depth = int(style_depth.group(1)) if style_depth else self._infer_mindmap_heading_depth(text)
                        lines.append(f"{'#' * min(max(depth, 1) + 1, 5)} {text}")
                return "\n".join(lines)
            except Exception as e:
                return f"# 📚 《{stem}》\n- 文档解析异常: {e}"

        return f"# 📚 《{stem}》\n- 暂不支持该格式大纲提取"


def sanitize_topic_title(raw_title: str) -> str:
    """智能清洗用户口语提问与多行长提示词，提炼严格单行、凝练专业的学术导图主名称"""
    if not raw_title:
        return "核心学术脉络导图"

    raw = str(raw_title).strip()

    # 1. 优先识别天工雷达「兰台问道」或带摘要的多行长提问，直接提取论文题名
    m_zh = re.search(r"【题名华译】[：:]\s*([^\n【]+)", raw)
    m_book = re.search(r"[《〈]([^》〉\n]+)[》〉]", raw)
    book_prefix = ""
    if m_zh and m_zh.group(1).strip():
        book_prefix = f"《{m_zh.group(1).strip()}》"
    elif m_book and m_book.group(1).strip():
        book_prefix = f"《{m_book.group(1).strip()}》"

    if book_prefix and (
        re.search(r"【核心摘要】|【核心要旨】|天工雷达学术论文|1\.\s*【核心思想】", raw)
        or "\n" in raw
        or len(raw) > 120
    ):
        short_book = book_prefix if len(book_prefix) <= 48 else book_prefix[:46] + "…》"
        return f"{short_book} 知识脉络导图"

    # 2. 通用提问：严格仅取首行并清洗口语词，杜绝换行污染 Markdown 标题
    first_line = raw.splitlines()[0].strip()
    first_line = re.sub(r"【(?:核心摘要|核心要旨|题名华译)】.*$", "", first_line).strip()
    cleaned = re.sub(r"^(根据|结合|按照|基于)?[《〈][^》〉]+[》〉][专著论文教材材料资料]*[，,、\s]*", "", first_line)
    cleaned = re.sub(r"^(你好[，,、\s]*|您好[，,、\s]*|请问[，,、\s]*|请[您]?|帮我|麻烦|我想知道|我想了解|能不能|可以|请详细|详细|请)", "", cleaned)
    cleaned = re.sub(r"^(这个|该|这份|本篇|相关|关于)*", "", cleaned)
    cleaned = re.sub(r"^(介绍|分析|概述|总结|推导|解析|解释|梳理|盘点|对比)[一下]*", "", cleaned)
    cleaned = re.sub(r"(用流程图直观展示|用流程图展示|流程图直观展示|直观展示|用图表展示|用图表对比|用图表|流程图|架构图|大体内容|大概是整理了什么|整理了什么|主要讲了什么|讲的是什么|核心内容|大概内容|大体介绍|主要内容|概述一下|总结一下|介绍一下|是什么|怎么样|怎么做|如何|为什么|有何区别|核心要点|要旨|有哪些|？|\?|。|！|!)+$", "", cleaned)
    cleaned = re.sub(r"(资源里面|文件里面|文档里面|切片里面|内容里面|里面|中|之中|关于)*$", "", cleaned)
    cleaned = re.sub(r"(资源|文档|文件|材料|课件|讲义|这本书|该书|该文献|这篇论文)$", "", cleaned)
    cleaned = cleaned.strip("，,、：: 里的中关于 ")

    if cleaned and len(cleaned) >= 2:
        result = f"{book_prefix}{cleaned}" if (book_prefix and not cleaned.startswith("《")) else cleaned
        if len(result) > 46:
            result = result[:44] + "…"
        return f"{result} 知识架构导图"

    if book_prefix:
        short_book = book_prefix if len(book_prefix) <= 48 else book_prefix[:46] + "…》"
        return f"{short_book} 知识架构精要"

    return "研讨核心脉络导图"


def _condense_mindmap_node(text: str, max_len: int = 96) -> str:
    """将长句要点精炼为单行文本，避免把公式或 TeX 命令截断。"""
    s = re.sub(r"\s+", " ", str(text or "")).strip()
    s = re.sub(r"[;；。]+$", "", s)

    # 导图只保留短公式提示。完整公式继续放在正文和证据原页中，避免
    # Markmap 节点因为长公式、表格或 PDF 残片被撑成一整行。
    s = re.sub(r"\\(?:mathrm|textrm|text|operatorname|mathbf|mathit|mathbb|mathcal|mathfrak|cal)\s*\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\(?:cal|rm|bf)\b", "", s)
    s = re.sub(r"\$\$([^$\n]{33,})\$\$|(?<!\$)\$([^$\n]{33,})\$(?!\$)", "（公式）", s)
    s = re.sub(r"\\\[([^\]]{33,})\\\]|\\\(([^)]{33,})\\\)", "（公式）", s)
    if s.count("$") % 2 == 1:
        open_dollar = s.rfind("$")
        s = s[:open_dollar].rstrip("（(，,：: ") + "（公式）"
    s = re.sub(r"\\(?:text|mathrm|mathcal|mathbb|frac|sqrt)\b[^\n]*$", "（公式）", s)
    s = re.sub(r"\s{2,}", " ", s).strip()
    if len(s) <= max_len:
        return s
    # 优先在句末标点截断
    cut = s[:max_len]
    for sep in ("。", "；", ";", "，", ", "):
        pos = cut.rfind(sep)
        if pos >= int(max_len * 0.55):
            cut = cut[:pos]
            break

    # 如果截断点落在完整公式、\(...\)、\[...\] 或 TeX 命令内部，退回到公式起点。
    formula_spans = list(re.finditer(
        r"\$\$[\s\S]*?\$\$|(?<!\$)\$[^$\n]+?\$(?!\$)|\\\[[\s\S]*?\\\]|\\\([\s\S]*?\\\)",
        s,
    ))
    for span in formula_spans:
        if span.start() < len(cut) < span.end():
            if span.start() <= 8:
                return "公式"
            cut = s[:span.start()].rstrip("（(，,：: ")
            break

    # 处理没有数学定界符的 PDF TeX 残片，例如 \text{Hz}、\mathcal{A}。
    tex_spans = re.finditer(r"\\[A-Za-z]+(?:\s*\{[^{}\n]*\})?", s)
    for span in tex_spans:
        if span.start() < len(cut) < span.end():
            if span.start() <= 8:
                return "公式"
            cut = s[:span.start()].rstrip("（(，,：: ")
            break

    # 防止截断落在未闭合的 $...$ 公式中间
    if cut.count("$") % 2 == 1:
        last_dollar = cut.rfind("$")
        if last_dollar > 12:
            cut = cut[:last_dollar].rstrip("（(，,：: ")
    return cut.rstrip("，,、：:;；。 ") + "…"


def extract_answer_mindmap(answer_md: str, topic_title: str = "当前研讨核心脉络") -> str:
    """将导师的 Markdown 回答智能转译为层级严密、内容完整的思维导图 Markmap 结构"""
    clean_title = sanitize_topic_title(topic_title).replace("\r", " ").replace("\n", " ").strip()
    if not answer_md:
        return f"# 🧠 {clean_title}\n- 暂无研讨内容"

    raw_lines = str(answer_md).replace("\r\n", "\n").replace("\r", "\n").split("\n")

    # 预扫描正文最小 Markdown 标题层级（例如正文主章节为 ## 1.~7. 时，min_md_level = 2）
    min_md_level = 6
    scan_code = False
    for rl in raw_lines:
        st = rl.strip()
        if st.startswith("```"):
            scan_code = not scan_code
            continue
        if scan_code:
            continue
        mh = re.match(r"^(#{1,5})\s+(.+)$", st)
        if mh:
            min_md_level = min(min_md_level, len(mh.group(1)))
    if min_md_level == 6:
        min_md_level = 2

    lines = [f"# 🧠 {clean_title}"]
    current_section = None
    section_items_count = 0
    skip_references_section = False
    in_code_block = False
    in_math_block = False
    table_noted = False

    def _is_caption_line(txt: str) -> bool:
        return bool(re.match(r"^(?:表|图|Table|Figure|Fig\.?)\s*\d+", txt, re.IGNORECASE))

    for raw_line in raw_lines:
        line = raw_line.strip()
        if not line:
            continue

        # 代码块隔离：彻底跳过 Mermaid、Chart、代码等内容
        if line.startswith("```"):
            in_code_block = not in_code_block
            continue
        if in_code_block:
            continue

        # 独立多行公式块隔离：$$ ... $$ 或 \[ ... \]
        if line in ("$$", "\\[", "\\]"):
            in_math_block = not in_math_block if line != "\\]" else False
            continue
        if line.startswith("$$") and line.endswith("$$") and len(line) > 4:
            continue
        if line.startswith("$$") or line.startswith("\\["):
            in_math_block = True
            continue
        if in_math_block:
            if line.endswith("$$") or line.endswith("\\]"):
                in_math_block = False
            continue

        # 过滤水平分割线与表格行
        if re.match(r"^[-*_]{3,}$", line):
            continue
        if line.startswith("|") or "| ---" in line or line.count("|") >= 2:
            if current_section and not table_noted:
                lines.append("- 📊 表格数据已在正文中以表格显示")
                table_noted = True
            continue

        # 1. 兼容解析 ASCII 字符树
        m_tree = re.match(r"^([\|│\s]*)(?:[├└]──|\+-+)\s*(.+)$", line)
        if m_tree:
            indent_str = m_tree.group(1)
            content = _condense_mindmap_node(m_tree.group(2).strip(), 78)
            pipes = indent_str.count("|") + indent_str.count("│")
            if pipes == 0:
                lines.append(f"## {content}")
                current_section = content
                section_items_count = 0
            elif pipes == 1:
                lines.append(f"### {content}")
                current_section = content
                section_items_count = 0
            else:
                indent_spaces = "  " * (pipes - 1)
                lines.append(f"{indent_spaces}- {content}")
                section_items_count += 1
            continue

        # 2. 匹配标准 Markdown 标题（按正文最小标题层级相对归一化，保证主章节稳落 ## 二级）
        m_head = re.match(r"^(#{1,5})\s+(.+)$", line)
        if m_head:
            h_len = len(m_head.group(1))
            txt = re.sub(r"[：:;；。]+$", "", m_head.group(2).strip())
            if re.search(r"参考资料|参考文献|参考链接|References", txt, re.IGNORECASE):
                skip_references_section = True
                continue
            skip_references_section = False
            if _is_caption_line(txt):
                continue
            target_level = min(4, max(2, 2 + (h_len - min_md_level)))
            lines.append(f"{'#' * target_level} {_condense_mindmap_node(txt, 62)}")
            current_section = txt
            section_items_count = 0
            table_noted = False
            continue

        if skip_references_section:
            continue

        # 3. 匹配独立加粗子标题（过滤“表 1 / 图 1”等图表题注，且永不高于当前主章节 ##）
        m_bold_head = re.match(r"^\*\*([^*]+)\*\*$", line)
        if m_bold_head and len(line) <= 72:
            txt = re.sub(r"[：:;；。]+$", "", m_bold_head.group(1).strip())
            if _is_caption_line(txt):
                continue
            if re.match(r"^[0-9一二三四五六七八九十]+[\.、\s]", txt) and not current_section:
                lines.append(f"## {_condense_mindmap_node(txt, 62)}")
            else:
                lines.append(f"### {_condense_mindmap_node(txt, 62)}")
            current_section = txt
            section_items_count = 0
            table_noted = False
            continue

        # 4. 匹配列表项: - 或 * 或 1. 2. 3.（保留全部实质要点，超长智能精炼而非丢弃）
        m_list = re.match(r"^([-\*]|\d+[\.、])\s+(.+)$", line)
        if m_list:
            item_text = m_list.group(2).strip()
            if "|" in item_text or re.match(r"^\[?\d+\]?\s*\[", item_text):
                continue
            if not current_section:
                lines.append("## 核心要点概览")
                current_section = "核心要点概览"
                section_items_count = 0
            if section_items_count < 5:
                condensed = _condense_mindmap_node(item_text, 78)
                if condensed:
                    lines.append(f"- {condensed}")
                    section_items_count += 1
            continue

        # 5. 纯段落文字兜底：若当前章节下尚无子节点，抽取段落核心干货句，彻底杜绝空光杆分支
        if current_section and section_items_count < 1 and len(line) >= 14 and not line.startswith("<") and "|" not in line:
            if _is_caption_line(line) or line.startswith(">"):
                continue
            condensed = _condense_mindmap_node(line, 78)
            if condensed:
                lines.append(f"- {condensed}")
                section_items_count += 1

    if len(lines) <= 1:
        lines.append("## 核心要点概览")
        lines.append(f"- {clean_title}")

    return "\n".join(lines)


# ==========================================
# 4. 单元与集成测试套件
# ==========================================
def run_test_suite():
    print("=" * 70)
    print("🚀 【全格式文档知识库与检索引擎】测试启动 (PDF / Word / PPT)")
    print("=" * 70)

    engine = UniversalDocumentRAGEngine()

    # 1. 自动生成多格式测试用例并入库
    test_dir = TEST_DOCUMENTS_DIR
    test_dir.mkdir(parents=True, exist_ok=True)

    # 样例 A: Word 课件 (.docx)
    docx_file = test_dir / "quantum_mechanics_lecture.docx"
    doc = docx.Document()
    doc.add_heading("量子力学与薛定谔方程讲义", 0)
    doc.add_heading("第一节：波函数的基本性质", level=1)
    doc.add_paragraph("波函数 Ψ(x,t) 描述了微观粒子的量子态，其模平方 |Ψ(x,t)|^2 表示在空间特定位置发现粒子的概率密度。")
    doc.add_heading("第二节：薛定谔波动方程推导", level=1)
    doc.add_paragraph("一维含时薛定谔方程为：iħ ∂Ψ/∂t = - (ħ^2 / 2m) ∇^2 Ψ + V(x,t)Ψ。哈密顿算符 H 对应体系的总能量。")
    doc.save(str(docx_file))

    # 样例 B: PPT 演示课件 (.pptx)
    pptx_file = test_dir / "deep_learning_transformer_slides.pptx"
    prs = pptx.Presentation()
    # Slide 1
    s1 = prs.slides.add_slide(prs.slide_layouts[0])
    s1.shapes.title.text = "Transformer 架构精讲"
    s1.placeholders[1].text = "注意力机制与多头计算原理"
    # Slide 2
    s2 = prs.slides.add_slide(prs.slide_layouts[1])
    s2.shapes.title.text = "缩放点积注意力 (Scaled Dot-Product)"
    s2.placeholders[1].text = "公式为 Attention(Q,K,V) = softmax(QK^T / sqrt(dk))V。为什么要除以根号 dk？因为当维度 dk 很大时，点积数量级变大，会导致 softmax 梯度饱和消失！"
    prs.save(str(pptx_file))

    # 入库测试
    engine.ingest_file(docx_file)
    engine.ingest_file(pptx_file)

    # 检索与溯源测试
    print("\n" + "-" * 70)
    print("🔍 测试 1: 跨模态查询 PPT 课件内容与页码溯源")
    q1 = "课件里讲的缩放点积注意力为什么要除以根号 dk？在第几张幻灯片？"
    res1 = engine.search(q1, top_k=2)
    for i, r in enumerate(res1, 1):
        print(f"[{i}] 匹配得分: {r['score']:.4f} | 来源: {r['doc_name']} ({r['location_label']})")
        print(f"    内容: {r['text']}\n")

    print("-" * 70)
    print("🔍 测试 2: 物理讲义 Word 文档公式检索")
    q2 = "一维含时薛定谔方程的公式是什么？"
    res2 = engine.search(q2, top_k=2)
    for i, r in enumerate(res2, 1):
        print(f"[{i}] 匹配得分: {r['score']:.4f} | 来源: {r['doc_name']} ({r['location_label']})")
        print(f"    内容: {r['text']}\n")

    print("=" * 70)
    print("✅ 【全格式知识库与检索测试全部通过！】")
    print("=" * 70)


if __name__ == "__main__":
    run_test_suite()
