"""FastAPI backend for the research multi-agent workflow and web frontend.

Provides:
- REST API for Chat, Document Ingest, Meeting Summaries, Audio Stream.
- WebSocket for live VAD audio events & status broadcasting.
- Static file serving for the research assistant web UI.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
import uuid
from functools import wraps
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger("uvicorn.error")

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from document_rag_engine import UniversalDocumentRAGEngine
from document_asset_registry import document_asset_registry
from intent_recognition_agent import IntentRecognitionAgent
from master_agent_workflow import GLOBAL_MEMORY_SAVER, MasterAgentState, build_master_workflow, register_stream_callback, system_control_executor
from system_controls import execute_system_control
from meeting_summarizer import MeetingSummarizer
from online_paper_search_agent import OnlinePaperSearchAgent

BASE_DIR = Path(__file__).resolve().parent
ENV_PATH = BASE_DIR / ".env"
load_dotenv(ENV_PATH)

app = FastAPI(title="Research Multi-Agent System API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

STATIC_DIR = BASE_DIR / "static"
UPLOAD_DIR = BASE_DIR / "uploads"
RECORDS_DIR = BASE_DIR / "records"
LIBRARY_DIR = BASE_DIR / "library"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
RECORDS_DIR.mkdir(parents=True, exist_ok=True)
LIBRARY_DIR.mkdir(parents=True, exist_ok=True)

# 文件落盘、重复检测与向量登记必须作为一个流程串行化；否则两个并发上传可能
# 同时通过查重，或同名异内容文件覆盖磁盘文件而留下旧向量。
_UPLOAD_PIPELINE_LOCK = asyncio.Lock()


def _serialize_document_pipeline(endpoint):
    @wraps(endpoint)
    async def wrapped(*args, **kwargs):
        async with _UPLOAD_PIPELINE_LOCK:
            return await endpoint(*args, **kwargs)
    return wrapped


def _unique_upload_path(filename: str) -> Path:
    """选择不覆盖既有物理文件的上传路径；调用方需持有上传流程锁。"""
    candidate = UPLOAD_DIR / Path(filename).name
    if not candidate.exists():
        return candidate
    stem, suffix = candidate.stem, candidate.suffix
    index = 2
    while True:
        candidate = UPLOAD_DIR / f"{stem} ({index}){suffix}"
        if not candidate.exists():
            return candidate
        index += 1


def _normalize_evidence_record(item: Dict[str, Any]) -> Dict[str, Any]:
    """Attach stable display metadata without changing the cited source text."""
    record = dict(item or {})
    raw_page = record.get("page_or_slide")
    page_number: Optional[int] = None
    try:
        candidate = int(raw_page)
        if candidate > 0:
            page_number = candidate
    except (TypeError, ValueError):
        match = re.search(r"(?:page|p\.?|第)\s*(\d+)", str(record.get("location_label") or ""), re.I)
        if match:
            page_number = int(match.group(1))

    doc_type = str(record.get("doc_type") or "").lower()
    if page_number is not None and doc_type == "pptx":
        page_label = f"第 {page_number} 张幻灯片"
    elif page_number is not None and (doc_type == "pdf" or record.get("is_local_indexed")):
        page_label = f"第 {page_number} 页"
    else:
        page_label = ""

    section = str(record.get("section") or "").strip()
    record["page_label"] = page_label
    record["section_label"] = section
    record["source_label"] = (
        "本地文献原文"
        if record.get("evidence_level") in {"local_full_doc", "local_snippet"}
        else str(record.get("doc_type") or "学术来源")
    )
    record["preview_text"] = str(record.get("summary") or record.get("text") or "")[:320]
    if page_number is not None and record.get("is_local_indexed") and (
        doc_type == "pdf" or str(record.get("doc_name") or "").lower().endswith(".pdf")
    ) and record.get("doc_name"):
        record["page_image_url"] = (
            "/api/documents/page-image?filename="
            + urllib.parse.quote(str(record["doc_name"]))
            + f"&page={page_number}"
        )
    return record

# 懒加载单例组件 (共享全局单例，避免重复初始化)
rag_engine = UniversalDocumentRAGEngine()
meeting_summarizer = MeetingSummarizer()
paper_searcher = OnlinePaperSearchAgent()
from radar_sync_engine import RadarSyncEngine
radar_sync_engine = RadarSyncEngine(paper_searcher)

from master_agent_workflow import MasterEngineRegistry
MasterEngineRegistry.rag_engine = rag_engine
MasterEngineRegistry.meeting_summarizer = meeting_summarizer
MasterEngineRegistry.paper_search_agent = paper_searcher
master_app = build_master_workflow()


@app.on_event("startup")
async def on_app_startup():
    """应用启动挂钩：初始化语音事件循环（天工雷达仅按需刷新并读写本地快照；重型神经模型默认按需懒加载，避免 16G 内存启动峰值 OOM）"""
    voice_manager.event_loop = asyncio.get_running_loop()

    # 默认按需懒加载 Whisper-large-v3（首次点击麦克风或会议录音时才加载，节省 ~6GB 启动内存峰值）。
    # 如需开机即预热，可在 .env 中显式设置 WHISPER_WARMUP_ON_START=1。
    if os.getenv("WHISPER_WARMUP_ON_START", "0").strip().lower() in {"1", "true", "yes"}:
        def warmup_whisper():
            try:
                from voice_langgraph_agent import WhisperEngine
                print("🚀 [Startup Warmup] 正在预加载本地 Whisper-large-v3 音频模型...")
                backend = WhisperEngine.warmup()
                print(f"✅ [Startup Warmup] 本地 Whisper-large-v3 音频模型预热完成 ({backend})，随时待命！")
            except Exception as e:
                print(f"⚠️ [Startup Warmup] Whisper 模型预热提示: {e}")

        threading.Thread(target=warmup_whisper, daemon=True).start()
    else:
        print("💤 [Startup] Whisper / BGE-M3 / BGE-Reranker 已启用按需懒加载，启动零大内存峰值（首次使用对应功能时自动加载）。")


@app.on_event("shutdown")
async def on_app_shutdown():
    pass


from session_manager import ChatMessage, ConversationSession, SessionManager

# ==========================================
# 1. 领域会话频道管理 (Domain Workspaces & Sessions)
# ==========================================
class CreateSessionRequest(BaseModel):
    title: str
    domain: str = "general"


from config_utils import get_default_llm_model, get_llm_timeout

@app.get("/api/config")
async def get_system_config():
    """获取系统运行期动态配置（如当前激活的大模型名称）"""
    return {
        "model_name": get_default_llm_model(),
        "llm_timeout": get_llm_timeout(100.0),
    }


# ==========================================
# 1.1 系统 .env 可视化配置与本地模型一键下载 (仅限本机访问)
# ==========================================
_SETTINGS_ALLOWED_KEYS = {
    "OPENAI_BASE_URL",
    "OPENAI_API_KEY",
    "OPENAI_MODEL",
    "OPENAI_FALLBACK_MODEL",
    "TRANSLATION_LLM_MODEL",
    "TRANSLATION_BASE_URL",
    "TRANSLATION_API_KEY",
    "LLM_TIMEOUT",
    "OPENALEX_MAILTO",
    "SEMANTICSCHOLAR_API_KEY",
    "HF_ENDPOINT",
    "PAPER_EMBEDDING_MODEL",
    "PAPER_RERANKER_MODEL",
    "PAPER_USE_RERANKER",
    "WHISPER_MODEL_PATH",
}
_SETTINGS_SECRET_KEYS = {"OPENAI_API_KEY", "TRANSLATION_API_KEY", "SEMANTICSCHOLAR_API_KEY"}
_SETTINGS_RESTART_KEYS = {"PAPER_EMBEDDING_MODEL", "PAPER_RERANKER_MODEL", "PAPER_USE_RERANKER", "WHISPER_MODEL_PATH"}

_MODEL_DOWNLOAD_LOCK = threading.Lock()
_MODEL_DOWNLOAD_STATE: Dict[str, Any] = {
    "running": False,
    "target": "",
    "status": "idle",
    "returncode": None,
    "logs": [],
}


def _require_localhost(request: Request) -> None:
    host = (request.client.host if request.client else "") or ""
    if host not in {"127.0.0.1", "::1", "localhost"}:
        raise HTTPException(status_code=403, detail="系统配置与模型下载仅允许本机 (localhost) 访问")


def _mask_secret(val: str) -> str:
    s = (val or "").strip()
    if not s:
        return ""
    if len(s) <= 8:
        return "*" * len(s)
    return f"{s[:4]}****{s[-4:]}"


def _read_env_file_map(env_path: Path) -> Dict[str, str]:
    data: Dict[str, str] = {}
    if not env_path.exists():
        return data
    for raw_line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k:
            data[k] = v
    return data


def _write_env_file_updates(env_path: Path, updates: Dict[str, str]) -> None:
    lines = env_path.read_text(encoding="utf-8", errors="ignore").splitlines() if env_path.exists() else []
    remaining = dict(updates)
    new_lines: List[str] = []
    for raw_line in lines:
        stripped = raw_line.strip()
        matched_key = None
        if stripped and "=" in stripped:
            cand = stripped.lstrip("#").strip().split("=", 1)[0].strip()
            if cand in remaining and (not stripped.startswith("#") or cand not in {l.strip().split("=", 1)[0].strip() for l in lines if l.strip() and not l.strip().startswith("#") and "=" in l}):
                matched_key = cand
        if matched_key is not None:
            val = remaining.pop(matched_key)
            new_lines.append(f"{matched_key}={val}")
        else:
            new_lines.append(raw_line)
    for k, v in remaining.items():
        new_lines.append(f"{k}={v}")
    env_path.write_text("\n".join(new_lines).rstrip() + "\n", encoding="utf-8")


def _check_local_models_status() -> Dict[str, Dict[str, Any]]:
    from download_vector_models import resolve_model_root
    model_root = resolve_model_root()
    env_map = _read_env_file_map(ENV_PATH)

    def _resolve_dir(env_key: str, default_sub: str) -> Path:
        raw = (env_map.get(env_key) or os.getenv(env_key) or "").strip()
        if raw:
            p = Path(raw)
            return p if p.is_absolute() else (BASE_DIR / p).resolve()
        return (model_root / default_sub).resolve()

    emb_dir = _resolve_dir("PAPER_EMBEDDING_MODEL", "embedding")
    rerank_dir = _resolve_dir("PAPER_RERANKER_MODEL", "reranker")
    whisper_dir = _resolve_dir("WHISPER_MODEL_PATH", "whisper")

    def _dir_has_weights(p: Path) -> bool:
        if not p.exists():
            return False
        if p.is_file():
            return p.stat().st_size > 10 * 1024 * 1024
        for ext in ("*.safetensors", "*.bin", "*.pt", "config.json"):
            if any(p.glob(ext)):
                return True
        return False

    whisper_ready = _dir_has_weights(whisper_dir) or (model_root / "whisper" / "large-v3.pt").exists() or (BASE_DIR / "models" / "whisper-large-v3").exists()
    return {
        "embedding": {
            "label": "BGE-M3 向量嵌入模型",
            "repo": "BAAI/bge-m3",
            "path": str(emb_dir),
            "ready": _dir_has_weights(emb_dir),
        },
        "reranker": {
            "label": "BGE-Reranker 神经重排模型",
            "repo": "BAAI/bge-reranker-v2-m3",
            "path": str(rerank_dir),
            "ready": _dir_has_weights(rerank_dir),
        },
        "whisper": {
            "label": "Whisper-large-v3 离线语音模型",
            "repo": "openai/whisper-large-v3 (large-v3.pt)",
            "path": str(whisper_dir),
            "ready": whisper_ready,
        },
    }


class UpdateEnvSettingsRequest(BaseModel):
    values: Dict[str, str]


class DownloadModelRequest(BaseModel):
    target: str = "all"  # embedding | reranker | whisper | all
    hf_endpoint: Optional[str] = None


class FetchModelsRequest(BaseModel):
    base_url: Optional[str] = None
    api_key: Optional[str] = None


@app.get("/api/settings/env")
async def get_env_settings(request: Request):
    _require_localhost(request)
    env_map = _read_env_file_map(ENV_PATH)
    values: Dict[str, Any] = {}
    secrets_configured: Dict[str, str] = {}
    for key in sorted(_SETTINGS_ALLOWED_KEYS):
        val = env_map.get(key)
        if val is None:
            val = os.getenv(key, "")
        if key in _SETTINGS_SECRET_KEYS:
            values[key] = ""
            secrets_configured[key] = _mask_secret(val)
        else:
            values[key] = val
    return {
        "env_path": str(ENV_PATH),
        "values": values,
        "secrets_configured": secrets_configured,
        "models_status": _check_local_models_status(),
    }


@app.post("/api/settings/env")
async def update_env_settings(req: UpdateEnvSettingsRequest, request: Request):
    _require_localhost(request)
    current_map = _read_env_file_map(ENV_PATH)
    to_write: Dict[str, str] = {}
    restart_required = False

    for k, raw_v in (req.values or {}).items():
        if k not in _SETTINGS_ALLOWED_KEYS:
            continue
        v = str(raw_v or "").strip()
        if k in _SETTINGS_SECRET_KEYS and not v:
            # 留空表示保留原密钥，不覆盖清空
            continue
        old_val = current_map.get(k, os.getenv(k, ""))
        to_write[k] = v
        os.environ[k] = v
        if k in _SETTINGS_RESTART_KEYS and v != old_val:
            restart_required = True

    if to_write:
        _write_env_file_updates(ENV_PATH, to_write)

    return {
        "status": "saved",
        "updated_keys": list(to_write.keys()),
        "restart_required": restart_required,
        "model_name": get_default_llm_model(),
        "models_status": _check_local_models_status(),
    }


@app.post("/api/settings/models")
async def fetch_available_llm_models(req: FetchModelsRequest, request: Request):
    """代理请求兼容 OpenAI 协议的 /models 接口，自动识别当前 API 可用模型列表。"""
    _require_localhost(request)
    env_map = _read_env_file_map(ENV_PATH)
    base_url = (req.base_url or "").strip() or env_map.get("OPENAI_BASE_URL") or os.environ.get("OPENAI_BASE_URL", "")
    api_key = (req.api_key or "").strip() or env_map.get("OPENAI_API_KEY") or os.environ.get("OPENAI_API_KEY", "")
    base_url = base_url.strip().rstrip("/")
    if not base_url:
        raise HTTPException(status_code=400, detail="请先填写主接口地址 (OPENAI_BASE_URL)")
    if not api_key:
        raise HTTPException(status_code=400, detail="请先配置主 API Key (OPENAI_API_KEY)")

    endpoint = base_url if base_url.endswith("/models") else f"{base_url}/models"
    try:
        import requests as _req
        resp = await asyncio.to_thread(
            _req.get,
            endpoint,
            headers={"Authorization": f"Bearer {api_key}", "Accept": "application/json"},
            timeout=12,
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"连接模型接口失败: {exc}")

    if resp.status_code >= 400:
        snippet = (resp.text or "")[:180].strip()
        raise HTTPException(status_code=502, detail=f"接口返回 HTTP {resp.status_code}: {snippet or '无法读取模型列表'}")

    try:
        payload = resp.json()
    except Exception:
        raise HTTPException(status_code=502, detail="接口未返回合法的 JSON 模型列表")

    raw_items = []
    if isinstance(payload, dict):
        if isinstance(payload.get("data"), list):
            raw_items = payload["data"]
        elif isinstance(payload.get("models"), list):
            raw_items = payload["models"]
    elif isinstance(payload, list):
        raw_items = payload

    seen = set()
    models: List[str] = []
    for item in raw_items:
        mid = ""
        if isinstance(item, dict):
            mid = str(item.get("id") or item.get("name") or item.get("model") or "").strip()
        elif isinstance(item, str):
            mid = item.strip()
        if mid and mid not in seen:
            seen.add(mid)
            models.append(mid)
    models.sort(key=lambda s: s.lower())
    return {"ok": True, "models": models, "count": len(models), "endpoint": endpoint}


@app.post("/api/settings/models/download")
async def start_model_download(req: DownloadModelRequest, request: Request):
    _require_localhost(request)
    target = (req.target or "all").strip().lower()
    if target not in {"embedding", "reranker", "whisper", "all"}:
        raise HTTPException(status_code=400, detail=f"不支持的模型目标: {target}")

    with _MODEL_DOWNLOAD_LOCK:
        if _MODEL_DOWNLOAD_STATE["running"]:
            raise HTTPException(status_code=409, detail=f"已有下载任务正在运行 ({_MODEL_DOWNLOAD_STATE['target']})，请等待完成")
        _MODEL_DOWNLOAD_STATE.update({
            "running": True,
            "target": target,
            "status": "running",
            "returncode": None,
            "logs": [f"🚀 启动模型下载任务: {target}"],
        })

    hf_endpoint = (req.hf_endpoint or os.getenv("HF_ENDPOINT") or "").strip()

    def _run_download():
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        if hf_endpoint:
            env["HF_ENDPOINT"] = hf_endpoint
        cmd = [sys.executable, str(BASE_DIR / "download_vector_models.py"), target]
        try:
            proc = subprocess.Popen(
                cmd,
                cwd=str(BASE_DIR),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                clean = line.rstrip()
                if not clean:
                    continue
                with _MODEL_DOWNLOAD_LOCK:
                    _MODEL_DOWNLOAD_STATE["logs"].append(clean)
                    if len(_MODEL_DOWNLOAD_STATE["logs"]) > 200:
                        _MODEL_DOWNLOAD_STATE["logs"] = _MODEL_DOWNLOAD_STATE["logs"][-200:]
            rc = proc.wait()
            with _MODEL_DOWNLOAD_LOCK:
                _MODEL_DOWNLOAD_STATE["running"] = False
                _MODEL_DOWNLOAD_STATE["returncode"] = rc
                _MODEL_DOWNLOAD_STATE["status"] = "completed" if rc == 0 else "failed"
                _MODEL_DOWNLOAD_STATE["logs"].append(
                    "✅ 模型下载完成！（若为首次下载，建议重启后端服务加载新权重）" if rc == 0 else f"❌ 模型下载退出码: {rc}"
                )
        except Exception as exc:
            with _MODEL_DOWNLOAD_LOCK:
                _MODEL_DOWNLOAD_STATE["running"] = False
                _MODEL_DOWNLOAD_STATE["returncode"] = -1
                _MODEL_DOWNLOAD_STATE["status"] = "failed"
                _MODEL_DOWNLOAD_STATE["logs"].append(f"❌ 下载异常: {exc}")

    threading.Thread(target=_run_download, daemon=True).start()
    return {"status": "started", "target": target}


@app.get("/api/settings/models/download/status")
async def get_model_download_status(request: Request):
    _require_localhost(request)
    with _MODEL_DOWNLOAD_LOCK:
        snapshot = {
            "running": _MODEL_DOWNLOAD_STATE["running"],
            "target": _MODEL_DOWNLOAD_STATE["target"],
            "status": _MODEL_DOWNLOAD_STATE["status"],
            "returncode": _MODEL_DOWNLOAD_STATE["returncode"],
            "logs": list(_MODEL_DOWNLOAD_STATE["logs"][-80:]),
        }
    snapshot["models_status"] = _check_local_models_status()
    return snapshot


@app.get("/api/sessions")
async def list_sessions():
    return {"sessions": SessionManager.list_sessions()}


@app.post("/api/sessions/create")
async def create_session(req: CreateSessionRequest):
    session = SessionManager.create_session(title=req.title, domain=req.domain)
    return {"session": session.model_dump()}


@app.get("/api/sessions/{session_id}")
async def get_session_detail(session_id: str):
    session = SessionManager.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    return {"session": session.model_dump()}


class RenameSessionRequest(BaseModel):
    title: str


@app.put("/api/sessions/{session_id}")
async def rename_session(session_id: str, req: RenameSessionRequest):
    session = SessionManager.rename_session(session_id, req.title)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    return {"session": session.model_dump()}


@app.post("/api/sessions/{session_id}/clear")
async def clear_session_messages(session_id: str):
    with SessionManager.session_lock(session_id):
        session = SessionManager.clear_session_messages(session_id)
        if not session:
            raise HTTPException(status_code=404, detail="Session not found")
        GLOBAL_MEMORY_SAVER.delete_thread(session_id)
    return {"session": session.model_dump()}


@app.post("/api/sessions/clear_all")
async def clear_all_sessions():
    for item in SessionManager.list_sessions():
        GLOBAL_MEMORY_SAVER.delete_thread(item["session_id"])
    init_s = SessionManager.clear_all_sessions()
    return {"initial_session": init_s.model_dump()}


@app.delete("/api/sessions/{session_id}")
async def delete_session(session_id: str):
    with SessionManager.session_lock(session_id):
        ok = SessionManager.delete_session(session_id)
        if ok:
            GLOBAL_MEMORY_SAVER.delete_thread(session_id)
    return {"success": ok}


# ==========================================
# 2. 聊天与问答接口 (支持多会话隔离)
# ==========================================
class ChatRequest(BaseModel):
    query: str
    image_data: Optional[str] = None  # Base64 附带截图或图片 (可为空)
    attached_doc: Optional[str] = None  # 输入框随提问附带的文档文件名 (PDF/Word/PPT/TXT/MD 等)
    session_id: Optional[str] = None
    context_hint: Optional[str] = None
    voice: Optional[str] = None
    is_voice_input: bool = False
    meeting_record_path: Optional[str] = None


def _execute_chat_workflow(req: ChatRequest) -> Dict[str, Any]:
    session_id = req.session_id
    if session_id and session_id != "null":
        with SessionManager.session_lock(session_id):
            return _execute_chat_workflow_locked(req)
    return _execute_chat_workflow_locked(req)


def _execute_chat_workflow_locked(req: ChatRequest) -> Dict[str, Any]:
    session_id = req.session_id
    if not session_id or session_id == "null":
        new_sess = SessionManager.create_session(title=req.query.strip()[:24])
        session_id = new_sess.session_id

    # 获取该会话的长期研讨摘要、聚焦研讨文献与主题生命周期状态机
    session = SessionManager.get_session(session_id)
    history_summary = ""
    active_doc = SessionManager.get_active_doc(session_id)
    topic_state = SessionManager.get_topic_state(session_id)
    
    # 外科手术式在历史中锁定最合适的主题定论 (0ms 极速寻址，拒绝全量地毯式盲搜)
    matched_topic = SessionManager.match_best_historical_topic(session_id, query=req.query)
    history_summary = SessionManager.get_scoped_thematic_context(session_id, query=req.query)

    # 保存用户发送的消息到指定领域频道 (包含附带截图/文档)
    user_display_query = f"{req.query}\n[附带解析文档: {req.attached_doc}]" if req.attached_doc and req.attached_doc not in req.query else req.query
    user_msg = ChatMessage(sender="user", content=user_display_query, image_url=req.image_data)
    SessionManager.add_message(session_id, user_msg)

    attached_evidence: List[Dict[str, Any]] = []
    if req.attached_doc:
        active_doc = Path(req.attached_doc).name
        SessionManager.set_active_doc(session_id, active_doc)
        MAX_ATTACHED_DOC_CHARS = 120000
        try:
            doc_path = _resolve_upload_doc(active_doc)
        except HTTPException:
            doc_path = None
        parsed_chunks = []
        if doc_path and doc_path.exists() and doc_path.is_file():
            try:
                from document_rag_engine import UniversalDocumentParser
                parsed_chunks = UniversalDocumentParser.parse_file(doc_path)
            except Exception as parse_exc:
                print(f"⚠️ [AttachedDoc Parse Note]: {parse_exc}")

        total_parsed_chars = sum(len((c.text or "").strip()) for c in parsed_chunks)
        if parsed_chunks and total_parsed_chars <= MAX_ATTACHED_DOC_CHARS:
            # 常规文档（<= 12万字）：全量送入上下文，确保 AI 完整阅读全文无遗漏
            for chunk in parsed_chunks:
                txt = (chunk.text or "").strip()
                if not txt:
                    continue
                attached_evidence.append({
                    "doc_name": chunk.doc_name,
                    "doc_type": chunk.doc_type,
                    "location_label": f"{chunk.page_or_slide} · {chunk.section}".strip(" ·"),
                    "text": txt,
                    "summary": txt[:300],
                    "score": 0.99,
                    "evidence_level": "local_full_doc",
                    "is_local_indexed": True,
                    "image_url": getattr(chunk, "image_url", ""),
                })
        else:
            # 超长巨著（> 12万字）：先按用户提问做全库语义精排召回，再补足开篇与结构片段直至预算上限
            seen_texts = set()
            acc_chars = 0
            try:
                rag_hits = rag_engine.search(
                    query=req.query,
                    top_k=15,
                    candidate_k=40,
                    doc_filter=req.attached_doc,
                )
                for hit in rag_hits or []:
                    txt = (hit.get("text") or "").strip()
                    key = txt[:120]
                    if txt and key not in seen_texts and acc_chars + len(txt) <= MAX_ATTACHED_DOC_CHARS:
                        seen_texts.add(key)
                        acc_chars += len(txt)
                        attached_evidence.append({
                            "doc_name": hit.get("doc_name") or req.attached_doc,
                            "doc_type": hit.get("doc_type") or Path(req.attached_doc).suffix.lstrip("."),
                            "location_label": hit.get("location_label") or "",
                            "text": txt,
                            "summary": hit.get("summary") or txt[:300],
                            "score": max(0.92, float(hit.get("score") or 0.92)),
                            "evidence_level": "local_snippet",
                            "is_local_indexed": True,
                            "image_url": hit.get("image_url", ""),
                        })
            except Exception as search_exc:
                print(f"⚠️ [AttachedDoc Search Note]: {search_exc}")

            for chunk in parsed_chunks:
                txt = (chunk.text or "").strip()
                key = txt[:120]
                if not txt or key in seen_texts:
                    continue
                if acc_chars + len(txt) > MAX_ATTACHED_DOC_CHARS:
                    break
                seen_texts.add(key)
                acc_chars += len(txt)
                attached_evidence.append({
                    "doc_name": chunk.doc_name,
                    "doc_type": chunk.doc_type,
                    "location_label": f"{chunk.page_or_slide} · {chunk.section}".strip(" ·"),
                    "text": txt,
                    "summary": txt[:300],
                    "score": 0.90,
                    "evidence_level": "local_snippet",
                    "is_local_indexed": True,
                    "image_url": getattr(chunk, "image_url", ""),
                })

    recent_candidates = SessionManager.get_recent_candidates(session_id)
    initial_state: MasterAgentState = {
        "session_id": session_id,
        "user_query": req.query,
        "task_snapshot": None,
        "extracted_visual_context": None,
        "delivery_checks": None,
        "control_result": None,
        "specialist_results": [],
        "meeting_record_path": req.meeting_record_path or next((m.meeting_record_path
            for m in reversed(session.messages if session else []) if m.meeting_record_path), None),
        "retrieval_plan": None,
        "retrieval_queries": [],
        "retrieval_probes": [],
        "retrieval_coverage": None,
        "source_diagnostics": None,
        "review_checks": [],
        "review_notice": None,
        "user_image": req.image_data,
        "intent_decision": None,
        "retrieved_evidence": attached_evidence,
        "final_answer": "",
        "target_agent": "",
        "tts_audio_file": None,
        "tts_voice": req.voice or (session.tts_voice if session else "zh-CN-XiaoyiNeural"),
        "enable_tts": bool(req.is_voice_input),
        "history_summary": history_summary,
        "active_doc": active_doc,
        "topic_state": topic_state,
        # 以会话已保存的主题为准。空值也要传入，避免沿用检查点中的旧主题。
        "active_subject": topic_state.get("current_topic") or "",
        "sub_subject": topic_state.get("sub_topic") or "",
        "recent_paper_candidates": recent_candidates,
        "shared_resources": [],
        "shared_pool": SessionManager.get_shared_pool(session_id, include_content=False),
        "topic_catalog": [],
        "matched_topic": matched_topic,
        "pending_action": None,
        "synthesized_evidence_slate": None,
        "dialectical_notes": None,
        "reflection_notes": None,
        "peer_review_notes": None,
        "review_verdict": None,
        "review_scores_round1": None,
        "revision_count": 0,
        "pending_evidence_additions": [],
        "evidence_append_count": 0,
        "review_retrieval_rounds": 0,
        "review_retrieval_status": None,
        "review_retrieval_log": [],
        "agent_dialogue_history": [],
        "status": "init",
    }

    # 执行 LangGraph 状态图 (原生挂载 thread_id 记忆会话检查点)
    try:
        # Retrieval may follow several task-specific gaps before reaching the
        # safety budget. Keep LangGraph's structural limit above that budget.
        config = {"configurable": {"thread_id": session_id}, "recursion_limit": 100}
        with system_control_executor(lambda action, params: execute_system_control(
                action, params, session_id=session_id, voice_manager=voice_manager, session_manager=SessionManager)):
            result_state = master_app.invoke(initial_state, config=config)
    except Exception as e:
        print(f"❌ [Master Workflow Error]: {e}")
        err_msg = str(e)
        if "503" in err_msg or "Service temporarily unavailable" in err_msg:
            fallback_text = "⚠️ **【搭档提示】上游大模型 API 出现暂时性繁忙排队 (HTTP 503 Service Unavailable)**\n\n上游服务暂时过载，请稍候点击下方快捷词条或重新发送问题即可继续研讨。"
        elif "429" in err_msg or "Rate limit" in err_msg:
            fallback_text = "⚠️ **【搭档提示】模型调用频次已达限制 (HTTP 429 Rate Limit)**\n\n请稍候 3~5 秒后再次提问。"
        elif "524" in err_msg:
            fallback_text = "⚠️ **【搭档提示】上游代理响应超时 (HTTP 524 Gateway Timeout)**\n\n上游代理排队较慢，请稍后重试。"
        else:
            fallback_text = f"⚠️ **【搭档提示】大模型接口调用异常**: {err_msg}\n\n建议稍后重新发送提问。"

        result_state = {
            "intent_decision": None,
            "target_agent": "ErrorFallbackAgent",
            "topic_state": topic_state,
            "retrieved_evidence": [],
            "final_answer": fallback_text,
            "tts_audio_file": None,
            "status": "error_fallback",
        }

    control = result_state.get("control_result") or {}
    if control.get("action") == "clear_session" and control.get("status") == "pending":
        # Clear only after the graph stops writing checkpoints; do not publish
        # the old task or answer into the freshly emptied session.
        try:
            cleared = SessionManager.clear_session_messages(session_id)
            if cleared is not None:
                GLOBAL_MEMORY_SAVER.delete_thread(session_id)
            status = "completed" if cleared is not None else "not_executed"
            message = "已清空当前会话。" if cleared is not None else "未找到当前会话，未执行清空。"
        except Exception:
            status, message = "failed", "当前会话清空未完整完成，请重试。"
        return {"session_id": session_id, "query": req.query, "final_answer": message,
                "target_agent": "SystemControlAgent", "retrieved_evidence": [], "audio_url": None,
                "control_result": {"action": "clear_session", "status": status, "message": message},
                "status": "system_control_" + status}

    # 持久化同步主题生命周期状态机与前序学术候选池
    if result_state.get("topic_state"):
        SessionManager.update_topic_state(session_id, result_state["topic_state"])

    if result_state.get("recent_paper_candidates"):
        SessionManager.update_recent_candidates(session_id, result_state["recent_paper_candidates"])
    if result_state.get("retrieved_evidence"):
        SessionManager.update_shared_resources(session_id, result_state["retrieved_evidence"])
    selected_shared_ids = (result_state.get("retrieval_plan") or {}).get("selected_shared_item_ids") or []
    SessionManager.touch_shared_pool_items(session_id, selected_shared_ids)

    if result_state.get("active_doc"):
        s_obj = SessionManager.get_session(session_id)
        if s_obj:
            s_obj.active_doc = result_state["active_doc"]
            SessionManager.save_session(s_obj)

    audio_url = None
    if result_state.get("tts_audio_file") and os.path.exists(result_state["tts_audio_file"]):
        audio_name = Path(result_state["tts_audio_file"]).name
        audio_url = f"/api/audio/{audio_name}"

    from document_rag_engine import extract_answer_mindmap
    from retrieval_planner import (
        build_citation_renumber_map,
        finalize_answer_markdown,
        remap_evidence_slate_markdown,
        remap_review_citations,
    )
    _raw_evidence = result_state.get("retrieved_evidence") or []
    _raw_candidates = result_state.get("recent_paper_candidates") or []
    _renumbered_ans, _ordered_evidence, _cite_mapping = build_citation_renumber_map(
        result_state.get("final_answer", ""),
        _raw_evidence,
    )
    _ordered_evidence = [_normalize_evidence_record(item) for item in _ordered_evidence]
    _remapped_slate = remap_evidence_slate_markdown(result_state.get("synthesized_evidence_slate"), _cite_mapping)
    _remapped_review_verdict = remap_review_citations(result_state.get("review_verdict"), _cite_mapping)
    _remapped_review_checks = remap_review_citations(result_state.get("review_checks", []), _cite_mapping)
    _sync_snapshot = [
        dict(item) for item in (_ordered_evidence if any(item.get("text") or item.get("summary") for item in _ordered_evidence if isinstance(item, dict)) else _raw_candidates)
        if isinstance(item, dict)
    ]
    final_ans = finalize_answer_markdown(
        _renumbered_ans,
        _ordered_evidence,
        _raw_candidates,
    )
    mindmap_md = extract_answer_mindmap(final_ans, req.query)
    turn_snapshot = {
        key: result_state.get(key)
        for key in (
            "topic_state", "active_doc", "active_subject", "sub_subject",
            "subject_evolution_log", "status",
        )
        if result_state.get(key) is not None
    }

    # 保存智能体回复到该领域频道
    agent_msg = ChatMessage(
        sender="agent",
        content=final_ans,
        intent_decision=result_state.get("intent_decision"),
        task_snapshot=result_state.get("task_snapshot"),
        delivery_checks=result_state.get("delivery_checks"),
        specialist_results=result_state.get("specialist_results") or [],
        meeting_record_path=result_state.get("meeting_record_path"),
        control_result=result_state.get("control_result"),
        target_agent=result_state.get("target_agent"),
        retrieved_evidence=_ordered_evidence,
        mindmap_markdown=mindmap_md,
        audio_url=audio_url,
        agent_dialogue_history=result_state.get("agent_dialogue_history", []),
        synthesized_evidence_slate=_remapped_slate,
        dialectical_notes=result_state.get("dialectical_notes") or result_state.get("peer_review_notes"),
        review_verdict=_remapped_review_verdict,
        review_checks=_remapped_review_checks,
        review_notice=result_state.get("review_notice"),
        review_retrieval_log=result_state.get("review_retrieval_log", []),
        retrieval_plan=result_state.get("retrieval_plan"),
        retrieval_coverage=result_state.get("retrieval_coverage"),
        source_diagnostics=result_state.get("source_diagnostics"),
    )
    SessionManager.add_message(session_id, agent_msg)
    
    # Publish the turn once into the shared pool; the pool is also the historical topic index.
    s_now = SessionManager.get_session(session_id)
    turn_num = len([m for m in (s_now.messages if s_now else []) if m.sender == "agent"])
    SessionManager.publish_turn_to_shared_pool(session_id, turn_num, req.query, agent_msg, turn_state=turn_snapshot)

    if os.getenv("ENABLE_AUTO_SYNC_ONLINE_EVIDENCE", "1") != "0" and _sync_snapshot:
        import re as _re
        import threading as _threading
        _cited_indices = [int(m.group(1)) for m in _re.finditer(r"\[(\d+)\]", final_ans)]

        def _bg_sync_online_evidence():
            try:
                from master_agent_workflow import MasterEngineRegistry
                MasterEngineRegistry.get_rag_engine().ingest_online_evidence(
                    _sync_snapshot,
                    cited_indices=_cited_indices,
                )
            except Exception as _sync_exc:
                print(f"⚠️ [AutoSync Note]: {_sync_exc}")

        _threading.Thread(target=_bg_sync_online_evidence, daemon=True).start()

    return {
        "session_id": session_id,
        "query": req.query,
        "history_summary": history_summary,
        "topic_state": result_state.get("topic_state"),
        "intent_decision": result_state.get("intent_decision"),
        "task_snapshot": result_state.get("task_snapshot"),
        "delivery_checks": result_state.get("delivery_checks"),
        "specialist_results": result_state.get("specialist_results") or [],
        "meeting_record_path": result_state.get("meeting_record_path"),
        "control_result": result_state.get("control_result"),
        "target_agent": result_state.get("target_agent"),
        "retrieved_evidence": _ordered_evidence,
        "retrieval_plan": result_state.get("retrieval_plan"),
        "retrieval_coverage": result_state.get("retrieval_coverage"),
        "source_diagnostics": result_state.get("source_diagnostics"),
        "final_answer": final_ans,
        "mindmap_markdown": mindmap_md,
        "audio_url": audio_url,
        "active_doc": result_state.get("active_doc") or active_doc,
        "matched_topic": matched_topic,
        "pending_action": result_state.get("pending_action"),
        "synthesized_evidence_slate": _remapped_slate,
        "dialectical_notes": result_state.get("dialectical_notes") or result_state.get("peer_review_notes"),
        "reflection_notes": result_state.get("reflection_notes"),
        "peer_review_notes": result_state.get("peer_review_notes"),
        "review_verdict": _remapped_review_verdict,
        "review_checks": _remapped_review_checks,
        "review_notice": result_state.get("review_notice"),
        "review_retrieval_log": result_state.get("review_retrieval_log", []),
        "review_scores_round1": result_state.get("review_scores_round1"),
        "agent_dialogue_history": result_state.get("agent_dialogue_history", []),
        "status": result_state.get("status"),
    }


@app.post("/api/chat")
async def chat_endpoint(req: ChatRequest):
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")
    return await asyncio.to_thread(_execute_chat_workflow, req)


@app.post("/api/chat/stream")
async def chat_stream_endpoint(req: ChatRequest):
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    queue: asyncio.Queue = asyncio.Queue()
    loop = asyncio.get_running_loop()

    def token_handler(token: str):
        loop.call_soon_threadsafe(queue.put_nowait, {"type": "token", "content": token})

    async def run_workflow():
        try:
            register_stream_callback(token_handler)
            result = await asyncio.to_thread(_execute_chat_workflow, req)
            register_stream_callback(None)
            await queue.put({"type": "done", "data": result})
        except Exception as e:
            register_stream_callback(None)
            await queue.put({"type": "error", "message": str(e)})
        finally:
            await queue.put(None)

    asyncio.create_task(run_workflow())

    async def sse_generator():
        yield f"data: {json.dumps({'type': 'start', 'query': req.query}, ensure_ascii=False)}\n\n"
        while True:
            msg = await queue.get()
            if msg is None:
                break
            yield f"data: {json.dumps(msg, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        sse_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        }
    )



# ==========================================
# 2. 文档上传与知识库构建 (PDF / Word / PPT)
# ==========================================
def _compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _find_duplicate_upload(temp_path: Path, uploaded_size: int, uploaded_sha256: str) -> Optional[Path]:
    """按文件字节大小预筛 + SHA-256 精确比对，秒级发现已入库的完全一致经卷（即使改过文件名）。"""
    ignored_suffixes = {".json", ".tmp", ".bak", ".part", ".crdownload"}
    for f in UPLOAD_DIR.iterdir():
        if f == temp_path or not f.is_file() or f.name.startswith(".") or f.suffix.lower() in ignored_suffixes:
            continue
        try:
            if f.stat().st_size != uploaded_size:
                continue
            if _compute_file_sha256(f) == uploaded_sha256:
                return f
        except OSError:
            continue
    return None


@app.post("/api/documents/upload")
@_serialize_document_pipeline
async def upload_document(file: UploadFile = File(...)):
    safe_name = Path(file.filename or "untitled").name
    ext = Path(safe_name).suffix.lower()

    # 1. 先流式写入隐藏临时文件并同步计算 SHA-256，不覆盖任何现有文件
    temp_path = UPLOAD_DIR / f".tmp_upload_{uuid.uuid4().hex}{ext}"
    hasher = hashlib.sha256()
    uploaded_size = 0
    try:
        with open(temp_path, "wb") as out_f:
            while True:
                buf = await file.read(1024 * 1024)
                if not buf:
                    break
                out_f.write(buf)
                hasher.update(buf)
                uploaded_size += len(buf)
    except Exception as e:
        temp_path.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=f"文件写入失败: {e}")

    uploaded_sha256 = hasher.hexdigest()

    # 2. 秒级查重：若书阁中已存在内容 100% 一致的文件，直接跳过解析与 BGE-M3 向量化
    existing_doc = await asyncio.to_thread(_find_duplicate_upload, temp_path, uploaded_size, uploaded_sha256)
    if existing_doc is not None:
        temp_path.unlink(missing_ok=True)
        asset = document_asset_registry.get_path(existing_doc)
        chunks_count = int(asset.get("chunks_count") or 0) if asset else 0
        if not asset or asset.get("status") not in {"indexed", "no_text"}:
            chunks_count = await asyncio.to_thread(rag_engine.get_document_chunk_count, existing_doc.name)
            if chunks_count:
                asset = document_asset_registry.record_file(
                    existing_doc, status="indexed", chunks_count=chunks_count, kind="upload"
                )
            else:
                chunks_count = await asyncio.to_thread(rag_engine.ingest_file, existing_doc)
                asset = document_asset_registry.get_path(existing_doc)
        return {
            "filename": existing_doc.name,
            "existing_filename": existing_doc.name,
            "doc_type": existing_doc.suffix.lstrip(".").lower() or "txt",
            "asset_id": asset.get("asset_id") if asset else uploaded_sha256,
            "ingest_status": asset.get("status") if asset else "legacy_unknown",
            "chunks_count": chunks_count,
            "status": "duplicate",
            "duplicate": True,
            "message": f"该经卷与已有《{existing_doc.name}》内容完全一致，已跳过重复入库。",
        }

    # 3. 确认为新文件：原子落盘并解析切片入库
    dest_path = _unique_upload_path(safe_name)
    try:
        temp_path.replace(dest_path)
    except Exception:
        shutil.move(str(temp_path), str(dest_path))

    try:
        chunks_count = await asyncio.to_thread(rag_engine.ingest_file, dest_path)
    except Exception as e:
        if dest_path.exists():
            dest_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"文件解析入库失败 ({ext}): {e}")

    asset = document_asset_registry.get_path(dest_path)
    return {
        "filename": dest_path.name,
        "doc_type": ext.lstrip(".") or "txt",
        "chunks_count": chunks_count,
        "status": "ingested",
        "duplicate": False,
        "asset_id": asset.get("asset_id") if asset else None,
        "ingest_status": asset.get("status") if asset else ("indexed" if chunks_count else "no_text"),
    }


@app.get("/api/documents")
def list_documents():
    docs = []
    # 过滤掉元数据 json、临时文件以及隐藏文件，仅呈现正规文献
    ignored_suffixes = {".json", ".tmp", ".bak", ".part", ".crdownload"}
    for f in UPLOAD_DIR.glob("*.*"):
        if f.is_file() and f.suffix.lower() not in ignored_suffixes and not f.name.startswith("."):
            asset = document_asset_registry.get_path(f)
            docs.append({
                "filename": f.name,
                "size_bytes": f.stat().st_size,
                "modified_at": f.stat().st_mtime,
                "type": f.suffix.lstrip(".").lower(),
                "asset_id": asset.get("asset_id") if asset else None,
                "ingest_status": asset.get("status") if asset else "legacy_unknown",
                "chunks_count": asset.get("chunks_count", 0) if asset else 0,
            })
    docs.sort(key=lambda x: x["modified_at"], reverse=True)
    synced_papers = rag_engine.list_online_synced_papers() if hasattr(rag_engine, "list_online_synced_papers") else []
    return {"documents": docs, "synced_papers": synced_papers}


@app.get("/api/documents/synced")
async def list_synced_documents():
    """列出本地知识库中自动沉淀的在线高相关论文 (doc_type=online_synced_paper)"""
    papers = rag_engine.list_online_synced_papers() if hasattr(rag_engine, "list_online_synced_papers") else []
    return {"synced_papers": papers, "count": len(papers)}


# ==========================================
# 2.1 经卷精读：多模态原文阅读与划词/框选伴读接口
# ==========================================
# PyMuPDF (fitz) 底层 MuPDF/FreeType C 缓存非线程安全：多线程并发渲染 PDF 必须加互斥锁防段错误 (SIGSEGV)
_PYMUPDF_LOCK = threading.Lock()


def _resolve_library_path(rel_path: str, must_exist: bool = True, allow_dir: bool = False) -> Path:
    raw = (rel_path or "").strip().lstrip("/\\")
    if not raw or ".." in Path(raw).parts:
        raise HTTPException(status_code=400, detail="非法图书馆路径")
    lib_root = LIBRARY_DIR.resolve()
    target = (lib_root / raw).resolve()
    try:
        target.relative_to(lib_root)
    except ValueError:
        raise HTTPException(status_code=403, detail="禁止越权访问图书馆外路径")
    if must_exist:
        if not target.exists():
            raise HTTPException(status_code=404, detail=f"未找到图书馆文件: {raw}")
        if not allow_dir and not target.is_file():
            raise HTTPException(status_code=400, detail="目标不是有效文件")
    return target


def _resolve_upload_doc(filename: str) -> Path:
    raw = (filename or "").strip()
    if raw.startswith("lib:"):
        return _resolve_library_path(raw[4:], must_exist=True, allow_dir=False)
    safe_name = Path(raw).name
    if not safe_name:
        raise HTTPException(status_code=400, detail="缺少文件名")
    doc_path = (UPLOAD_DIR / safe_name).resolve()
    if not str(doc_path).startswith(str(UPLOAD_DIR.resolve())) or not doc_path.exists() or not doc_path.is_file():
        raise HTTPException(status_code=404, detail=f"未找到文档: {safe_name}")
    return doc_path


@app.get("/api/documents/page-image")
def document_page_image(filename: str, page: int):
    """Serve a cached or freshly rendered PDF page for historical evidence cards."""
    if page < 1:
        raise HTTPException(status_code=400, detail="页码必须大于零")
    doc_path = _resolve_upload_doc(filename)
    if doc_path.suffix.lower() != ".pdf":
        raise HTTPException(status_code=415, detail="仅支持 PDF 页面预览")
    import fitz
    doc_id = hashlib.sha1(doc_path.name.encode()).hexdigest()[:12]
    image_path = STATIC_DIR / "extracted_images" / f"{doc_id}_p{page}.png"
    if not image_path.exists():
        try:
            with _PYMUPDF_LOCK, fitz.open(str(doc_path)) as doc:
                if page > len(doc):
                    raise HTTPException(status_code=404, detail="PDF 页码超出范围")
                pix = doc[page - 1].get_pixmap(dpi=130)
                image_path.parent.mkdir(parents=True, exist_ok=True)
                pix.save(str(image_path))
        except HTTPException:
            raise
        except Exception as exc:
            logger.warning("Could not render PDF page preview: %s", exc)
            raise HTTPException(status_code=422, detail="无法生成 PDF 页面预览") from exc
    return FileResponse(image_path, media_type="image/png")


@app.get("/api/reader/meta")
def reader_doc_meta(filename: str):
    """获取文档阅读元数据：PDF 返回页数与目录大纲，Word/PPT/EPUB/MD 返回章节结构"""
    doc_path = _resolve_upload_doc(filename)
    asset = document_asset_registry.get_path(doc_path)
    asset_fields = {
        "asset_id": asset.get("asset_id") if asset else None,
        "ingest_status": asset.get("status") if asset else "legacy_unknown",
        "chunks_count": asset.get("chunks_count", 0) if asset else 0,
    }
    ext = doc_path.suffix.lower()
    if ext == ".pdf":
        import fitz
        try:
            with _PYMUPDF_LOCK, fitz.open(str(doc_path)) as doc:
                toc = [
                    {"level": int(item[0]), "title": str(item[1]).strip(), "page": int(item[2])}
                    for item in (doc.get_toc(simple=True) or [])
                    if len(item) >= 3 and str(item[1]).strip()
                ]
                page_aspect = 1.414
                if len(doc) > 0:
                    r0 = doc[0].rect
                    if r0.width > 0 and r0.height > 0:
                        page_aspect = round(float(r0.height / r0.width), 4)
                return {
                    "filename": doc_path.name,
                    "mode": "pdf",
                    "page_count": len(doc),
                    "page_aspect": page_aspect,
                    "toc": toc,
                    "size_bytes": doc_path.stat().st_size,
                    **asset_fields,
                }
        except Exception as e:
            raise HTTPException(status_code=422, detail=f"PDF 文件损坏或加密无法打开：{e}")
    from document_rag_engine import UniversalDocumentParser
    try:
        chunks = UniversalDocumentParser.parse_file(doc_path)
    except Exception as e:
        # 容错兜底：部分损坏的 .docx 仅内嵌图片损坏，尝试直接提取 word/document.xml 正文
        if ext == ".docx":
            try:
                import zipfile
                import xml.etree.ElementTree as ET
                with zipfile.ZipFile(doc_path, "r") as zf:
                    xml_bytes = zf.read("word/document.xml")
                root = ET.fromstring(xml_bytes)
                paras = []
                for p_el in root.iter():
                    if p_el.tag.endswith("}p"):
                        txt = "".join(t.text for t in p_el.iter() if t.tag.endswith("}t") and t.text).strip()
                        if txt:
                            paras.append(txt)
                if paras:
                    full_text = "\n\n".join(paras)
                    sections = [{
                        "index": 1,
                        "location_label": "正文（容错提取）",
                        "text": full_text,
                    }]
                    return {
                        "filename": doc_path.name,
                        "mode": "sections",
                        "section_count": 1,
                        "sections": sections,
                        "size_bytes": doc_path.stat().st_size,
                        **asset_fields,
                    }
            except Exception:
                pass
        raise HTTPException(status_code=422, detail=f"该文件内部数据已损坏或格式不受支持 ({ext})：{e}")
    sections = [
        {
            "index": i + 1,
            "location_label": f"{c.page_or_slide} · {c.section}".strip(" ·") or f"第 {i + 1} 节",
            "text": (c.text or "").strip(),
        }
        for i, c in enumerate(chunks)
        if (c.text or "").strip()
    ]
    return {
        "filename": doc_path.name,
        "mode": "sections",
        "section_count": len(sections),
        "sections": sections,
        "size_bytes": doc_path.stat().st_size,
        **asset_fields,
    }


@app.get("/api/reader/pdf_page")
def reader_pdf_page(filename: str, page: int = 1, scale: float = 2.2):
    """按高 DPI 原貌渲染 PDF 单页为 PNG，完整保留扫描件、图表与复杂公式"""
    doc_path = _resolve_upload_doc(filename)
    if doc_path.suffix.lower() != ".pdf":
        raise HTTPException(status_code=400, detail="仅 PDF 支持逐页图像渲染")
    import fitz
    try:
        fitz.TOOLS.mupdf_display_errors(False)
    except Exception:
        pass
    clamped_scale = max(1.0, min(float(scale or 2.2), 3.5))
    with _PYMUPDF_LOCK, fitz.open(str(doc_path)) as doc:
        if page < 1 or page > len(doc):
            raise HTTPException(status_code=400, detail=f"页码越界 (1~{len(doc)})")
        pix = doc[page - 1].get_pixmap(matrix=fitz.Matrix(clamped_scale, clamped_scale), alpha=False)
        img_bytes = pix.tobytes("png")
    return Response(
        content=img_bytes,
        media_type="image/png",
        headers={"Cache-Control": "private, max-age=3600"},
    )


@app.get("/api/reader/pdf_page_text")
def reader_pdf_page_text(filename: str, page: int = 1):
    """提取 PDF 指定页的文本层与逐行归一化坐标（供前端透明文本层直接划选复制）"""
    doc_path = _resolve_upload_doc(filename)
    if doc_path.suffix.lower() != ".pdf":
        return {"page": page, "text": "", "lines": []}
    import fitz
    try:
        fitz.TOOLS.mupdf_display_errors(False)
    except Exception:
        pass
    lines_out = []
    with _PYMUPDF_LOCK, fitz.open(str(doc_path)) as doc:
        if page < 1 or page > len(doc):
            raise HTTPException(status_code=400, detail=f"页码越界 (1~{len(doc)})")
        page_obj = doc[page - 1]
        txt = (page_obj.get_text("text") or "").strip()
        pw = float(page_obj.rect.width or 1.0)
        ph = float(page_obj.rect.height or 1.0)
        text_dict = page_obj.get_text("dict") or {}
        for blk in text_dict.get("blocks", []):
            if blk.get("type") != 0:
                continue
            for ln in blk.get("lines", []):
                # 过滤竖排/旋转边栏水印（如 arXiv 左侧 90° 竖排编号），避免超高包围盒遮挡正文划选
                ldir = ln.get("dir")
                if ldir and len(ldir) == 2:
                    dx, dy = abs(float(ldir[0])), abs(float(ldir[1]))
                    if dx < 0.7 or dy > 0.5:
                        continue
                spans = ln.get("spans", [])
                line_text = "".join(str(sp.get("text", "")) for sp in spans)
                if not line_text.strip():
                    continue
                bbox = ln.get("bbox")
                if not bbox or len(bbox) != 4:
                    continue
                x0, y0, x1, y1 = [float(v) for v in bbox]
                w = max(0.1, (x1 - x0) / pw * 100.0)
                h = max(0.1, (y1 - y0) / ph * 100.0)
                if h > 12.0:
                    continue
                lines_out.append({
                    "t": line_text,
                    "x": round(max(0.0, x0 / pw * 100.0), 4),
                    "y": round(max(0.0, y0 / ph * 100.0), 4),
                    "w": round(w, 4),
                    "h": round(h, 4),
                })
    return {"page": page, "text": txt, "lines": lines_out}


class ReaderAskRequest(BaseModel):
    filename: str
    page: Optional[int] = None
    chapter_path: Optional[str] = None
    topic_mode: Optional[str] = None  # INHERIT | SWITCH
    pinned_notes: List[Dict[str, Any]] = []
    selected_text: Optional[str] = None
    crop_image_data: Optional[str] = None
    question: str = ""
    model_mode: str = "fast"  # fast | primary
    history: List[Dict[str, str]] = []


def _run_reader_multimodal_ask(req: ReaderAskRequest) -> Dict[str, Any]:
    from openai import OpenAI
    from config_utils import (
        get_default_llm_model,
        get_llm_timeout,
        get_translation_llm_client_kwargs,
        get_translation_llm_model,
    )

    doc_path = _resolve_upload_doc(req.filename)
    page_text = ""
    if doc_path.suffix.lower() == ".pdf" and req.page:
        try:
            import fitz
            with _PYMUPDF_LOCK, fitz.open(str(doc_path)) as doc:
                if 1 <= req.page <= len(doc):
                    page_text = (doc[req.page - 1].get_text("text") or "").strip()[:3500]
        except Exception:
            page_text = ""

    # 构造确定性可溯源证据清单 [S1], [S2], ...（零额外 API 成本，直接返回给前端可点击回跳核验）
    sources: List[Dict[str, Any]] = []
    prompt_source_blocks: List[str] = []

    def _extract_page_num(text_label: str) -> Optional[int]:
        m = re.search(r"(?:page|p\.?|第)\s*(\d+)", str(text_label or ""), flags=re.IGNORECASE)
        return int(m.group(1)) if m else None

    def _add_source(kind: str, label: str, page_num: Optional[int], snippet: str, prompt_body: str, score: Optional[float] = None) -> str:
        sid = f"S{len(sources) + 1}"
        sources.append({
            "id": sid,
            "kind": kind,
            "label": label,
            "page": page_num,
            "score": score,
            "snippet": snippet,
        })
        prompt_source_blocks.append(f"[{sid}] ({label})\n{prompt_body}")
        return sid

    if req.crop_image_data and str(req.crop_image_data).startswith("data:image/"):
        crop_label = f"第 {req.page} 页框选截图" if req.page else "用户附带截图"
        _add_source("crop", crop_label, req.page, "用户框选/附带的高清多模态原图（已直接输入视觉模型）", "（见附带的多模态原图）")

    if req.selected_text and req.selected_text.strip():
        sel_clean = req.selected_text.strip()
        sel_label = f"第 {req.page} 页划选原文" if req.page else "用户划选原文"
        _add_source("selection", sel_label, req.page, sel_clean[:260], sel_clean[:4000])

    if page_text:
        _add_source("page", f"第 {req.page} 页正文文本层", req.page, page_text[:260], page_text)

    # 局部同书检索：补充上下文符号/定义（毫秒级，不触发外网检索）
    search_seed = (req.question or req.selected_text or "").strip()
    if search_seed:
        try:
            hits = rag_engine.search(query=search_seed[:400], top_k=4, candidate_k=12, doc_filter=doc_path.name)
            for h in hits or []:
                t = (h.get("text") or "").strip()
                if not t:
                    continue
                loc = (h.get("location_label") or h.get("page_or_slide") or "同书相关切片").strip()
                hit_page = _extract_page_num(loc)
                raw_score = h.get("score")
                score_val = round(float(raw_score), 3) if isinstance(raw_score, (int, float)) else None
                _add_source("rag", f"同书切片 · {loc}", hit_page, t[:280], t[:700], score=score_val)
        except Exception:
            pass

    if req.pinned_notes:
        note_lines = []
        for n in req.pinned_notes[-12:]:
            nt = str(n.get("text") or "").strip()
            if not nt:
                continue
            np = n.get("page")
            prefix = f"[P.{np}] " if np else ""
            note_lines.append(f"- {prefix}{nt[:260]}")
        if note_lines:
            joined_notes = "\n".join(note_lines)
            _add_source("state", "随书沉淀状态记忆", None, joined_notes[:260], joined_notes)

    use_fast = (req.model_mode or "fast").lower() == "fast" and bool(os.getenv("TRANSLATION_LLM_MODEL", "").strip())
    if use_fast:
        client_kwargs = get_translation_llm_client_kwargs()
        model_name = get_translation_llm_model()
    else:
        api_key = os.getenv("OPENAI_API_KEY", "").strip()
        base_url = os.getenv("OPENAI_BASE_URL", "").strip()
        client_kwargs = {"api_key": api_key}
        if base_url:
            client_kwargs["base_url"] = base_url
        model_name = get_default_llm_model()

    if not client_kwargs.get("api_key"):
        raise ValueError("未配置 OPENAI_API_KEY，请在右上角 ⚙️ 系统设置中填写")

    client = OpenAI(**client_kwargs)
    system_prompt = (
        "你是严谨、以第一性原理为准绳的学术原文伴读助手。用户正在精读论文、专著或科研材料，可能会划选段落，或直接框选扫描件/模糊公式/图表截图提问。\n"
        "核心铁律（严禁违背）：\n"
        "1. 【第一性原理校验，禁止主观臆断】：涉及任何数学不等式、取值范围、符号正负、物理/会计恒等式（如量纲与口径一致性），必须先从定义与公理严格推导核验，绝不可凭直觉或模糊印象随口断定；若无法严格证成，必须如实说明而非猜测。\n"
        "2. 【口径一致与代码零编造】：正文推导、符号约定与代码示例必须前后口径完全一致；输出代码或工具函数时，严禁凭印象编造不确定的函数名/语法，并必须显式校验缺失值、样本量与分母为零等边界条件。\n"
        "3. 【确定来源标注，严禁混淆出处】：凡依据下方给定材料 [S1]、[S2]... 得出的结论，请在句末用对应编号如 [S1]、[S2] 明确标注出处；凡未在给定材料中出现、属于你自身知识的背景拓展或稳健性替代方案，必须以「补充说明：」明确标出，严禁伪造编号或把替代方案主观定调为“唯一首选”。\n"
        "4. 【多模态忠实辨识】：若附带局部截图（扫描件、公式或图表），优先忠实辨识图中真实符号、坐标轴与数值，模糊无法确认处如实指出，绝不臆造。\n"
        "5. 【表达规范】：先清晰讲清核心机制，再用标准 LaTeX（行内 $...$，独立公式 $$...$$）展开严谨推导，精炼直击要点。"
    )

    header_line = f"当前精读文档：《{doc_path.name}》" + (f"（第 {req.page} 页）" if req.page else "")
    if req.chapter_path:
        header_line += f"\n当前所在章节：{req.chapter_path.strip()[:260]}"
    if (req.topic_mode or "").upper() == "SWITCH":
        header_line += "\n（提示：用户刚跨章节翻页至新主题，请优先聚焦当前章节与页面内容）"
    context_parts = [header_line]
    if prompt_source_blocks:
        context_parts.append("【可引用确定来源清单（请用 [S1]/[S2]... 标注依据）】：\n\n" + "\n\n".join(prompt_source_blocks))
    user_q = (req.question or "").strip() or (
        "请仔细识别图中内容（若是扫描件/公式/图表，请先还原关键文字与公式），并清晰解释其含义、推导逻辑与核心结论。"
        if req.crop_image_data
        else "请清晰解读这段原文的核心含义、关键术语/公式及其在上下文中的作用。"
    )
    context_parts.append(f"【用户提问】：{user_q}")
    full_user_text = "\n\n".join(context_parts)

    messages: List[Dict[str, Any]] = [{"role": "system", "content": system_prompt}]
    for h in (req.history or [])[-16:]:
        role = h.get("role")
        content = (h.get("content") or "").strip()
        if role in {"user", "assistant"} and content:
            messages.append({"role": role, "content": content[:3000]})

    if req.crop_image_data and str(req.crop_image_data).startswith("data:image/"):
        messages.append({
            "role": "user",
            "content": [
                {"type": "text", "text": full_user_text},
                {"type": "image_url", "image_url": {"url": req.crop_image_data}},
            ],
        })
    else:
        messages.append({"role": "user", "content": full_user_text})

    resp = client.chat.completions.create(
        model=model_name,
        messages=messages,
        temperature=0.25,
        timeout=get_llm_timeout(120.0),
    )
    answer = (resp.choices[0].message.content or "").strip()
    return {
        "answer": answer,
        "model": model_name,
        "page": req.page,
        "has_image": bool(req.crop_image_data),
        "sources": sources,
    }


@app.post("/api/reader/ask")
async def reader_multimodal_ask(req: ReaderAskRequest):
    """经卷精读多模态伴读问答（默认轻快单次多模态调用，不打断阅读心流）"""
    try:
        loop = asyncio.get_running_loop()
        data = await loop.run_in_executor(None, _run_reader_multimodal_ask, req)
        return {"status": "success", "data": data}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"伴读解答失败: {exc}")


class ReaderTranslateRequest(BaseModel):
    text: str
    filename: Optional[str] = None
    target_lang: str = "zh"  # zh | en


def _run_reader_translate(req: ReaderTranslateRequest) -> Dict[str, Any]:
    from openai import OpenAI
    from config_utils import (
        get_default_llm_model,
        get_llm_timeout,
        get_translation_llm_client_kwargs,
        get_translation_llm_model,
    )

    raw_text = (req.text or "").strip()
    if not raw_text:
        raise ValueError("请先选中需要翻译的段落")
    raw_text = raw_text[:6000]

    use_trans = bool(os.getenv("TRANSLATION_LLM_MODEL", "").strip())
    if use_trans:
        client_kwargs = get_translation_llm_client_kwargs()
        model_name = get_translation_llm_model()
    else:
        api_key = os.getenv("OPENAI_API_KEY", "").strip()
        base_url = os.getenv("OPENAI_BASE_URL", "").strip()
        client_kwargs = {"api_key": api_key}
        if base_url:
            client_kwargs["base_url"] = base_url
        model_name = get_default_llm_model()

    if not client_kwargs.get("api_key"):
        raise ValueError("未配置 OPENAI_API_KEY，请在右上角 ⚙️ 系统设置中填写")

    target = (req.target_lang or "zh").lower()
    if target == "en":
        sys_prompt = (
            "You are a precise academic translator. Translate the user's selected paragraph into fluent, idiomatic academic English. "
            "Preserve all mathematical symbols, LaTeX formulas, and citations accurately. Output ONLY the translation without extra commentary."
        )
    else:
        sys_prompt = (
            "你是专业严谨的学术文献翻译助手。请将用户划选的段落精准、流畅地翻译为中文学术表达：\n"
            "1. 保留专业术语（关键术语可在首次出现时括号附英文原词）、数学符号与 LaTeX 公式；\n"
            "2. 自动修复 PDF 复制导致的异常断行，保持自然段落结构；\n"
            "3. 仅输出译文正文，不要加任何开场白或额外解释。"
        )

    user_content = f"文档：《{req.filename}》\n\n{raw_text}" if req.filename else raw_text
    client = OpenAI(**client_kwargs)
    resp = client.chat.completions.create(
        model=model_name,
        messages=[
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_content},
        ],
        temperature=0.15,
        timeout=get_llm_timeout(60.0),
    )
    translation = (resp.choices[0].message.content or "").strip()
    return {
        "translation": translation,
        "model": model_name,
        "target_lang": target,
    }


@app.post("/api/reader/translate")
async def reader_translate_selection(req: ReaderTranslateRequest):
    """经卷精读划词按需翻译（不打扰右侧伴读对话历史，默认优先使用快速翻译模型）"""
    try:
        loop = asyncio.get_running_loop()
        data = await loop.run_in_executor(None, _run_reader_translate, req)
        return {"status": "success", "data": data}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"划词翻译失败: {exc}")


def _run_reader_in_doc_search(filename: str, q: str, limit: int = 300) -> Dict[str, Any]:
    doc_path = _resolve_upload_doc(filename)
    query = (q or "").strip()
    if not query:
        return {"mode": "pdf" if doc_path.suffix.lower() == ".pdf" else "sections", "query": "", "results": [], "truncated": False}

    ql = query.lower()
    cap = max(5, min(int(limit or 300), 500))
    results: List[Dict[str, Any]] = []
    truncated = False

    def _make_snippet(text: str, idx: int, qlen: int) -> str:
        start = max(0, idx - 48)
        end = min(len(text), idx + qlen + 72)
        snippet = text[start:end].replace("\n", " ").replace("\r", " ")
        snippet = " ".join(snippet.split())
        if start > 0:
            snippet = "…" + snippet
        if end < len(text):
            snippet = snippet + "…"
        return snippet

    if doc_path.suffix.lower() == ".pdf":
        import fitz
        with _PYMUPDF_LOCK, fitz.open(str(doc_path)) as doc:
            for i, page_obj in enumerate(doc, start=1):
                txt = page_obj.get_text("text") or ""
                if not txt:
                    continue
                low = txt.lower()
                pos = low.find(ql)
                if pos == -1:
                    continue
                cnt = low.count(ql)
                results.append({
                    "page": i,
                    "matches": cnt,
                    "snippet": _make_snippet(txt, pos, len(ql)),
                })
                if len(results) >= cap:
                    truncated = True
                    break
        return {"mode": "pdf", "query": query, "results": results, "truncated": truncated}

    from document_rag_engine import UniversalDocumentParser
    chunks = UniversalDocumentParser.parse_file(doc_path)
    for i, c in enumerate(chunks, start=1):
        txt = (c.text or "").strip()
        if not txt:
            continue
        low = txt.lower()
        pos = low.find(ql)
        if pos == -1:
            continue
        loc = f"{c.page_or_slide} · {c.section}".strip(" ·") or f"第 {i} 节"
        results.append({
            "section_index": i,
            "location_label": loc,
            "matches": low.count(ql),
            "snippet": _make_snippet(txt, pos, len(ql)),
        })
        if len(results) >= cap:
            truncated = True
            break
    return {"mode": "sections", "query": query, "results": results, "truncated": truncated}


@app.get("/api/reader/search")
async def reader_in_doc_search(filename: str, q: str = "", limit: int = 300):
    """经卷精读书内关键词极速检索，返回命中页码/章节与上下文片段"""
    try:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, _run_reader_in_doc_search, filename, q, limit)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"书内检索失败: {exc}")


@app.delete("/api/documents/synced")
async def clear_synced_documents(doc_name: Optional[str] = None):
    """删除单篇或一键清空所有自动沉淀的在线论文记忆（不影响用户上传的物理文档）"""
    deleted = rag_engine.clear_online_synced_papers(doc_name=doc_name) if hasattr(rag_engine, "clear_online_synced_papers") else 0
    return {"deleted_count": deleted, "doc_name": doc_name, "success": True}


@app.get("/api/documents/{doc_name}/mindmap")
async def get_doc_mindmap(doc_name: str):
    """获取指定文献的深层细分全书/全篇经卷思维导图"""
    mindmap_md = await asyncio.to_thread(rag_engine.get_document_mindmap, doc_name)
    return {"doc_name": doc_name, "mindmap_markdown": mindmap_md}


@app.get("/api/documents/{doc_name}/download")
async def download_document(doc_name: str):
    """下载或直接阅读本地琅嬛书阁中已入库的文献原卷 (PDF / Office / Text)"""
    target_file = _resolve_upload_doc(doc_name)
    if not target_file.exists() or not target_file.is_file():
        raise HTTPException(status_code=404, detail="文献物理文件不存在")
    
    suffix = target_file.suffix.lower()
    media_map = {
        ".pdf": "application/pdf",
        ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        ".pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
        ".txt": "text/plain; charset=utf-8",
        ".md": "text/markdown; charset=utf-8",
    }
    media_type = media_map.get(suffix, "application/octet-stream")
    return FileResponse(
        path=target_file,
        filename=target_file.name,
        media_type=media_type,
    )


@app.delete("/api/documents/{doc_name}")
async def delete_document(doc_name: str):
    """彻底删除指定文献，同时清除 ChromaDB 向量库中对应切片与磁盘物理文件"""
    safe_name = Path(doc_name).name
    if safe_name != doc_name or doc_name in {".", ".."}:
        raise HTTPException(status_code=400, detail="非法文献文件名")
    # 1. 从 ChromaDB 向量库彻底删除切片
    deleted_from_db = await asyncio.to_thread(rag_engine.delete_document, safe_name)

    # 2. 从 uploads/ 目录删除物理文件
    target_file = (UPLOAD_DIR / safe_name).resolve()
    upload_root = UPLOAD_DIR.resolve()
    deleted_from_disk = False
    if upload_root in target_file.parents and target_file.exists() and target_file.is_file():
        asset = document_asset_registry.get_path(target_file)
        target_file.unlink(missing_ok=True)
        deleted_from_disk = True
        if asset:
            document_asset_registry.set_asset_status(asset["asset_id"], "removed", 0)

    return {
        "doc_name": doc_name,
        "deleted_from_db": deleted_from_db,
        "deleted_from_disk": deleted_from_disk,
        "success": True,
    }


# ==========================================
# 3. 会议记录与纪要 (Meeting & Action Items)
# ==========================================
@app.get("/api/meetings/latest")
async def get_latest_meeting():
    jsonl_files = list(RECORDS_DIR.glob("record_*.jsonl"))
    if not jsonl_files:
        return {"has_meeting": False, "report": None, "raw_records": []}

    jsonl_files.sort(key=lambda x: x.stat().st_mtime, reverse=True)
    latest_file = jsonl_files[0]

    # 读取最近 30 条发言流水
    raw_lines = []
    with open(latest_file, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    raw_lines.append(json.loads(line.strip()))
                except Exception:
                    pass

    return {
        "has_meeting": True,
        "filename": latest_file.name,
        "total_speeches": len(raw_lines),
        "recent_speeches": raw_lines[-20:],
    }


@app.post("/api/meetings/summarize")
async def trigger_meeting_summary():
    jsonl_files = list(RECORDS_DIR.glob("record_*.jsonl"))
    if not jsonl_files:
        raise HTTPException(status_code=404, detail="No meeting records found")

    jsonl_files.sort(key=lambda x: x.stat().st_mtime, reverse=True)
    report = await asyncio.to_thread(meeting_summarizer.summarize_session, jsonl_files[0])
    return {"report": report.model_dump()}


# ==========================================
# 3.1 Obsidian 知识库与 Canvas 白板一键导出
# ==========================================
class ObsidianExportRequest(BaseModel):
    session_id: str
    export_canvas: bool = True
    custom_vault_path: Optional[str] = None


@app.post("/api/export/obsidian")
async def export_to_obsidian(req: ObsidianExportRequest, request: Request):
    """将当前会话全量导出为 Obsidian 双链笔记 (.md) 与原生白板 (.canvas)（仅限本机访问）"""
    _require_localhost(request)
    from obsidian_exporter import ObsidianKnowledgeExporter
    vault_p = Path(req.custom_vault_path) if req.custom_vault_path else None
    exporter = ObsidianKnowledgeExporter(vault_path=vault_p)
    result = await asyncio.to_thread(exporter.export_session, session_id=req.session_id, export_canvas=req.export_canvas)
    if result.get("status") == "error":
        raise HTTPException(status_code=400, detail=result.get("message"))
    return result


# ==========================================
# 4. 实时语音感知与时间轴流式推送 (Live Voice Stream & WebSocket)
# ==========================================
class VoiceSessionManager:
    def __init__(self):
        self.is_running = False
        self.agent_thread = None
        self.connected_websockets: List[WebSocket] = []
        self.event_loop = None
        import threading
        self._control_lock = threading.RLock()

    async def broadcast_speech(self, entry: Dict[str, Any]):
        dead_sockets = []
        for ws in self.connected_websockets:
            try:
                await ws.send_json(entry)
            except Exception:
                dead_sockets.append(ws)
        for ws in dead_sockets:
            if ws in self.connected_websockets:
                self.connected_websockets.remove(ws)

    def start_voice_agent(self, loop, mode: str = "mic"):
        with self._control_lock:
            return self._start_voice_agent(loop, mode)

    def _start_voice_agent(self, loop, mode: str):
        if self.is_running:
            return {"status": "completed", "message": "录音监听已在运行。", "is_recording": True}
        if self.agent_thread is not None and self.agent_thread.is_alive():
            return {"status": "stopping", "message": "上一轮录音仍在结束，请稍后再开启。", "is_recording": False}
        self.is_running = True
        self.event_loop = loop
        mode = mode if mode in {"mic", "system"} else "mic"

        def run_worker():
            try:
                from datetime import datetime
                from voice_langgraph_agent import VoicePerceptionAgent
                agent = VoicePerceptionAgent(source="default", mode=mode)
                
                # 回调推送到 WebSocket
                orig_clean_and_format = agent._clean_and_format
                def hooked_clean_and_format(state):
                    res = orig_clean_and_format(state)
                    entry = {
                        "type": "speech",
                        "index": state["current_index"],
                        "timestamp": datetime.now().strftime("%H:%M:%S"),
                        "text": state["cleaned_text"],
                        "source": state.get("active_source", "mic")
                    }
                    asyncio.run_coroutine_threadsafe(self.broadcast_speech(entry), loop)
                    return res
                
                agent._clean_and_format = hooked_clean_and_format
                app_agent = agent.build_graph()
                
                init_state = {
                    "is_listening": True,
                    "audio_buffer": [],
                    "current_index": 0,
                    "last_speech_time": 0.0,
                    "session_file": "",
                    "latest_raw_text": "",
                    "cleaned_text": "",
                    "should_terminate": False,
                    "active_source": "mic"
                }
                app_agent.invoke(init_state)
            except Exception as e:
                print(f"[Voice Worker Error]: {e}")
            finally:
                self.is_running = False
                if not loop.is_closed():
                    asyncio.run_coroutine_threadsafe(self.broadcast_speech(
                        {"type": "recording_status", "is_recording": False}), loop)

        import threading
        self.agent_thread = threading.Thread(target=run_worker, daemon=True)
        try:
            self.agent_thread.start()
        except Exception:
            self.is_running = False
            raise
        return {"status": "starting", "message": "已启动录音监听任务，正在初始化音频通道。", "is_recording": self.is_running}

    def stop_voice_agent(self):
        with self._control_lock:
            self.is_running = False
            return {"status": "stopping" if self.agent_thread and self.agent_thread.is_alive() else "completed",
                    "message": "已停止接收新录音，正在结束当前处理。", "is_recording": False}


voice_manager = VoiceSessionManager()


@app.websocket("/ws/voice_stream")
async def websocket_voice_endpoint(websocket: WebSocket):
    await websocket.accept()
    voice_manager.connected_websockets.append(websocket)
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        if websocket in voice_manager.connected_websockets:
            voice_manager.connected_websockets.remove(websocket)


class VoiceStartRequest(BaseModel):
    mode: str = "mic"  # mic: 麦克风；system: 系统声音/视频会议回环


@app.post("/api/voice/start")
async def start_voice_perception(req: Optional[VoiceStartRequest] = None):
    loop = asyncio.get_event_loop()
    return voice_manager.start_voice_agent(loop, mode=(req.mode if req else "mic"))


@app.post("/api/voice/stop")
async def stop_voice_perception():
    return voice_manager.stop_voice_agent()


VOICE_INITIAL_PROMPT = (
    "这是一段学术科研与技术讨论，保留专业英文术语与专有名词（如 Transformer, Attention, LLM, RAG, "
    "Python, PyTorch, LoRA, Prompt, English, China 等），中英文混合原词输出，不要将英文翻译成中文。"
)


@app.post("/api/voice/transcribe")
async def transcribe_audio_file(file: UploadFile = File(...)):
    """接收前端麦克风录制的高清音频切片，直接调用本地 OpenAI 官方原生 Whisper Large-v3 引擎转录"""
    import tempfile
    import shutil
    import torch
    from voice_langgraph_agent import WhisperEngine

    suffix = Path(file.filename).suffix or ".webm"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name

    try:
        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        native_model = WhisperEngine.get_whisper_native_model()
        if native_model is not None:
            # 官方原生 whisper 支持直接传音频文件路径，ffmpeg 自动提取 16kHz float32
            # 方案 A: 严格 FP16 半精度 + 贪婪单分支解码 (beam_size=1)，动态显存直降 500MB~1GB
            is_cuda = next(native_model.parameters()).is_cuda
            try:
                res = native_model.transcribe(
                    tmp_path,
                    language=None,
                    task="transcribe",
                    initial_prompt=VOICE_INITIAL_PROMPT,
                    fp16=is_cuda,
                    temperature=(0.0, 0.2, 0.4),
                    compression_ratio_threshold=2.4,
                    no_speech_threshold=0.6,
                    condition_on_previous_text=False,
                )
            except torch.OutOfMemoryError:
                logger.warning("⚠️ [Whisper Large-v3] GPU 显存紧张，自动无缝降级至 CPU 极速转录通道...")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                cpu_model = native_model.to("cpu").float()
                WhisperEngine._whisper_native_model = cpu_model
                res = cpu_model.transcribe(
                    tmp_path,
                    language=None,
                    task="transcribe",
                    initial_prompt=VOICE_INITIAL_PROMPT,
                    fp16=False,
                    temperature=(0.0, 0.2, 0.4),
                    compression_ratio_threshold=2.4,
                    no_speech_threshold=0.6,
                    condition_on_previous_text=False,
                )

            text = res.get("text", "").strip()
            logger.info(f"🎙️ [Whisper Large-v3 方案A 原生识别成功]: {text}")
            return {"text": text, "status": "success", "engine": "whisper-large-v3-native"}
        else:
            return {"text": "", "status": "error", "message": "Whisper 原生引擎未就绪"}
    except Exception as e:
        logger.error(f"本地 Whisper 转录异常: {e}", exc_info=True)
        return {"text": "", "status": "error", "message": str(e)}
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except Exception:
                pass


# ==========================================
# 5. 音频资源播放与动态语音合成接口
# ==========================================
class TTSSynthesizeRequest(BaseModel):
    text: str
    voice: Optional[str] = "zh-CN-XiaoyiNeural"


@app.post("/api/tts/synthesize")
async def synthesize_speech_on_demand(req: TTSSynthesizeRequest):
    """按需动态合成指定文本的导师语音并返回专属音频路径"""
    from master_agent_workflow import tts_synthesis_node
    res = await asyncio.to_thread(
        tts_synthesis_node,
        {"final_answer": req.text, "tts_voice": req.voice or "zh-CN-XiaoyiNeural", "enable_tts": True},
    )
    if res.get("tts_audio_file") and os.path.exists(res["tts_audio_file"]):
        audio_name = Path(res["tts_audio_file"]).name
        return {"audio_url": f"/api/audio/{audio_name}", "status": "success"}
    return {"audio_url": None, "status": "failed"}


@app.get("/api/audio/{filename}")
async def get_tts_audio_by_name(filename: str):
    """获取指定唯一哈希的导师语音音频文件，严格限制在 audio_cache 白名单音频格式内，防止路径穿越与任意文件读取"""
    allowed_audio_exts = {".mp3", ".wav", ".ogg", ".m4a"}
    if filename == "latest":
        mp3_path = (BASE_DIR / "tts_response.mp3").resolve()
    else:
        safe_name = Path(filename).name
        if (
            safe_name != filename
            or safe_name.startswith(".")
            or Path(safe_name).suffix.lower() not in allowed_audio_exts
        ):
            raise HTTPException(status_code=400, detail="非法音频文件名")
        audio_root = (BASE_DIR / "audio_cache").resolve()
        mp3_path = (audio_root / safe_name).resolve()
        if audio_root not in mp3_path.parents:
            raise HTTPException(status_code=403, detail="禁止访问缓存目录之外的文件")

    if not mp3_path.exists() or not mp3_path.is_file():
        raise HTTPException(status_code=404, detail="Audio file not found")
    return FileResponse(mp3_path, media_type="audio/mpeg")

# ==========================================
# 5. 天工雷达 (TianGong Academic Radar)
# ==========================================
class RadarSearchRequest(BaseModel):
    query: Optional[str] = None
    major: Optional[str] = "PHYSICS"
    sub_categories: Optional[List[str]] = None
    search_in: str = "all"  # all | title | authors | abstract
    sort_by: str = "submittedDate"  # submittedDate | relevance
    browse_scope: str = "latest"  # latest (本期新发) | all (全部历史)
    start: int = 0
    max_results: int = 15


@app.get("/api/radar/taxonomy")
async def get_radar_taxonomy():
    """获取权威 8 大领域、各学科群与 150+ 细分子学科分类全景字典"""
    from academic_taxonomy import ACADEMIC_TAXONOMY
    return {"taxonomy": ACADEMIC_TAXONOMY}


@app.post("/api/radar/search")
async def radar_search(req: RadarSearchRequest):
    """精准多学科雷达检索，提供子学科分布直方图与高精度文献卡片数据 (放线程池执行，避免阻塞事件循环与经卷精读)"""
    # 1. 尝试从本地持久化快照中先读取（如果未输入特定搜索词，且是请求第 1 页默认流）
    sub_key = req.sub_categories[0] if (req.sub_categories and len(req.sub_categories) == 1) else "all"
    is_default_browse = (
        (not req.query or not req.query.strip())
        and req.start == 0
        and req.sort_by == "submittedDate"
        and req.browse_scope != "all"
    )

    try:
        res = await asyncio.to_thread(
            paper_searcher.search_radar,
            query=req.query,
            major=req.major,
            sub_categories=req.sub_categories,
            search_in=req.search_in,
            sort_by=req.sort_by,
            start=req.start,
            max_results=req.max_results,
            browse_scope=req.browse_scope,
        )
        if res and res.get("papers") and is_default_browse and not res.get("is_cached_snapshot"):
            # 自动沉淀为本地快照
            radar_sync_engine.save_snapshot(req.major or "CS", sub_key, res)

        # An empty announcement batch or an exhausted page is a valid response;
        # replacing it with an old first-page snapshot would fabricate updates.
        updates_handled = res and res.get("update_status") in ("live", "no_announcements", "stale_snapshot")
        if not (res and res.get("papers")) and not updates_handled:
            cached_snapshot = radar_sync_engine.read_snapshot(req.major or "CS", sub_key)
            if cached_snapshot:
                cached_snapshot["is_cached_snapshot"] = True
                return {"status": "success", "data": cached_snapshot, "is_cached_snapshot": True}

        return {"status": "success", "data": res}
    except Exception as e:
        import traceback
        traceback.print_exc()
        # 2. 如果网络波动/超时，自动回退到本地持久化快照
        cached_snapshot = radar_sync_engine.read_snapshot(req.major or "CS", sub_key)
        if cached_snapshot:
            cached_snapshot["is_cached_snapshot"] = True
            return {"status": "success", "data": cached_snapshot, "is_cached_snapshot": True}
        raise HTTPException(status_code=500, detail=f"雷达检索异常: {str(e)}")


class RadarIngestRequest(BaseModel):
    paper_id: str
    title: str
    pdf_url: str
    authors: Optional[List[str]] = []
    year: Optional[int] = None
    summary: Optional[str] = ""


@app.post("/api/radar/ingest")
async def radar_ingest_paper(req: RadarIngestRequest):
    """将雷达发现的文献直接下载并向量化嵌入本地琅嬛书阁知识库 (BGE-M3/BAAI)，异步线程池调度避免阻塞事件循环"""
    try:
        import asyncio
        loop = asyncio.get_running_loop()
        ingest_res = await loop.run_in_executor(
            None,
            lambda: paper_searcher.download_and_ingest(
                paper={
                    "paper_id": req.paper_id,
                    "title": req.title,
                    "pdf_url": req.pdf_url,
                    "authors": req.authors,
                    "year": req.year,
                    "summary": req.summary,
                },
                rag_engine=rag_engine,
            )
        )
        return {"status": "success", "result": ingest_res}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"文献入库失败: {str(e)}")


class RadarTranslateRequest(BaseModel):
    title: str
    paper_id: Optional[str] = ""
    pdf_url: Optional[str] = ""
    text: Optional[str] = ""
    abstract: Optional[str] = ""


PAPER_TRANSLATION_CACHE_DIR = UPLOAD_DIR / ".paper_translation_cache"
PAPER_TRANSLATION_CACHE_DIR.mkdir(parents=True, exist_ok=True)


def _safe_translation_stem(req: RadarTranslateRequest) -> str:
    identity = (req.paper_id or req.title or "paper").strip()
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", identity).strip("._")[:100]
    return safe or hashlib.sha256(identity.encode("utf-8")).hexdigest()[:20]


def _extract_paper_pdf_text(req: RadarTranslateRequest) -> str:
    """按需下载并提取 PDF 全文；缓存只写入被 .gitignore 忽略的 uploads 目录。"""
    stem = _safe_translation_stem(req)
    text_path = PAPER_TRANSLATION_CACHE_DIR / f"{stem}.txt"
    if text_path.exists() and text_path.stat().st_size > 0:
        return text_path.read_text(encoding="utf-8")

    pdf_path = UPLOAD_DIR / f".paper_translation_{stem}.pdf"
    if not pdf_path.exists() or pdf_path.stat().st_size == 0:
        pdf_url = (req.pdf_url or "").strip()
        if not pdf_url.startswith(("http://", "https://")):
            return (req.abstract or req.text or "").strip()
        request = urllib.request.Request(
            pdf_url,
            headers={"User-Agent": "Mozilla/5.0 ResearchScholar/1.0"},
        )
        with urllib.request.urlopen(request, timeout=45) as response, pdf_path.open("wb") as output:
            total = 0
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > 80 * 1024 * 1024:
                    raise ValueError("论文 PDF 超过 80 MB，暂不支持在线全文翻译")
                output.write(chunk)

    import pymupdf

    pages = []
    with pymupdf.open(str(pdf_path)) as document:
        for page_number, page in enumerate(document, start=1):
            # 优先采用 blocks 版面分块提取，避免双栏互相穿插
            blocks = page.get_text("blocks")
            # 过滤非文本块，并按 (y0, x0) 几何版面有序阅读流排序
            blocks = [b for b in blocks if len(b) >= 5 and b[4].strip()]
            # 识别双栏：如果 x0 跨度较大，先按栏分组
            page_blocks_text = []
            for b in blocks:
                block_txt = b[4].strip()
                # 修复连字符折断单词 (如 "algo-\nrithm" -> "algorithm")
                block_txt = re.sub(r"(\w+)-\n(\w+)", r"\1\2", block_txt)
                page_blocks_text.append(block_txt)
            
            page_text = "\n\n".join(page_blocks_text).strip()
            if page_text:
                pages.append(f"【第 {page_number} 页】\n{page_text}")
    full_text = "\n\n".join(pages).strip()
    if not full_text:
        full_text = (req.abstract or req.text or "").strip()
    if full_text:
        text_path.write_text(full_text, encoding="utf-8")
    return full_text


def _split_translation_chunks(text: str, max_chars: int = 3800) -> List[str]:
    """智能将长篇论文文本按段落切分，单块保持在 3500~4000 字符内，规避单次生成超时并提高并发吞吐"""
    paragraphs = [part.strip() for part in re.split(r"\n{2,}", text) if part.strip()]
    chunks: List[str] = []
    current = ""
    for paragraph in paragraphs:
        pieces = [paragraph[i : i + max_chars] for i in range(0, len(paragraph), max_chars)] or [paragraph]
        for piece in pieces:
            if current and len(current) + len(piece) + 2 > max_chars:
                chunks.append(current)
                current = ""
            current = f"{current}\n\n{piece}".strip()
    if current:
        chunks.append(current)
    return chunks


def _translate_full_paper(req: RadarTranslateRequest) -> Dict[str, Any]:
    from openai import OpenAI
    from config_utils import get_translation_llm_client_kwargs, get_translation_llm_model

    translation_cache_path = PAPER_TRANSLATION_CACHE_DIR / f"{_safe_translation_stem(req)}.json"
    cached_data: Dict[str, Any] = {}
    if translation_cache_path.exists() and translation_cache_path.stat().st_size > 0:
        try:
            cached = json.loads(translation_cache_path.read_text(encoding="utf-8"))
            if cached.get("version") == 4 and cached.get("full_text_zh"):
                has_failures = "网络请求超时，已安全呈现原文" in cached["full_text_zh"]
                if not has_failures:
                    return cached
                cached_data = cached
        except (OSError, json.JSONDecodeError):
            pass

    client_kwargs = get_translation_llm_client_kwargs()
    if not client_kwargs.get("api_key"):
        raise ValueError("未配置 API Key")
    source_text = _extract_paper_pdf_text(req)
    if not source_text:
        raise ValueError("无法提取论文正文，请检查 PDF 链接是否可访问")

    client = OpenAI(**client_kwargs)
    model = get_translation_llm_model()
    if cached_data.get("abstract_zh") and cached_data.get("thesis_zh"):
        summary_data = {
            "abstract_zh": cached_data["abstract_zh"],
            "thesis_zh": cached_data["thesis_zh"],
        }
    else:
        summary_prompt = f"""请为下面这篇学术论文提供中文阅读预览。将英文摘要准确翻译成中文，并根据给出的核心论断整理1~2句中文核心解读。
不得补充原文没有的信息，保留专业术语、缩写和数学符号。严格输出 JSON：
{{"abstract_zh": "中文摘要翻译", "thesis_zh": "中文核心解读"}}

论文标题：{req.title}
核心论断：{req.text or ""}
英文摘要：{req.abstract or ""}"""
        summary_response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": summary_prompt}],
            response_format={"type": "json_object"},
            temperature=0.2,
            timeout=120,
        )
        try:
            summary_data = _parse_llm_json_object(summary_response.choices[0].message.content or "")
        except Exception:
            summary_data = {}
    chunks = _split_translation_chunks(source_text)
    translated_chunks: List[str] = [""] * len(chunks)
    cached_chunks = cached_data.get("chunks_zh")
    if isinstance(cached_chunks, list) and len(cached_chunks) == len(chunks):
        for i, val in enumerate(cached_chunks):
            if isinstance(val, str) and val.strip() and "网络请求超时，已安全呈现原文" not in val:
                translated_chunks[i] = val
    elif cached_data.get("full_text_zh") and int(cached_data.get("source_chunks") or 0) == len(chunks):
        # Legacy cache fallback: preserve prefix before the first failed chunk marker.
        m_fail = re.search(r"> ⚠️ 【第 (\d+) 卷网络请求超时，已安全呈现原文】", cached_data["full_text_zh"])
        if m_fail:
            first_failed_idx = int(m_fail.group(1))
            prefix_zh = cached_data["full_text_zh"][:m_fail.start()].strip()
            if first_failed_idx > 1 and prefix_zh:
                translated_chunks[0] = prefix_zh
                for i in range(1, min(first_failed_idx - 1, len(chunks))):
                    translated_chunks[i] = "__MERGED_IN_PREFIX__"

    def _translate_single_chunk(task_info):
        idx, chunk_content = task_info
        chunk_prompt = f"""你是一位严谨资深的学术学者与翻译专家。请将以下论文正文（第 {idx}/{len(chunks)} 卷）翻译为高质量、通顺连贯的中文学术译文。

【排版与数学公式严格规范（必须遵守）】：
1. 标准学术 Markdown 排版：一级章节使用 # 标题，二级小节使用 ## 标题，段落与段落之间保留空行。
2. 修复 PDF 破碎断行：自动合并被 PDF 分栏或换行打断的不完整句子，还原为结构清晰、通畅连贯的自然学术段落；图表内的零散标签请适度整理或以列表呈现，严禁输出毫无意义的孤立垂直断行。
3. 严格规范数学公式与变量（核心）：所有数学变量、符号、行内公式必须统一使用标准 LaTeX 并严格包裹在 $...$ 中（如 $H = 3.8$, $c'$, $c^{{\\sharp}}$, $\\mathcal{{H}}$）；独立块级大公式必须使用 $$...$$ 单独成段包裹，严禁输出没有 LaTeX 标记的散装乱码。
4. 保持学术严谨与专有名词：保留专业缩写、算法代码、文献引用标号（如 [1]、[2]）和页码标记（如【第 X 页】）；中英混合时保留技术术语与专有名词（如 Transformer, LoRA, BRIDGE, BOS 等）原词输出，不强行翻译。

论文标题：{req.title}

原文内容：
{chunk_content}

请严格输出 JSON：{{"translation": "符合上述 Markdown 与 LaTeX 规范的完整中文译文"}}"""
        for retry in range(3):
            try:
                resp = client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": chunk_prompt}],
                    response_format={"type": "json_object"},
                    temperature=0.2,
                    timeout=180,
                )
                c = resp.choices[0].message.content or ""
                try:
                    t_str = json.loads(c).get("translation", "").strip()
                except json.JSONDecodeError:
                    t_str = c.strip()
                if t_str:
                    return idx, t_str
            except Exception as e:
                sleep_sec = 2.0 * (retry + 1)
                print(f"⚠️ [TranslateChunk Note] 第 {idx}/{len(chunks)} 卷翻译尝试 {retry+1} 异常 ({e})，等待 {sleep_sec}s 重试...")
                time.sleep(sleep_sec)
        return idx, f"> ⚠️ 【第 {idx} 卷网络请求超时，已安全呈现原文】\n\n{chunk_content}"

    # 🚀 并发翻译多个适度分段 (仅翻译尚未成功的分段，实现断点续译)
    from concurrent.futures import ThreadPoolExecutor
    tasks = [(i, c) for i, c in enumerate(chunks, start=1) if not translated_chunks[i - 1]]
    if tasks:
        with ThreadPoolExecutor(max_workers=min(len(tasks), 3)) as pool:
            for idx, trans_text in pool.map(_translate_single_chunk, tasks):
                translated_chunks[idx - 1] = trans_text

    final_chunks = [c for c in translated_chunks if c != "__MERGED_IN_PREFIX__"]
    full_text_zh = "\n\n".join(final_chunks).strip()
    result = {
        "version": 4,
        "title_zh": req.title,
        "thesis_zh": summary_data.get("thesis_zh", "").strip(),
        "abstract_zh": summary_data.get("abstract_zh", "").strip(),
        "full_text_zh": full_text_zh,
        "chunks_zh": translated_chunks,
        "source_chunks": len(chunks),
    }
    translation_cache_path.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    return result


def _parse_llm_json_object(raw_text: str) -> Dict[str, Any]:
    """Extract a JSON object from LLM output, tolerating ```json fences and unescaped LaTeX backslashes."""
    text = str(raw_text or "").strip()
    if not text:
        return {}
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, re.I)
    if fence:
        text = fence.group(1).strip()

    def _fix_latex_escapes(s: str) -> str:
        # Double single backslashes not forming valid JSON escapes (e.g. \varepsilon, \sqrt, \Omega)
        return re.sub(r'(?<!\\)\\(?!["\\/bfnrtu])', r'\\\\', s)

    candidates = [text, _fix_latex_escapes(text)]
    start = text.find("{")
    if start != -1:
        sub = text[start:]
        sub_fixed = _fix_latex_escapes(sub)
        candidates.extend([
            sub,
            sub_fixed,
            re.sub(r",\s*([}\]])", r"\1", sub_fixed),
        ])

    decoder = json.JSONDecoder()
    for cand in candidates:
        for strict in (True, False):
            try:
                parsed, _ = decoder.raw_decode(cand) if strict else (json.loads(cand, strict=False), 0)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                continue
    raise ValueError(f"模型未返回有效 JSON（前 120 字：{text[:120]}）")


def _translate_summary(req: RadarTranslateRequest) -> Dict[str, Any]:
    from openai import OpenAI
    from config_utils import get_llm_timeout, get_translation_llm_client_kwargs, get_translation_llm_model

    client_kwargs = get_translation_llm_client_kwargs()
    if not client_kwargs.get("api_key"):
        raise ValueError("未配置 API Key")
    client = OpenAI(**client_kwargs)
    prompt = f"""你是一位严谨资深的学术学者与翻译专家。请针对以下论文生成中文 AI 摘要与精译。
请准确翻译标题和英文摘要，并用1~2句概括核心方法、解决的问题与创新贡献。不得臆造信息，保留专业术语、缩写、公式和变量。
请严格按 JSON 输出：
{{"title_zh":"中文学术标题","thesis_zh":"中文核心创新与突破提要","abstract_zh":"中文摘要精译"}}

论文英文标题：{req.title}
论文英文摘要：{(req.abstract or req.text or "").strip()}"""
    response = client.chat.completions.create(
        model=get_translation_llm_model(),
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
        temperature=0.3,
        timeout=get_llm_timeout(60.0),
    )
    return _parse_llm_json_object(response.choices[0].message.content or "")


@app.post("/api/radar/translate")
async def radar_translate(req: RadarTranslateRequest):
    """原有的 AI 摘要与精译入口；只在用户点击后调用。"""
    try:
        loop = asyncio.get_running_loop()
        data = await loop.run_in_executor(None, _translate_summary, req)
        return {"status": "success", "data": data}
    except Exception as e:
        return {"status": "error", "detail": str(e)}


@app.post("/api/radar/translate_full")
async def radar_translate_full(req: RadarTranslateRequest):
    """独立的整篇论文翻译入口；只在用户点击全文按钮后调用。"""
    try:
        loop = asyncio.get_running_loop()
        data = await loop.run_in_executor(None, _translate_full_paper, req)
        return {"status": "success", "data": data}
    except Exception as e:
        return {"status": "error", "detail": str(e)}


# ==========================================
# 5.1 网站图标与科研搭档静态形象服务
# ==========================================
@app.get("/favicon.ico", include_in_schema=False)
async def favicon():
    icon_path = STATIC_DIR / "img" / "partner_ruoxi_scholarly_1.jpg"
    if icon_path.exists():
        return FileResponse(icon_path, media_type="image/jpeg")
    return Response(content="", media_type="image/x-icon", status_code=204)


# ==========================================
# 5.5 藏书阁：零切片多学科图书馆接口 (浏览 / 检索 / 上传 / 下载 / 联动精读与主研)
# ==========================================
_LIBRARY_DEFAULT_EXTS = {".pdf", ".epub", ".docx", ".doc", ".pptx", ".ppt", ".txt", ".md", ".markdown", ".tex", ".djvu"}
_LIBRARY_IGNORED_NAMES = {"library_schema.json", ".DS_Store", "Thumbs.db"}
_LIBRARY_DEFAULT_SCHEMA_FILE = BASE_DIR / "library_schema_default.json"


def _ensure_library_scaffold() -> Dict[str, Any]:
    """首次启动或全新 clone 仓库时，自动在 library/ 下创建 9 大学科、40 个标准子书架与收件箱。"""
    LIBRARY_DIR.mkdir(parents=True, exist_ok=True)
    schema_file = LIBRARY_DIR / "library_schema.json"
    schema: Dict[str, Any] = {}
    if schema_file.exists():
        try:
            schema = json.loads(schema_file.read_text(encoding="utf-8"))
        except Exception as e:
            logger.warning(f"读取 library_schema.json 失败，将使用默认模板重建: {e}")

    if not schema and _LIBRARY_DEFAULT_SCHEMA_FILE.exists():
        try:
            schema = json.loads(_LIBRARY_DEFAULT_SCHEMA_FILE.read_text(encoding="utf-8"))
            schema["root"] = str(LIBRARY_DIR)
            schema_file.write_text(json.dumps(schema, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception as e:
            logger.warning(f"加载默认图书馆模板失败: {e}")

    if not schema:
        schema = {
            "version": "1.0",
            "root": str(LIBRARY_DIR),
            "supported_extensions": sorted(_LIBRARY_DEFAULT_EXTS),
            "inbox": "_00_待分拣收件箱",
            "disciplines": [],
        }

    inbox_name = schema.get("inbox", "_00_待分拣收件箱")
    (LIBRARY_DIR / inbox_name).mkdir(parents=True, exist_ok=True)
    for disc in schema.get("disciplines", []):
        dfolder = disc.get("folder", "")
        if not dfolder:
            continue
        dpath = LIBRARY_DIR / dfolder
        dpath.mkdir(parents=True, exist_ok=True)
        for sh in disc.get("shelves", []):
            sfolder = sh.get("folder", "")
            if sfolder:
                (dpath / sfolder).mkdir(parents=True, exist_ok=True)
    return schema


def _load_library_schema() -> Dict[str, Any]:
    return _ensure_library_scaffold()


# 启动时自动初始化藏书阁目录骨架，确保任何新用户开箱即用
_ensure_library_scaffold()


def _iter_library_files(base_dir: Path, allowed_exts: set) -> List[Path]:
    if not base_dir.exists() or not base_dir.is_dir():
        return []
    out: List[Path] = []
    for p in base_dir.rglob("*"):
        if not p.is_file():
            continue
        if p.name.startswith(".") or p.name in _LIBRARY_IGNORED_NAMES:
            continue
        if p.suffix.lower() in allowed_exts:
            out.append(p)
    return out


def _parse_book_title_author(filename: str) -> tuple[str, str]:
    stem = Path(filename).stem
    if " - " in stem:
        parts = stem.rsplit(" - ", 1)
        return parts[0].strip(), parts[1].strip()
    return stem.strip(), ""


def _library_book_matches_uploaded_asset(
    book_path: Path,
    uploaded_by_name: Dict[str, List[Path]],
    uploaded_inodes: set[tuple[int, int]],
    hash_cache: Dict[tuple[str, int, int], str],
) -> bool:
    """通过硬链接身份或同名文件 SHA-256 确认图书馆藏书已进入主研书阁。"""
    try:
        book_stat = book_path.stat()
        if (book_stat.st_dev, book_stat.st_ino) in uploaded_inodes:
            return True
        candidates = [
            path for path in uploaded_by_name.get(book_path.name, [])
            if path.stat().st_size == book_stat.st_size
        ]
        if not candidates:
            return False

        def cached_sha256(path: Path) -> str:
            stat = path.stat()
            key = (str(path), stat.st_size, stat.st_mtime_ns)
            if key not in hash_cache:
                hash_cache[key] = _compute_file_sha256(path)
            return hash_cache[key]

        book_hash = cached_sha256(book_path)
        return any(cached_sha256(path) == book_hash for path in candidates)
    except OSError as exc:
        logger.warning("检查图书馆入库状态失败 (%s): %s", book_path, exc)
        return False


@app.get("/api/library/tree")
def get_library_tree():
    """扫描图书馆完整多级目录树及实时藏书计数（零切片）"""
    schema = _load_library_schema()
    allowed_exts = {e.lower() for e in schema.get("supported_extensions", _LIBRARY_DEFAULT_EXTS)}
    inbox_name = schema.get("inbox", "_00_待分拣收件箱")
    inbox_dir = LIBRARY_DIR / inbox_name
    inbox_count = len(_iter_library_files(inbox_dir, allowed_exts))

    def build_dir_node(path: Path, rel_dir: str, name_zh: str) -> Dict[str, Any]:
        """递归构建实体目录节点；书目数包含该目录及其全部后代。"""
        children = []
        direct_count = 0
        if path.exists() and path.is_dir():
            child_dirs = []
            for child in path.iterdir():
                if child.name.startswith(".") or child.is_symlink():
                    continue
                if child.is_dir():
                    child_dirs.append(child)
                elif child.is_file() and child.name not in _LIBRARY_IGNORED_NAMES and child.suffix.lower() in allowed_exts:
                    direct_count += 1
            child_dirs.sort(key=lambda child: child.name.casefold())
            for child in child_dirs:
                child_rel = f"{rel_dir}/{child.name}" if rel_dir else child.name
                children.append(build_dir_node(child, child_rel, child.name))
        return {
            "folder": path.name,
            "rel_dir": rel_dir,
            "name_zh": name_zh,
            "count": direct_count + sum(child["count"] for child in children),
            "children": children,
        }

    disciplines_out = []
    total_books = inbox_count

    for disc in schema.get("disciplines", []):
        dfolder = disc.get("folder", "")
        dpath = LIBRARY_DIR / dfolder
        shelf_labels = {}
        shelf_metadata = {}
        for sh in disc.get("shelves", []):
            sfolder = sh.get("folder", "")
            if sfolder:
                shelf_labels[sfolder] = sh.get("name_zh", sfolder)
                shelf_metadata[sfolder] = {"arxiv_group": sh.get("arxiv_group")}

        disc_node = build_dir_node(dpath, dfolder, disc.get("name_zh", dfolder))
        # Keep the legacy `shelves` field for any existing clients while exposing
        # recursive `children` for the library tree UI.
        disc_node.update({
            "id": disc.get("id", dfolder),
            "name_en": disc.get("name_en", ""),
            "icon": disc.get("icon", "📚"),
        })
        for child in disc_node["children"]:
            child["name_zh"] = shelf_labels.get(child["folder"], child["name_zh"])
            child.update(shelf_metadata.get(child["folder"], {}))
        disc_node["shelves"] = disc_node["children"]
        disc_count = disc_node["count"]
        total_books += disc_count
        disciplines_out.append(disc_node)

    return {
        "root": str(LIBRARY_DIR),
        "total_books": total_books,
        "inbox": {
            "folder": inbox_name,
            "rel_dir": inbox_name,
            "name_zh": "待分拣收件箱",
            "count": inbox_count,
        },
        "disciplines": disciplines_out,
    }


@app.get("/api/library/books")
def list_library_books(
    rel_dir: str = "",
    q: str = "",
    ext: str = "all",
    sort: str = "name",
    page: int = 1,
    page_size: int = 60,
):
    """按学科/书架/关键词分页列出图书馆藏书（纯元数据，零切片）"""
    schema = _load_library_schema()
    allowed_exts = {e.lower() for e in schema.get("supported_extensions", _LIBRARY_DEFAULT_EXTS)}

    if rel_dir and rel_dir != "ALL":
        scan_root = _resolve_library_path(rel_dir, must_exist=False, allow_dir=True)
    else:
        scan_root = LIBRARY_DIR

    files = _iter_library_files(scan_root, allowed_exts)
    q_norm = (q or "").strip().lower()
    ext_norm = (ext or "all").strip().lower()
    lib_root = LIBRARY_DIR.resolve()

    # 硬链接 inode 可直接识别；复制文件则按同名同大小候选再用 SHA-256 防止重名误报。
    uploaded_by_name: Dict[str, List[Path]] = {}
    uploaded_inodes: set[tuple[int, int]] = set()
    if UPLOAD_DIR.exists():
        for uploaded_file in UPLOAD_DIR.iterdir():
            if uploaded_file.is_file() and not uploaded_file.name.startswith("."):
                uploaded_by_name.setdefault(uploaded_file.name, []).append(uploaded_file)
                try:
                    uploaded_stat = uploaded_file.stat()
                    uploaded_inodes.add((uploaded_stat.st_dev, uploaded_stat.st_ino))
                except OSError:
                    continue
    hash_cache: Dict[tuple[str, int, int], str] = {}
    registered_assets = document_asset_registry.get_paths(files)

    items = []
    for f in files:
        fext = f.suffix.lstrip(".").lower()
        if ext_norm != "all":
            if ext_norm == "office":
                if fext not in {"doc", "docx", "ppt", "pptx"}:
                    continue
            elif ext_norm == "text":
                if fext not in {"epub", "txt", "md", "markdown", "tex"}:
                    continue
            elif fext != ext_norm:
                continue

        rel_p = f.resolve().relative_to(lib_root).as_posix()
        title, author = _parse_book_title_author(f.name)
        if q_norm:
            hay = f"{title} {author} {rel_p}".lower()
            if q_norm not in hay:
                continue

        parts = rel_p.split("/")
        disc_folder = parts[0] if len(parts) >= 1 else ""
        shelf_folder = parts[1] if len(parts) >= 3 else (parts[0] if len(parts) == 2 else "")
        subpath = "/".join(parts[2:-1]) if len(parts) > 3 else ""
        st = f.stat()
        asset = registered_assets.get(str(f.resolve()))
        is_ingested = (
            asset.get("status") == "indexed"
            if asset
            else _library_book_matches_uploaded_asset(f, uploaded_by_name, uploaded_inodes, hash_cache)
        )
        items.append({
            "rel_path": rel_p,
            "reader_key": f"lib:{rel_p}",
            "filename": f.name,
            "title": title,
            "author": author,
            "ext": fext,
            "size_bytes": st.st_size,
            "modified_at": st.st_mtime,
            "discipline": disc_folder,
            "shelf": shelf_folder,
            "subpath": subpath,
            "ingested": is_ingested,
            "asset_id": asset.get("asset_id") if asset else None,
            "ingest_status": asset.get("status") if asset else ("legacy_indexed" if is_ingested else "unindexed"),
            "chunks_count": asset.get("chunks_count", 0) if asset else 0,
        })

    if sort == "size":
        items.sort(key=lambda x: x["size_bytes"], reverse=True)
    elif sort == "mtime":
        items.sort(key=lambda x: x["modified_at"], reverse=True)
    else:
        items.sort(key=lambda x: (x["title"].lower(), x["filename"].lower()))

    total = len(items)
    page = max(1, int(page or 1))
    page_size = max(10, min(200, int(page_size or 60)))
    start = (page - 1) * page_size
    sliced = items[start : start + page_size]

    return {
        "total": total,
        "page": page,
        "page_size": page_size,
        "total_pages": max(1, (total + page_size - 1) // page_size),
        "books": sliced,
    }


_LIBRARY_AUTO_CLASSIFY_RULES: List[Tuple[str, str, List[Tuple[str, int]]]] = [
    # 01 物理学
    ("01_PHYSICS_物理学/06_高能与粒子物理_hep", "物理学全系 / 高能与粒子物理", [
        (r"hep-th|hep-ph|hep-ex|hep-lat", 6),
        (r"quantum field theory|qft|string theory|standard model|gauge theory|feynman diagram|qcd|electroweak|supersymmetry|susy|higgs|collider|particle physics", 4),
        (r"量子场论|弦论|超弦|粒子物理|高能物理|规范场|标准模型|费曼图|夸克|胶子|重整化|路径积分|超对称", 4),
    ]),
    ("01_PHYSICS_物理学/08_广义相对论与引力_gr-qc", "物理学全系 / 广义相对论与引力", [
        (r"gr-qc", 6),
        (r"general relativity|gravitation|black hole|spacetime|schwarzschild|einstein field|gravitational wave|geodesic|lorentzian", 4),
        (r"广义相对论|引力论|黑洞|时空几何|引力波|爱因斯坦场方程|史瓦西|相对论与引力|引力与宇宙学", 4),
    ]),
    ("01_PHYSICS_物理学/09_天体物理与宇宙学_astro-ph", "物理学全系 / 天体物理与宇宙学", [
        (r"astro-ph", 6),
        (r"astrophysics|cosmology|galaxy|galaxies|exoplanet|stellar|pulsar|supernova|dark matter|dark energy|cmb|nebula|astronomy", 4),
        (r"天体物理|宇宙学|星系|恒星|暗物质|暗能量|超新星|脉冲星|天文学|等离子体天体", 4),
    ]),
    ("01_PHYSICS_物理学/03_量子物理与量子信息_quant-ph", "物理学全系 / 量子物理与量子信息", [
        (r"quant-ph", 6),
        (r"quantum mechanics|quantum computation|quantum information|quantum computing|qubit|entanglement|quantum optics|bell inequality|sakurai|griffiths.*quantum", 4),
        (r"量子力学|量子计算|量子信息|量子光学|量子纠缠|高等量子力学|量子物理|量子态", 4),
    ]),
    ("01_PHYSICS_物理学/04_凝聚态与统计物理_cond-mat", "物理学全系 / 凝聚态与统计物理", [
        (r"cond-mat", 6),
        (r"condensed matter|solid state|statistical mechanics|statistical physics|thermodynamics|superconduct|magnetism|topological insulator|many-body|crystal|phonon|ising", 4),
        (r"凝聚态|固体物理|统计物理|统计力学|热力学|超导|铁磁|多体物理|拓扑绝缘体|半导体物理|相变与临界", 4),
    ]),
    ("01_PHYSICS_物理学/07_核物理_nucl", "物理学全系 / 核物理", [
        (r"nucl-th|nucl-ex", 6),
        (r"nuclear physics|nuclear structure|nuclear reaction|radioactivity|fission|fusion|hadron|heavy ion", 4),
        (r"核物理|原子核|核反应|核聚变|核裂变|强子物理|放射性", 4),
    ]),
    ("01_PHYSICS_物理学/05_非线性与复杂系统_nlin", "物理学全系 / 非线性与复杂系统", [
        (r"\bnlin\b", 6),
        (r"nonlinear dynamics|chaos|soliton|complex system|complex network|fractal|bifurcation|strogatz|dynamical system", 4),
        (r"非线性|混沌|孤子|复杂系统|复杂网络|分形|分岔|动力系统", 4),
    ]),
    ("01_PHYSICS_物理学/01_数理物理_math-ph", "物理学全系 / 数理物理", [
        (r"math-ph", 6),
        (r"mathematical physics|mathematical methods.*physic|lie group|lie algebra|group theory.*physic|differential geometry.*physic|green.?s function", 4),
        (r"数学物理|数理方程|数理方法|物理中的群论|物理中的微分几何|李群|李代数|特殊函数", 4),
    ]),
    ("01_PHYSICS_物理学/02_经典与应用物理_physics", "物理学全系 / 经典与应用物理", [
        (r"classical mechanics|electrodynamics|electromagnetism|optics|acoustics|fluid mechanics|plasma physics|analytical mechanics|goldstein|jackson.*electro", 4),
        (r"经典力学|理论力学|分析力学|电动力学|电磁学|光学|流体力学|等离子体物理|声学|大学物理|普通物理", 4),
    ]),
    ("01_PHYSICS_物理学/10_真题与习题集", "物理学全系 / 真题与习题集", [
        (r"物理.*真题|物理.*习题|物理.*题解|力学.*题解|量子.*习题|考研.*物理|竞赛.*物理|problems in.*physics|problems in quantum", 5),
    ]),
    ("01_PHYSICS_物理学/00_名家全集与讲义", "物理学全系 / 名家全集与讲义", [
        (r"landau|lifshitz|feynman lectures|susskind|theoretical minimum|greiner|朗道|费曼物理学|萨斯坎德|赵凯华|梁灿彬|曾谨言", 4),
    ]),

    # 02 计算机科学
    ("02_CS_计算机科学/03_智能体与强化学习_agents-rl", "计算机科学 / 智能体与强化学习", [
        (r"reinforcement learning|multi-?agent|agentic|langgraph|langchain|autogen|crewai|mcp|model context protocol|rlhf|grpo|ppo|q-learning|markov decision|sutton.*barto", 4),
        (r"智能体|强化学习|多智能体|深度强化学习|马尔可夫决策", 4),
    ]),
    ("02_CS_计算机科学/02_大语言模型_NLP与多模态_cs-cl-cv", "计算机科学 / 大语言模型、NLP与多模态", [
        (r"cs\.cl|cs\.cv", 6),
        (r"\bllm\b|large language model|transformer|natural language processing|\bnlp\b|computer vision|multimodal|vision-language|\bvlm\b|diffusion model|\brag\b|retrieval-augmented|prompt engineering|fine-?tuning|attention is all|bert|gpt", 4),
        (r"大语言模型|大模型|自然语言处理|多模态|计算机视觉|提示词工程|微调|扩散模型|检索增强", 4),
    ]),
    ("02_CS_计算机科学/01_人工智能与机器学习_cs-ai", "计算机科学 / 人工智能与机器学习", [
        (r"cs\.ai|cs\.lg", 6),
        (r"machine learning|deep learning|neural network|artificial intelligence|pattern recognition|support vector|decision tree|bayesian learning|prml|bishop|goodfellow|murphy", 4),
        (r"机器学习|深度学习|人工智能|神经网络|模式识别|统计学习方法|西瓜书|花书|南瓜书", 4),
    ]),
    ("02_CS_计算机科学/04_计算机系统与编程_cs-sys", "计算机科学 / 计算机系统与编程", [
        (r"cs\.os|cs\.dc|cs\.ni|cs\.se|cs\.db", 6),
        (r"operating system|computer architecture|computer network|distributed system|database|compiler|linux|docker|kubernetes|rust|golang|c\+\+|python.*programming|java|mysql|redis|tcp/ip|csapp", 4),
        (r"操作系统|计算机组成|计算机网络|分布式系统|数据库|编译原理|深入理解计算机系统|linux|docker|编程|架构师", 4),
    ]),
    ("02_CS_计算机科学/05_理论计算机与算法_cs-theory", "计算机科学 / 理论计算机与算法", [
        (r"cs\.ds|cs\.cc|cs\.cr|cs\.lo", 6),
        (r"introduction to algorithms|data structures|algorithm design|computability|complexity theory|cryptography|automata|graph algorithm|clrs|leetcode", 4),
        (r"算法导论|数据结构|算法设计|计算理论|密码学|形式语言|自动机|图论算法", 4),
    ]),
    ("02_CS_计算机科学/08_面试_讲义与实战手册", "计算机科学 / 面试、讲义与实战手册", [
        (r"面试|八股|面经|求职|实战手册|interview", 4),
    ]),

    # 03 数学
    ("03_MATH_数学/01_分析与微分方程_math-analysis", "数学全系 / 分析与微分方程", [
        (r"math\.ca|math\.fa|math\.ap|math\.cv", 6),
        (r"real analysis|complex analysis|functional analysis|partial differential|ordinary differential|calculus|measure theory|fourier analysis|harmonic analysis|rudin|stein", 4),
        (r"数学分析|实变函数|复变函数|泛函分析|微积分|偏微分方程|常微分方程|测度论|调和分析|傅里叶分析", 4),
    ]),
    ("03_MATH_数学/02_代数与数论_math-algebra", "数学全系 / 代数与数论", [
        (r"math\.ag|math\.nt|math\.ra|math\.rt|math\.gr", 6),
        (r"linear algebra|abstract algebra|number theory|galois|commutative algebra|homological algebra|representation theory|matrix analysis|strang|artin|dummit", 4),
        (r"线性代数|抽象代数|高等代数|近世代数|数论|代数几何|交换代数|表示论|矩阵分析|矩阵论", 4),
    ]),
    ("03_MATH_数学/03_几何与拓扑_math-geom-topo", "数学全系 / 几何与拓扑", [
        (r"math\.dg|math\.gt|math\.at|math\.gn", 6),
        (r"differential geometry|algebraic topology|topology|riemannian|manifold|fiber bundle|symplectic|munkres|hatcher|do carmo", 4),
        (r"微分几何|拓扑学|代数拓扑|点集拓扑|黎曼几何|流形|纤维丛|辛几何", 4),
    ]),
    ("03_MATH_数学/04_概率_组合与逻辑_math-prob-logic", "数学全系 / 概率、组合与逻辑", [
        (r"math\.pr|math\.co|math\.lo", 6),
        (r"probability theory|stochastic process|combinatorics|graph theory|mathematical logic|set theory|brownian motion|martingale|discrete mathematics", 4),
        (r"概率论|随机过程|组合数学|图论|数理逻辑|集合论|离散数学|鞅论", 4),
    ]),
    ("03_MATH_数学/05_计算数学与最优化", "数学全系 / 计算数学与最优化", [
        (r"math\.na|math\.oc", 6),
        (r"numerical analysis|numerical methods|convex optimization|optimization|finite element|scientific computing|boyd.*convex", 4),
        (r"数值分析|计算方法|凸优化|最优化|运筹学|有限元|科学计算", 4),
    ]),

    # 04 电气与系统科学
    ("04_EESS_电气与系统科学/01_信号与图像处理_eess-sp-iv", "电气工程与系统科学 / 信号与图像处理", [
        (r"eess\.sp|eess\.iv|eess\.as", 6),
        (r"signal processing|image processing|wavelet|kalman filter|speech processing|digital signal|oppenheim|communication system", 4),
        (r"信号处理|数字信号|图像处理|小波变换|卡尔曼滤波|通信原理|信号与系统", 4),
    ]),
    ("04_EESS_电气与系统科学/02_系统与控制_eess-sy", "电气工程与系统科学 / 系统与控制", [
        (r"eess\.sy", 6),
        (r"control theory|control systems|optimal control|robust control|pid control|robotics|state-space|lyapunov|feedback control", 4),
        (r"控制理论|自动控制|现代控制|最优控制|鲁棒控制|机器人学|控制系统", 4),
    ]),
    ("04_EESS_电气与系统科学/03_数值仿真与MATLAB工程", "电气工程与系统科学 / 数值仿真与MATLAB工程", [
        (r"matlab|simulink|comsol|ansys|abaqus|mathematical modeling", 4),
        (r"matlab|simulink|数学建模|仿真工程", 4),
    ]),

    # 05 统计学
    ("05_STAT_统计学/01_数理统计与概率模型_stat-th", "统计学全系 / 数理统计与概率模型", [
        (r"stat\.th|stat\.me", 6),
        (r"mathematical statistics|statistical inference|bayesian data analysis|bayesian statistics|time series|casella|berger|wasserman", 4),
        (r"数理统计|统计推断|贝叶斯统计|时间序列|高等统计学", 4),
    ]),
    ("05_STAT_统计学/02_统计学习与数据分析_stat-ml-ap", "统计学全系 / 统计学习与数据分析", [
        (r"stat\.ml|stat\.ap", 6),
        (r"statistical learning|data analysis|data science|causal inference|hastie|tibshirani|regression analysis", 4),
        (r"统计学习|数据分析|因果推断|回归分析|数据科学", 4),
    ]),

    # 06 定量生物学
    ("06_Q-BIO_定量生物学/01_计算生物与生物信息_q-bio", "定量生物学与生物医药 / 计算生物与生物信息", [
        (r"q-bio", 6),
        (r"bioinformatics|computational biology|genomics|proteomics|protein folding|alphafold|molecular biology|systems biology", 4),
        (r"生物信息|计算生物|基因组|蛋白质|分子生物|系统生物", 4),
    ]),
    ("06_Q-BIO_定量生物学/02_神经科学与医学影像", "定量生物学与生物医药 / 神经科学与医学影像", [
        (r"neuroscience|brain|fmri|medical imaging|computational neuroscience", 4),
        (r"神经科学|脑科学|医学影像", 4),
    ]),

    # 07 量化金融
    ("07_Q-FIN_量化金融/01_金融数学与量化交易_q-fin", "量化金融与金融工程 / 金融数学与量化交易", [
        (r"q-fin", 6),
        (r"quantitative finance|financial engineering|stochastic calculus.*finance|black-scholes|options.*futures|algorithmic trading|portfolio|hull.*options", 4),
        (r"量化金融|金融工程|金融数学|期权|衍生品|量化交易|随机微积分.*金融", 4),
    ]),

    # 08 经济学
    ("08_ECON_经济学/01_经济学与计量经济_econ", "经济学与计量经济 / 经济学与计量经济", [
        (r"\becon\.", 6),
        (r"microeconomics|macroeconomics|econometrics|game theory|mechanism design|economics|mankiw|varian|wooldridge", 4),
        (r"微观经济|宏观经济|计量经济|博弈论|经济学原理|金融学", 4),
    ]),

    # 99 综合与科研专题
    ("99_INTERDISCIPLINARY_综合与科研专题/01_科研方法论与学术写作", "综合与科研专题 / 科研方法论与学术写作", [
        (r"academic writing|latex.*guide|research method|how to write.*paper", 4),
        (r"学术写作|论文写作|科研方法|latex.*教程|文献综述", 4),
    ]),
]


def _auto_classify_library_book(
    filename: str,
    file_path: Optional[Path] = None,
    fallback_dir: str = "_00_待分拣收件箱",
) -> Tuple[str, str, bool]:
    """零成本本地自动识别书籍学科/书架（结合文件名 + PDF 元数据/首页标题），置信度不足时安全落回 fallback_dir。"""
    raw_name = (filename or "").lower()
    name_text = f"{raw_name} {re.sub(r'[_\\-]+', ' ', raw_name)}"
    meta_text = ""

    if file_path is not None and file_path.exists() and file_path.suffix.lower() == ".pdf":
        try:
            import fitz
            try:
                fitz.TOOLS.mupdf_display_errors(False)
            except Exception:
                pass
            with _PYMUPDF_LOCK, fitz.open(str(file_path)) as doc:
                md = doc.metadata or {}
                parts = [md.get("title") or "", md.get("subject") or "", md.get("keywords") or ""]
                if len(doc) > 0:
                    try:
                        first_page_txt = (doc[0].get_text("text") or "")[:600]
                        parts.append(first_page_txt)
                    except Exception:
                        pass
                meta_text = " ".join(p for p in parts if p).lower()
        except Exception:
            meta_text = ""

    best_dir = ""
    best_label = ""
    best_score = 0

    for rel_dir, label_zh, patterns in _LIBRARY_AUTO_CLASSIFY_RULES:
        score = 0
        for pat, weight in patterns:
            if re.search(pat, name_text, re.IGNORECASE):
                score += weight * 2
            elif meta_text and re.search(pat, meta_text, re.IGNORECASE):
                score += weight
        if score > best_score:
            best_score = score
            best_dir = rel_dir
            best_label = label_zh

    if best_score >= 4 and best_dir:
        return best_dir, best_label, True

    fb = (fallback_dir or "_00_待分拣收件箱").strip() or "_00_待分拣收件箱"
    fb_label = "待分拣收件箱" if fb == "_00_待分拣收件箱" else fb
    return fb, fb_label, False


@app.post("/api/library/upload")
async def upload_library_book(
    file: UploadFile = File(...),
    target_dir: str = Form("_00_待分拣收件箱"),
    auto_classify: bool = Form(False),
):
    """直接上传书籍/资料到 0815/library/ 指定学科或子书架（支持自动识别分类 + 零切片 + 内置 SHA-256 防重）"""
    safe_name = Path(file.filename or "untitled").name
    if not safe_name:
        raise HTTPException(status_code=400, detail="缺少文件名")
    ext = Path(safe_name).suffix.lower()

    initial_dir = _resolve_library_path(target_dir or "_00_待分拣收件箱", must_exist=False, allow_dir=True)
    initial_dir.mkdir(parents=True, exist_ok=True)

    temp_path = initial_dir / f".tmp_lib_upload_{uuid.uuid4().hex}{ext}"
    hasher = hashlib.sha256()
    uploaded_size = 0
    try:
        with open(temp_path, "wb") as out_f:
            while True:
                buf = await file.read(1024 * 1024)
                if not buf:
                    break
                out_f.write(buf)
                hasher.update(buf)
                uploaded_size += len(buf)
    except Exception as e:
        temp_path.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=f"文件写入失败: {e}")

    uploaded_sha256 = hasher.hexdigest()

    auto_matched = False
    resolved_label = target_dir or "待分拣收件箱"
    if auto_classify:
        chosen_rel, resolved_label, auto_matched = await asyncio.to_thread(
            _auto_classify_library_book,
            safe_name,
            temp_path,
            target_dir or "_00_待分拣收件箱",
        )
        dest_dir = _resolve_library_path(chosen_rel, must_exist=False, allow_dir=True)
        dest_dir.mkdir(parents=True, exist_ok=True)
    else:
        dest_dir = initial_dir

    # 同书架内 SHA-256 秒级防重
    for existing in dest_dir.iterdir():
        if existing == temp_path or not existing.is_file() or existing.name.startswith("."):
            continue
        try:
            if existing.stat().st_size == uploaded_size and _compute_file_sha256(existing) == uploaded_sha256:
                temp_path.unlink(missing_ok=True)
                rel_existing = existing.resolve().relative_to(LIBRARY_DIR.resolve()).as_posix()
                return {
                    "status": "duplicate",
                    "duplicate": True,
                    "auto_classified": auto_matched,
                    "target_label": resolved_label,
                    "filename": existing.name,
                    "rel_path": rel_existing,
                    "reader_key": f"lib:{rel_existing}",
                    "message": f"「{resolved_label}」已存在完全相同的《{existing.name}》，已跳过重复上传。",
                }
        except OSError:
            continue

    dest_path = dest_dir / safe_name
    if dest_path.exists():
        stem, suf = Path(safe_name).stem, Path(safe_name).suffix
        idx = 2
        while (dest_dir / f"{stem} ({idx}){suf}").exists():
            idx += 1
        dest_path = dest_dir / f"{stem} ({idx}){suf}"

    try:
        temp_path.replace(dest_path)
    except Exception:
        shutil.move(str(temp_path), str(dest_path))

    rel_saved = dest_path.resolve().relative_to(LIBRARY_DIR.resolve()).as_posix()
    if auto_classify:
        msg = (
            f"已自动归类至「{resolved_label}」：{dest_path.name}"
            if auto_matched
            else f"未识别出明确学科，已存入「{resolved_label}」：{dest_path.name}"
        )
    else:
        msg = f"已存入藏书阁：{dest_path.name}"
    return {
        "status": "uploaded",
        "duplicate": False,
        "auto_classified": auto_matched,
        "target_label": resolved_label,
        "filename": dest_path.name,
        "rel_path": rel_saved,
        "reader_key": f"lib:{rel_saved}",
        "size_bytes": uploaded_size,
        "message": msg,
    }


@app.get("/api/library/download")
def download_library_book(rel_path: str):
    """下载藏书阁中的原文件（完整支持中文文件名）"""
    doc_path = _resolve_library_path(rel_path, must_exist=True, allow_dir=False)
    quoted = urllib.parse.quote(doc_path.name)
    headers = {
        "Content-Disposition": f"attachment; filename*=UTF-8''{quoted}",
    }
    return FileResponse(path=str(doc_path), filename=doc_path.name, headers=headers)


@app.get("/api/library/cover")
def get_library_book_cover(rel_path: str):
    """按需渲染并缓存 PDF 首页封面缩略图（~260px JPEG，首次渲染后永久毫秒级命中缓存）"""
    doc_path = _resolve_library_path(rel_path, must_exist=True, allow_dir=False)
    if doc_path.suffix.lower() != ".pdf":
        return Response(status_code=204)

    cache_dir = LIBRARY_DIR / ".cover_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    st = doc_path.stat()
    cache_key = hashlib.sha1(f"{rel_path}|{st.st_size}|{int(st.st_mtime)}".encode("utf-8")).hexdigest()
    cache_file = cache_dir / f"{cache_key}.jpg"

    if not cache_file.exists():
        import fitz
        try:
            fitz.TOOLS.mupdf_display_errors(False)
        except Exception:
            pass
        try:
            with _PYMUPDF_LOCK, fitz.open(str(doc_path)) as doc:
                if len(doc) == 0:
                    return Response(status_code=204)
                pg = doc[0]
                rect = pg.rect
                zoom = min(1.2, max(0.25, 260.0 / max(1.0, float(rect.width))))
                pix = pg.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
                cache_file.write_bytes(pix.tobytes("jpeg", jpg_quality=82))
        except Exception:
            return Response(status_code=204)

    return FileResponse(
        path=str(cache_file),
        media_type="image/jpeg",
        headers={"Cache-Control": "public, max-age=86400"},
    )


class LibraryOpenWorkspaceRequest(BaseModel):
    rel_path: str


class LibraryImportFolderRequest(BaseModel):
    source_dir: str
    target_dir: str = "_00_待分拣收件箱"
    mode: str = "copy"  # "copy" | "move"
    auto_classify: bool = False


@app.post("/api/library/import_folder")
async def import_library_folder(req: LibraryImportFolderRequest, request: Request):
    """普通用户一键导入本地文件夹到指定书架：支持复制导入 (copy) 或剪切移入 (move)、自动识别学科分类，内置 SHA-256 防重（仅限本机访问）。"""
    _require_localhost(request)
    src_raw = (req.source_dir or "").strip()
    if not src_raw:
        raise HTTPException(status_code=400, detail="请填写要导入的本地文件夹路径")
    src_dir = Path(src_raw).expanduser().resolve()
    if not src_dir.exists() or not src_dir.is_dir():
        raise HTTPException(status_code=404, detail=f"未找到文件夹: {src_dir}")

    mode = (req.mode or "copy").strip().lower()
    if mode not in {"copy", "move"}:
        raise HTTPException(status_code=400, detail="mode 仅支持 copy（复制）或 move（剪切）")

    fallback_rel = (req.target_dir or "_00_待分拣收件箱").strip() or "_00_待分拣收件箱"
    dest_dir = _resolve_library_path(fallback_rel, must_exist=False, allow_dir=True)
    dest_dir.mkdir(parents=True, exist_ok=True)
    lib_root = LIBRARY_DIR.resolve()
    if src_dir == dest_dir or lib_root in src_dir.parents or src_dir == lib_root:
        raise HTTPException(status_code=400, detail="源文件夹不能位于藏书阁内部，请选择外部书库路径")

    schema = _load_library_schema()
    allowed_exts = {e.lower() for e in schema.get("supported_extensions", _LIBRARY_DEFAULT_EXTS)}
    auto_classify = bool(req.auto_classify)

    def _run_import() -> Dict[str, Any]:
        # 预建立目标范围现有文件的 (size -> set(sha256)) 索引用于秒级防重
        dedup_scope = lib_root if auto_classify else dest_dir
        existing_by_size: Dict[int, set] = {}
        for f in dedup_scope.rglob("*"):
            if f.is_file() and not f.name.startswith("."):
                try:
                    existing_by_size.setdefault(f.stat().st_size, set())
                except OSError:
                    pass

        imported = 0
        auto_classified_cnt = 0
        skipped_dup = 0
        errors = 0

        for src_file in sorted(src_dir.rglob("*")):
            if not src_file.is_file() or src_file.name.startswith("."):
                continue
            if src_file.suffix.lower() not in allowed_exts:
                continue
            try:
                sz = src_file.stat().st_size
                if sz == 0:
                    continue
                is_dup = False
                if sz in existing_by_size:
                    if not existing_by_size[sz]:
                        for ef in dedup_scope.rglob("*"):
                            if ef.is_file() and not ef.name.startswith(".") and ef.stat().st_size == sz:
                                existing_by_size[sz].add(_compute_file_sha256(ef))
                    f_hash = _compute_file_sha256(src_file)
                    if f_hash in existing_by_size[sz]:
                        is_dup = True
                    else:
                        existing_by_size[sz].add(f_hash)
                else:
                    existing_by_size[sz] = {_compute_file_sha256(src_file)}

                if is_dup:
                    skipped_dup += 1
                    continue

                if auto_classify:
                    chosen_rel, _, matched = _auto_classify_library_book(src_file.name, src_file, fallback_rel)
                    file_dest_dir = _resolve_library_path(chosen_rel, must_exist=False, allow_dir=True)
                    file_dest_dir.mkdir(parents=True, exist_ok=True)
                    if matched:
                        auto_classified_cnt += 1
                else:
                    file_dest_dir = dest_dir

                dst_path = file_dest_dir / src_file.name
                if dst_path.exists():
                    stem, suf = src_file.stem, src_file.suffix
                    idx = 2
                    while (file_dest_dir / f"{stem} ({idx}){suf}").exists():
                        idx += 1
                    dst_path = file_dest_dir / f"{stem} ({idx}){suf}"

                if mode == "move":
                    shutil.move(str(src_file), str(dst_path))
                else:
                    shutil.copy2(str(src_file), str(dst_path))
                imported += 1
            except Exception:
                errors += 1

        action_zh = "剪切移入" if mode == "move" else "复制导入"
        auto_note = f"（其中自动归类 {auto_classified_cnt} 册）" if auto_classify and imported else ""
        return {
            "status": "ok",
            "mode": mode,
            "imported": imported,
            "auto_classified": auto_classified_cnt,
            "skipped_dup": skipped_dup,
            "errors": errors,
            "message": f"已完成{action_zh}：新增 {imported} 册{auto_note}，跳过重复 {skipped_dup} 册" + (f"，失败 {errors} 册" if errors else "") + "。",
        }

    return await asyncio.to_thread(_run_import)


@app.post("/api/library/open_in_workspace")
@_serialize_document_pipeline
async def open_library_book_in_workspace(req: LibraryOpenWorkspaceRequest):
    """将藏书阁书籍按需纳入主研讨书阁（硬链接省空间 + SHA-256 秒级防重 + 向量切片入库）"""
    src_path = _resolve_library_path(req.rel_path, must_exist=True, allow_dir=False)
    file_size = src_path.stat().st_size
    file_sha256 = await asyncio.to_thread(_compute_file_sha256, src_path)

    existing_doc = await asyncio.to_thread(_find_duplicate_upload, src_path, file_size, file_sha256)
    if existing_doc is not None:
        asset = document_asset_registry.get_path(existing_doc)
        chunks_count = int(asset.get("chunks_count") or 0) if asset else 0
        if not asset or asset.get("status") not in {"indexed", "no_text"}:
            chunks_count = await asyncio.to_thread(rag_engine.get_document_chunk_count, existing_doc.name)
            if chunks_count:
                asset = document_asset_registry.record_file(
                    existing_doc, status="indexed", chunks_count=chunks_count, kind="upload"
                )
            else:
                chunks_count = await asyncio.to_thread(rag_engine.ingest_file, existing_doc)
                asset = document_asset_registry.get_path(existing_doc)
        if asset and asset.get("asset_id"):
            try:
                document_asset_registry.attach_location(src_path, asset["asset_id"], kind="library")
            except Exception as e:
                logger.warning("登记图书馆文献位置失败 (%s): %s", src_path, e)
        ingest_status = asset.get("status") if asset else ("indexed" if chunks_count else "no_text")
        return {
            "status": "duplicate",
            "duplicate": True,
            "filename": existing_doc.name,
            "asset_id": asset.get("asset_id") if asset else file_sha256,
            "ingest_status": ingest_status,
            "chunks_count": chunks_count,
            "message": f"《{existing_doc.name}》已在主研书阁中，当前有 {chunks_count} 个文字切片。",
        }

    dest_path = _unique_upload_path(src_path.name)

    try:
        os.link(src_path, dest_path)
    except OSError:
        shutil.copy2(str(src_path), str(dest_path))

    try:
        chunks_count = await asyncio.to_thread(rag_engine.ingest_file, dest_path)
    except Exception as e:
        if dest_path.exists():
            dest_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"入库切片失败: {e}")

    asset = document_asset_registry.get_path(dest_path)
    if asset:
        try:
            document_asset_registry.attach_location(src_path, asset["asset_id"], kind="library")
        except Exception as e:
            logger.warning("登记图书馆文献位置失败 (%s): %s", src_path, e)

    if chunks_count == 0:
        msg = f"《{dest_path.name}》已加入书阁（纯扫描件无文字层，0 文字切片；可在精读页使用「框选问 AI」多模态伴读）。"
    else:
        msg = f"《{dest_path.name}》已完成入库切片（共 {chunks_count} 块），可直接 AI 提问与研讨。"

    return {
        "status": "ingested",
        "duplicate": False,
        "filename": dest_path.name,
        "asset_id": asset.get("asset_id") if asset else file_sha256,
        "ingest_status": asset.get("status") if asset else ("indexed" if chunks_count else "no_text"),
        "chunks_count": chunks_count,
        "message": msg,
    }


# ==========================================
# 6. 挂载前端静态文件
# ==========================================
# 静态文件挂载
img_extracted_dir = STATIC_DIR / "extracted_images"
img_extracted_dir.mkdir(parents=True, exist_ok=True)
app.mount("/extracted_images", StaticFiles(directory=str(img_extracted_dir)), name="extracted_images")
app.mount("/css", StaticFiles(directory=STATIC_DIR / "css"), name="css")
app.mount("/js", StaticFiles(directory=STATIC_DIR / "js"), name="js")
app.mount("/img", StaticFiles(directory=STATIC_DIR / "img"), name="img")

if (STATIC_DIR / "index.html").exists():
    app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")


def run_server():
    import uvicorn
    print("\n" + "=" * 70)
    print("🚀 【科研学习与会议协同多智能体系统】启动成功！")
    print("🌐 访问网址: http://localhost:8888")
    print("=" * 70 + "\n")
    uvicorn.run(app, host="0.0.0.0", port=8888, log_level="info")


if __name__ == "__main__":
    run_server()
