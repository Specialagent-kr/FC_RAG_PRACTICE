"""FastAPI 서버 진입점"""
import asyncio
import json
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from pathlib import Path

from src.config import PINECONE_INDEX_NAME, DATA_CHUNKED_DIR
from src.pinecone_client import get_pinecone_client, get_index_stats
from src.rag_engine import rag_query, NAMESPACES, set_bm25_stats, is_hybrid_ready
from src.gemini_client import check_gemini_connection

BM25_STATS_PATH = DATA_CHUNKED_DIR / '_bm25_stats.json'

# 전역 Pinecone 클라이언트 (재사용)
_pc = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _pc
    _pc = get_pinecone_client()

    # BM25 통계 로드 (하이브리드 인덱스가 준비된 경우)
    if BM25_STATS_PATH.exists():
        with open(BM25_STATS_PATH, 'r', encoding='utf-8') as f:
            bm25 = json.load(f)
        set_bm25_stats(bm25['idf'], bm25['avg_dl'])
        print(f"[서버] 하이브리드 검색 활성화 (어휘: {len(bm25['idf']):,}개 토큰)")
    else:
        print("[서버] BM25 통계 없음 — dense 검색 모드로 시작")
        print("[서버] 하이브리드 활성화: python scripts/04_reindex_hybrid.py 실행 후 재시작")

    yield
    _pc = None


app = FastAPI(
    title="RAG 기반 AI 용어 검색 챗봇",
    version="1.0.0",
    lifespan=lifespan
)

# CORS 전체 허용
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 정적 파일 (public/)
PUBLIC_DIR = Path(__file__).parent / "public"
app.mount("/static", StaticFiles(directory=str(PUBLIC_DIR)), name="static")


# --- 요청/응답 모델 ---

class SearchRequest(BaseModel):
    query: str
    namespace: str | None = None
    top_k: int = 5
    generate_answer: bool = True
    use_hybrid: bool | None = None  # None=자동, True=강제 하이브리드, False=강제 dense


# --- 엔드포인트 ---

@app.get("/")
async def root():
    return FileResponse(str(PUBLIC_DIR / "index.html"))


@app.post("/api/search")
async def search(req: SearchRequest):
    """검색 + 번역 + AI 답변 생성"""
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="질문을 입력해주세요.")

    namespace = req.namespace if req.namespace in NAMESPACES else None

    try:
        result = await asyncio.wait_for(
            rag_query(
                query=req.query,
                namespace=namespace,
                top_k=req.top_k,
                gen_answer=req.generate_answer,
                pc=_pc,
                use_hybrid=req.use_hybrid
            ),
            timeout=120
        )
        return result
    except asyncio.TimeoutError:
        raise HTTPException(status_code=504, detail="검색 시간 초과 (120초)")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/health")
async def health():
    """Pinecone·Gemini 연결 상태 확인"""
    pinecone_ok = False
    gemini_ok = False

    try:
        get_index_stats(_pc)
        pinecone_ok = True
    except Exception:
        pass

    try:
        loop = asyncio.get_event_loop()
        gemini_ok = await loop.run_in_executor(None, check_gemini_connection)
    except Exception:
        pass

    status = "healthy" if (pinecone_ok and gemini_ok) else "degraded"
    return {
        "status": status,
        "pinecone": "ok" if pinecone_ok else "error",
        "gemini": "ok" if gemini_ok else "error",
        "search_mode": "hybrid" if is_hybrid_ready() else "dense"
    }


@app.get("/api/stats")
async def stats():
    """네임스페이스별 벡터 수 조회"""
    try:
        index_stats = get_index_stats(_pc)
        ns_stats = index_stats.get('namespaces', {})
        result = {}
        for ns in NAMESPACES:
            ns_data = ns_stats.get(ns, {})
            result[ns] = ns_data.get('vector_count', 0)
        result['total'] = index_stats.get('total_vector_count', 0)
        result['search_mode'] = 'hybrid' if is_hybrid_ready() else 'dense'
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
