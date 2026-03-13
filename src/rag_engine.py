"""RAG 파이프라인 통합 — 멀티 네임스페이스 병렬 검색 (하이브리드 지원)"""
import asyncio
from pinecone import Pinecone
from src.config import PINECONE_API_KEY, MULTI_NS_TOP_N
from src.pinecone_client import (
    search_namespace, search_namespace_hybrid,
    get_pinecone_client
)
from src.gemini_client import translate_to_korean, generate_answer

NAMESPACES = ['korean-terms', 'technical-guides', 'business-reports']

# BM25 통계 (하이브리드 검색 시 사용, 재인덱싱 후 로드)
_idf: dict = {}
_avg_dl: float = 100.0


def set_bm25_stats(idf: dict, avg_dl: float) -> None:
    """서버 시작 시 BM25 통계 주입"""
    global _idf, _avg_dl
    _idf = idf
    _avg_dl = avg_dl


def is_hybrid_ready() -> bool:
    """하이브리드 인덱스 사용 가능 여부"""
    return bool(_idf)


async def search_single_namespace(query: str, namespace: str, pc: Pinecone, use_hybrid: bool = False) -> list[dict]:
    """단일 네임스페이스 비동기 검색 (dense 또는 하이브리드)"""
    loop = asyncio.get_event_loop()
    try:
        if use_hybrid and is_hybrid_ready():
            fn = lambda: search_namespace_hybrid(query, namespace, pc, _idf, _avg_dl)
        else:
            fn = lambda: search_namespace(query, namespace, pc)
        return await loop.run_in_executor(None, fn)
    except Exception as e:
        print(f"  네임스페이스 '{namespace}' 검색 오류: {e}")
        return []


def _merge_and_dedupe(results_per_ns: list[list[dict]], top_n: int) -> list[dict]:
    """네임스페이스별 결과 병합 + 점수순 정렬 + 중복 제거"""
    all_results = [r for ns_results in results_per_ns for r in ns_results]
    all_results.sort(key=lambda x: x['score'], reverse=True)
    seen, unique = set(), []
    for r in all_results:
        fp = r['content'][:200]
        if fp not in seen:
            seen.add(fp)
            unique.append(r)
    return unique[:top_n]


async def multi_namespace_search(query: str, top_n: int = MULTI_NS_TOP_N, pc: Pinecone = None, use_hybrid: bool = False) -> list[dict]:
    """3개 네임스페이스를 병렬 검색 후 병합 + 중복 제거"""
    if pc is None:
        pc = get_pinecone_client()
    tasks = [search_single_namespace(query, ns, pc, use_hybrid) for ns in NAMESPACES]
    results_per_ns = await asyncio.gather(*tasks)
    return _merge_and_dedupe(results_per_ns, top_n)


async def single_namespace_search(query: str, namespace: str, top_n: int = MULTI_NS_TOP_N, pc: Pinecone = None, use_hybrid: bool = False) -> list[dict]:
    """단일 네임스페이스 검색"""
    if pc is None:
        pc = get_pinecone_client()
    results = await search_single_namespace(query, namespace, pc, use_hybrid)
    results.sort(key=lambda x: x['score'], reverse=True)
    return results[:top_n]


async def rag_query(query: str, namespace: str = None, top_k: int = 5, gen_answer: bool = True, pc: Pinecone = None, use_hybrid: bool = None) -> dict:
    """RAG 전체 파이프라인: 검색 + 번역 + 답변 생성

    use_hybrid=None  → 하이브리드 인덱스 준비되면 자동 사용, 아니면 dense
    use_hybrid=True  → 강제 하이브리드
    use_hybrid=False → 강제 dense
    """
    import time
    start_time = time.time()

    if pc is None:
        pc = get_pinecone_client()

    # 하이브리드 사용 여부 결정
    if use_hybrid is None:
        use_hybrid = is_hybrid_ready()

    # 쿼리 번역 (영문이면 한국어로)
    translated_query = await translate_to_korean(query)

    # 검색
    if namespace and namespace in NAMESPACES:
        results = await single_namespace_search(translated_query, namespace, top_k, pc, use_hybrid)
    else:
        results = await multi_namespace_search(translated_query, top_k, pc, use_hybrid)

    # AI 답변 생성
    answer = None
    if gen_answer and results:
        contexts = [r['content'] for r in results]
        answer = await generate_answer(translated_query, contexts)

    elapsed_ms = int((time.time() - start_time) * 1000)
    avg_score = sum(r['score'] for r in results) / len(results) if results else 0

    return {
        'query': query,
        'translated_query': translated_query,
        'results': results,
        'answer': answer,
        'search_mode': 'hybrid' if use_hybrid else 'dense',
        'stats': {
            'total': len(results),
            'avg_score': round(avg_score, 4),
            'search_time_ms': elapsed_ms
        }
    }
