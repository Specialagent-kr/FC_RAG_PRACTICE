"""Pinecone 연결 / 업로드 / 검색 모듈"""
import os
import time
import json
import math
from collections import Counter
from pathlib import Path
from pinecone import Pinecone
from src.config import (
    PINECONE_API_KEY, PINECONE_INDEX_NAME, PINECONE_HYBRID_INDEX_NAME,
    PINECONE_CLOUD, PINECONE_REGION,
    BATCH_SIZE, UPLOAD_WAIT_SECONDS,
    SEARCH_TOP_K, RERANK_TOP_N,
    EMBED_MODEL, EMBED_DIMENSION, EMBED_BATCH_SIZE,
    HYBRID_ALPHA, DATA_CHUNKED_DIR
)


# ──────────────────────────────────────────────
# 클라이언트
# ──────────────────────────────────────────────

def get_pinecone_client() -> Pinecone:
    return Pinecone(api_key=PINECONE_API_KEY)


# ──────────────────────────────────────────────
# BM25 sparse 벡터 유틸리티
# ──────────────────────────────────────────────

def _tokenize(text: str) -> list[str]:
    """간단한 whitespace + 소문자 토크나이저"""
    import re
    return re.findall(r'\w+', text.lower())


def _build_idf(corpus: list[str]) -> dict[str, float]:
    """코퍼스 전체에서 IDF 계산"""
    N = len(corpus)
    df: Counter = Counter()
    for doc in corpus:
        tokens = set(_tokenize(doc))
        df.update(tokens)
    return {term: math.log((N + 1) / (count + 1)) + 1 for term, count in df.items()}


def _bm25_sparse_vector(text: str, idf: dict[str, float], k1: float = 1.5, b: float = 0.75, avg_dl: float = 100.0) -> tuple[list[int], list[float]]:
    """BM25 sparse 벡터 반환 (indices, values)"""
    tokens = _tokenize(text)
    dl = len(tokens)
    tf: Counter = Counter(tokens)

    indices, values = [], []
    for term, freq in tf.items():
        if term not in idf:
            continue
        idf_val = idf[term]
        # BM25 TF 정규화
        tf_norm = (freq * (k1 + 1)) / (freq + k1 * (1 - b + b * dl / avg_dl))
        score = idf_val * tf_norm
        if score > 0:
            # 토큰을 정수 인덱스로 해시
            idx = abs(hash(term)) % (2 ** 31)
            indices.append(idx)
            values.append(score)

    return indices, values


# ──────────────────────────────────────────────
# 인덱스 생성
# ──────────────────────────────────────────────

def create_index_if_not_exists(pc: Pinecone) -> None:
    """기존 dense 인덱스 (integrated embedding) 생성"""
    existing = [idx.name for idx in pc.list_indexes()]
    if PINECONE_INDEX_NAME in existing:
        print(f"인덱스 '{PINECONE_INDEX_NAME}' 이미 존재합니다.")
        return

    print(f"인덱스 '{PINECONE_INDEX_NAME}' 생성 중...")
    pc.create_index_for_model(
        name=PINECONE_INDEX_NAME,
        cloud=PINECONE_CLOUD,
        region=PINECONE_REGION,
        embed={
            'model': EMBED_MODEL,
            'field_map': {'text': 'content'}
        }
    )
    print(f"인덱스 '{PINECONE_INDEX_NAME}' 생성 완료")


def create_hybrid_index_if_not_exists(pc: Pinecone) -> None:
    """하이브리드 인덱스 생성 (dotproduct metric, dimension=1024)"""
    existing = [idx.name for idx in pc.list_indexes()]
    if PINECONE_HYBRID_INDEX_NAME in existing:
        print(f"하이브리드 인덱스 '{PINECONE_HYBRID_INDEX_NAME}' 이미 존재합니다.")
        return

    print(f"하이브리드 인덱스 '{PINECONE_HYBRID_INDEX_NAME}' 생성 중...")
    from pinecone import ServerlessSpec
    pc.create_index(
        name=PINECONE_HYBRID_INDEX_NAME,
        dimension=EMBED_DIMENSION,
        metric='dotproduct',            # sparse 지원 필수 조건
        spec=ServerlessSpec(cloud=PINECONE_CLOUD, region=PINECONE_REGION)
    )
    print(f"하이브리드 인덱스 '{PINECONE_HYBRID_INDEX_NAME}' 생성 완료")


# ──────────────────────────────────────────────
# 업로드
# ──────────────────────────────────────────────

def upload_chunks(chunks: list[dict], pc: Pinecone) -> dict:
    """dense 인덱스에 integrated embedding으로 업로드"""
    index = pc.Index(PINECONE_INDEX_NAME)
    ns_chunks: dict[str, list] = {}
    for chunk in chunks:
        ns = chunk['namespace']
        ns_chunks.setdefault(ns, []).append(chunk)

    stats = {}
    for namespace, ns_chunk_list in ns_chunks.items():
        success = fail = 0
        print(f"\n네임스페이스 '{namespace}' 업로드 중 ({len(ns_chunk_list)}개 청크)...")
        for batch_start in range(0, len(ns_chunk_list), BATCH_SIZE):
            batch = ns_chunk_list[batch_start:batch_start + BATCH_SIZE]
            records = [
                {
                    '_id': f"{namespace}-{c['chunk_index']}-{batch_start}",
                    'content': c['text'],
                    'source': c['filename'],
                    'namespace': namespace,
                    'chunk_index': c['chunk_index']
                }
                for c in batch
            ]
            try:
                index.upsert_records(namespace=namespace, records=records)
                success += len(records)
                print(f"  배치 {batch_start // BATCH_SIZE + 1}: {len(records)}개 업로드 성공")
            except Exception as e:
                fail += len(records)
                print(f"  배치 {batch_start // BATCH_SIZE + 1}: 오류 — {e}")
        stats[namespace] = {'success': success, 'fail': fail}

    print(f"\n전체 업로드 완료. {UPLOAD_WAIT_SECONDS}초 대기 중...")
    time.sleep(UPLOAD_WAIT_SECONDS)
    return stats


def upload_chunks_hybrid(chunks: list[dict], pc: Pinecone, idf: dict[str, float], avg_dl: float) -> dict:
    """하이브리드 인덱스에 dense+sparse 벡터로 업로드"""
    index = pc.Index(PINECONE_HYBRID_INDEX_NAME)
    ns_chunks: dict[str, list] = {}
    for chunk in chunks:
        ns = chunk['namespace']
        ns_chunks.setdefault(ns, []).append(chunk)

    stats = {}
    for namespace, ns_chunk_list in ns_chunks.items():
        success = fail = 0
        print(f"\n[하이브리드] '{namespace}' 업로드 중 ({len(ns_chunk_list)}개 청크)...")

        for batch_start in range(0, len(ns_chunk_list), EMBED_BATCH_SIZE):
            batch = ns_chunk_list[batch_start:batch_start + EMBED_BATCH_SIZE]
            texts = [c['text'] for c in batch]

            # Dense 임베딩 (Pinecone inference API)
            try:
                embed_resp = pc.inference.embed(
                    model=EMBED_MODEL,
                    inputs=texts,
                    parameters={'input_type': 'passage', 'truncate': 'END'}
                )
                dense_vecs = [e.values for e in embed_resp.data]
            except Exception as e:
                fail += len(batch)
                print(f"  임베딩 오류: {e}")
                continue

            # upsert
            vectors = []
            for i, (chunk, dense_vec) in enumerate(zip(batch, dense_vecs)):
                sparse_indices, sparse_values = _bm25_sparse_vector(chunk['text'], idf, avg_dl=avg_dl)
                vec_id = f"{namespace}-{chunk['chunk_index']}-{batch_start}"
                vectors.append({
                    'id': vec_id,
                    'values': dense_vec,
                    'sparse_values': {'indices': sparse_indices, 'values': sparse_values},
                    'metadata': {
                        'content': chunk['text'],
                        'source': chunk['filename'],
                        'namespace': namespace,
                        'chunk_index': chunk['chunk_index']
                    }
                })

            try:
                index.upsert(vectors=vectors, namespace=namespace)
                success += len(vectors)
                print(f"  배치 {batch_start // EMBED_BATCH_SIZE + 1}: {len(vectors)}개 업로드 성공")
            except Exception as e:
                fail += len(vectors)
                print(f"  배치 오류: {e}")

        stats[namespace] = {'success': success, 'fail': fail}

    print(f"\n전체 업로드 완료. {UPLOAD_WAIT_SECONDS}초 대기 중...")
    time.sleep(UPLOAD_WAIT_SECONDS)
    return stats


# ──────────────────────────────────────────────
# 검색
# ──────────────────────────────────────────────

def search_namespace(query: str, namespace: str, pc: Pinecone, top_k: int = SEARCH_TOP_K, top_n: int = RERANK_TOP_N) -> list[dict]:
    """Dense 인덱스 검색 (integrated embedding + BGE 리랭킹)"""
    index = pc.Index(PINECONE_INDEX_NAME)
    results = index.search(
        namespace=namespace,
        query={'top_k': top_k, 'inputs': {'text': query}},
        rerank={
            'model': 'bge-reranker-v2-m3',
            'top_n': top_n,
            'rank_fields': ['content']
        }
    )
    hits = results['result']['hits']
    return [
        {
            'id': hit['_id'],
            'score': hit['_score'],
            'content': hit['fields'].get('content', ''),
            'source': hit['fields'].get('source', ''),
            'namespace': namespace,
            'chunk_index': hit['fields'].get('chunk_index', -1)
        }
        for hit in hits
    ]


def search_namespace_hybrid(
    query: str,
    namespace: str,
    pc: Pinecone,
    idf: dict[str, float],
    avg_dl: float,
    top_k: int = SEARCH_TOP_K,
    top_n: int = RERANK_TOP_N,
    alpha: float = HYBRID_ALPHA
) -> list[dict]:
    """하이브리드 인덱스 검색 (dense+sparse, alpha 가중치 적용, BGE 리랭킹)"""
    index = pc.Index(PINECONE_HYBRID_INDEX_NAME)

    # 쿼리 dense 임베딩
    embed_resp = pc.inference.embed(
        model=EMBED_MODEL,
        inputs=[query],
        parameters={'input_type': 'query', 'truncate': 'END'}
    )
    query_dense = embed_resp.data[0].values

    # 쿼리 sparse 벡터
    sparse_indices, sparse_values = _bm25_sparse_vector(query, idf, avg_dl=avg_dl)

    # alpha 가중치 적용
    scaled_dense = [v * alpha for v in query_dense]
    scaled_sparse_values = [v * (1 - alpha) for v in sparse_values]

    results = index.query(
        namespace=namespace,
        vector=scaled_dense,
        sparse_vector={'indices': sparse_indices, 'values': scaled_sparse_values},
        top_k=top_k,
        include_metadata=True
    )

    hits = results.matches

    # BGE 리랭킹 (pinecone inference rerank)
    if hits:
        passages = [h.metadata.get('content', '') for h in hits]
        try:
            rerank_resp = pc.inference.rerank(
                model='bge-reranker-v2-m3',
                query=query,
                documents=passages,
                top_n=top_n,
                return_documents=False
            )
            reranked = sorted(rerank_resp.data, key=lambda x: x.score, reverse=True)[:top_n]
            hits = [hits[r.index] for r in reranked]
            scores = [r.score for r in reranked]
        except Exception:
            # 리랭킹 실패 시 원본 순서 사용
            hits = hits[:top_n]
            scores = [h.score for h in hits]
    else:
        scores = []

    return [
        {
            'id': hit.id,
            'score': score,
            'content': hit.metadata.get('content', ''),
            'source': hit.metadata.get('source', ''),
            'namespace': namespace,
            'chunk_index': hit.metadata.get('chunk_index', -1)
        }
        for hit, score in zip(hits, scores)
    ]


# ──────────────────────────────────────────────
# 통계
# ──────────────────────────────────────────────

def get_index_stats(pc: Pinecone, hybrid: bool = False) -> dict:
    name = PINECONE_HYBRID_INDEX_NAME if hybrid else PINECONE_INDEX_NAME
    index = pc.Index(name)
    return index.describe_index_stats()


# ──────────────────────────────────────────────
# 로컬 데이터 로드
# ──────────────────────────────────────────────

def load_all_chunks(chunked_dir: Path = DATA_CHUNKED_DIR) -> list[dict]:
    all_chunks_path = chunked_dir / '_all_chunks.json'
    if all_chunks_path.exists():
        with open(all_chunks_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    all_chunks = []
    for json_path in sorted(chunked_dir.glob('*_chunks.json')):
        with open(json_path, 'r', encoding='utf-8') as f:
            all_chunks.extend(json.load(f))
    return all_chunks


def build_bm25_stats(chunks: list[dict]) -> tuple[dict[str, float], float]:
    """전체 청크에서 IDF와 평균 문서 길이 계산"""
    corpus = [c['text'] for c in chunks]
    idf = _build_idf(corpus)
    avg_dl = sum(len(_tokenize(t)) for t in corpus) / max(len(corpus), 1)
    return idf, avg_dl
