"""하이브리드 인덱스 생성 스크립트 — 실행: python scripts/04_reindex_hybrid.py"""
import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import validate_config, DATA_CHUNKED_DIR
from src.pinecone_client import (
    get_pinecone_client,
    create_hybrid_index_if_not_exists,
    upload_chunks_hybrid,
    load_all_chunks,
    build_bm25_stats,
    get_index_stats
)

BM25_STATS_PATH = DATA_CHUNKED_DIR / '_bm25_stats.json'


def save_bm25_stats(idf: dict, avg_dl: float) -> None:
    BM25_STATS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(BM25_STATS_PATH, 'w', encoding='utf-8') as f:
        json.dump({'idf': idf, 'avg_dl': avg_dl}, f, ensure_ascii=False)
    print(f"BM25 통계 저장 완료: {BM25_STATS_PATH}")


if __name__ == '__main__':
    print("=" * 60)
    print("하이브리드 인덱스 생성 시작")
    print("=" * 60)

    try:
        validate_config()
    except ValueError as e:
        print(f"\n[오류] {e}")
        sys.exit(1)

    pc = get_pinecone_client()

    # 1. 하이브리드 인덱스 생성
    create_hybrid_index_if_not_exists(pc)

    # 2. 청크 로드
    chunks = load_all_chunks()
    if not chunks:
        print("\n[오류] 청킹된 데이터가 없습니다. scripts/02_chunk.py를 먼저 실행하세요.")
        sys.exit(1)
    print(f"\n총 {len(chunks):,}개 청크 로드 완료")

    # 3. BM25 통계 계산
    print("BM25 IDF 계산 중...")
    idf, avg_dl = build_bm25_stats(chunks)
    print(f"  어휘 크기: {len(idf):,}개 토큰, 평균 문서 길이: {avg_dl:.1f} 토큰")
    save_bm25_stats(idf, avg_dl)

    # 4. 하이브리드 업로드 (dense + sparse)
    print("\n하이브리드 업로드 시작 (dense + BM25 sparse)...")
    upload_stats = upload_chunks_hybrid(chunks, pc, idf, avg_dl)

    # 5. 결과 출력
    print("\n" + "=" * 60)
    print("업로드 결과 (네임스페이스별)")
    print("=" * 60)
    print(f"{'네임스페이스':<25} {'성공':>8} {'실패':>8} {'성공률':>8}")
    print("-" * 52)
    for namespace, stat in sorted(upload_stats.items()):
        total = stat['success'] + stat['fail']
        rate = (stat['success'] / total * 100) if total > 0 else 0
        print(f"{namespace:<25} {stat['success']:>8,} {stat['fail']:>8,} {rate:>7.1f}%")

    # 6. 인덱스 통계
    print("\n인덱스 통계 조회 중...")
    try:
        stats = get_index_stats(pc, hybrid=True)
        ns_stats = stats.get('namespaces', {})
        for ns, ns_stat in ns_stats.items():
            cnt = ns_stat.get('vector_count', 0) if isinstance(ns_stat, dict) else 0
            print(f"  {ns}: {cnt:,}개 벡터")
        print(f"  합계: {stats.get('total_vector_count', 0):,}개 벡터")
    except Exception as e:
        print(f"  통계 조회 오류: {e}")

    print("\n하이브리드 인덱스 생성 완료!")
    print("서버를 재시작하면 하이브리드 검색이 자동으로 활성화됩니다.")
