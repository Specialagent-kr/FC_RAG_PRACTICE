"""Pinecone 업로드 스크립트 — 실행: python scripts/03_upload.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import validate_config
from src.pinecone_client import (
    get_pinecone_client, create_index_if_not_exists,
    upload_chunks, load_all_chunks, get_index_stats
)

if __name__ == '__main__':
    print("=" * 60)
    print("Phase 1-3: Pinecone 업로드 시작")
    print("=" * 60)

    # 환경변수 검증
    try:
        validate_config()
    except ValueError as e:
        print(f"\n[오류] {e}")
        print(".env 파일에 실제 API 키를 입력해주세요.")
        sys.exit(1)

    # Pinecone 클라이언트 초기화
    pc = get_pinecone_client()

    # 인덱스 생성
    create_index_if_not_exists(pc)

    # 청크 로드
    chunks = load_all_chunks()
    if not chunks:
        print("\n[오류] 청킹된 데이터가 없습니다. scripts/02_chunk.py를 먼저 실행하세요.")
        sys.exit(1)

    print(f"\n총 {len(chunks):,}개 청크를 업로드합니다.")

    # 업로드
    upload_stats = upload_chunks(chunks, pc)

    # 결과 출력
    print("\n" + "=" * 60)
    print("업로드 결과 요약 (네임스페이스별)")
    print("=" * 60)
    print(f"{'네임스페이스':<25} {'성공':>8} {'실패':>8} {'성공률':>8}")
    print("-" * 52)

    for namespace, stat in sorted(upload_stats.items()):
        total = stat['success'] + stat['fail']
        rate = (stat['success'] / total * 100) if total > 0 else 0
        print(f"{namespace:<25} {stat['success']:>8,} {stat['fail']:>8,} {rate:>7.1f}%")

    # 인덱스 통계 조회
    print("\n인덱스 통계 조회 중...")
    try:
        stats = get_index_stats(pc)
        print(f"\nPinecone 인덱스 통계:")
        ns_stats = stats.get('namespaces', {})
        for ns, ns_stat in ns_stats.items():
            print(f"  {ns}: {ns_stat.get('vector_count', 0):,}개 벡터")
        total_vectors = stats.get('total_vector_count', 0)
        print(f"  합계: {total_vectors:,}개 벡터")
    except Exception as e:
        print(f"  통계 조회 오류: {e}")

    print("\n업로드 완료! Pinecone 콘솔(app.pinecone.io)에서 벡터 수를 확인하세요.")
