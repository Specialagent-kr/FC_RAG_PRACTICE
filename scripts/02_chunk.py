"""문서 청킹 스크립트 — 실행: python scripts/02_chunk.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.chunker import chunk_all_documents

if __name__ == '__main__':
    print("=" * 60)
    print("Phase 1-2: 문서 청킹 시작")
    print("=" * 60)

    print("\n청킹 진행 중...")
    namespace_stats = chunk_all_documents()

    print("\n" + "=" * 60)
    print("청킹 결과 요약 (네임스페이스별)")
    print("=" * 60)
    print(f"{'네임스페이스':<25} {'청크 수':>10}")
    print("-" * 37)

    total_chunks = 0
    for namespace, count in sorted(namespace_stats.items()):
        print(f"{namespace:<25} {count:>10,}")
        total_chunks += count

    print("-" * 37)
    print(f"{'합계':<25} {total_chunks:>10,}")
    print("\n문서 청킹 완료! data/chunked/ 폴더를 확인하세요.")
