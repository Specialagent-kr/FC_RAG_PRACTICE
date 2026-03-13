"""PDF 파싱 스크립트 — 실행: python scripts/01_parse.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.pdf_parser import parse_all_pdfs

if __name__ == '__main__':
    print("=" * 60)
    print("Phase 1-1: PDF 파싱 시작")
    print("=" * 60)

    results = parse_all_pdfs()

    print("\n" + "=" * 60)
    print("파싱 결과 요약")
    print("=" * 60)
    print(f"{'파일명':<50} {'페이지':>6} {'글자 수':>10}")
    print("-" * 70)

    total_pages = 0
    total_chars = 0
    for r in results:
        if 'error' in r:
            print(f"{r['filename']:<50} {'오류':>6} {r['error']:>10}")
        else:
            print(f"{r['filename']:<50} {r['total_pages']:>6} {r['total_chars']:>10,}")
            total_pages += r['total_pages']
            total_chars += r['total_chars']

    print("-" * 70)
    print(f"{'합계':<50} {total_pages:>6} {total_chars:>10,}")
    print("\nPDF 파싱 완료! data/parsed/ 폴더를 확인하세요.")
