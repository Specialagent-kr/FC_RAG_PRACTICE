"""PDF 파싱 모듈 — PyMuPDF(fitz) 사용"""
import json
import fitz  # PyMuPDF
from pathlib import Path
from src.config import DATA_RAW_DIR, DATA_PARSED_DIR


def parse_pdf(pdf_path: Path) -> dict:
    """PDF 파일을 파싱해서 딕셔너리로 반환"""
    doc = fitz.open(str(pdf_path))
    pages = []
    total_chars = 0

    for page_num in range(len(doc)):
        page = doc[page_num]
        text = page.get_text()
        pages.append({
            'page_number': page_num + 1,
            'text': text,
            'char_count': len(text)
        })
        total_chars += len(text)

    doc.close()

    return {
        'filename': pdf_path.name,
        'filepath': str(pdf_path),
        'total_pages': len(pages),
        'total_chars': total_chars,
        'pages': pages
    }


def parse_all_pdfs(raw_dir: Path = DATA_RAW_DIR, parsed_dir: Path = DATA_PARSED_DIR) -> list[dict]:
    """data/raw/의 모든 PDF를 파싱해서 data/parsed/에 JSON으로 저장"""
    parsed_dir.mkdir(parents=True, exist_ok=True)
    results = []

    pdf_files = list(raw_dir.glob('*.pdf'))
    if not pdf_files:
        print(f"PDF 파일을 찾을 수 없습니다: {raw_dir}")
        return results

    for pdf_path in sorted(pdf_files):
        print(f"파싱 중: {pdf_path.name}")
        try:
            data = parse_pdf(pdf_path)

            # JSON 파일명: 한글/특수문자를 안전하게 처리
            safe_name = pdf_path.stem.encode('ascii', 'ignore').decode('ascii')
            if not safe_name:
                safe_name = f"doc_{len(results)}"
            output_path = parsed_dir / f"{safe_name}.json"

            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)

            results.append({
                'filename': pdf_path.name,
                'total_pages': data['total_pages'],
                'total_chars': data['total_chars'],
                'output': str(output_path)
            })
        except Exception as e:
            print(f"  오류 발생: {e}")
            results.append({
                'filename': pdf_path.name,
                'error': str(e)
            })

    return results
