"""문서 청킹 모듈 — LangChain RecursiveCharacterTextSplitter 사용"""
import json
import re
from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter
from src.config import (
    DATA_PARSED_DIR, DATA_CHUNKED_DIR,
    CHUNK_CONFIG, NAMESPACE_KEYWORDS
)


def detect_namespace(filename: str) -> str:
    """파일명 키워드로 네임스페이스를 자동 분류"""
    filename_lower = filename.lower()

    for namespace, keywords in NAMESPACE_KEYWORDS.items():
        for keyword in keywords:
            if keyword.lower() in filename_lower:
                return namespace

    # 한글 파일명 감지 (ord > 127인 문자가 많으면 한글 파일)
    korean_chars = sum(1 for c in filename if ord(c) > 127)
    if korean_chars > 3:
        return 'korean-terms'

    return 'default'


def chunk_document(parsed_data: dict) -> list[dict]:
    """파싱된 문서를 청킹해서 청크 리스트로 반환"""
    filename = parsed_data['filename']
    namespace = detect_namespace(filename)
    config = CHUNK_CONFIG.get(namespace, CHUNK_CONFIG['default'])

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config['chunk_size'],
        chunk_overlap=config['chunk_overlap'],
        length_function=len,
    )

    # 전체 텍스트를 페이지 구분자로 합침
    full_text = '\n\n'.join(
        page['text'] for page in parsed_data['pages']
        if page['text'].strip()
    )

    chunks = splitter.split_text(full_text)

    return [
        {
            'namespace': namespace,
            'filename': filename,
            'chunk_index': i,
            'text': chunk,
            'char_count': len(chunk)
        }
        for i, chunk in enumerate(chunks)
        if chunk.strip()
    ]


def chunk_all_documents(parsed_dir: Path = DATA_PARSED_DIR, chunked_dir: Path = DATA_CHUNKED_DIR) -> dict:
    """data/parsed/의 모든 JSON을 청킹해서 data/chunked/에 저장"""
    chunked_dir.mkdir(parents=True, exist_ok=True)

    # 네임스페이스별 청크 수 통계
    namespace_stats = {}
    all_chunks = []

    json_files = list(parsed_dir.glob('*.json'))
    if not json_files:
        print(f"파싱된 JSON 파일을 찾을 수 없습니다: {parsed_dir}")
        return namespace_stats

    for json_path in sorted(json_files):
        with open(json_path, 'r', encoding='utf-8') as f:
            parsed_data = json.load(f)

        chunks = chunk_document(parsed_data)
        namespace = chunks[0]['namespace'] if chunks else 'default'

        # 청킹 결과 저장
        output_path = chunked_dir / f"{json_path.stem}_chunks.json"
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(chunks, f, ensure_ascii=False, indent=2)

        # 통계 업데이트
        namespace_stats[namespace] = namespace_stats.get(namespace, 0) + len(chunks)
        all_chunks.extend(chunks)

        print(f"  {parsed_data['filename']}: {len(chunks)}개 청크 → {namespace}")

    # 전체 청킹 결과 저장
    all_chunks_path = chunked_dir / '_all_chunks.json'
    with open(all_chunks_path, 'w', encoding='utf-8') as f:
        json.dump(all_chunks, f, ensure_ascii=False, indent=2)

    return namespace_stats
