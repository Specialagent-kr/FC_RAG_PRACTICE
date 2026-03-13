"""환경변수 로드 및 상수 정의"""
import os
import pathlib
from dotenv import load_dotenv

# .env 파일 로드 (프로젝트 루트 기준 절대 경로)
_ROOT = pathlib.Path(__file__).parent.parent
load_dotenv(dotenv_path=_ROOT / '.env', override=True)

# Pinecone 설정
PINECONE_API_KEY = os.getenv('PINECONE_API_KEY')
PINECONE_INDEX_NAME = os.getenv('PINECONE_INDEX_NAME', 'ai-terminology-rag')
PINECONE_HYBRID_INDEX_NAME = os.getenv('PINECONE_HYBRID_INDEX_NAME', 'ai-terminology-rag-hybrid')
PINECONE_CLOUD = os.getenv('PINECONE_CLOUD', 'aws')
PINECONE_REGION = os.getenv('PINECONE_REGION', 'us-east-1')

# 임베딩 설정
EMBED_MODEL = 'llama-text-embed-v2'
EMBED_DIMENSION = 1024
EMBED_BATCH_SIZE = 96  # inference API 배치 크기

# 하이브리드 검색 alpha (1.0=dense only, 0.0=sparse only, 0.7=권장)
HYBRID_ALPHA = 0.7

# Gemini 설정
GEMINI_API_KEY = os.getenv('GEMINI_API_KEY')
GEMINI_MODEL = 'gemini-2.5-flash'

# 청킹 설정 (네임스페이스별)
CHUNK_CONFIG = {
    'korean-terms': {'chunk_size': 400, 'chunk_overlap': 150},
    'technical-guides': {'chunk_size': 750, 'chunk_overlap': 150},
    'business-reports': {'chunk_size': 1000, 'chunk_overlap': 200},
    'default': {'chunk_size': 750, 'chunk_overlap': 150},
}

# 파일명 키워드 → 네임스페이스 매핑
NAMESPACE_KEYWORDS = {
    'korean-terms': ['용어', 'glossary', '핵심용어'],
    'technical-guides': ['guide', 'technical', 'agent', 'startup'],
    'business-reports': ['report', 'trend', 'future', 'perspectives'],
}

# 업로드 설정
BATCH_SIZE = 96
UPLOAD_WAIT_SECONDS = 10

# 검색 설정
SEARCH_TOP_K = 20
RERANK_TOP_N = 5
MULTI_NS_TOP_N = 10

# 경로 설정
BASE_DIR = _ROOT
DATA_RAW_DIR = BASE_DIR / 'data' / 'raw'
DATA_PARSED_DIR = BASE_DIR / 'data' / 'parsed'
DATA_CHUNKED_DIR = BASE_DIR / 'data' / 'chunked'

# 설정 검증
def validate_config():
    missing = []
    if not PINECONE_API_KEY or PINECONE_API_KEY == 'your_pinecone_api_key':
        missing.append('PINECONE_API_KEY')
    if not GEMINI_API_KEY or GEMINI_API_KEY == 'your_gemini_api_key':
        missing.append('GEMINI_API_KEY')
    if missing:
        raise ValueError(f"다음 환경변수가 설정되지 않았습니다: {', '.join(missing)}")
    return True


if __name__ == '__main__':
    print(f"PINECONE_INDEX_NAME: {PINECONE_INDEX_NAME}")
    print(f"PINECONE_CLOUD: {PINECONE_CLOUD}")
    print(f"PINECONE_REGION: {PINECONE_REGION}")
    print(f"GEMINI_MODEL: {GEMINI_MODEL}")
    print(f"BASE_DIR: {BASE_DIR}")
    print('환경변수 로드 OK')
