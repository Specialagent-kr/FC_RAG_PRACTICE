# RAG 기반 AI 용어 검색 챗봇 — 프로젝트 계획서

---

## 프로젝트 개요

아래 사양으로 RAG 기반 AI 용어 검색 챗봇을 처음부터 끝까지 구축해줘.
각 Phase가 완료될 때마다 실행 결과를 보여주고, 다음 단계로 넘어가기 전에 확인해줘.

| 항목 | 내용 |
|---|---|
| **목적** | AI 관련 PDF 문서를 벡터 DB에 인덱싱하고, 자연어 질문에 답하는 RAG 챗봇 구축 |
| **핵심 기술** | Pinecone · LangChain · Gemini API · Python FastAPI |
| **입력 데이터** | `data/raw/` 폴더의 AI 관련 PDF 문서들 |
| **최종 결과물** | `http://localhost:8000`에서 실행되는 웹 챗봇 |

---

## 기술 스택

| 레이어 | 기술 | 비고 |
|---|---|---|
| Vector DB | Pinecone | integrated embedding, `llama-text-embed-v2` 모델 |
| 문서 청킹 | LangChain `RecursiveCharacterTextSplitter` | |
| LLM | Google Gemini API (`gemini-2.0-flash`) | 번역 + 답변 생성 |
| Backend | Python 3.11+ · FastAPI · uvicorn | |
| Frontend | Vanilla HTML/CSS/JavaScript | 단일 `index.html` |
| 환경 변수 | python-dotenv | `.env` 파일 |

---

## 디렉토리 구조

아래 구조를 정확히 따라서 파일을 생성해줘.

```
project-root/
├── .env                    # API 키 (gitignore 필수)
├── .gitignore
├── requirements.txt
├── main.py                 # FastAPI 진입점
├── data/
│   ├── raw/                # 원본 PDF
│   ├── parsed/             # 파싱된 JSON
│   └── chunked/            # 청킹된 JSON
├── src/
│   ├── config.py           # 환경변수 로드 및 상수
│   ├── pdf_parser.py       # PDF 파싱 (PyMuPDF 사용)
│   ├── chunker.py          # 문서 청킹
│   ├── pinecone_client.py  # Pinecone 연결/업로드/검색
│   ├── rag_engine.py       # RAG 파이프라인 통합
│   └── gemini_client.py    # Gemini 번역 + 답변 생성
├── scripts/
│   ├── 01_parse.py
│   ├── 02_chunk.py
│   ├── 03_upload.py
│   └── test_search.py
└── public/
    └── index.html
```

---

## Phase 0. 환경 설정

### requirements.txt

아래 내용으로 `requirements.txt`를 생성하고 `pip install -r requirements.txt`를 실행해줘.

```
pinecone>=6.0.0
langchain-text-splitters>=0.3.0
google-generativeai>=0.8.0
fastapi>=0.115.0
uvicorn[standard]>=0.32.0
python-dotenv>=1.0.0
pymupdf>=1.24.0
httpx>=0.27.0
python-multipart>=0.0.12
```

### .env 파일

아래 형식으로 `.env`를 생성해줘. (실제 키는 내가 직접 입력할게)

```
PINECONE_API_KEY=your_pinecone_api_key
GEMINI_API_KEY=your_gemini_api_key
PINECONE_INDEX_NAME=ai-terminology-rag
PINECONE_CLOUD=aws
PINECONE_REGION=us-east-1
```

**완료 확인**: `python -c "from src.config import *; print('환경변수 로드 OK')"` 실행해서 확인해줘.

---

## Phase 1. 데이터 파이프라인

### 1-1. PDF 파싱 (`src/pdf_parser.py`)

PyMuPDF(`fitz`)로 `data/raw/`의 PDF를 파싱해서 `data/parsed/`에 JSON으로 저장해줘.
파싱 완료 후 `scripts/01_parse.py`를 실행해서 파일별 페이지 수와 추출 글자 수를 출력해줘.

### 1-2. 문서 청킹 (`src/chunker.py`)

파일명 키워드로 네임스페이스를 자동 분류하고, 아래 전략으로 청킹해줘.

| 네임스페이스 | 분류 기준 (파일명 키워드) | 청크 크기 | 오버랩 |
|---|---|---|---|
| `korean-terms` | 한글 파일명, "용어", "glossary" | 400 tokens | 150 |
| `technical-guides` | "guide", "technical", "agent" | 750 tokens | 150 |
| `business-reports` | "report", "trend", "future" | 1000 tokens | 200 |
| (기본값) | 위 조건 미해당 | 750 tokens | 150 |

청킹 완료 후 `scripts/02_chunk.py`를 실행해서 네임스페이스별 청크 수를 출력해줘.

### 1-3. Pinecone 업로드 (`src/pinecone_client.py`)

아래 코드 패턴을 정확히 따라서 구현해줘.

**인덱스 생성**

```python
from pinecone import Pinecone

pc = Pinecone(api_key=os.getenv('PINECONE_API_KEY'))

pc.create_index_for_model(
    name=INDEX_NAME,
    cloud='aws',
    region='us-east-1',
    embed={
        'model': 'llama-text-embed-v2',
        'field_map': {'text': 'content'}  # 반드시 'content' 필드 지정
    }
)
```

**업로드 레코드 포맷** — `_id`는 반드시 ASCII만 사용 (한글/특수문자 금지)

```python
record = {
    '_id': f'{namespace}-{index}',  # 한글, ★ 등 특수문자 절대 금지
    'content': chunk_text,           # field_map의 'content'와 반드시 일치
    'source': filename,
    'namespace': namespace,
    'chunk_index': index
}
```

**배치 업로드** — 배치 크기 96개 이하, 완료 후 10초 대기

```python
BATCH_SIZE = 96
# 전체 업로드 완료 후
import time
time.sleep(10)  # 인덱싱 반영 대기
```

**검색** — `query()` 사용 금지, `search()` 사용

```python
results = index.search(
    namespace=namespace,
    query={'top_k': 20, 'inputs': {'text': query}},
    rerank={
        'model': 'bge-reranker-v2-m3',
        'top_n': 5,
        'rank_fields': ['content']
    }
)
hits = results['result']['hits']  # results.matches 아님
```

`scripts/03_upload.py`를 실행하고 네임스페이스별 업로드 성공률을 출력해줘.

> **업로드 후 Pinecone 콘솔(app.pinecone.io)에서 벡터 수를 직접 확인해야 해. 0이면 업로드 실패야.**

---

## Phase 2. RAG 검색 엔진

### 2-1. Gemini 클라이언트 (`src/gemini_client.py`)

번역과 답변 생성 모두 아래 패턴으로 구현해줘. Gemini SDK는 동기 방식이므로 FastAPI의 async와 충돌하지 않도록 `run_in_executor`로 감싸줘.

```python
import google.generativeai as genai
import asyncio
from concurrent.futures import ThreadPoolExecutor

genai.configure(api_key=os.getenv('GEMINI_API_KEY'))
model = genai.GenerativeModel('gemini-2.0-flash')
executor = ThreadPoolExecutor()

async def translate_to_korean(text: str) -> str:
    # 영문일 때만 번역 (불필요한 API 호출 방지)
    if not any(ord(c) > 127 for c in text[:50]):
        def _call():
            return model.generate_content(
                f'다음 텍스트를 자연스러운 한국어로 번역해. 번역문만 출력:\n{text}'
            ).text
        return await asyncio.get_event_loop().run_in_executor(executor, _call)
    return text

async def generate_answer(query: str, contexts: list[str]) -> str:
    context_text = '\n\n'.join(contexts[:5])
    def _call():
        prompt = f"""다음 컨텍스트를 바탕으로 질문에 답해줘.

컨텍스트:
{context_text}

질문: {query}

답변은 한국어로 3~5문장으로 작성해. 컨텍스트에 없는 내용은 추측하지 마."""
        return model.generate_content(prompt).text
    return await asyncio.get_event_loop().run_in_executor(executor, _call)
```

### 2-2. RAG 엔진 (`src/rag_engine.py`)

namespace가 null이면 3개 네임스페이스를 병렬 검색 후 아래 순서로 처리해줘.

1. 3개 네임스페이스 병렬 검색 (각 topK=20, BGE reranking top_n=5)
2. 결과 병합 후 점수순 정렬
3. 중복 제거 — `content` 앞 200자를 fingerprint로 사용
4. 상위 10개 반환

```python
async def multi_namespace_search(query: str, top_n: int = 10):
    namespaces = ['korean-terms', 'technical-guides', 'business-reports']
    tasks = [search_single_namespace(query, ns) for ns in namespaces]
    results_per_ns = await asyncio.gather(*tasks)

    all_results = [r for ns_results in results_per_ns for r in ns_results]
    all_results.sort(key=lambda x: x['score'], reverse=True)

    seen, unique = set(), []
    for r in all_results:
        fp = r['content'][:200]
        if fp not in seen:
            seen.add(fp)
            unique.append(r)
    return unique[:top_n]
```

`scripts/test_search.py`로 샘플 쿼리 3개를 실행해서 검색 결과가 정상 반환되는지 확인해줘.

---

## Phase 3. API 서버 및 웹 UI

### 3-1. FastAPI 서버 (`main.py`)

아래 엔드포인트를 구현해줘. 모든 핸들러는 `async def`, CORS는 전체 허용, timeout은 120초로 설정해줘.

| 메서드 | 경로 | 설명 |
|---|---|---|
| POST | `/api/search` | 검색 + 번역 + AI 답변 생성 |
| GET | `/api/health` | Pinecone·Gemini 연결 상태 확인 |
| GET | `/api/stats` | 네임스페이스별 벡터 수 조회 |

```
POST /api/search
  요청: { query: str, namespace: str | null, top_k: int = 5, generate_answer: bool = true }
  응답: { query, results: [...], answer: str | null, stats: { total, avg_score, search_time_ms } }
```

서버 실행 후 `/api/health`가 `{"status": "healthy"}` 반환하는지 확인해줘.

### 3-2. 웹 UI (`public/index.html`)

단일 HTML 파일로 아래 기능을 포함해줘.

- 검색창 + 네임스페이스 필터 (전체 / 한글 용어 / 기술 가이드 / 비즈니스 리포트)
- 검색 결과 카드: 랭크, 점수(점수 높을수록 초록 계열), 내용, 출처 파일명
- AI 답변 영역: 검색 결과와 구분된 카드
- 통계 영역: 페이지 로드 시 `/api/stats` 자동 호출해서 네임스페이스별 벡터 수 표시
- 예시 질문 버튼 5개 (클릭 시 자동 검색)
- 로딩 스피너

---

## Phase 4. 최종 검증

`scripts/test_search.py`로 아래 질문 5개를 실행하고 각각 검색 결과 수, 평균 점수, AI 답변 생성 여부, 응답 시간을 출력해줘. Pinecone의 레퍼런스를 참고해서 RAGAS 프레임워크를 활용해

1. "AI Agent란 무엇인가?"
2. "RAG와 Fine-tuning의 차이는?"
3. "2025년 주요 AI 트렌드는?"
4. "Vector Database가 왜 필요한가?"
5. "Chunking 전략은 어떻게 결정하나?"

**모든 항목이 통과되어야 완료야.**

| 체크 항목 | 기준 |
|---|---|
| Pinecone 벡터 수 | 500개 이상 |
| `/api/health` | `"status": "healthy"` |
| 검색 결과 | 질문당 5개 이상 반환 |
| AI 답변 | 한국어로 생성됨 |
| 응답 시간 | 15초 이내 |

---

## 오류 방지 규칙

구현 중 아래 규칙을 반드시 지켜줘. 어기면 런타임 오류가 발생해.

| 금지 | 올바른 방법 |
|---|---|
| `_id`에 한글·특수문자 포함 | `f'{namespace}-{index}'` ASCII 형식만 사용 |
| `index.query()` 호출 | `index.search()` 사용 |
| `results.matches`로 결과 접근 | `results['result']['hits']` 사용 |
| `field_map` 없이 인덱스 생성 | `field_map: {'text': 'content'}` 명시 |
| 레코드에 `text` 필드 사용 | `content` 필드 사용 |
| 배치 크기 96 초과 | 96개 이하로 분할 |
| 동기 함수에서 Gemini 직접 호출 | `run_in_executor`로 감싸기 |
| timeout 120초 미만 설정 | 최소 120초 |

---
