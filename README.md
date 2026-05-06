# RAG 기반 AI 용어 검색 챗봇

AI 관련 PDF 문서를 벡터 DB에 인덱싱하고, 자연어 질문에 한국어로 답변하는 RAG 챗봇.

<img width="457" height="377" alt="2026-01-08 08;21;15" src="https://github.com/user-attachments/assets/45681a45-2f4d-4350-b730-0634dd578605" />
<img width="444" height="406" alt="2026-01-08 08;21;25" src="https://github.com/user-attachments/assets/1ccbfaef-3444-457a-acf9-44fc9c24020f" />


## 기술 스택

| 레이어 | 기술 |
|--------|------|
| Vector DB | Pinecone (dense + hybrid 인덱스) |
| 임베딩 | `llama-text-embed-v2` (1024dim, Pinecone integrated) |
| 검색 | Hybrid Search (BM25 sparse + dense, α=0.7) + BGE Reranking |
| LLM | Google Gemini `gemini-2.5-flash` |
| Backend | Python 3.11+ · FastAPI · uvicorn |
| Frontend | Vanilla HTML/CSS/JavaScript |

## 빠른 시작

```bash
# 1. 의존성 설치
pip install -r requirements.txt

# 2. 환경변수 설정
cp .env.example .env  # PINECONE_API_KEY, GEMINI_API_KEY 입력

# 3. 서버 실행
python main.py
# -> http://localhost:8000
```

## 데이터 파이프라인

```bash
python scripts/01_parse.py        # PDF 파싱
python scripts/02_chunk.py        # 문서 청킹
python scripts/03_upload.py       # Pinecone dense 인덱스 업로드
python scripts/04_reindex_hybrid.py  # Hybrid 인덱스 업로드
```

## 디렉토리 구조

```
FC_RAG_Practice/
├── main.py                  # FastAPI 서버 진입점
├── requirements.txt
├── data/
│   ├── raw/                 # 원본 PDF (7개)
│   ├── parsed/              # 파싱된 JSON
│   └── chunked/             # 청킹된 JSON (1,619개 청크)
├── src/
│   ├── config.py            # 환경변수 및 상수
│   ├── pdf_parser.py        # PyMuPDF PDF 파싱
│   ├── chunker.py           # 네임스페이스별 청킹
│   ├── pinecone_client.py   # Pinecone 연결/검색 (dense + hybrid)
│   ├── rag_engine.py        # 멀티 네임스페이스 병렬 검색
│   └── gemini_client.py     # 번역 + 답변 생성
├── scripts/
│   ├── 01_parse.py
│   ├── 02_chunk.py
│   ├── 03_upload.py
│   ├── 04_reindex_hybrid.py
│   ├── 05_rag_eval_agent.py # RAG 품질 평가
│   └── test_search.py
├── public/
│   └── index.html           # 웹 UI
├── .claude/
│   └── skills/
│       └── evaluate-rag/    # RAG 평가 스킬 (로컬)
├── README.md
└── ARCHITECTURE.md
```

## Pinecone 인덱스

| 인덱스 | 용도 | 청크 수 |
|--------|------|---------|
| `ai-terminology-rag` | Dense 검색 (integrated embedding) | 1,619 |
| `ai-terminology-rag-hybrid` | Hybrid 검색 (dense + BM25 sparse) | 1,619 |

### 네임스페이스

| 네임스페이스 | 문서 유형 | 청크 수 | 청크 크기 |
|---|---|---|---|
| `korean-terms` | 한글 용어집 | 858 | 400 tokens |
| `technical-guides` | 기술 가이드 | 617 | 750 tokens |
| `business-reports` | 비즈니스 리포트 | 77 | 1,000 tokens |

## API 엔드포인트

| 메서드 | 경로 | 설명 |
|--------|------|------|
| POST | `/api/search` | RAG 검색 + AI 답변 생성 |
| GET | `/api/health` | 서비스 상태 확인 |
| GET | `/api/stats` | 네임스페이스별 벡터 수 |

```bash
# 헬스 체크
curl http://localhost:8000/api/health
# {"status":"healthy","pinecone":"ok","gemini":"ok","search_mode":"hybrid"}

# 검색
curl -X POST http://localhost:8000/api/search \
  -H "Content-Type: application/json" \
  -d '{"query": "AI Agent란 무엇인가?", "top_k": 5}'
```

## RAG 품질 평가

두 가지 프레임워크로 측정:

### RAGAS (ragas 0.4.3)

```bash
python scripts/test_search.py --full
```

| 지표 | 점수 |
|------|------|
| Faithfulness | 0.9895 |
| Answer Relevancy | 0.6596 |
| Context Precision | 0.6342 |
| **평균** | **0.7611** |

### Eval Agent (evaluate-rag 스킬)

```bash
python scripts/05_rag_eval_agent.py
```

| 지표 | 점수 |
|------|------|
| Recall@5 | 0.6250 |
| Precision@5 | 0.8400 |
| MRR | 0.8400 |
| Faithfulness | 1.0000 |
| Answer Relevancy | 0.3667 |

자세한 분석: [ragas_evaluation_report.md](ragas_evaluation_report.md) · [rag_eval_agent_report.md](rag_eval_agent_report.md)

## 아키텍처

전체 시스템 구조: [ARCHITECTURE.md](ARCHITECTURE.md)
