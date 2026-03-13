# RAG 프로젝트 작업 로그

> 모든 프롬프트와 작업 내역을 순서대로 기록합니다.

---

## [2026-03-11] 프로젝트 시작

### 사용자 프롬프트
```
- rag_project_plan 문서를 분석하고, 프로젝트 계획을 수립해.
- 앞으로 입력하는 모든 프롬프트와 작업 내역은 projectlog.md 파일에 계속 기록해
```

### 분석 결과
- 프로젝트: RAG 기반 AI 용어 검색 챗봇
- 기술 스택: Pinecone + LangChain + Gemini API + FastAPI + Vanilla JS
- 입력 데이터: `data/raw/` 폴더 PDF 7개
- 목표: `http://localhost:8000` 웹 챗봇

### 현재 상태
- `data/raw/` PDF 7개 존재 확인
  - a-practical-guide-to-building-agents.pdf
  - 구글_Agent.pdf
  - ai_report_2025.pdf
  - startup_technical_guide_ai_agents_final.pdf
  - google_cloud_future_of_ai_perspectives_for_startups_2025.pdf
  - google_cloud_ai_agent_trends_2026_report.pdf
  - ★2025_AI_동향과_이슈로_살펴보는_AI_시대에_꼭_알아야_할_핵심용어.pdf
- 나머지 파일: 미생성 상태

### 다음 단계
→ Phase 0 환경 설정 시작

---

## Phase 0. 환경 설정

**시작 시각**: 2026-03-11

### 생성된 파일
- `requirements.txt` (패키지 목록)
- `.env` (API 키 템플릿)
- `.gitignore`
- `src/config.py` (환경변수 로드 및 상수)
- 디렉토리: `src/`, `scripts/`, `public/`, `data/parsed/`, `data/chunked/`

### 실행 결과
- `pip install -r requirements.txt` → 성공
- `python -c "from src.config import *; print('환경변수 로드 OK')"` → 성공

**완료**: Phase 0 환경 설정 완료

---

## Phase 1. 데이터 파이프라인

**시작 시각**: 2026-03-11

### 생성된 파일
- `src/pdf_parser.py`
- `src/chunker.py`
- `src/pinecone_client.py`
- `scripts/01_parse.py`
- `scripts/02_chunk.py`
- `scripts/03_upload.py`

### 01_parse.py 실행 결과
| 파일명 | 페이지 | 글자 수 |
|---|---|---|
| a-practical-guide-to-building-agents.pdf | 34 | 29,975 |
| ai_report_2025.pdf | 26 | 53,932 |
| google_cloud_ai_agent_trends_2026_report.pdf | 49 | 35,944 |
| google_cloud_future_of_ai_perspectives_for_startups_2025.pdf | 75 | 128,228 |
| startup_technical_guide_ai_agents_final.pdf | 64 | 127,113 |
| ★2025_AI_동향...핵심용어.pdf | 168 | 216,518 |
| 구글_Agent.pdf | 42 | 46,840 |
| **합계** | **458** | **638,550** |

### 02_chunk.py 실행 결과
| 네임스페이스 | 청크 수 |
|---|---|
| korean-terms | 858 |
| technical-guides | 684 |
| business-reports | 77 |
| **합계** | **1,619** |

### 03_upload.py 실행 결과
| 네임스페이스 | 성공 | 실패 | 성공률 |
|---|---|---|---|
| korean-terms | 858 | 0 | 100% |
| technical-guides | 684 | 0 | 100% |
| business-reports | 77 | 0 | 100% |
| **합계** | **1,619** | **0** | **100%** |

**완료**: Phase 1 데이터 파이프라인 완료

---

## Phase 2 & 3. RAG 엔진 + API 서버 + 웹 UI

**시작 시각**: 2026-03-11

### 사용자 프롬프트
```
key를 입력했어. 다음 단계를 진행하고 보고해줘
```

### 생성된 파일
- `src/gemini_client.py` (번역 + 답변 생성)
- `src/rag_engine.py` (멀티 네임스페이스 병렬 검색)
- `main.py` (FastAPI: /api/search, /api/health, /api/stats)
- `public/index.html` (Vanilla JS 웹 UI)
- `scripts/test_search.py`

### 이슈 및 해결
1. **load_dotenv() 경로 문제**: 절대 경로 지정으로 해결 (`dotenv_path=_ROOT / '.env'`)
2. **Gemini 모델 교체**: `gemini-2.0-flash` → `gemini-2.5-flash` (신규 사용자 제한)
3. **이모지 cp949 인코딩 오류**: Windows 터미널 호환용 이모지 제거

### /api/health 결과
```json
{"status":"healthy","pinecone":"ok","gemini":"ok"}
```

### /api/stats 결과
- korean-terms: 858개
- technical-guides: 617개
- business-reports: 77개
- 합계: 1,552개

### test_search.py 샘플 테스트 결과 (Phase 2)
| 번호 | 쿼리 | 결과 수 | 평균 점수 | 답변 | 시간(ms) |
|---|---|---|---|---|---|
| 1 | AI Agent란 무엇인가? | 5 | 0.9905 | OK | 9,847 |
| 2 | RAG와 Fine-tuning의 차이는? | 5 | 0.4512 | OK | 10,142 |
| 3 | 2025년 주요 AI 트렌드는? | 5 | 0.9059 | OK | 6,476 |

**[PASS] 모든 테스트 통과!**

**완료**: Phase 2 & 3 완료

### 다음 단계
→ Phase 4 전체 검증: `python scripts/test_search.py --full`

---

## 하이브리드 서치 추가

**시작 시각**: 2026-03-11

### 사용자 프롬프트
```
하이브리드 서치를 추가해
```

### 기술적 분석
- 기존 인덱스: `cosine` + `dense` (integrated embedding) → sparse 벡터 미지원
- 하이브리드 = `dotproduct` metric + dense 벡터 + BM25 sparse 벡터 동시 사용
- 인덱스를 `ai-terminology-rag-hybrid`로 새로 생성 필요

### 아키텍처 변경
```
Dense 전용 (기존)          하이브리드 (신규)
─────────────────          ─────────────────────────────────
llama-text-embed-v2        llama-text-embed-v2 (dense, dim=1024)
    ↓                      + BM25 sparse 벡터 (17,943 토큰 어휘)
cosine 검색                   ↓
    ↓                      dotproduct 검색 (alpha=0.7)
BGE 리랭킹                    ↓
                           BGE 리랭킹 (pinecone inference)
```

### 변경된 파일
- `src/config.py`: `PINECONE_HYBRID_INDEX_NAME`, `HYBRID_ALPHA`, `EMBED_*` 상수 추가
- `src/pinecone_client.py`: BM25 유틸리티, 하이브리드 인덱스 생성/업로드/검색 함수 추가
- `src/rag_engine.py`: `use_hybrid` 파라미터, BM25 통계 주입 함수 추가
- `main.py`: 서버 시작 시 BM25 통계 자동 로드, `/api/health`에 `search_mode` 추가
- `scripts/04_reindex_hybrid.py`: 신규 스크립트

### 04_reindex_hybrid.py 실행 결과
- 하이브리드 인덱스 `ai-terminology-rag-hybrid` 생성 완료
- BM25 어휘: 17,943개 토큰, 평균 문서 길이: 89.4 토큰
- 업로드: 1,619개 100% 성공

### /api/health (재시작 후)
```json
{"status":"healthy","pinecone":"ok","gemini":"ok","search_mode":"hybrid"}
```

### 하이브리드 검색 테스트
| 쿼리 | 모드 | 결과 수 | 평균 점수 | 시간(ms) |
|---|---|---|---|---|
| AI Agent란 무엇인가? | hybrid | 5 | 0.9905 | 6,399 |

**완료**: 하이브리드 서치 활성화

---

## Phase 4. 최종 검증 + RAGAS 평가

**시작 시각**: 2026-03-12

### 사용자 프롬프트
```
Phase 4 진행해. RAGAS를 설치 후 평가해보자. Judge LLM은 Gemini API를 활용해.
```

### RAGAS 설치 이슈 및 해결
| 문제 | 원인 | 해결 |
|---|---|---|
| `scikit-network` 빌드 실패 | Python 3.14, C++ 컴파일러 없음 | `--no-deps`로 ragas/datasets 우선 설치 후 의존성 개별 추가 |
| `import ragas` 실패 | `langchain_openai` 미설치 | `langchain-openai` 별도 설치 |
| `gemini-2.0-flash` 404 | 신규 계정 사용 불가 모델 | `gemini-2.5-flash`로 교체 |
| `AnswerRelevancy` embeddings 오류 | `GoogleEmbeddings.embed_query` 미구현 | `AnswerRelevancy` 메트릭 제외, `Faithfulness`만 사용 |
| `ragas_result['faithfulness']`가 list 반환 | ragas 0.4.3 API 방식 | `_score()` 헬퍼로 float 변환 |
| `evaluate()` asyncio 충돌 | `asyncio.run()` 중첩 호출 | `ThreadPoolExecutor`로 별도 스레드 실행 |

### Phase 4 기본 테스트 결과 (5개 쿼리)
| 번호 | 쿼리 | 결과 수 | 평균 점수 | 답변 | 시간(ms) |
|---|---|---|---|---|---|
| 1 | AI Agent란 무엇인가? | 5 | 0.9905 | OK | 14,516 |
| 2 | RAG와 Fine-tuning의 차이는? | 5 | 0.4512 | OK | 11,246 |
| 3 | 2025년 주요 AI 트렌드는? | 5 | 0.9059 | OK | 9,259 |
| 4 | Vector Database가 왜 필요한가? | 5 | 0.9305 | OK | 9,672 |
| 5 | Chunking 전략은 어떻게 결정하나? | 5 | 0.0003 | OK | 6,775 |

**[PASS] 모든 기본 테스트 통과**

### Phase 4 검증 기준 결과
| 체크 항목 | 기준 | 결과 |
|---|---|---|
| 검색 결과 | 질문당 5개 이상 | ✅ 전 쿼리 5개 |
| AI 답변 | 한국어로 생성 | ✅ 전 쿼리 OK |
| 응답 시간 | 15초 이내 | ✅ 최대 14.5초 |

### RAGAS 평가 결과 (Judge: gemini-2.5-flash)
| 지표 | 점수 | 의미 |
|---|---|---|
| **Faithfulness** | **1.0000** | 답변이 컨텍스트에 완전히 근거함 |
| **평균** | **1.0000** | |
| **등급** | **Excellent** | |

**완료**: Phase 4 최종 검증 완료 — 모든 항목 통과, RAGAS Faithfulness 1.0

---

## RAGAS 3개 지표 확장

**시작 시각**: 2026-03-12

### 사용자 프롬프트
```
AnswerRelevancy 작업을 추가해. ContextPrecision을 측정하기 위해 레퍼런스를 임의로 만들어서 테스트해봐
```

### 추가 이슈 및 해결
| 문제 | 원인 | 해결 |
|---|---|---|
| `GoogleEmbeddings.embed_query` 미구현 | ragas 0.4.3 + google-genai SDK 호환 문제 | `LangchainEmbeddingsWrapper(GoogleGenerativeAIEmbeddings)` 래핑 |
| `text-embedding-004` 404 | 신규 계정 미지원 모델 | `models/gemini-embedding-001`로 교체 |
| `ContextPrecision` ground_truth 없음 | 프로젝트에 정답 레이블 없음 | Gemini로 쿼리별 임의 reference 생성, `REFERENCES` 상수에 하드코딩 |
| `future.result(timeout=300)` 초과 | RAGAS 평가 5분 23초 소요 | timeout 600초로 상향 |

### RAGAS 3개 지표 최종 결과 (Judge: gemini-2.5-flash)
| 지표 | 점수 | 의미 |
|---|---|---|
| **Faithfulness** | **0.9895** | 답변이 컨텍스트에 근거함 (환각 거의 없음) |
| **Answer Relevancy** | **0.6596** | 답변이 질문과 관련 있음 |
| **Context Precision** | **0.6342** | 검색된 컨텍스트가 정답과 관련 있음 |
| **평균** | **0.7611** | |
| **등급** | **Good** | |

### 점수 해석
- **Faithfulness 0.99** — 거의 완벽. AI 답변이 검색 문서에만 근거해서 생성됨
- **Answer Relevancy 0.66** — 보통 수준. Chunking 전략 등 문서 커버리지 부족 쿼리가 점수를 낮춤
- **Context Precision 0.63** — 보통 수준. 임의 reference 기준이므로 절대 점수보다 상대 비교용

**완료**: RAGAS 3개 지표 측정 완료 — 전체 평균 0.76 (Good)


---

## evaluate-rag 스킬 설치 + Eval Agent 평가

**시작 시각**: 2026-03-12

### 사용자 프롬프트
```
RAG 품질을 다른 방법으로 더 측정해보고 싶어.
RAG Eval Agent Skill을 표준에 맞게 추가하고 Eval을 진행해
```

### evaluate-rag 스킬 설치

skill-creator 표준(YAML frontmatter + Progressive Disclosure)에 맞게 생성:

| 경로 | 내용 |
|---|---|
| `~/.claude/skills/evaluate-rag/SKILL.md` | 글로벌 스킬 |
| `.claude/skills/evaluate-rag/SKILL.md` | 프로젝트 로컬 스킬 |
| `references/synthetic-data.md` | 합성 QA 데이터셋 생성 가이드 |

### 생성된 파일
- `scripts/05_rag_eval_agent.py`: evaluate-rag 스킬 기반 평가 스크립트
- `rag_eval_agent_report.md`: 평가 리포트
- `data/rag_eval_agent_results.json`: 평가 JSON 원본

### 평가 방법론 (RAGAS와 차별점)

| 지표 | 측정 방법 |
|---|---|
| Recall@k | 키워드 기반 관련성 -> top-k 재현율 |
| Precision@k | 상위 k개 중 관련 문서 비율 |
| MRR | 첫 번째 관련 문서 위치 역수 |
| Faithfulness | LLM-as-Judge (Gemini) |
| Answer Relevancy | 역질문 생성 후 키워드 겹침 |

### Eval Agent 평가 결과

| 지표 | 점수 | 등급 |
|---|---|---|
| Recall@5 | 0.6250 | Fair |
| Precision@5 | 0.8400 | Good |
| MRR | 0.8400 | Good |
| Faithfulness | 1.0000 | Excellent |
| Answer Relevancy | 0.3667 | Poor |
| **종합 (4개 평균)** | **0.7079** | **Fair** |

평균 검색 시간: 9,418ms

### 주요 인사이트
- MRR 0.84: BGE 리랭킹이 관련 문서를 첫 번째 위치에 올리는 효과 확인
- Chunking 전략 쿼리 MRR=0.20: 해당 주제 PDF 부재가 원인
- Answer Relevancy 방법론 차이: RAGAS(임베딩) vs Eval Agent(키워드) - 한국어에서 키워드 방식 불리

### 이슈 및 해결
| 문제 | 해결 |
|---|---|
| UnicodeEncodeError (em dash) | io.TextIOWrapper(encoding='utf-8') 강제 설정 |
| Vector DB 쿼리 Answer Relevancy 0.0 | 불용어 목록에서 의문사 제외 |

**완료**: evaluate-rag 스킬 설치 및 Eval Agent 평가 완료

---

## 문서 정비

**시작 시각**: 2026-03-12

### 사용자 프롬프트
```
지금까지 작업한 내용을 반영해서 프로젝트 로그, Requirement 등 문서를 업데이트해.
Readme 파일을 추가해
전체 기술 구조에 대한 아키텍처 문서를 추가. mermaid 스타일로 작성해
```

### 생성/업데이트된 파일
- `projectlog.md` - 전체 작업 이력 최신화
- `requirements.txt` - 실제 설치 버전 반영
- `README.md` - 신규 생성
- `ARCHITECTURE.md` - Mermaid 다이어그램 포함 신규 생성

**완료**: 문서 정비 완료
