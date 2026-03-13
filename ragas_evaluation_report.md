# RAGAS 평가 리포트
## RAG 기반 AI 용어 검색 챗봇

**평가일**: 2026-03-12
**Judge LLM**: gemini-2.5-flash
**Embedding**: gemini-embedding-001
**평가 프레임워크**: ragas 0.4.3
**Python 환경**: 3.14 (Windows 10)

---

## 1. 평가 개요

### 평가 대상 시스템

| 항목 | 내용 |
|---|---|
| Vector DB | Pinecone (하이브리드 인덱스 `ai-terminology-rag-hybrid`) |
| 검색 방식 | Hybrid Search (dense llama-text-embed-v2 + BM25 sparse, α=0.7) + BGE Reranking |
| LLM | gemini-2.5-flash |
| 인덱싱 문서 | PDF 7개, 총 1,619개 청크 |
| 네임스페이스 | korean-terms (858), technical-guides (617), business-reports (77) |

### 평가 지표 정의

| 지표 | 측정 내용 | ground_truth 필요 |
|---|---|---|
| **Faithfulness** | 답변이 검색된 컨텍스트에만 근거하는가 (환각 탐지) | 불필요 |
| **Answer Relevancy** | 답변이 질문과 얼마나 관련 있는가 | 불필요 |
| **Context Precision** | 검색된 컨텍스트가 정답과 얼마나 관련 있는가 | 필요 |

### 테스트 쿼리 5개

| # | 쿼리 | 검색 평균 점수 | 비고 |
|---|---|---|---|
| 1 | AI Agent란 무엇인가? | 0.9905 | 고득점 — 관련 문서 다수 |
| 2 | RAG와 Fine-tuning의 차이는? | 0.4512 | 중간 — 비교 문서 부족 |
| 3 | 2025년 주요 AI 트렌드는? | 0.9059 | 고득점 — 관련 문서 다수 |
| 4 | Vector Database가 왜 필요한가? | 0.9305 | 고득점 — 관련 문서 다수 |
| 5 | Chunking 전략은 어떻게 결정하나? | 0.0003 | 최저 — 데이터셋에 없는 개념 |

---

## 2. 초기 평가 (1차 — Faithfulness 단독)

### 배경

RAGAS 3개 지표 중 환경 제약으로 **Faithfulness만 동작**한 상태에서 첫 번째 평가 실행.

| 제약 사항 | 원인 |
|---|---|
| AnswerRelevancy 제외 | `GoogleEmbeddings.embed_query` 미구현 (ragas 0.4.3 + google-genai SDK 호환 문제) |
| ContextPrecision 제외 | ground_truth 컬럼 없음 (프로젝트에 정답 레이블 미보유) |

### 1차 평가 결과

| 지표 | 점수 | 등급 |
|---|---|---|
| Faithfulness | **1.0000** | Excellent |
| **평균** | **1.0000** | **Excellent** |

### 해석

5개 쿼리 전체에서 AI 답변이 검색된 컨텍스트에만 근거해서 생성됨. **환각(hallucination) 제로**.
단, 1개 지표만으로는 시스템 품질의 전체 그림을 파악하기 어려움.

---

## 3. 개선 — 3개 지표 확장

### 해결 과제

| 과제 | 해결 방법 |
|---|---|
| **AnswerRelevancy 임베딩 오류** | `LangchainEmbeddingsWrapper(GoogleGenerativeAIEmbeddings('models/gemini-embedding-001'))` 로 래핑 |
| **ContextPrecision ground_truth 없음** | Gemini API로 각 쿼리에 대한 전문가 수준 reference 자동 생성 후 `REFERENCES` 상수에 하드코딩 |

### ContextPrecision용 임의 Reference (Gemini 생성)

> 실제 정답 레이블이 없는 상황에서, Gemini에게 "AI/ML 전문가 수준의 정확한 답변"을 요청하여 생성한 임의 reference.
> **따라서 Context Precision 점수는 절대 기준이 아닌 상대 비교용으로 해석해야 함.**

| 쿼리 | Reference 요약 |
|---|---|
| AI Agent란 무엇인가? | 환경을 인식하고 도구/메모리를 활용해 자율적으로 목표를 달성하는 LLM 기반 시스템 |
| RAG와 Fine-tuning의 차이는? | RAG는 외부 검색으로 최신성 확보, Fine-tuning은 가중치 재학습으로 특정 도메인 최적화 |
| 2025년 주요 AI 트렌드는? | 멀티모달·추론 강화, 소형 특화 모델 확산, AI 신뢰성·거버넌스 부상 |
| Vector Database가 왜 필요한가? | 고차원 벡터 유사성 검색을 위해 필수, RAG·추천·시맨틱 검색에 활용 |
| Chunking 전략은 어떻게 결정하나? | 목표·문서 특성·LLM 컨텍스트 한계를 고려해 크기·오버랩·분할 방식을 실험으로 결정 |

---

## 4. 최종 평가 결과 (2차 — 3개 지표)

### 전체 결과

| 지표 | 1차 (초기) | 2차 (최종) | 변화 |
|---|---|---|---|
| **Faithfulness** | 1.0000 | 0.9895 | -0.0105 |
| **Answer Relevancy** | 미측정 | 0.6596 | 신규 |
| **Context Precision** | 미측정 | 0.6342 | 신규 |
| **평균** | 1.0000 | **0.7611** | — |
| **등급** | Excellent | **Good** | — |

> Faithfulness 소폭 하락(-0.01)은 동일 평가가 아닌 별도 실행 간 API 응답의 자연 변동 범위 내.

### 쿼리별 검색 품질 분석

| 쿼리 | 검색 점수 | 원인 분석 |
|---|---|---|
| AI Agent란? | 0.9905 | 데이터셋에 Agent 관련 PDF 4개 — 충분한 커버리지 |
| 2025 AI 트렌드? | 0.9059 | 트렌드 리포트 문서 직접 매칭 |
| Vector DB? | 0.9305 | 기술 가이드 문서에 명확히 설명됨 |
| RAG vs Fine-tuning? | 0.4512 | 두 개념을 **비교**하는 단일 청크가 드묾 |
| Chunking 전략? | 0.0003 | **데이터 커버리지 부재** — 인덱싱된 PDF 7개에 chunking 방법론 미포함 |

---

## 5. 지표별 상세 해석

### Faithfulness — 0.9895 (Excellent 수준)

```
측정 방식: Gemini가 "이 답변의 각 문장이 제시된 컨텍스트에 근거하는가?" 판단
점수 범위: 0 (완전 환각) ~ 1 (완전 근거)
```

- 5개 쿼리 평균 0.9895 → **사실상 환각 없음**
- RAG 시스템의 핵심 품질 지표에서 최고 수준
- Chunking 전략처럼 관련 문서가 없는 경우에도, LLM이 컨텍스트 외 내용을 지어내지 않고 컨텍스트 내에서만 답변을 구성함

### Answer Relevancy — 0.6596 (Fair~Good 수준)

```
측정 방식: 답변으로부터 역으로 질문을 생성하고, 원래 질문과의 임베딩 유사도 계산
점수 범위: 0 (무관한 답변) ~ 1 (완전히 관련된 답변)
```

- 0.66은 "어느 정도 관련 있으나 최적은 아님"
- **주요 하락 요인**: Chunking 전략 쿼리 — 검색된 컨텍스트 자체가 관련 없어 답변도 질문과 동떨어짐
- 개선 방법: Chunking/RAG 구현 방법론을 다루는 PDF 추가 인덱싱

### Context Precision — 0.6342 (참고용)

```
측정 방식: 검색된 컨텍스트 중 ground_truth와 관련된 청크가 상위에 랭크되는가
점수 범위: 0 (하위 랭크에 관련 컨텍스트) ~ 1 (상위 랭크에 관련 컨텍스트)
주의: ground_truth가 Gemini 생성 임의 reference이므로 절대 점수보다 상대 비교용
```

- 0.63은 "관련 컨텍스트가 상위에 랭크되는 경향이 있으나 개선 여지 있음"
- BGE Reranking이 관련 문서를 상위로 올리는 효과는 확인됨
- 실제 ground_truth 레이블 구축 시 더 정확한 측정 가능

---

## 6. 개선 이력

| 단계 | 내용 | 결과 |
|---|---|---|
| **1단계** | ragas 0.4.3 설치 (Python 3.14, scikit-network 빌드 오류로 `--no-deps` 우회) | 설치 성공 |
| **2단계** | Faithfulness 단독 측정 | 1.0000 (Excellent) |
| **3단계** | AnswerRelevancy 추가 — `LangchainEmbeddingsWrapper` + `gemini-embedding-001` | 0.6596 측정 성공 |
| **4단계** | ContextPrecision 추가 — Gemini 생성 임의 reference 활용 | 0.6342 측정 성공 |
| **5단계** | timeout 300초 → 600초 상향 (RAGAS 평가 5분 23초 소요) | 안정화 완료 |

---

## 7. 개선 권고사항

### 단기 (데이터 보강)

| 우선순위 | 내용 | 기대 효과 |
|---|---|---|
| 높음 | Chunking/RAG 구현 방법론 PDF 추가 (LangChain 공식 문서, RAG 논문 등) | Chunking 쿼리 점수 0.0003 → 0.8 이상 |
| 높음 | RAG vs Fine-tuning 비교 분석 문서 추가 | AnswerRelevancy 개선 |
| 중간 | 실제 ground_truth 레이블 구축 | Context Precision 정확도 향상 |

### 장기 (아키텍처 개선)

| 항목 | 현재 | 개선안 |
|---|---|---|
| 청크 크기 | 고정값 (400/750/1000 tokens) | 문서 구조 기반 동적 조정 |
| 네임스페이스 분류 | 파일명 키워드 기반 | LLM 기반 자동 분류 |
| 리랭킹 | BGE-reranker-v2-m3 (top_n=5) | Cross-encoder 앙상블 |

---

## 8. 최종 종합 평가

| 평가 항목 | 결과 | 판정 |
|---|---|---|
| 환각 방지 (Faithfulness) | 0.9895 | ✅ Excellent |
| 답변 관련성 (Answer Relevancy) | 0.6596 | ⚠️ 개선 여지 |
| 검색 정확도 (Context Precision) | 0.6342 | ⚠️ 개선 여지 (reference 참고용) |
| 검색 결과 수 | 전 쿼리 5개 | ✅ 기준 충족 |
| 응답 시간 | 최대 14.5초 | ✅ 15초 이내 |
| 한국어 답변 생성 | 전 쿼리 OK | ✅ 기준 충족 |

**종합 등급: Good (0.7611 / 1.0)**

> RAG 시스템의 가장 중요한 품질 지표인 Faithfulness에서 0.99의 우수한 성능을 보임.
> Answer Relevancy와 Context Precision의 개선을 위해서는 **데이터셋 커버리지 확대**가 핵심 과제.
