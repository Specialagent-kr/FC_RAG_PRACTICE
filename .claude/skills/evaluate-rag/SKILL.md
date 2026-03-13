---
name: evaluate-rag
description: Evaluate RAG (Retrieval-Augmented Generation) system quality by measuring retrieval metrics (Recall@k, Precision@k, MRR, NDCG@k) and generation quality (faithfulness, relevance). Use when the user wants to assess RAG pipeline performance, run eval scripts, generate synthetic QA datasets, analyze error traces, or optimize chunking/retrieval. Triggers on: "RAG 평가", "RAG eval", "retrieval quality", "hallucination 측정", "evaluate rag", "recall@k", "faithfulness", "RAG 품질 측정".
---

# RAG Evaluation Skill

## 평가 원칙

**검색(Retrieval)과 생성(Generation)을 독립적으로 평가**한다. 엔드-투-엔드 단일 지표에 의존하지 말 것.

1. 먼저 end-to-end 트레이스에서 **오류 분석** 실행
2. 실패가 검색 문제인지, 생성 문제인지 판단
3. 각 컴포넌트에 맞는 지표 선택

---

## 검색(Retrieval) 평가

### 메트릭 선택 가이드

| 단계 | 메트릭 | 용도 |
|------|--------|------|
| 1차 검색 | **Recall@k** | 관련 문서를 top-k 안에 얼마나 찾는가 |
| 리랭킹 | **Precision@k** | 상위 k개 중 관련 문서 비율 |
| 단일 사실 쿼리 | **MRR** | 첫 번째 관련 문서의 위치 |
| 등급별 관련성 | **NDCG@k** | 관련도 수준을 반영한 순위 품질 |

### 평가 데이터셋 구축 방법

**방법 1 — 수동 큐레이션**: 실제 질문과 관련 청크 매핑 (최고 품질)

**방법 2 — 합성 QA 생성** (확장성):
```
각 청크에서 사실을 추출하고 질문을 생성하라.
현실성 점수 4-5/5인 것만 필터링.
```

**방법 3 — 어드버서리얼 질문**: 여러 청크 용어를 사용하되 하나의 청크만 답하는 질문 생성.

자세한 합성 데이터 생성 → [references/synthetic-data.md](references/synthetic-data.md) 참조

---

## 생성(Generation) 평가

두 차원을 독립적으로 측정:

- **Faithfulness**: 답변이 검색된 컨텍스트에만 근거하는가 (환각 탐지)
- **Answer Relevancy**: 답변이 원래 질문과 얼마나 관련 있는가

### LLM-as-Judge 패턴

```python
# Faithfulness 판단 예시
prompt = """다음 답변의 각 문장이 제시된 컨텍스트에 근거하는가?
컨텍스트: {context}
답변: {answer}
각 문장에 대해 Yes/No와 이유를 출력하라."""
```

---

## 청킹 최적화

청킹을 **튜닝 가능한 하이퍼파라미터**로 취급:

1. chunk_size × overlap 조합으로 그리드 서치
2. 각 설정에서 Recall@k 측정
3. 최적 설정 선택

Content-aware 전략: 청크 앞에 제목/섹션 헤딩 추가 후 임베딩.

---

## 이 프로젝트의 Eval 실행

스크립트 위치: `scripts/05_rag_eval_agent.py`

```bash
cd "c:/Users/jinso/Desktop/Claude Code Test/FC_RAG_Practice"
python scripts/05_rag_eval_agent.py
```

평가 지표:
- Recall@k (합성 QA 데이터셋 기반)
- Precision@k / MRR (리랭킹 효과 측정)
- Faithfulness (LLM-as-Judge)
- Answer Relevancy (역질문 유사도)

결과는 `rag_eval_agent_report.md`로 저장.

---

## 피해야 할 안티패턴

- 오류 분석 없이 지표 선택
- 엔드-투-엔드 단일 지표만 사용
- 합성 데이터 과적합 (실제 쿼리로 검증 필수)
- 생성 평가에 유사도 지표만 사용
