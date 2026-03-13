"""
RAG Eval Agent — evaluate-rag 스킬 기반 평가 스크립트
==========================================================
측정 지표:
  - Recall@k      : 합성 QA 데이터셋 기반 검색 재현율
  - Precision@k   : 상위 k개 중 관련 문서 비율
  - MRR           : 첫 번째 관련 문서 위치 (Mean Reciprocal Rank)
  - Faithfulness  : LLM-as-Judge 환각 탐지
  - Answer Relevancy : 역질문 유사도 기반 답변 관련성

실행:
  python scripts/05_rag_eval_agent.py
"""
import sys, os, json, time, asyncio, re
import io
from pathlib import Path

# Windows stdout 인코딩 강제 UTF-8
if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

# 프로젝트 루트를 sys.path에 추가
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import google.generativeai as genai
from src.config import GEMINI_API_KEY, GEMINI_MODEL
from src.rag_engine import rag_query
from src.pinecone_client import get_pinecone_client

genai.configure(api_key=GEMINI_API_KEY)
judge_model = genai.GenerativeModel(GEMINI_MODEL)

# ──────────────────────────────────────────────
# 평가 쿼리 및 합성 Ground Truth
# ──────────────────────────────────────────────

# 5개 기본 쿼리 + ground_truth 키워드 (관련 있다고 판단할 청크 내 포함 단어)
EVAL_QUERIES = [
    {
        "query": "AI Agent란 무엇인가?",
        "relevant_keywords": ["agent", "에이전트", "자율", "목표", "행동", "환경"],
        "reference": "AI Agent는 환경을 인식하고 목표를 설정하여 자율적으로 행동하는 LLM 기반 시스템이다. 도구 사용, 메모리, 계획 능력을 갖추고 있다."
    },
    {
        "query": "RAG와 Fine-tuning의 차이는?",
        "relevant_keywords": ["rag", "fine-tuning", "파인튜닝", "검색", "retrieval", "학습", "가중치"],
        "reference": "RAG는 외부 문서를 실시간 검색해 최신 정보를 활용하고, Fine-tuning은 모델 가중치를 재학습해 특정 도메인에 최적화한다."
    },
    {
        "query": "2025년 주요 AI 트렌드는?",
        "relevant_keywords": ["2025", "트렌드", "trend", "멀티모달", "추론", "소형", "거버넌스"],
        "reference": "2025년 AI 트렌드는 멀티모달 모델 강화, 추론 능력 향상, 소형 특화 모델 확산, AI 신뢰성 및 거버넌스 부상이다."
    },
    {
        "query": "Vector Database가 왜 필요한가?",
        "relevant_keywords": ["vector", "벡터", "유사성", "임베딩", "embedding", "검색", "고차원"],
        "reference": "Vector Database는 고차원 임베딩 벡터의 유사성 검색을 효율적으로 처리하기 위해 필요하며, RAG·추천·시맨틱 검색에 활용된다."
    },
    {
        "query": "Chunking 전략은 어떻게 결정하나?",
        "relevant_keywords": ["chunk", "청크", "분할", "크기", "오버랩", "overlap", "토큰"],
        "reference": "청킹 전략은 문서 특성, LLM 컨텍스트 한계, 검색 목적을 고려해 크기·오버랩·분할 방식을 실험적으로 결정한다."
    },
]

K_VALUES = [1, 3, 5, 10]  # Recall@k, Precision@k 측정 k값

# ──────────────────────────────────────────────
# 유틸리티
# ──────────────────────────────────────────────

def is_relevant(content: str, keywords: list[str]) -> bool:
    """청크 내용에 키워드가 포함되어 있으면 관련 있다고 판단"""
    content_lower = content.lower()
    return any(kw.lower() in content_lower for kw in keywords)


def call_judge(prompt: str, retries: int = 3) -> str:
    """Gemini judge 호출 (재시도 포함)"""
    for attempt in range(retries):
        try:
            resp = judge_model.generate_content(prompt)
            return resp.text.strip()
        except Exception as e:
            if attempt < retries - 1:
                time.sleep(2 ** attempt)
            else:
                return f"ERROR: {e}"
    return "ERROR"


# ──────────────────────────────────────────────
# 검색 메트릭 계산
# ──────────────────────────────────────────────

def compute_retrieval_metrics(hits: list[dict], keywords: list[str], k_values: list[int]) -> dict:
    """
    Recall@k, Precision@k, MRR 계산.
    hits: 검색 결과 (score 내림차순)
    keywords: 관련성 판단 키워드 목록
    """
    relevance = [is_relevant(h["content"], keywords) for h in hits]
    total_relevant = max(sum(relevance), 1)  # 0 나눗셈 방지

    metrics = {}
    for k in k_values:
        top_k = relevance[:k]
        retrieved_relevant = sum(top_k)

        metrics[f"recall@{k}"] = round(retrieved_relevant / total_relevant, 4)
        metrics[f"precision@{k}"] = round(retrieved_relevant / k, 4) if k > 0 else 0.0

    # MRR: 첫 번째 관련 문서의 역수 순위
    mrr = 0.0
    for rank, rel in enumerate(relevance, start=1):
        if rel:
            mrr = 1.0 / rank
            break
    metrics["mrr"] = round(mrr, 4)

    return metrics


# ──────────────────────────────────────────────
# 생성 메트릭 계산 (LLM-as-Judge)
# ──────────────────────────────────────────────

def compute_faithfulness(answer: str, contexts: list[str]) -> float:
    """
    각 답변 문장이 컨텍스트에 근거하는지 판단.
    점수: 근거 있는 문장 수 / 전체 문장 수
    """
    sentences = [s.strip() for s in re.split(r'[.!?。]', answer) if len(s.strip()) > 10]
    if not sentences:
        return 1.0

    context_text = "\n\n".join(contexts[:5])
    prompt = f"""다음 답변의 각 문장이 제시된 컨텍스트에 근거하는지 판단하라.
각 문장에 대해 "YES" 또는 "NO"만 출력하라.

컨텍스트:
{context_text}

답변 문장들:
{chr(10).join(f"{i+1}. {s}" for i, s in enumerate(sentences))}

출력 형식 (문장 수만큼):
1. YES/NO
2. YES/NO
..."""

    result = call_judge(prompt)
    lines = [l.strip() for l in result.split('\n') if l.strip()]
    yes_count = sum(1 for l in lines if 'YES' in l.upper())
    total = len(sentences)

    return round(yes_count / total, 4) if total > 0 else 1.0


def compute_answer_relevancy(query: str, answer: str) -> float:
    """
    역질문 생성 후 원래 질문과 키워드 기반 유사도 계산.
    LLM에게 답변에서 질문을 역생성하고 원질문과 비교.
    """
    prompt = f"""다음 답변을 읽고, 이 답변이 대답하고 있는 질문을 3개 생성하라.
질문만 출력하고 번호를 붙여라.

답변: {answer}

출력:
1. 질문1
2. 질문2
3. 질문3"""

    generated = call_judge(prompt)
    lines = [l.strip() for l in generated.split('\n') if re.match(r'^\d+\.', l.strip())]

    if not lines:
        return 0.5  # fallback

    # 원래 질문 키워드와 역생성 질문 키워드 겹침 비율
    query_words = set(re.findall(r'\w+', query.lower()))
    # 의미 없는 조사/어미만 제거 (의문사는 유지)
    query_words -= {'은', '는', '이', '가', '의', '을', '를', '이란', '것', '한'}

    scores = []
    for gen_q in lines[:3]:
        gen_words = set(re.findall(r'\w+', gen_q.lower()))
        if not query_words:
            scores.append(0.5)
            continue
        overlap = len(query_words & gen_words) / len(query_words)
        scores.append(min(overlap * 1.5, 1.0))  # 스케일 조정

    return round(sum(scores) / len(scores), 4) if scores else 0.5


# ──────────────────────────────────────────────
# 메인 평가 루프
# ──────────────────────────────────────────────

async def run_evaluation():
    pc = get_pinecone_client()
    results = []

    print("=" * 60)
    print("RAG Eval Agent -- 평가 시작")
    print(f"평가 쿼리: {len(EVAL_QUERIES)}개  |  k값: {K_VALUES}")
    print("=" * 60)

    for i, eval_item in enumerate(EVAL_QUERIES, 1):
        query = eval_item["query"]
        keywords = eval_item["relevant_keywords"]
        print(f"\n[{i}/{len(EVAL_QUERIES)}] 쿼리: {query}")

        # RAG 실행
        t0 = time.time()
        try:
            rag_result = await rag_query(
                query=query,
                namespace=None,
                top_k=10,
                gen_answer=True,
                pc=pc
            )
        except Exception as e:
            print(f"  RAG 오류: {e}")
            results.append({"query": query, "error": str(e)})
            continue
        elapsed_ms = int((time.time() - t0) * 1000)

        hits = rag_result.get("results", [])
        answer = rag_result.get("answer", "") or ""
        contexts = [h["content"] for h in hits]

        # 검색 메트릭
        retrieval_metrics = compute_retrieval_metrics(hits, keywords, K_VALUES)

        # 생성 메트릭 (LLM-as-Judge)
        print(f"  검색 결과 {len(hits)}개 — Faithfulness 판단 중...")
        faithfulness = compute_faithfulness(answer, contexts) if answer else 0.0
        print(f"  Answer Relevancy 계산 중...")
        answer_relevancy = compute_answer_relevancy(query, answer) if answer else 0.0

        item_result = {
            "query": query,
            "translated_query": rag_result.get("translated_query", query),
            "search_mode": rag_result.get("search_mode", "dense"),
            "num_hits": len(hits),
            "avg_score": rag_result["stats"]["avg_score"],
            "search_time_ms": elapsed_ms,
            "retrieval_metrics": retrieval_metrics,
            "faithfulness": faithfulness,
            "answer_relevancy": answer_relevancy,
            "answer_preview": answer[:200] if answer else "(답변 없음)"
        }
        results.append(item_result)

        # 중간 출력
        print(f"  Recall@5={retrieval_metrics.get('recall@5', 0):.3f}  "
              f"Precision@5={retrieval_metrics.get('precision@5', 0):.3f}  "
              f"MRR={retrieval_metrics['mrr']:.3f}  "
              f"Faithfulness={faithfulness:.3f}  "
              f"AnswerRel={answer_relevancy:.3f}  "
              f"({elapsed_ms}ms)")

        time.sleep(1)  # API rate limit 방지

    return results


# ──────────────────────────────────────────────
# 집계 및 리포트 생성
# ──────────────────────────────────────────────

def aggregate_results(results: list[dict]) -> dict:
    """쿼리별 결과를 집계해 평균 지표 계산"""
    valid = [r for r in results if "error" not in r]
    if not valid:
        return {}

    avg = {}
    for k in K_VALUES:
        avg[f"recall@{k}"] = round(sum(r["retrieval_metrics"].get(f"recall@{k}", 0) for r in valid) / len(valid), 4)
        avg[f"precision@{k}"] = round(sum(r["retrieval_metrics"].get(f"precision@{k}", 0) for r in valid) / len(valid), 4)

    avg["mrr"] = round(sum(r["retrieval_metrics"]["mrr"] for r in valid) / len(valid), 4)
    avg["faithfulness"] = round(sum(r["faithfulness"] for r in valid) / len(valid), 4)
    avg["answer_relevancy"] = round(sum(r["answer_relevancy"] for r in valid) / len(valid), 4)
    avg["avg_search_time_ms"] = round(sum(r["search_time_ms"] for r in valid) / len(valid))
    avg["overall"] = round((avg["recall@5"] + avg["mrr"] + avg["faithfulness"] + avg["answer_relevancy"]) / 4, 4)

    return avg


def grade(score: float) -> str:
    if score >= 0.9: return "Excellent"
    if score >= 0.75: return "Good"
    if score >= 0.6: return "Fair"
    return "Poor"


def generate_report(results: list[dict], agg: dict) -> str:
    from datetime import date

    lines = [
        "# RAG Eval Agent 평가 리포트",
        f"## {Path(ROOT).name}",
        "",
        f"**평가일**: {date.today()}",
        f"**Judge LLM**: {GEMINI_MODEL}",
        f"**평가 방법**: evaluate-rag 스킬 (Recall@k · Precision@k · MRR · Faithfulness · Answer Relevancy)",
        "",
        "---",
        "",
        "## 1. 전체 평균 지표",
        "",
        "| 지표 | 점수 | 등급 |",
        "|------|------|------|",
        f"| Recall@5 | {agg.get('recall@5', 0):.4f} | {grade(agg.get('recall@5', 0))} |",
        f"| Precision@5 | {agg.get('precision@5', 0):.4f} | {grade(agg.get('precision@5', 0))} |",
        f"| MRR | {agg.get('mrr', 0):.4f} | {grade(agg.get('mrr', 0))} |",
        f"| Faithfulness | {agg.get('faithfulness', 0):.4f} | {grade(agg.get('faithfulness', 0))} |",
        f"| Answer Relevancy | {agg.get('answer_relevancy', 0):.4f} | {grade(agg.get('answer_relevancy', 0))} |",
        f"| **종합 (4개 평균)** | **{agg.get('overall', 0):.4f}** | **{grade(agg.get('overall', 0))}** |",
        "",
        f"평균 검색 시간: {agg.get('avg_search_time_ms', 0)}ms",
        "",
        "---",
        "",
        "## 2. Recall@k 상세",
        "",
        "| k | Recall@k | Precision@k |",
        "|---|----------|-------------|",
    ]
    for k in K_VALUES:
        lines.append(f"| {k} | {agg.get(f'recall@{k}', 0):.4f} | {agg.get(f'precision@{k}', 0):.4f} |")

    lines += [
        "",
        "---",
        "",
        "## 3. 쿼리별 상세 결과",
        "",
        "| # | 쿼리 | Recall@5 | MRR | Faithfulness | AnswerRel | 검색수 | ms |",
        "|---|------|----------|-----|--------------|-----------|--------|-----|",
    ]
    for i, r in enumerate(results, 1):
        if "error" in r:
            lines.append(f"| {i} | {r['query']} | ERROR | - | - | - | - | - |")
            continue
        rm = r["retrieval_metrics"]
        lines.append(
            f"| {i} | {r['query']} "
            f"| {rm.get('recall@5', 0):.3f} "
            f"| {rm['mrr']:.3f} "
            f"| {r['faithfulness']:.3f} "
            f"| {r['answer_relevancy']:.3f} "
            f"| {r['num_hits']} "
            f"| {r['search_time_ms']} |"
        )

    lines += [
        "",
        "---",
        "",
        "## 4. RAGAS 기존 결과 vs Eval Agent 비교",
        "",
        "| 지표 | RAGAS (기존) | Eval Agent (신규) | 비고 |",
        "|------|-------------|------------------|------|",
        f"| Faithfulness | 0.9895 | {agg.get('faithfulness', 0):.4f} | LLM-as-Judge |",
        f"| Answer Relevancy | 0.6596 | {agg.get('answer_relevancy', 0):.4f} | 역질문 키워드 유사도 |",
        f"| Context Precision | 0.6342 | {agg.get('precision@5', 0):.4f} | Precision@5로 대체 |",
        f"| Recall@5 | 미측정 | {agg.get('recall@5', 0):.4f} | **신규 지표** |",
        f"| MRR | 미측정 | {agg.get('mrr', 0):.4f} | **신규 지표** |",
        "",
        "---",
        "",
        "## 5. 지표 해석",
        "",
        "### Recall@k — 검색 재현율",
        "```",
        "정의: 관련 문서 중 top-k 안에 포함된 비율",
        f"Recall@5 = {agg.get('recall@5', 0):.4f}",
        "키워드 기반 관련성 판단 (실제 레이블 대체)",
        "```",
        "",
        "### MRR — 평균 역순위",
        "```",
        "정의: 첫 번째 관련 문서 위치의 역수 평균",
        f"MRR = {agg.get('mrr', 0):.4f}",
        "1.0 = 항상 첫 번째에 관련 문서 위치",
        "```",
        "",
        "### Faithfulness — 환각 탐지",
        "```",
        "방법: LLM-as-Judge (Gemini)",
        f"점수 = {agg.get('faithfulness', 0):.4f}",
        "1.0 = 모든 답변 문장이 컨텍스트에 근거",
        "```",
        "",
        "### Answer Relevancy — 답변 관련성",
        "```",
        "방법: 역질문 생성 후 키워드 겹침 비율",
        f"점수 = {agg.get('answer_relevancy', 0):.4f}",
        "1.0 = 답변이 질문과 완전히 관련",
        "```",
        "",
        "---",
        "",
        "## 6. 개선 권고",
        "",
    ]

    if agg.get('recall@5', 0) < 0.6:
        lines.append("- **Recall@5 낮음**: 관련 문서가 검색 결과에 충분히 포함되지 않음 → 데이터셋 커버리지 확대 또는 청크 크기 조정")
    if agg.get('mrr', 0) < 0.7:
        lines.append("- **MRR 낮음**: 관련 문서가 상위에 위치하지 않음 → 리랭킹 전략 개선 또는 임베딩 모델 교체 검토")
    if agg.get('faithfulness', 0) < 0.9:
        lines.append("- **Faithfulness 낮음**: 환각 답변 감지 → 프롬프트 강화 또는 컨텍스트 필터링")
    if agg.get('answer_relevancy', 0) < 0.7:
        lines.append("- **Answer Relevancy 낮음**: 답변이 질문과 동떨어짐 → 검색 커버리지 또는 답변 생성 프롬프트 개선")

    lines.append("")
    lines.append(f"**종합 등급: {grade(agg.get('overall', 0))} ({agg.get('overall', 0):.4f} / 1.0)**")

    return "\n".join(lines)


# ──────────────────────────────────────────────
# 진입점
# ──────────────────────────────────────────────

async def main():
    results = await run_evaluation()
    agg = aggregate_results(results)

    print("\n" + "=" * 60)
    print("집계 결과")
    print("=" * 60)
    for key, val in agg.items():
        print(f"  {key:25s}: {val}")

    report = generate_report(results, agg)
    report_path = ROOT / "rag_eval_agent_report.md"
    report_path.write_text(report, encoding="utf-8")
    print(f"\n리포트 저장: {report_path}")

    # JSON 결과도 저장
    json_path = ROOT / "data" / "rag_eval_agent_results.json"
    json_path.parent.mkdir(exist_ok=True)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"results": results, "aggregate": agg}, f, ensure_ascii=False, indent=2)
    print(f"JSON 저장: {json_path}")


if __name__ == "__main__":
    asyncio.run(main())
