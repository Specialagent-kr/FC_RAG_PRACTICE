"""검색 테스트 스크립트 — 실행: python scripts/test_search.py [--full]"""
import sys
import asyncio
import os
import warnings
from pathlib import Path

# Pydantic V1 경고 억제
warnings.filterwarnings("ignore", category=UserWarning, module="langchain_core")
warnings.filterwarnings("ignore", category=DeprecationWarning, module="ragas")

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import validate_config, GEMINI_API_KEY
from src.rag_engine import rag_query
from src.pinecone_client import get_pinecone_client

# Phase 4 테스트 쿼리 5개
TEST_QUERIES = [
    "AI Agent란 무엇인가?",
    "RAG와 Fine-tuning의 차이는?",
    "2025년 주요 AI 트렌드는?",
    "Vector Database가 왜 필요한가?",
    "Chunking 전략은 어떻게 결정하나?"
]

# Phase 2 샘플 쿼리 3개 (빠른 테스트)
SAMPLE_QUERIES = TEST_QUERIES[:3]

# ContextPrecision용 임의 reference (Gemini가 생성한 전문가 수준 정답)
REFERENCES = [
    "AI 에이전트는 환경을 인식하고, 특정 목표를 달성하기 위해 자율적으로 행동하는 시스템입니다. "
    "이는 도구와 메모리를 활용하여 환경과 상호작용하며, 학습, 추론, 계획 등의 능력을 활용하여 복잡한 문제를 해결합니다.",

    "RAG(Retrieval-Augmented Generation)는 외부 지식 베이스에서 관련 정보를 검색하여 LLM 응답의 정확성과 최신성을 높이는 방식이며, "
    "별도 학습 없이 즉시 적용 가능합니다. 반면 Fine-tuning은 특정 데이터셋으로 모델 가중치를 재학습하여 특정 도메인이나 태스크에 "
    "최적화하는 방식으로 두 방법은 상호 보완적으로 활용됩니다.",

    "2025년에는 멀티모달 및 추론 능력이 강화되며, 특정 도메인에 특화된 소형 모델과 AI 에이전트의 활용이 크게 확산될 전망입니다. "
    "아울러 AI의 신뢰성, 책임 있는 활용, 그리고 규제 및 거버넌스 확산이 다시금 중요한 이슈로 부상할 전망입니다.",

    "Vector Database는 기존 관계형 또는 NoSQL 데이터베이스가 지원하지 않는 고차원 벡터의 효율적인 유사성 검색(Similarity Search)을 "
    "지원하기 위해 필수적입니다. 이는 의미론적 이해가 필요하여 유사한 데이터에서 관련성 높은 결과를 찾아야 하는 AI/ML 애플리케이션, "
    "시맨틱 유사 검색, 추천 시스템, RAG 등 다양한 분야에서 활용됩니다.",

    "청킹 전략은 애플리케이션의 목표(예: RAG의 정확성 향상), 문서 데이터의 구조와 특성, 그리고 활용하려는 LLM의 컨텍스트 윈도우 "
    "한계를 종합적으로 고려하여 결정됩니다. 정보 손실을 최소화하면서 검색 효율성과 생성 답변 품질을 극대화하는 방향으로 "
    "청크 크기, 오버랩, 그리고 분할 방식을 신중하게 선택하고 실험하여 결정합니다.",
]


async def run_tests(queries: list[str], pc=None) -> tuple[bool, list[dict]]:
    """쿼리 목록 테스트 실행 — (전체 통과 여부, 결과 목록) 반환"""
    print(f"\n{'번호':<4} {'쿼리':<35} {'결과 수':>6} {'평균 점수':>10} {'답변':>6} {'시간(ms)':>10}")
    print("-" * 75)

    all_pass = True
    results_data = []

    for i, query in enumerate(queries, 1):
        try:
            result = await rag_query(query, gen_answer=True, pc=pc)
            stats = result['stats']
            answer_ok = 'OK' if result['answer'] else 'NO'
            time_ok = '' if stats['search_time_ms'] <= 15000 else ' [느림]'

            print(f"{i:<4} {query[:33]:<35} {stats['total']:>6} {stats['avg_score']:>10.4f} {answer_ok:>6} {stats['search_time_ms']:>8}{time_ok}")

            if stats['total'] < 5:
                print(f"     [경고] 검색 결과 5개 미만 (기준 미달)")
                all_pass = False
            if not result['answer']:
                all_pass = False

            # TEST_QUERIES 인덱스에서 reference 매칭
            ref_idx = TEST_QUERIES.index(query) if query in TEST_QUERIES else -1
            reference = REFERENCES[ref_idx] if ref_idx >= 0 else ''

            results_data.append({
                'query': query,
                'answer': result['answer'] or '',
                'contexts': [r['content'] for r in result['results']],
                'reference': reference,
                'search_time_ms': stats['search_time_ms'],
                'avg_score': stats['avg_score'],
                'total': stats['total'],
            })

        except Exception as e:
            print(f"{i:<4} {query[:33]:<35} {'오류':>6} {str(e)[:40]}")
            all_pass = False

    return all_pass, results_data


def run_ragas_evaluation(results_data: list[dict]) -> dict:
    """RAGAS 평가 실행 (Gemini judge) — 동기 함수"""
    print("\n" + "=" * 60)
    print("RAGAS 품질 평가 (Judge: Gemini)")
    print("=" * 60)

    try:
        from google import genai
        from ragas.llms import llm_factory
        from ragas.embeddings.base import LangchainEmbeddingsWrapper
        from langchain_google_genai import GoogleGenerativeAIEmbeddings
        from ragas.metrics._faithfulness import Faithfulness
        from ragas.metrics._answer_relevance import AnswerRelevancy
        from ragas.metrics._context_precision import ContextPrecision
        import numpy as np
        from ragas import evaluate
        from datasets import Dataset

        # Gemini judge LLM 설정
        client = genai.Client(api_key=GEMINI_API_KEY)
        llm = llm_factory('gemini-2.5-flash', provider='google', client=client)

        # AnswerRelevancy용 임베딩 — LangchainEmbeddingsWrapper로 래핑
        lc_emb = GoogleGenerativeAIEmbeddings(
            model='models/gemini-embedding-001',
            google_api_key=GEMINI_API_KEY
        )
        emb = LangchainEmbeddingsWrapper(lc_emb)

        print(f"Judge LLM  : gemini-2.5-flash")
        print(f"Embeddings : gemini-embedding-001 (LangchainEmbeddingsWrapper)")

        # 평가 데이터셋 구성 (reference 포함)
        eval_data = {
            'question':    [r['query']     for r in results_data],
            'answer':      [r['answer']    for r in results_data],
            'contexts':    [r['contexts']  for r in results_data],
            'ground_truth':[r['reference'] for r in results_data],
        }
        dataset = Dataset.from_dict(eval_data)

        # 3개 메트릭 정의
        metrics = [
            Faithfulness(llm=llm),
            AnswerRelevancy(llm=llm, embeddings=emb),
            ContextPrecision(llm=llm),
        ]

        print(f"평가 대상  : {len(results_data)}개 쿼리")
        print(f"평가 지표  : Faithfulness, AnswerRelevancy, ContextPrecision")
        print(f"참고       : ContextPrecision의 ground_truth는 Gemini가 생성한 임의 reference")
        print("평가 중... (Gemini API 호출 중)")

        ragas_result = evaluate(dataset, metrics=metrics)

        # 결과값이 list로 반환될 수 있어 float으로 변환
        def _score(v):
            if isinstance(v, (list, np.ndarray)):
                vals = [x for x in v if x is not None and not (isinstance(x, float) and np.isnan(x))]
                return float(np.mean(vals)) if vals else 0.0
            return float(v) if v is not None else 0.0

        faith   = _score(ragas_result['faithfulness'])
        ar      = _score(ragas_result['answer_relevancy'])
        cp      = _score(ragas_result['context_precision'])
        avg     = (faith + ar + cp) / 3

        print("\n[RAGAS 평가 결과]")
        print(f"  Faithfulness      : {faith:.4f}  (답변이 컨텍스트에 근거하는가)")
        print(f"  Answer Relevancy  : {ar:.4f}  (답변이 질문과 관련 있는가)")
        print(f"  Context Precision : {cp:.4f}  (검색된 컨텍스트가 정답과 관련 있는가)")
        print(f"  {'─'*47}")
        print(f"  평균 점수         : {avg:.4f}")

        grade = 'Excellent' if avg >= 0.85 else 'Good' if avg >= 0.70 else 'Fair' if avg >= 0.55 else 'Poor'
        print(f"  등급              : {grade}")

        return {
            'faithfulness': faith,
            'answer_relevancy': ar,
            'context_precision': cp,
            'average': avg,
            'grade': grade,
        }

    except Exception as e:
        print(f"[오류] RAGAS 평가 실패: {e}")
        import traceback
        traceback.print_exc()
        return {}


async def main():
    full_test = '--full' in sys.argv

    print("=" * 60)
    print("RAG 검색 테스트")
    print("=" * 60)

    try:
        validate_config()
    except ValueError as e:
        print(f"\n[오류] 환경변수: {e}")
        sys.exit(1)

    pc = get_pinecone_client()
    queries = TEST_QUERIES if full_test else SAMPLE_QUERIES
    mode = "Phase 4 전체" if full_test else "Phase 2 샘플"
    print(f"\n{mode} 테스트 ({len(queries)}개 쿼리)")

    all_pass, results_data = await run_tests(queries, pc)

    print("\n" + "=" * 60)
    if all_pass:
        print("[PASS] 모든 기본 테스트 통과!")
    else:
        print("[FAIL] 일부 테스트 실패. 위 결과를 확인하세요.")

    if full_test:
        print("\nPhase 4 검증 기준:")
        print("  - 질문당 검색 결과: 5개 이상")
        print("  - AI 답변: 한국어로 생성")
        print("  - 응답 시간: 15초 이내")

        # RAGAS 평가 (asyncio 이벤트 루프 충돌 방지 — 별도 스레드에서 실행)
        valid = [r for r in results_data if r['answer'] and r['contexts']]
        if valid:
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor() as pool:
                future = pool.submit(run_ragas_evaluation, valid)
                ragas_scores = future.result(timeout=600)
        else:
            print("\n[경고] RAGAS 평가 불가 — 유효한 결과 없음")


if __name__ == '__main__':
    asyncio.run(main())
