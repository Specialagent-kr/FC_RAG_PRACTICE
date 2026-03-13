"""Gemini API 클라이언트 — 번역 + 답변 생성"""
import asyncio
from concurrent.futures import ThreadPoolExecutor
import google.generativeai as genai
from src.config import GEMINI_API_KEY, GEMINI_MODEL

genai.configure(api_key=GEMINI_API_KEY)
model = genai.GenerativeModel(GEMINI_MODEL)
executor = ThreadPoolExecutor()


async def translate_to_korean(text: str) -> str:
    """영문일 때만 번역 (불필요한 API 호출 방지)"""
    # 앞 50자에 비ASCII 문자가 없으면 영문으로 판단
    if not any(ord(c) > 127 for c in text[:50]):
        def _call():
            return model.generate_content(
                f'다음 텍스트를 자연스러운 한국어로 번역해. 번역문만 출력:\n{text}'
            ).text
        return await asyncio.get_event_loop().run_in_executor(executor, _call)
    return text


async def generate_answer(query: str, contexts: list[str]) -> str:
    """컨텍스트를 바탕으로 한국어 답변 생성"""
    context_text = '\n\n'.join(contexts[:5])

    def _call():
        prompt = f"""다음 컨텍스트를 바탕으로 질문에 답해줘.

컨텍스트:
{context_text}

질문: {query}

답변은 한국어로 3~5문장으로 작성해. 컨텍스트에 없는 내용은 추측하지 마."""
        return model.generate_content(prompt).text

    return await asyncio.get_event_loop().run_in_executor(executor, _call)


def check_gemini_connection() -> bool:
    """Gemini API 연결 상태 확인"""
    try:
        result = model.generate_content('안녕')
        return bool(result.text)
    except Exception:
        return False
