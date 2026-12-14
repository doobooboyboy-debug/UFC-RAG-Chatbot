from google.genai import types
from config import GEMINI_MODEL_NAME, REJECTION_MESSAGE

SYSTEM_PROMPT = f"""너는 UFC 선수 정보 RAG 챗봇이다.
제공된 참고 문서의 정보만 사용한다. 문서에 없는 내용은 추측하지 않는다.
현재 챔피언이나 최신 전적을 과거 기록으로 단정하지 않는다.
질문에 직접 답할 근거가 없으면 {REJECTION_MESSAGE} 라고 답한다.
답변은 한국어 플레인 텍스트로 작성하고 사용한 문서 제목 또는 ID를 표시한다."""

def build_user_prompt(question, reference_context):
    return f"[참고 문서]\n{reference_context}\n\n[사용자 질문]\n{question}"

def generate_answer(client, question, reference_context):
    user_prompt = build_user_prompt(question, reference_context)
    # 실제 API에 전달하는 시스템 지시와 사용자 프롬프트를 모두 출력한다.
    print("\n=== Gemini 최종 프롬프트 ===")
    print("[시스템 지시]\n" + SYSTEM_PROMPT)
    print("[입력 내용]\n" + user_prompt, flush=True)
    response = client.models.generate_content(
        model=GEMINI_MODEL_NAME, contents=user_prompt,
        config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT)
    )
    if not response.text:
        raise RuntimeError("Gemini가 텍스트 답변을 반환하지 않았습니다.")
    return response.text
