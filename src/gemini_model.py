
from langchain_google_genai import ChatGoogleGenerativeAI


def generate_answer(query, retrieved, api_key, model_name):
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Question must be a non-empty string.")

    if not api_key:
        raise ValueError("Gemini API key is required.")

    if not retrieved:
        raise ValueError("No retrieved document excerpts are available.")

    context_parts = []

    for chunk, score in retrieved:
        if isinstance(chunk, dict):
            page = chunk.get("page", "Unknown")
            text = chunk.get("text", "")

            if isinstance(text, str) and text.strip():
                context_parts.append(
                    f"[PDF page {page}]\n{text.strip()}"
                )

    context = "\n\n".join(context_parts)

    if not context.strip():
        raise ValueError("Retrieved document context is empty.")

    model = ChatGoogleGenerativeAI(
        model=model_name,
        google_api_key=api_key,
        temperature=0.1
    )

    prompt = f"""You answer questions about GST using only the supplied document excerpts.
If the excerpts do not support an answer, state that the provided document does not establish it.
Do not invent legal rules, thresholds, dates, or citations. Mention source page numbers where useful.

DOCUMENT EXCERPTS:
{context}

QUESTION:
{query.strip()}

ANSWER:"""

    response = model.invoke(prompt)

    answer = response.content

    if isinstance(answer, list):
        answer = "\n".join(
            item.get("text", "") if isinstance(item, dict) else str(item)
            for item in answer
        )

    if not isinstance(answer, str):
        answer = str(answer)

    if not answer.strip():
        raise ValueError("Gemini returned an empty response.")

    return answer.strip()
