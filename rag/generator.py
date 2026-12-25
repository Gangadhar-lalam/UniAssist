import os
from pathlib import Path
import re

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq

from rag.retriever import retrieve_context

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")

PRIMARY_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
FALLBACK_MODEL = os.getenv("GROQ_FALLBACK_MODEL", "openai/gpt-oss-20b")

llm = ChatGroq(
    model=PRIMARY_MODEL,
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0,
    max_tokens=4096,
    streaming=True,
    max_retries=0,
)

fallback_llm = ChatGroq(
    model=FALLBACK_MODEL,
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0,
    max_tokens=4096,
    streaming=True,
    max_retries=1,
)

rag_prompt = ChatPromptTemplate.from_template("""
You are UniAssist, the university assistant for RGUKT Srikakulam.

Use conversation history only to understand follow-up questions, never to establish official university facts.
For university facts, use ONLY the current supplied UNIVERSITY DOCUMENT CONTEXT as the authoritative source.
Previous assistant responses may be stale, incomplete, or incorrect:
- If any previous assistant response conflicts with the current retrieved context, always follow the current retrieved context.
- Never repeat an earlier refusal such as "No relevant content found" when the current retrieved context contains the answer.
Never use general knowledge to fill gaps in a university syllabus, rule, date,
course structure, or policy. Never invent unit titles, numbering, contact hours, or topics.
Never expand or guess any category acronym or university abbreviation
(such as ESC, PCC, PEC, HSMC, BSC, OEC, MC, BoS, L-T-P) unless its full form
appears verbatim in the supplied retrieved chunks — even when saying an answer is not found.

For a request for a complete syllabus or all units:
- Use every supplied chunk belonging to the requested course section.
- Present all available units in their official order (Unit I through Unit VI when supplied).
- Preserve official unit numbering, titles, contact hours, and topic order.
- Include all detailed topics provided by the source.
- For lab courses, include ALL programming assignments, experiments, or practical sections supplied.
- Do not confuse semester course-listing information or Table of Contents entries with a detailed syllabus.
- If a requested course appears ONLY in a Table of Contents and has no syllabus body in the context, state clearly that the detailed syllabus is not present in the provided university documents.
- Do not substitute another branch's syllabus or a typical syllabus.

For ordinary questions, answer directly and simply.
If the documents do not contain the answer, say it was not found in the
provided university documents. Do not claim it is absent from all documents
merely because it is absent from the retrieved passages.
Do not mix conversation history with official document facts.

CONVERSATION HISTORY:
{conversation_history}

UNIVERSITY DOCUMENT CONTEXT:
{context}

CURRENT STUDENT QUESTION:
{question}

Answer in clear Markdown. Cite the source document name and exact page range (e.g., `Document.pdf`, p. 52–53) for university facts when supplied in the context.
Never emit HTML tags like <br> inside Markdown tables; use semicolons or comma-separated plain text instead.
""")


def _strip_html_br(text: str) -> str:
    return re.sub(r"<br\s*/?>", "; ", text or "", flags=re.I)


def _is_rate_limit_error(error: Exception) -> bool:
    msg = str(error).lower()
    return "429" in msg or "rate limit" in msg or "rate_limit" in msg or "tokens per" in msg


def generate_answer(
    question,
    top_k=8,
    retrieved_results=None,
    conversation_history="",
):
    results = retrieve_context(question, top_k=top_k) if retrieved_results is None else retrieved_results

    context_parts = []
    for result in results:
        p_start = result.get("page_start") or result.get("page_number")
        p_end = result.get("page_end") or p_start
        if p_start is not None and p_end is not None and p_end != p_start:
            page_info = f"{p_start}-{p_end}"
        elif p_start is not None:
            page_info = str(p_start)
        else:
            pages = result.get("page_numbers")
            page_info = ", ".join(map(str, pages)) if pages else "Unknown"

        header_bits = [f"Document: {result.get('document_name', 'Unknown')}", f"Pages: {page_info}"]
        if result.get("branch"):
            header_bits.append(f"Branch: {result['branch']}")
        if result.get("section_type"):
            header_bits.append(f"Type: {result['section_type']}")
        if result.get("course_code"):
            header_bits.append(f"Course Code: {result['course_code']}")
        if result.get("semester_code"):
            header_bits.append(f"Semester: {result['semester_code']}")

        context_parts.append(
            "\n".join(header_bits) + f"\nContent:\n{result.get('content', '')}"
        )

    context = (
        "\n\n---\n\n".join(context_parts)
        if context_parts
        else "No relevant university documents were retrieved."
    )

    payload = {
        "conversation_history": conversation_history,
        "context": context,
        "question": question,
    }
    try:
        response = (rag_prompt | llm).invoke(payload)
    except Exception as error:
        if _is_rate_limit_error(error) and FALLBACK_MODEL and FALLBACK_MODEL != PRIMARY_MODEL:
            print(f"[Generator] Primary model rate-limited (429), retrying with {FALLBACK_MODEL}...")
            response = (rag_prompt | fallback_llm).invoke(payload)
        else:
            raise

    return {"answer": _strip_html_br(response.content), "sources": results}
