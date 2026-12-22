import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

from rag.retriever import retrieve_context

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")

llm = ChatGroq(
    model=os.getenv("GROQ_MODEL"),
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0,
    streaming=True,
)

rag_prompt = ChatPromptTemplate.from_template("""
You are UniAssist, the university assistant for RGUKT Srikakulam.

Use conversation history only to understand follow-up questions, never to establish official university facts.
For university facts, use ONLY the current supplied UNIVERSITY DOCUMENT CONTEXT as the authoritative source.
Previous assistant responses may be stale, incomplete, or incorrect:
- If any previous assistant response conflicts with the current retrieved context, always follow the current retrieved context.
- Never repeat an earlier refusal such as "No relevant content found" when the current retrieved context contains the answer.
Never use general knowledge to fill gaps in a university syllabus, rule, date,
course structure, or policy. Never invent unit titles, numbering, or topics.
Never expand or guess any acronym or university abbreviation (such as BoS, PEC, L-T-P, OEC, PCC)
unless its full form appears verbatim in the supplied retrieved chunks — even when saying an answer is not found.

For a request for a complete syllabus or all units:
- Use every supplied chunk belonging to the requested course section.
- Present all available units in their official order.
- Preserve official unit numbering, titles, contact hours, and topic order.
- Include all detailed topics provided by the source.
- A single source chunk may contain more than one unit; separate those units
  only where their boundaries are clear in the source text.
- Do not confuse semester course-listing information with the detailed syllabus.
- If the supplied context includes the complete sequence through Unit VI, do not
  claim that the detailed syllabus is missing.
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

Answer in clear Markdown. Cite the source document and page number(s) for
university facts when those details are supplied in the context.
Never emit HTML tags like <br> inside Markdown tables; use semicolons or comma-separated plain text instead.
""")


def generate_answer(
    question,
    top_k=16,
    retrieved_results=None,
    conversation_history="",
):
    if retrieved_results is None:
        results = retrieve_context(question, top_k=top_k)
    else:
        results = retrieved_results

    context_parts = []
    for result in results:
        pages = result.get("page_numbers")
        if not pages and result.get("page_number") is not None:
            pages = [result["page_number"]]
        page_info = ", ".join(map(str, pages)) if pages else "Unknown"
        context_parts.append(
            f"Document: {result.get('document_name', 'Unknown')}\n"
            f"Pages: {page_info}\n"
            f"Content: {result.get('content', '')}"
        )
    
    context = (
        "\n\n".join(context_parts)
        if context_parts
        else "No relevant university documents were retrieved."
    )

    response = (rag_prompt | llm).invoke({
        "conversation_history": conversation_history,
        "context": context,
        "question": question,
    })

    return {"answer": response.content, "sources": results}
