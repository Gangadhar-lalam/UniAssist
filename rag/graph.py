
import os
import re
import threading
from functools import lru_cache
from pathlib import Path
from typing import TypedDict, Annotated

from dotenv import load_dotenv
from psycopg.conninfo import make_conninfo

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")

os.environ.setdefault("LANGGRAPH_STRICT_MSGPACK", "true")

from langchain_core.messages import (
    HumanMessage,
    AIMessage,
    BaseMessage,
)
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.postgres import PostgresSaver

from rag.retriever import retrieve_context
from rag.generator import generate_answer


# --------------------------------------------------
# 1. PostgreSQL connection string
# --------------------------------------------------

def get_checkpoint_connection_string():

    required_variables = [
        "DB_HOST",
        "DB_PORT",
        "DB_NAME",
        "DB_USER",
        "DB_PASSWORD",
    ]

    missing_variables = [
        variable
        for variable in required_variables
        if not os.getenv(variable)
    ]

    if missing_variables:
        raise ValueError(
            f"Missing database environment variables: {missing_variables}"
        )

    return make_conninfo(
        host=os.getenv("DB_HOST"),
        port=int(os.getenv("DB_PORT")),
        dbname=os.getenv("DB_NAME"),
        user=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD"),
    )


# --------------------------------------------------
# 2. Define LangGraph state
# --------------------------------------------------

class UniAssistState(TypedDict, total=False):

    messages: Annotated[list[BaseMessage], add_messages]

    question: str

    retrieval_query: str

    retrieved_chunks: list[dict]
    
    answer: str

    sources: list[dict]


# --------------------------------------------------
# 3. Context-aware query rewriting helpers
# --------------------------------------------------

_CONTINUATION_START_RE = re.compile(
    r"^\s*(?:"
    r"and|also|or|but|so|then|now|next|else|"
    r"what\s+about|how\s+about|what\s+else|anything\s+else|"
    r"tell\s+me\s+more|explain\s+more|more\s+about|more\s+on|"
    r"for|in|from|about|only|except|same"
    r")\b",
    re.IGNORECASE,
)

_ANAPHORA_RE = re.compile(
    r"\b(?:"
    r"it|its|it's|they|them|their|theirs|"
    r"this|that|these|those|"
    r"he|she|his|her|him|"
    r"above|previous|earlier|mentioned|same|such|another|"
    r"former|latter|step\s+\d+|point\s+\d+"
    r")\b",
    re.IGNORECASE,
)

_CORE_PRONOUN_RE = re.compile(
    r"\b(?:it|its|it's|they|them|their|theirs|this|that|these|those)\b",
    re.IGNORECASE,
)

_COURSE_CODE_RE = re.compile(r"\b\d{2}[A-Z]{2}\s?[A-Z0-9]{4}\b", re.IGNORECASE)

_FOLLOWUP_EXACT_SET = {
    "why", "how", "yes", "no", "ok", "okay", "details", "more",
    "more details", "continue", "elaborate", "summarize", "summarise",
    "explain", "list them", "show them", "next",
}

_GENERIC_QUERY_WORDS = {
    # Question/filler/stop words
    "what", "which", "where", "when", "who", "whom", "whose", "why", "how",
    "are", "is", "was", "were", "be", "been", "being", "am", "do", "does", "did",
    "can", "could", "would", "should", "will", "shall", "may", "might", "must",
    "have", "has", "had", "the", "a", "an", "of", "to", "in", "on", "at", "by",
    "for", "from", "with", "about", "into", "over", "under", "after", "before",
    "between", "within", "during", "and", "or", "but", "if", "as", "than",
    "me", "my", "mine", "i", "you", "your", "yours", "we", "our", "ours",
    "please", "pls", "kindly", "give", "show", "tell", "explain", "describe",
    "provide", "list", "share", "get", "take", "make", "use", "know", "find",
    "need", "want", "require", "requires", "required", "include", "including",
    "follow", "following", "applicable", "available", "allowed",
    # Generic university/domain-independent nouns
    "college", "university", "rgukt", "srikakulam", "campus", "student", "students",
    "branch", "branches", "department", "dept", "sem", "semester", "year",
    "document", "documents", "doc", "docs", "form", "forms", "file", "files",
    "step", "steps", "procedure", "procedures", "process", "rule", "rules",
    "guideline", "guidelines", "requirement", "requirements", "eligible",
    "eligibility", "criteria", "fee", "fees", "deadline", "deadlines", "date",
    "dates", "time", "duration", "submit", "submission", "apply", "application",
    "approval", "approve", "approved", "contact", "details", "detail", "info",
    "information", "all", "full", "complete", "entire", "total", "limit",
    "minimum", "maximum", "min", "max", "number", "count", "percentage", "percent",
    "marks", "credit", "credits", "hour", "hours", "weightage", "penalty",
    "action", "punishment", "reason", "benefit", "benefits", "difference",
    "example", "examples", "summary", "overview", "meaning", "purpose", "cost",
    "amount", "salary", "stipend", "location", "venue", "address", "email",
    "phone", "link", "url", "format", "template", "proof", "letter", "copy",
    "copies", "code", "unit", "units", "syllabus", "module", "modules",
    "chapter", "chapters", "topic", "topics", "subject", "subjects",
    "course", "courses",
    # Numerals / ordinals
    "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "first", "second", "third", "fourth", "fifth", "sixth", "last", "next",
}

_REWRITE_PROMPT = ChatPromptTemplate.from_template("""You rewrite follow-up questions for a university RAG search system (RGUKT Srikakulam).

Given the recent conversation history and the latest student question:
- If the latest question depends on the recent conversation (missing subject, pronouns like "it/that/this", "all six units", "what documents are required?", etc.), rewrite it into ONE concise, standalone search question using ONLY the specific relevant topic from the conversation.
- Preserve the exact intent of the latest student question.
- NEVER mix in unrelated earlier topics from the conversation.
- If the latest question is already self-contained or switches to a new topic, return the latest question unchanged.
- Output ONLY the final rewritten question with no quotes, labels, preamble, or explanation.

RECENT CONVERSATION:
{recent_history}

LATEST STUDENT QUESTION:
{question}

STANDALONE SEARCH QUESTION:""")


@lru_cache(maxsize=1)
def get_rewriter_llm():
    """Create a cached non-streaming Groq client for query rewriting."""
    return ChatGroq(
        model=os.getenv("GROQ_MODEL"),
        api_key=os.getenv("GROQ_API_KEY"),
        temperature=0,
        streaming=False,
        disable_streaming=True,
    )


def _needs_contextual_rewrite(question: str, previous_messages: list[BaseMessage]) -> bool:
    """Lightweight deterministic check to avoid LLM rewriting for standalone queries."""
    if not previous_messages:
        return False

    cleaned = (question or "").strip()
    if not cleaned:
        return False

    lowered = cleaned.lower().strip("?!.,;: ")
    if lowered in _FOLLOWUP_EXACT_SET:
        return True

    if _CONTINUATION_START_RE.search(cleaned):
        return True

    # Queries mentioning an explicit course code without core pronouns are self-contained.
    if _COURSE_CODE_RE.search(cleaned) and not _CORE_PRONOUN_RE.search(cleaned):
        return False

    if _ANAPHORA_RE.search(cleaned):
        return True

    tokens = re.findall(r"[A-Za-z0-9][A-Za-z0-9&+.-]*", lowered)
    topic_tokens = [
        tok for tok in tokens
        if tok not in _GENERIC_QUERY_WORDS and not tok.isdigit() and len(tok) >= 2
    ]

    # If no specific topic word remains (e.g. "Give me all six units." or
    # "What documents are required?"), the question relies on prior context.
    return len(topic_tokens) == 0


def _format_recent_history(previous_messages: list[BaseMessage], max_messages: int = 6) -> str:
    """Format only the most recent messages concisely for contextual rewriting."""
    parts = []
    for message in previous_messages[-max_messages:]:
        content = message.content if isinstance(message.content, str) else ""
        content = content.strip()
        if not content:
            continue
        if isinstance(message, HumanMessage):
            role = "Student"
        elif isinstance(message, AIMessage):
            role = "UniAssist"
            if len(content) > 500:
                content = content[:500].rstrip() + "..."
        else:
            continue
        parts.append(f"{role}: {content}")
    return "\n".join(parts)


def rewrite_followup_query(question: str, previous_messages: list[BaseMessage]) -> str:
    """Rewrite a contextual follow-up into one standalone retrieval query.

    Uses a dedicated non-streaming LLM client with callbacks disabled so no
    tokens ever leak to the streaming chat response. Falls back cleanly to the
    original question on any failure.
    """
    recent_history = _format_recent_history(previous_messages, max_messages=6)
    if not recent_history:
        return question

    try:
        prompt_value = _REWRITE_PROMPT.invoke(
            {
                "recent_history": recent_history,
                "question": question,
            },
            config={"callbacks": []},
        )
        response = get_rewriter_llm().invoke(
            prompt_value,
            config={"callbacks": []},
        )
        rewritten = response.content if isinstance(response.content, str) else ""
        rewritten = rewritten.strip()
        # Strip any accidental label or wrapping quotes returned by the model.
        rewritten = re.sub(
            r"^(?:rewritten|standalone)(?:\s+search)?\s+question\s*:\s*",
            "",
            rewritten,
            flags=re.IGNORECASE,
        ).strip()
        if len(rewritten) >= 2 and rewritten[0] == rewritten[-1] and rewritten[0] in ('"', "'"):
            rewritten = rewritten[1:-1].strip()

        return rewritten if rewritten else question
    except Exception as error:
        print(f"[LangGraph] Query rewrite failed, using original question: {error}")
        return question


def _find_latest_human_index(messages: list[BaseMessage]):
    """Return the index of the most recent HumanMessage, or None if absent."""
    return next(
        (
            idx
            for idx in range(len(messages) - 1, -1, -1)
            if isinstance(messages[idx], HumanMessage)
        ),
        None,
    )


# --------------------------------------------------
# 4. Retrieve node
# --------------------------------------------------

def retrieve_node(state: UniAssistState):

    messages = state.get("messages", [])

    # Locate the latest student question and preceding conversation messages
    latest_human_index = _find_latest_human_index(messages)

    if latest_human_index is None:
        raise ValueError("No student question found in graph state.")

    question = messages[latest_human_index].content
    if not isinstance(question, str) or not question.strip():
        raise ValueError("No student question found in graph state.")

    question = question.strip()
    previous_messages = messages[:latest_human_index]

    print("\n[LangGraph] Retrieving relevant documents...")

    needs_rewrite = _needs_contextual_rewrite(question, previous_messages)
    if needs_rewrite:
        retrieval_query = rewrite_followup_query(question, previous_messages)
    else:
        retrieval_query = question

    print(f"[LangGraph] Original question: {question}")
    print(f"[LangGraph] Contextual rewrite used: {needs_rewrite}")
    print(f"[LangGraph] Retrieval query: {retrieval_query}")

    results = retrieve_context(
        question=retrieval_query,
        top_k=8,
    )

    print(f"[LangGraph] Retrieved {len(results)} chunks.")

    return {
        "question": question,
        "retrieval_query": retrieval_query,
        "retrieved_chunks": results,
    }


# --------------------------------------------------
# 5. Generate node with conversational memory
# --------------------------------------------------

def generate_node(state: UniAssistState):

    messages = state.get("messages", [])

    # Locate the latest student question instead of assuming messages[-1]
    latest_human_index = _find_latest_human_index(messages)

    if latest_human_index is not None:
        previous_messages = messages[:latest_human_index]
        fallback_question = messages[latest_human_index].content
    else:
        previous_messages = messages[:-1]
        fallback_question = ""

    question = state.get("question") or fallback_question

    retrieved_chunks = state.get("retrieved_chunks", [])
    
    # Collapse consecutive duplicate HumanMessages while preserving order and AI messages
    deduped_messages = []
    last_human_key = None

    for message in previous_messages:

        content = message.content

        if not isinstance(content, str):
            continue

        if isinstance(message, HumanMessage):
            normalized = content.strip().lower()
            if normalized and normalized == last_human_key:
                continue
            last_human_key = normalized
            deduped_messages.append(message)

        elif isinstance(message, AIMessage):
            last_human_key = None
            deduped_messages.append(message)

    # Use the most recent 12 previous messages after deduplication
    recent_messages = deduped_messages[-12:]
    
    history_parts = []
    last_ai_idx = max(
        (i for i, m in enumerate(recent_messages) if isinstance(m, AIMessage)),
        default=-1,
    )

    for idx, message in enumerate(recent_messages):
    
        if isinstance(message, HumanMessage):
            role = "Student"
            content = message.content

        elif isinstance(message, AIMessage):
            role = "UniAssist"
            content = message.content
            # Keep user messages and the most recent AI reply intact; cap older AI replies
            # to cut Groq input token usage while preserving follow-up continuity.
            if idx != last_ai_idx and len(content) > 500:
                content = content[:500].rstrip() + "..."

        else:
            continue

        history_parts.append(
            f"{role}: {content}"
        )
    
    conversation_history = (
        "\n".join(history_parts)
        if history_parts
        else "No previous conversation."
    )
    
    print("[LangGraph] Using conversation history...")
    print("[LangGraph] Generating answer...")

    # Generate using conversation history and document context
    result = generate_answer(
        question=question,
        retrieved_results=retrieved_chunks,
        conversation_history=conversation_history,
    )
    
    answer = result["answer"]

    sources = result.get("sources", [])

    return {
        "answer": answer,
        "sources": sources,
        "messages": [
            AIMessage(content=answer)
        ],
    }
    

# --------------------------------------------------
# 6. Build LangGraph workflow
# --------------------------------------------------

def build_graph(checkpointer):

    workflow = StateGraph(UniAssistState)

    workflow.add_node("retrieve", retrieve_node)

    workflow.add_node("generate", generate_node)

    workflow.add_edge(START, "retrieve")

    workflow.add_edge("retrieve", "generate")

    workflow.add_edge("generate", END)

    return workflow.compile(
        checkpointer=checkpointer
    )


# --------------------------------------------------
# 7. Run conversation with PostgreSQL persistence
# --------------------------------------------------

_checkpoint_setup_done = False
_checkpoint_setup_lock = threading.Lock()


def ensure_checkpoint_setup(checkpointer=None):
    """Run PostgresSaver.setup() once per process instead of on every chat message."""
    global _checkpoint_setup_done
    if _checkpoint_setup_done:
        return

    with _checkpoint_setup_lock:
        if _checkpoint_setup_done:
            return
        if checkpointer is not None:
            checkpointer.setup()
        else:
            connection_string = get_checkpoint_connection_string()
            with PostgresSaver.from_conn_string(connection_string) as cp:
                cp.setup()
        _checkpoint_setup_done = True


def run_chat(question: str, thread_id: str, callbacks=None):

    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    if not thread_id or not thread_id.strip():
        raise ValueError("A valid thread_id is required.")

    connection_string = get_checkpoint_connection_string()

    with PostgresSaver.from_conn_string(
        connection_string
    ) as checkpointer:

        ensure_checkpoint_setup(checkpointer)

        graph = build_graph(checkpointer)

        config = {
            "configurable": {
                "thread_id": thread_id,
            },
            "callbacks": callbacks or [],
        }

        result = graph.invoke(
            {
                "messages": [
                    HumanMessage(content=question)
                ]
            },
            config=config,
        )

        return {
            "answer": result["answer"],
            "sources": result.get("sources", []),
            "thread_id": thread_id,
        }
