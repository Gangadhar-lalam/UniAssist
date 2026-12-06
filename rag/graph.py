
import os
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

    conversation_history: str

    retrieved_chunks: list[dict]

    answer: str

    sources: list[dict]


# --------------------------------------------------
# 3. Retrieve node
# --------------------------------------------------

def retrieve_node(state: UniAssistState):

    messages = state.get("messages", [])

    # Find the latest student question
    question = next(
        (
            message.content
            for message in reversed(messages)
            if isinstance(message, HumanMessage)
        ),
        None,
    )

    if not question:
        raise ValueError("No student question found in graph state.")

    print("\n[LangGraph] Retrieving relevant documents...")

    # Follow-up questions often omit the subject ("give me all six units").
    # Include recent student questions so retrieval retains the subject.
    prior_student_questions = [
        message.content
        for message in messages[:-1]
        if isinstance(message, HumanMessage)
        and isinstance(message.content, str)
        and message.content.strip()
    ][-3:]

    retrieval_query = "\\n".join(prior_student_questions + [question])

    results = retrieve_context(
        question=retrieval_query,
        top_k=16,
    )

    print(f"[LangGraph] Retrieved {len(results)} chunks.")

    return {
        "question": question,
        "retrieved_chunks": results,
    }


# --------------------------------------------------
# 4. Generate node with conversational memory
# --------------------------------------------------

def generate_node(state: UniAssistState):

    question = state["question"]

    retrieved_chunks = state.get("retrieved_chunks", [])

    messages = state.get("messages", [])

    # Exclude the latest question from previous conversation history
    previous_messages = messages[:-1]

    # Use the most recent 12 previous messages
    previous_messages = previous_messages[-12:]

    history_parts = []

    for message in previous_messages:

        if isinstance(message, HumanMessage):
            role = "Student"

        elif isinstance(message, AIMessage):
            role = "UniAssist"

        else:
            continue

        content = message.content

        if isinstance(content, str):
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
# 5. Build LangGraph workflow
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
# 6. Run conversation with PostgreSQL persistence
# --------------------------------------------------

def run_chat(question: str, thread_id: str, callbacks=None):

    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    if not thread_id or not thread_id.strip():
        raise ValueError("A valid thread_id is required.")

    connection_string = get_checkpoint_connection_string()

    with PostgresSaver.from_conn_string(
        connection_string
    ) as checkpointer:

        checkpointer.setup()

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
