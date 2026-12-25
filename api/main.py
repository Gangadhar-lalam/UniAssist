import queue
import threading
from contextlib import asynccontextmanager

from fastapi.responses import StreamingResponse
from langchain_core.callbacks import BaseCallbackHandler
from typing import Optional
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from rag.graph import run_chat, get_checkpoint_connection_string, ensure_checkpoint_setup
from langgraph.checkpoint.postgres import PostgresSaver

# --------------------------------------------------
# 1. Initialize FastAPI
# --------------------------------------------------

@asynccontextmanager
async def lifespan(_app: FastAPI):
    try:
        ensure_checkpoint_setup()
    except Exception as error:
        print(f"Checkpoint setup deferred (will retry on first request): {error}")
    yield


app = FastAPI(
    title="UniAssist API",
    description="API for the RGUKT Srikakulam University Assistant",
    version="1.0.0",
    lifespan=lifespan,
)


# --------------------------------------------------
# 2. Configure CORS
# --------------------------------------------------

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --------------------------------------------------
# 3. Request and response models
# --------------------------------------------------

class ChatRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=1,
        max_length=2000,
    )

    thread_id: Optional[str] = None


class SourceResponse(BaseModel):
    document_name: Optional[str] = None
    page_numbers: list[int] = Field(default_factory=list)
    similarity: Optional[float] = None
    content: Optional[str] = None


class ChatResponse(BaseModel):
    answer: str
    sources: list[SourceResponse]
    thread_id: str

class TokenQueueCallback(BaseCallbackHandler):

    def __init__(self, token_queue):
        self.token_queue = token_queue
        self.token_count = 0

    def on_llm_new_token(self, token: str, **kwargs):
        if token:
            self.token_count += 1
            self.token_queue.put(token)


# --------------------------------------------------
# 4. Health check endpoint
# --------------------------------------------------

@app.get("/")
def home():
    return {
        "message": "Welcome to UniAssist API",
        "status": "running",
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "application": "UniAssist",
    }


# --------------------------------------------------
# 5. Chat endpoint
# --------------------------------------------------

@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):

    question = request.question.strip()

    if not question:
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty.",
        )

    # Reuse the supplied conversation ID.
    # Create a new one if the client does not supply it.
    thread_id = request.thread_id or str(uuid4())

    try:

        # Call the existing LangGraph workflow
        result = run_chat(
            question=question,
            thread_id=thread_id,
        )

        # Normalize source information for the frontend
        sources = []

        for source in result.get("sources", []):

            pages = source.get("page_numbers")

            if not pages and source.get("page_number") is not None:
                pages = [source["page_number"]]

            sources.append(
                SourceResponse(
                    document_name=source.get("document_name"),
                    page_numbers=[
                        int(page) for page in (pages or [])
                    ],
                    similarity=(
                        float(source["similarity"])
                        if source.get("similarity") is not None
                        else None
                    ),
                    content=source.get("content"),
                )
            )

        return ChatResponse(
            answer=result["answer"],
            sources=sources,
            thread_id=thread_id,
        )

    except HTTPException:
        raise

    except Exception as error:

        # Keep technical details in the backend terminal.
        print(f"Chat API error: {error}")

        raise HTTPException(
            status_code=500,
            detail="Unable to process your question. Please try again.",
        ) from error



# --------------------------------------------------
# 6. Streaming chat endpoint
# --------------------------------------------------

@app.post("/chat/stream")
def stream_chat(request: ChatRequest):
    question = request.question.strip()

    if not question:
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty."
        )

    thread_id = request.thread_id or str(uuid4())

    token_queue = queue.Queue()
    stop_signal = object()
    callback = TokenQueueCallback(token_queue)

    def run_graph():
        try:
            result = run_chat(
                question=question,
                thread_id=thread_id,
                callbacks=[callback],
            )

            # If no tokens were streamed, send the final answer.
            if callback.token_count == 0:
                answer = result.get("answer", "")
                if answer:
                    token_queue.put(answer)

        except Exception as error:
            print("Streaming error:", error)
            token_queue.put(error)

        finally:
            token_queue.put(stop_signal)

    def generate_tokens():
        worker = threading.Thread(
            target=run_graph,
            daemon=True,
        )
        worker.start()

        while True:
            item = token_queue.get()

            if item is stop_signal:
                break

            if isinstance(item, Exception):
                yield f"\nError: {item}"
                break

            yield item

    return StreamingResponse(
        generate_tokens(),
        media_type="text/plain; charset=utf-8",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


# --------------------------------------------------

@app.delete("/conversations/{thread_id}")
def delete_conversation(thread_id: str):

    if not thread_id.strip():
        raise HTTPException(
            status_code=400,
            detail="Invalid conversation ID."
        )

    try:
        connection_string = get_checkpoint_connection_string()

        with PostgresSaver.from_conn_string(
            connection_string
        ) as checkpointer:

            # Delete persisted LangGraph state
            checkpointer.delete_thread(thread_id)

        return {
            "message": "Conversation deleted successfully.",
            "thread_id": thread_id,
        }

    except Exception as error:

        print(f"Conversation deletion error: {error}")

        raise HTTPException(
            status_code=500,
            detail="Unable to delete the conversation."
        ) from error


# Admin-only PDF management endpoints
from api.admin_documents import router as admin_documents_router
app.include_router(admin_documents_router)
