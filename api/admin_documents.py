import json
import os
import re
import secrets
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from fastapi import APIRouter, Depends, File, Header, HTTPException, UploadFile

load_dotenv()

router = APIRouter(prefix="/admin", tags=["Admin documents"])
PROJECT_ROOT = Path(__file__).resolve().parents[1]
STAGING_DIR = PROJECT_ROOT / "data" / "admin_staging"
MAX_UPLOAD_BYTES = 30 * 1024 * 1024
SIMILARITY_THRESHOLD = 0.80


def require_admin(authorization: str | None = Header(default=None)):
    expected = os.getenv("UNIASSIST_ADMIN_TOKEN", "").strip()
    if not expected:
        raise HTTPException(
            status_code=503,
            detail="Admin access is not configured. Set UNIASSIST_ADMIN_TOKEN in the project .env file.",
        )
    supplied = ""
    if authorization and authorization.lower().startswith("bearer "):
        supplied = authorization[7:].strip()
    if not supplied or not secrets.compare_digest(supplied, expected):
        raise HTTPException(status_code=401, detail="Invalid admin token.")
    return True


def _safe_filename(filename: str) -> str:
    name = Path(filename or "document.pdf").name
    name = re.sub(r"[^A-Za-z0-9._ -]", "_", name).strip(" .")
    if not name or not name.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are accepted.")
    return name[:180]


def _word_shingles(text: str, size: int = 5):
    words = re.findall(r"\w+", (text or "").lower())
    if not words:
        return set()
    if len(words) < size:
        return set(words)
    return {" ".join(words[i:i + size]) for i in range(len(words) - size + 1)}


def _similarity(first: str, second: str) -> float:
    a, b = _word_shingles(first), _word_shingles(second)
    union = a | b
    return len(a & b) / len(union) if union else 0.0


def _read_pending(pending_id: str):
    if not re.fullmatch(r"[0-9a-f]{32}", pending_id or ""):
        raise HTTPException(status_code=404, detail="Pending upload not found.")
    folder = STAGING_DIR / pending_id
    metadata_path = folder / "metadata.json"
    pdf_path = folder / "upload.pdf"
    if not metadata_path.is_file() or not pdf_path.is_file():
        raise HTTPException(status_code=404, detail="Pending upload has expired or was removed.")
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Could not read pending upload metadata.") from exc
    return folder, pdf_path, metadata


def _list_documents():
    from database.connection import get_connection
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """SELECT document_id, document_name, source_path, version,
                          status, created_at, updated_at
                   FROM ingested_documents
                   ORDER BY document_name;"""
            )
            rows = cur.fetchall()
    keys = ("document_id", "document_name", "source_path", "version", "status", "created_at", "updated_at")
    return [dict(zip(keys, row)) for row in rows]


@router.get("/documents")
def list_documents(_=Depends(require_admin)):
    documents = _list_documents()
    return {"documents": documents, "count": len(documents)}


@router.post("/documents/upload")
def upload_document(file: UploadFile = File(...), _=Depends(require_admin)):
    # Load PDF and ingestion libraries only when an admin uploads a document.
    from docling.document_converter import DocumentConverter
    from database.vector_store import (
        find_document_by_hash, get_all_document_texts, get_document_record,
        get_document_text,
    )
    from ingestion.chunker import chunk_document
    from ingestion.document_loader import (
        RAW_DOCUMENTS_DIR, calculate_file_hash, generate_document_id,
    )

    filename = _safe_filename(file.filename)
    STAGING_DIR.mkdir(parents=True, exist_ok=True)
    pending_id = uuid.uuid4().hex
    pending_folder = STAGING_DIR / pending_id
    pending_folder.mkdir(parents=True, exist_ok=False)
    staged_pdf = pending_folder / "upload.pdf"

    try:
        total = 0
        with staged_pdf.open("wb") as output:
            while True:
                block = file.file.read(1024 * 1024)
                if not block:
                    break
                total += len(block)
                if total > MAX_UPLOAD_BYTES:
                    raise HTTPException(status_code=413, detail="PDF exceeds the 30 MB upload limit.")
                output.write(block)
        if total < 5 or staged_pdf.read_bytes()[:5] != b"%PDF-":
            raise HTTPException(status_code=400, detail="The uploaded file is not a valid PDF.")

        file_hash = calculate_file_hash(staged_pdf)
        exact = find_document_by_hash(file_hash)
        if exact:
            shutil.rmtree(pending_folder, ignore_errors=True)
            return {
                "status": "duplicate",
                "message": f"This exact PDF is already registered as {exact['document_name']}.",
                "existing_document": exact["document_name"],
            }

        target_path = RAW_DOCUMENTS_DIR / filename
        document_id = generate_document_id(target_path)
        current = get_document_record(document_id)

        converter = DocumentConverter()
        converted = converter.convert(str(staged_pdf))
        loaded = {
            "document_id": document_id,
            "document_name": filename,
            "source_path": str(target_path.resolve()),
            "file_hash": file_hash,
            "document": converted.document,
        }
        chunks = chunk_document(loaded)
        if not chunks:
            raise HTTPException(status_code=422, detail="No usable text or tables could be extracted from this PDF.")
        new_text = "\n".join(chunk["content"] for chunk in chunks)

        pending = {
            "pending_id": pending_id,
            "filename": filename,
            "file_hash": file_hash,
            "document_id": document_id,
            "target_path": str(target_path.resolve()),
            "chunk_count": len(chunks),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "decision": "new",
            "version": 1,
            "similar_document": None,
            "similarity": None,
        }

        if current:
            old_text = "\n".join(get_document_text(document_id))
            similarity = _similarity(new_text, old_text)
            pending.update({
                "decision": "replacement",
                "version": int(current["version"]) + 1,
                "similar_document": current["document_name"],
                "similarity": similarity,
            })
            message = (
                f"Possible update to {current['document_name']} (version {current['version']}). "
                f"Text similarity: {similarity:.1%}. Approve to replace its indexed chunks."
            )
        else:
            existing = get_all_document_texts()
            candidates = []
            for other_id, record in existing.items():
                score = _similarity(new_text, record["text"])
                if score >= SIMILARITY_THRESHOLD:
                    candidates.append((score, other_id, record["document_name"]))
            if candidates:
                candidates.sort(reverse=True)
                score, other_id, other_name = candidates[0]
                pending.update({
                    "decision": "similar_new_document",
                    "similar_document": other_name,
                    "similar_document_id": other_id,
                    "similarity": score,
                })
                message = (
                    f"This PDF is {score:.1%} similar to {other_name}. "
                    "Approve only if it should be added as a separate document."
                )
            else:
                message = "New PDF parsed successfully. Approve to generate embeddings and add it to the knowledge base."

        (pending_folder / "metadata.json").write_text(
            json.dumps(pending, indent=2), encoding="utf-8"
        )
        return {
            "status": "pending_approval",
            "pending": pending,
            "message": message,
        }

    except HTTPException:
        shutil.rmtree(pending_folder, ignore_errors=True)
        raise
    except Exception as exc:
        shutil.rmtree(pending_folder, ignore_errors=True)
        print(f"Admin PDF upload failed: {exc}")
        raise HTTPException(status_code=500, detail="Could not process this PDF. Check the API terminal for details.") from exc
    finally:
        file.file.close()


@router.post("/documents/{pending_id}/approve")
def approve_document(pending_id: str, _=Depends(require_admin)):
    # Heavy PDF parsing and embedding packages are loaded only on approval.
    from docling.document_converter import DocumentConverter
    from database.vector_store import replace_document_chunks
    from ingestion.chunker import chunk_document
    from ingestion.embedding_generator import embed_chunks

    folder, staged_pdf, pending = _read_pending(pending_id)
    target_path = Path(pending["target_path"])
    target_path.parent.mkdir(parents=True, exist_ok=True)
    backup_path = folder / "previous.pdf"
    had_previous = target_path.exists()

    try:
        # Re-run parsing at approval time so no untrusted serialized chunks are used.
        converter = DocumentConverter()
        converted = converter.convert(str(staged_pdf))
        loaded = {
            "document_id": pending["document_id"],
            "document_name": pending["filename"],
            "source_path": str(target_path.resolve()),
            "file_hash": pending["file_hash"],
            "document": converted.document,
        }
        chunks = chunk_document(loaded)
        if not chunks:
            raise ValueError("No chunks were produced during approval processing.")
        embedded = embed_chunks(chunks, batch_size=32, show_progress_bar=True)

        if had_previous:
            shutil.copy2(target_path, backup_path)
        approved_copy = folder / "approved.pdf"
        shutil.copy2(staged_pdf, approved_copy)
        os.replace(approved_copy, target_path)
        try:
            stored = replace_document_chunks(
                chunks=embedded,
                document_id=pending["document_id"],
                document_name=pending["filename"],
                source_path=str(target_path.resolve()),
                file_hash=pending["file_hash"],
                version=int(pending["version"]),
            )
        except Exception:
            if had_previous and backup_path.exists():
                os.replace(backup_path, target_path)
            elif target_path.exists():
                target_path.unlink()
            raise

        shutil.rmtree(folder, ignore_errors=True)
        return {
            "status": "ingested",
            "message": f"{pending['filename']} was added to the knowledge base.",
            "document_id": pending["document_id"],
            "version": pending["version"],
            "chunks_stored": stored,
        }
    except HTTPException:
        raise
    except Exception as exc:
        print(f"Admin approval failed: {exc}")
        raise HTTPException(status_code=500, detail="Could not complete ingestion. The previous indexed version was preserved if this was an update.") from exc


@router.delete("/documents/{pending_id}/reject")
def reject_document(pending_id: str, _=Depends(require_admin)):
    folder, _, pending = _read_pending(pending_id)
    shutil.rmtree(folder, ignore_errors=True)
    return {"status": "rejected", "message": f"Upload of {pending['filename']} was rejected. Existing vectors were not changed."}
