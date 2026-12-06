import argparse
import re
import traceback
from pathlib import Path

from ingestion.document_loader import (
    RAW_DOCUMENTS_DIR,
    calculate_file_hash,
    discover_documents,
    generate_document_id,
    load_document,
)
from ingestion.chunker import chunk_document
from ingestion.embedding_generator import embed_chunks
from database.vector_store import (
    document_has_chunks,
    find_document_by_hash,
    get_all_document_texts,
    get_document_record,
    get_document_text,
    register_existing_document,
    replace_document_chunks,
)


def _word_shingles(text, size=5):
    words = re.findall(r"\w+", text.lower())
    if not words:
        return set()
    if len(words) < size:
        return set(words)
    return {
        " ".join(words[index:index + size])
        for index in range(len(words) - size + 1)
    }


def text_similarity(first_text, second_text):
    """Jaccard similarity over word shingles; returns a value from 0 to 1."""
    first = _word_shingles(first_text)
    second = _word_shingles(second_text)

    if not first or not second:
        return 0.0

    union = first | second
    return len(first & second) / len(union) if union else 0.0


def _confirm(prompt, interactive):
    if not interactive:
        return False
    answer = input(f"{prompt} [y/N]: ").strip().lower()
    return answer in {"y", "yes"}


def ingest_documents(
    directory=RAW_DOCUMENTS_DIR,
    interactive=True,
    similarity_threshold=0.80,
):
    """
    Incremental PDF ingestion.

    - Exact byte-identical PDFs are skipped using SHA-256.
    - Existing chunked documents are registered once without re-embedding.
    - Changed PDFs at the same source path are flagged for approval.
    - Similar PDFs with a different document ID are flagged for review.
    - Approved replacements are committed atomically.
    """
    summary = {
        "documents_processed": 0,
        "documents_failed": 0,
        "exact_duplicates_skipped": 0,
        "existing_documents_registered": 0,
        "updates_waiting_for_approval": 0,
        "similar_documents_flagged": 0,
        "total_chunks": 0,
        "total_embeddings": 0,
        "total_stored": 0,
    }

    pdf_files = discover_documents(directory)
    converter = None

    print(f"Found {len(pdf_files)} PDF file(s) in: {directory}")

    for file_path in pdf_files:
        try:
            file_hash = calculate_file_hash(file_path)
            document_id = generate_document_id(file_path)
            document_name = file_path.name
            source_path = str(Path(file_path).resolve())

            # 1. Exact duplicate check.
            exact_match = find_document_by_hash(file_hash)
            if exact_match:
                print(
                    f"\nSKIP exact duplicate: {document_name} "
                    f"(already registered as {exact_match['document_name']})"
                )
                summary["exact_duplicates_skipped"] += 1
                continue

            current_record = get_document_record(document_id)

            # 2. One-time baseline registration for existing vector data.
            # This avoids reloading/re-embedding the original 31 PDFs.
            if current_record is None and document_has_chunks(document_id):
                register_existing_document(
                    document_id, document_name, source_path, file_hash
                )
                print(
                    f"\nREGISTERED existing document without re-embedding: "
                    f"{document_name}"
                )
                summary["existing_documents_registered"] += 1
                continue

            # 3. Convert only documents that are new or have changed.
            if converter is None:
                from docling.document_converter import DocumentConverter
                converter = DocumentConverter()

            loaded_document = load_document(file_path, converter)
            chunks = chunk_document(loaded_document)

            if not chunks:
                raise ValueError("No usable text/table chunks were extracted.")

            new_text = "\n".join(chunk["content"] for chunk in chunks)

            is_replacement = current_record is not None
            next_version = (
                int(current_record["version"]) + 1 if is_replacement else 1
            )

            if is_replacement:
                old_text = "\n".join(get_document_text(document_id))
                similarity = text_similarity(new_text, old_text)

                print(f"\nPOSSIBLE DOCUMENT UPDATE: {document_name}")
                print(f"Existing version: {current_record['version']}")
                print(f"Text similarity with existing version: {similarity:.1%}")
                print("The PDF is at the same source path but has different bytes.")

                if not _confirm(
                    "Approve replacing the existing document and its chunks?",
                    interactive,
                ):
                    print("Update left unchanged; existing vectors preserved.")
                    summary["updates_waiting_for_approval"] += 1
                    continue

            else:
                # 4. Similarity check against other indexed documents.
                existing_documents = get_all_document_texts()
                candidates = []
                for other_id, existing in existing_documents.items():
                    similarity = text_similarity(new_text, existing["text"])
                    if similarity >= similarity_threshold:
                        candidates.append(
                            (similarity, other_id, existing["document_name"])
                        )

                if candidates:
                    candidates.sort(reverse=True)
                    best_similarity, best_id, best_name = candidates[0]

                    print(f"\nPOSSIBLY SIMILAR DOCUMENT: {document_name}")
                    print(
                        f"Closest indexed document: {best_name} "
                        f"({best_id})"
                    )
                    print(f"Text similarity: {best_similarity:.1%}")
                    print(
                        "This may be a renamed/reformatted copy or a related "
                        "notice. It will not overwrite the existing document."
                    )

                    if not _confirm(
                        "Add this as a separate document anyway?",
                        interactive,
                    ):
                        print("Skipped for administrator review.")
                        summary["similar_documents_flagged"] += 1
                        continue

            # 5. Embed only this PDF's chunks.
            summary["total_chunks"] += len(chunks)
            embedded_chunks = embed_chunks(
                chunks,
                batch_size=32,
                show_progress_bar=True,
            )
            summary["total_embeddings"] += len(embedded_chunks)

            # 6. Store new document or atomically replace approved version.
            stored_count = replace_document_chunks(
                chunks=embedded_chunks,
                document_id=document_id,
                document_name=document_name,
                source_path=source_path,
                file_hash=file_hash,
                version=next_version,
            )

            summary["total_stored"] += stored_count
            summary["documents_processed"] += 1
            print(
                f"Successfully ingested {document_name} "
                f"(version {next_version}, {stored_count} chunks)."
            )

        except Exception as error:
            summary["documents_failed"] += 1
            print(f"\nFAILED: {file_path.name}")
            print(f"Reason: {error}")
            traceback.print_exc()

    print("\n" + "=" * 60)
    print("INCREMENTAL INGESTION SUMMARY")
    print("=" * 60)
    for key, value in summary.items():
        print(f"{key}: {value}")

    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Incrementally ingest UniAssist university PDFs."
    )
    parser.add_argument(
        "--non-interactive",
        action="store_true",
        help="Do not approve similar documents or replacements automatically.",
    )
    parser.add_argument(
        "--directory",
        default=str(RAW_DOCUMENTS_DIR),
        help="Directory containing PDF documents.",
    )
    args = parser.parse_args()

    ingest_documents(
        directory=Path(args.directory),
        interactive=not args.non_interactive,
    )
