"""Universal Parent-Child PDF ingestion pipeline for UniAssist.

Discovers PDFs recursively under `data/raw_pdfs/`, parses each PDF with
PyMuPDF (`ingestion.parent_child_loader`), embeds overlapping child chunks
locally with `all-MiniLM-L6-v2`, and atomically upserts `parent_sections`,
`child_chunks`, and `ingested_documents`.
"""

import argparse
from pathlib import Path
import traceback

from database.vector_store import (
    document_has_chunks,
    find_document_by_hash,
    get_document_record,
    replace_document_parent_child,
)
from ingestion.document_loader import (
    RAW_DOCUMENTS_DIR,
    calculate_file_hash,
    discover_documents,
    generate_document_id,
)
from ingestion.embedding_generator import embed_chunks
from ingestion.parent_child_loader import parse_pdf_to_parent_child

SKIP_FILENAMES = {"cse bos 2026.pdf"}


def ingest_single_pdf(file_path: Path, force: bool = False) -> dict:
    """Ingest or update one PDF into parent_sections + child_chunks."""
    file_path = Path(file_path)
    document_id = generate_document_id(file_path)
    document_name = file_path.name
    source_path = str(file_path.resolve())
    file_hash = calculate_file_hash(file_path)

    if not force:
        exact_match = find_document_by_hash(file_hash)
        if exact_match and document_has_chunks(exact_match["document_id"]):
            return {"status": "skipped_duplicate", "document_name": document_name}

    current_record = get_document_record(document_id)
    next_version = int(current_record["version"]) + 1 if current_record else 1

    parents, children, meta = parse_pdf_to_parent_child(
        pdf_path=file_path,
        document_id=document_id,
        document_name=document_name,
    )
    if not parents or not children:
        raise ValueError(f"No usable parent/child chunks extracted from {document_name}.")

    embedded_children = embed_chunks(
        children,
        batch_size=64,
        show_progress_bar=False,
    )
    p_count, c_count = replace_document_parent_child(
        parents=parents,
        children=embedded_children,
        document_id=document_id,
        document_name=document_name,
        source_path=source_path,
        file_hash=file_hash,
        version=next_version,
    )
    return {
        "status": "ingested",
        "document_id": document_id,
        "document_name": document_name,
        "branch": meta.get("branch"),
        "version": next_version,
        "parents": p_count,
        "children": c_count,
    }


def ingest_documents(directory: Path = RAW_DOCUMENTS_DIR, force: bool = False) -> dict:
    """Discover and ingest all PDFs recursively under `directory`."""
    summary = {
        "documents_processed": 0,
        "documents_skipped": 0,
        "documents_failed": 0,
        "total_parents": 0,
        "total_children": 0,
    }

    pdf_files = discover_documents(directory)
    print(f"Found {len(pdf_files)} PDF file(s) in: {directory}")

    for file_path in pdf_files:
        if file_path.name.lower() in SKIP_FILENAMES:
            print(f"SKIP excluded duplicate file: {file_path.name}")
            summary["documents_skipped"] += 1
            continue

        try:
            res = ingest_single_pdf(file_path, force=force)
            if res["status"] == "skipped_duplicate":
                print(f"SKIP unchanged: {file_path.name}")
                summary["documents_skipped"] += 1
            else:
                summary["documents_processed"] += 1
                summary["total_parents"] += res["parents"]
                summary["total_children"] += res["children"]
                print(
                    f"INGESTED {res['document_name']} "
                    f"(id={res['document_id']}, branch={res['branch']}, "
                    f"v{res['version']}, parents={res['parents']}, children={res['children']})"
                )
        except Exception as error:
            summary["documents_failed"] += 1
            print(f"FAILED {file_path.name}: {error}")
            traceback.print_exc()

    print("\n" + "=" * 60)
    print("PARENT-CHILD INGESTION SUMMARY")
    print("=" * 60)
    for k, v in summary.items():
        print(f"{k}: {v}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Ingest UniAssist PDFs into parent_sections + child_chunks."
    )
    parser.add_argument(
        "--directory",
        default=str(RAW_DOCUMENTS_DIR),
        help="Directory containing PDF documents.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-parse and re-embed all PDFs even if unchanged.",
    )
    args = parser.parse_args()
    ingest_documents(directory=Path(args.directory), force=args.force)
