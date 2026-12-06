from pathlib import Path
from hashlib import sha256

from docling.document_converter import DocumentConverter


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DOCUMENTS_DIR = PROJECT_ROOT / "data" / "raw_pdfs"


def discover_documents(directory=RAW_DOCUMENTS_DIR):
    """Discover PDF files recursively."""
    directory = Path(directory)
    if not directory.exists():
        raise FileNotFoundError(f"Document directory not found: {directory}")

    return sorted(
        path for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() == ".pdf"
    )


def calculate_file_hash(file_path, block_size=1024 * 1024):
    """Return the SHA-256 fingerprint of the exact PDF bytes."""
    digest = sha256()
    with open(file_path, "rb") as file:
        for block in iter(lambda: file.read(block_size), b""):
            digest.update(block)
    return digest.hexdigest()


def generate_document_id(file_path):
    """
    Generate a stable ID from the path relative to data/raw_pdfs.
    Replacing a PDF at the same path keeps its document_id.
    """
    file_path = Path(file_path).resolve()
    relative_path = file_path.relative_to(
        RAW_DOCUMENTS_DIR.resolve()
    ).as_posix().lower()

    path_hash = sha256(relative_path.encode("utf-8")).hexdigest()[:12]
    return f"DOC_{path_hash}"


def load_document(file_path, converter=None):
    """Convert one PDF using Docling and return its metadata."""
    if converter is None:
        converter = DocumentConverter()

    file_path = Path(file_path)
    conversion_result = converter.convert(str(file_path))

    return {
        "document_id": generate_document_id(file_path),
        "document_name": file_path.name,
        "source_path": str(file_path.resolve()),
        "file_hash": calculate_file_hash(file_path),
        "document": conversion_result.document,
    }
