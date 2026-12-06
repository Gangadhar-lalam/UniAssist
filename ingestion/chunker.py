
from docling.chunking import HybridChunker
from docling_core.transforms.chunker.tokenizer.huggingface import (
    HuggingFaceTokenizer,
)

# Match the tokenizer to our embedding model.
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# MiniLM has a maximum sequence length of 256 tokens.
MAX_TOKENS = 256


# Initialize the tokenizer and chunker once.
tokenizer = HuggingFaceTokenizer.from_pretrained(
    model_name=EMBEDDING_MODEL,
    max_tokens=MAX_TOKENS,
)

chunker = HybridChunker(
    tokenizer=tokenizer,
    merge_peers=True,
    repeat_table_header=True,
)



def chunk_document(loaded_document: dict) -> list[dict]:
    """
    Convert one loaded Docling document into contextualized chunks.
    """

    required_fields = [
        "document_id",
        "document_name",
        "document",
    ]

    for field in required_fields:
        if field not in loaded_document:
            raise ValueError(f"Missing required field: {field}")

    document_id = loaded_document["document_id"]
    document_name = loaded_document["document_name"]
    doc = loaded_document["document"]

    chunks = []

    for index, chunk in enumerate(chunker.chunk(doc)):

        content = chunker.contextualize(chunk)

        if not content or not content.strip():
            continue

        doc_items = chunk.meta.doc_items or []

        # Get all source page numbers.
        page_numbers = sorted({
            provenance.page_no
            for item in doc_items
            for provenance in (item.prov or [])
            if getattr(provenance, "page_no", None) is not None
        })

        page_number = page_numbers[0] if page_numbers else None

        # Identify table chunks using Docling item labels.
        item_labels = [
            getattr(item.label, "name", str(item.label)).upper()
            for item in doc_items
        ]

        is_table = bool(item_labels) and all(
            label == "TABLE" for label in item_labels
        )

        chunks.append({
            "document_id": document_id,
            "document_name": document_name,
            "page_number": page_number,
            "page_numbers": page_numbers,
            "chunk_index": index,
            "chunk_type": "table" if is_table else "text",
            "content": content,
            "headings": chunk.meta.headings or [],
        })

    return chunks
