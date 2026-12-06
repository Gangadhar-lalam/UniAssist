
from functools import lru_cache

import numpy as np
from sentence_transformers import SentenceTransformer


# ==========================================================
# CONFIGURATION
# ==========================================================

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

EMBEDDING_DIMENSION = 384

BATCH_SIZE = 32

NORMALIZE_EMBEDDINGS = True


# ==========================================================
# MODEL LOADING
# ==========================================================

@lru_cache(maxsize=1)
def get_embedding_model() -> SentenceTransformer:
    """
    Load the embedding model only once.

    Reuses the same model across multiple documents.
    """

    print(f"Loading embedding model: {EMBEDDING_MODEL}")

    model = SentenceTransformer(EMBEDDING_MODEL)

    actual_dimension = model.get_sentence_embedding_dimension()

    if actual_dimension != EMBEDDING_DIMENSION:
        raise ValueError(
            f"Expected {EMBEDDING_DIMENSION} dimensions, "
            f"but model returned {actual_dimension}."
        )

    print("Embedding model loaded successfully.")

    return model


# ==========================================================
# EMBEDDING GENERATION
# ==========================================================

def generate_embeddings(
    texts: list[str],
    batch_size: int = BATCH_SIZE,
    show_progress_bar: bool = True,
) -> np.ndarray:
    """
    Generate normalized embeddings for a list of texts.

    Returns:
        NumPy array with shape (number_of_texts, 384).
    """

    if not texts:
        return np.empty(
            (0, EMBEDDING_DIMENSION),
            dtype=np.float32,
        )

    for index, text in enumerate(texts):

        if not isinstance(text, str) or not text.strip():
            raise ValueError(
                f"Invalid or empty text at position {index}."
            )

    if batch_size <= 0:
        raise ValueError("batch_size must be greater than zero.")

    model = get_embedding_model()

    embeddings = model.encode_document(
        texts,
        batch_size=batch_size,
        show_progress_bar=show_progress_bar,
        convert_to_numpy=True,
        normalize_embeddings=NORMALIZE_EMBEDDINGS,
    )

    embeddings = np.asarray(
        embeddings,
        dtype=np.float32,
    )

    if embeddings.shape != (
        len(texts),
        EMBEDDING_DIMENSION,
    ):
        raise ValueError(
            f"Unexpected embedding shape: {embeddings.shape}"
        )

    return embeddings


# ==========================================================
# CHUNK EMBEDDING
# ==========================================================

def embed_chunks(
    chunks: list[dict],
    batch_size: int = BATCH_SIZE,
    show_progress_bar: bool = True,
) -> list[dict]:
    """
    Generate embeddings for document chunks.

    Preserves existing chunk metadata and adds:
        embedding
        embedding_model
    """

    if not chunks:
        return []

    texts = []

    for index, chunk in enumerate(chunks):

        if "content" not in chunk:
            raise ValueError(
                f"Chunk at position {index} has no content field."
            )

        content = chunk["content"]

        if not isinstance(content, str) or not content.strip():
            raise ValueError(
                f"Chunk at position {index} has empty content."
            )

        texts.append(content)

    embeddings = generate_embeddings(
        texts,
        batch_size=batch_size,
        show_progress_bar=show_progress_bar,
    )

    embedded_chunks = []

    for chunk, embedding in zip(chunks, embeddings):

        embedded_chunk = chunk.copy()

        # Convert NumPy values into ordinary Python floats.
        embedded_chunk["embedding"] = embedding.tolist()

        embedded_chunk["embedding_model"] = EMBEDDING_MODEL

        embedded_chunks.append(embedded_chunk)

    return embedded_chunks
