import json
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer


# ==========================================
# PROJECT CONFIGURATION
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    PROJECT_DIR / "dataset" / "processed" / "chunks.json"
)

VECTOR_DB_DIR = PROJECT_DIR / "vector_db" / "chroma"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

COLLECTION_NAME = "hybrid_rag_research"

BATCH_SIZE = 100


# ==========================================
# LOAD CHUNKS
# ==========================================

def load_chunks():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Chunks file not found: {INPUT_FILE}"
        )

    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    if not chunks:
        raise ValueError("No chunks found!")

    print("Total chunks loaded:", len(chunks))

    return chunks


# ==========================================
# INITIALIZE EMBEDDING MODEL
# ==========================================

def load_embedding_model():

    print("\nLoading Sentence Transformer Model...")

    model = SentenceTransformer(MODEL_NAME)

    print("Embedding model loaded successfully!")

    print(
        "Embedding Dimension:",
        model.get_sentence_embedding_dimension()
    )

    return model


# ==========================================
# INITIALIZE CHROMADB
# ==========================================

def initialize_chromadb():

    VECTOR_DB_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    client = chromadb.PersistentClient(
        path=str(VECTOR_DB_DIR)
    )

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={
            "description": "Hybrid RAG research document embeddings",
            "hnsw:space": "cosine"
        }
    )

    return collection


# ==========================================
# GENERATE AND STORE EMBEDDINGS
# ==========================================

def build_index():

    chunks = load_chunks()

    model = load_embedding_model()

    collection = initialize_chromadb()

    print("\nGenerating embeddings and indexing...")

    total_chunks = len(chunks)

    for start in range(0, total_chunks, BATCH_SIZE):

        batch = chunks[start:start + BATCH_SIZE]

        texts = [
            item["text"]
            for item in batch
        ]

        embeddings = model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False
        )

        ids = [
            item["chunk_id"]
            for item in batch
        ]

        metadatas = [
            {
                "document_id": item["document_id"],
                "file_name": item["file_name"],
                "page_number": int(item["page_number"]),
                "chunk_number": int(item["chunk_number"])
            }
            for item in batch
        ]

        collection.upsert(
            ids=ids,
            embeddings=embeddings.tolist(),
            documents=texts,
            metadatas=metadatas
        )

        completed = min(
            start + len(batch),
            total_chunks
        )

        print(
            f"Indexed {completed}/{total_chunks} chunks"
        )

    # ======================================
    # VERIFY INDEX
    # ======================================

    print("\n================================")
    print("VECTOR INDEXING COMPLETED")
    print("================================")

    print("Collection:", COLLECTION_NAME)
    print("Stored Vectors:", collection.count())
    print("Database Path:", VECTOR_DB_DIR)


# ==========================================
# MAIN
# ==========================================

if __name__ == "__main__":

    try:
        build_index()

    except Exception as error:
        print("\nVECTOR INDEXING FAILED!")
        print("Error:", error)