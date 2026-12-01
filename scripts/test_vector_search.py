from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer


PROJECT_DIR = Path(__file__).resolve().parent.parent

VECTOR_DB_DIR = PROJECT_DIR / "vector_db" / "chroma"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

COLLECTION_NAME = "hybrid_rag_research"


# Load embedding model
model = SentenceTransformer(MODEL_NAME)

# Connect to ChromaDB
client = chromadb.PersistentClient(
    path=str(VECTOR_DB_DIR)
)

collection = client.get_collection(
    name=COLLECTION_NAME
)


# Sample research question
query = "What is Retrieval-Augmented Generation?"

# Generate query embedding
query_embedding = model.encode(
    query,
    normalize_embeddings=True
).tolist()


# Search similar chunks
results = collection.query(
    query_embeddings=[query_embedding],
    n_results=min(5, collection.count()),
    include=["documents", "metadatas", "distances"]
)


print("\n========== VECTOR SEARCH RESULTS ==========\n")

for index, document in enumerate(results["documents"][0]):

    metadata = results["metadatas"][0][index]
    distance = results["distances"][0][index]

    print(f"\nResult {index + 1}")
    print("Document:", metadata["file_name"])
    print("Page:", metadata["page_number"])
    print("Distance:", round(distance, 4))
    print("Text:", document[:500])
    print("-" * 60)