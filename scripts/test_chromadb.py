from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

# Project directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Create persistent ChromaDB storage
DB_PATH = PROJECT_ROOT / "vector_db" / "chroma_db"
DB_PATH.mkdir(parents=True, exist_ok=True)

print("Loading embedding model...")

model = SentenceTransformer("all-MiniLM-L6-v2")

# Initialize ChromaDB
client = chromadb.PersistentClient(path=str(DB_PATH))

# Create or access collection
collection = client.get_or_create_collection(
    name="hybrid_rag_documents"
)

# Sample research documents
documents = [
    "Retrieval Augmented Generation combines information retrieval with large language models.",
    "Vector databases store document embeddings and support semantic similarity search.",
    "Graph databases represent entities and relationships using nodes and edges.",
    "Hybrid RAG combines vector retrieval and graph retrieval to improve information access."
]

ids = ["doc1", "doc2", "doc3", "doc4"]

metadata = [
    {"source": "sample", "topic": "RAG"},
    {"source": "sample", "topic": "Vector Database"},
    {"source": "sample", "topic": "Graph Database"},
    {"source": "sample", "topic": "Hybrid RAG"}
]

# Generate embeddings
embeddings = model.encode(documents).tolist()

# Store documents in ChromaDB
collection.upsert(
    ids=ids,
    documents=documents,
    embeddings=embeddings,
    metadatas=metadata
)

print("\nDocuments stored successfully!")

# Perform semantic search
query = "How does semantic search work?"

query_embedding = model.encode([query]).tolist()

results = collection.query(
    query_embeddings=query_embedding,
    n_results=2
)

print("\n========== SEARCH RESULTS ==========")

for document, distance in zip(
    results["documents"][0],
    results["distances"][0]
):
    print("\nDocument:", document)
    print("Distance:", distance)

print("\nChromaDB Vector Search Successful!")