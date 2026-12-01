from sentence_transformers import SentenceTransformer

# Load embedding model
print("Loading Embedding Model...")

model = SentenceTransformer("all-MiniLM-L6-v2")

# Sample research documents
documents = [
    "Retrieval Augmented Generation combines information retrieval with large language models.",
    "Vector databases store embeddings and perform similarity search.",
    "Graph databases represent entities and relationships using nodes and edges."
]

# Generate embeddings
embeddings = model.encode(documents)

print("\nEmbedding Generation Successful!")

print("Number of Documents:", len(documents))
print("Embedding Shape:", embeddings.shape)

print("\nFirst Document Embedding:")
print(embeddings[0][:10])