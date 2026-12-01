import json
from pathlib import Path

import ollama
import chromadb

from sentence_transformers import SentenceTransformer
from neo4j import GraphDatabase


# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

CHUNKS_FILE = BASE_DIR / "dataset" / "processed" / "chunks.json"
CHROMA_PATH = BASE_DIR / "vector_db" / "chroma"

OLLAMA_MODEL = "llama3.2:3b"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

NEO4J_URI = "bolt://localhost:7687"
NEO4J_USERNAME = "neo4j"
NEO4J_PASSWORD = "Yadav@118"

COLLECTION_NAME = "hybrid_rag_research"

TOP_K = 5
RRF_K = 60


# ==========================================
# LOAD RESOURCES
# ==========================================

print("Loading embedding model...")

embedding_model = SentenceTransformer(EMBEDDING_MODEL)

print("Connecting to ChromaDB...")

chroma_client = chromadb.PersistentClient(
    path=str(CHROMA_PATH)
)

collection = chroma_client.get_collection(
    name=COLLECTION_NAME
)

print("Loading document chunks...")

with open(CHUNKS_FILE, "r", encoding="utf-8") as file:
    chunks = json.load(file)

chunk_lookup = {
    chunk["chunk_id"]: chunk
    for chunk in chunks
}


# ==========================================
# QUERY ENTITY EXTRACTION
# ==========================================

def extract_query_entities(question):

    prompt = f"""
    Extract important technical entities and concepts
    from this research question.

    Return only valid JSON:
    {{
        "entities": ["entity1", "entity2"]
    }}

    Question: {question}
    """

    response = ollama.chat(
        model=OLLAMA_MODEL,
        messages=[
            {"role": "user", "content": prompt}
        ],
        format="json",
        options={"temperature": 0}
    )

    result = json.loads(
        response["message"]["content"]
    )

    return [
        str(entity).lower().strip()
        for entity in result.get("entities", [])
        if str(entity).strip()
    ]


# ==========================================
# VECTOR RETRIEVAL
# ==========================================

def vector_retrieval(question):

    query_embedding = embedding_model.encode(
        question,
        normalize_embeddings=True
    ).tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=TOP_K
    )

    retrieved = []

    ids = results.get("ids", [[]])[0]
    documents = results.get("documents", [[]])[0]
    distances = results.get("distances", [[]])[0]

    for rank, chunk_id in enumerate(ids, start=1):

        retrieved.append({
            "chunk_id": chunk_id,
            "text": documents[rank - 1],
            "distance": distances[rank - 1],
            "rank": rank
        })

    return retrieved


# ==========================================
# GRAPH RETRIEVAL
# ==========================================

def graph_retrieval(question):

    entities = extract_query_entities(question)

    print("\nExtracted Entities:", entities)

    if not entities:
        return []

    driver = GraphDatabase.driver(
        NEO4J_URI,
        auth=(NEO4J_USERNAME, NEO4J_PASSWORD)
    )

    query = """
    MATCH (e:Entity)
    WHERE any(
        term IN $terms
        WHERE toLower(e.name) CONTAINS term
           OR term CONTAINS toLower(e.name)
    )

    OPTIONAL MATCH (e)-[:RELATED_TO]-(other:Entity)
    OPTIONAL MATCH (c:DocumentChunk)-[:MENTIONS]->(e)

    RETURN
        e.name AS entity,
        collect(DISTINCT other.name) AS related_entities,
        collect(DISTINCT c.chunk_id) AS chunk_ids

    LIMIT 20
    """

    try:
        with driver.session(database="neo4j") as session:

            records = list(
                session.run(query, terms=entities)
            )

    finally:
        driver.close()

    retrieved = []
    seen_chunks = set()

    for record in records:

        for chunk_id in record["chunk_ids"]:

            if not chunk_id:
                continue

            if chunk_id in seen_chunks:
                continue

            seen_chunks.add(chunk_id)

            chunk = chunk_lookup.get(chunk_id)

            if chunk:

                retrieved.append({
                    "chunk_id": chunk_id,
                    "text": chunk["text"],
                    "entity": record["entity"],
                    "related_entities": record["related_entities"]
                })

    return retrieved[:TOP_K]


# ==========================================
# RECIPROCAL RANK FUSION
# ==========================================

def reciprocal_rank_fusion(vector_results, graph_results):

    scores = {}
    result_lookup = {}

    # Vector ranking
    for result in vector_results:

        chunk_id = result["chunk_id"]

        scores[chunk_id] = scores.get(chunk_id, 0) + (
            1 / (RRF_K + result["rank"])
        )

        result_lookup[chunk_id] = result

    # Graph ranking
    for rank, result in enumerate(graph_results, start=1):

        chunk_id = result["chunk_id"]

        scores[chunk_id] = scores.get(chunk_id, 0) + (
            1 / (RRF_K + rank)
        )

        result_lookup[chunk_id] = result

    ranked_ids = sorted(
        scores,
        key=scores.get,
        reverse=True
    )

    final_results = []

    for chunk_id in ranked_ids:

        result = result_lookup[chunk_id].copy()

        result["rrf_score"] = scores[chunk_id]

        result["source"] = (
            "Vector + Graph"
            if any(
                item["chunk_id"] == chunk_id
                for item in vector_results
            )
            and any(
                item["chunk_id"] == chunk_id
                for item in graph_results
            )
            else "Vector"
            if any(
                item["chunk_id"] == chunk_id
                for item in vector_results
            )
            else "Graph"
        )

        final_results.append(result)

    return final_results


# ==========================================
# MAIN HYBRID RETRIEVAL
# ==========================================

def hybrid_retrieval(question):

    print("\n================================")
    print("HYBRID RAG RETRIEVAL")
    print("================================")

    print("\n1. Running Vector Retrieval...")

    vector_results = vector_retrieval(question)

    print("Vector results:", len(vector_results))

    print("\n2. Running Graph Retrieval...")

    graph_results = graph_retrieval(question)

    print("Graph results:", len(graph_results))

    print("\n3. Applying Reciprocal Rank Fusion...")

    final_results = reciprocal_rank_fusion(
        vector_results,
        graph_results
    )

    print("\n================================")
    print("FINAL HYBRID RETRIEVAL RESULTS")
    print("================================")

    for index, result in enumerate(
        final_results[:10],
        start=1
    ):

        chunk = chunk_lookup.get(
            result["chunk_id"], {}
        )

        print(f"\nResult {index}")
        print("Chunk ID:", result["chunk_id"])
        print("Source:", chunk.get("file_name", "Unknown"))
        print("Page:", chunk.get("page_number", "Unknown"))
        print("Retrieval:", result["source"])
        print("RRF Score:", round(result["rrf_score"], 5))
        print("Text:", result["text"][:500])
        print("-" * 60)

    return final_results


# ==========================================
# EXECUTION
# ==========================================

if __name__ == "__main__":

    question = input(
        "\nEnter your research question: "
    )

    hybrid_retrieval(question)