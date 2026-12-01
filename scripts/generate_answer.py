import json
from pathlib import Path

import ollama
import chromadb

from sentence_transformers import SentenceTransformer
from neo4j import GraphDatabase


# =====================================
# CONFIGURATION
# =====================================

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


# =====================================
# LOAD RESOURCES
# =====================================

print("Loading embedding model...")

embedding_model = SentenceTransformer(EMBEDDING_MODEL)

chroma_client = chromadb.PersistentClient(
    path=str(CHROMA_PATH)
)

collection = chroma_client.get_collection(
    name=COLLECTION_NAME
)

with open(CHUNKS_FILE, "r", encoding="utf-8") as file:
    chunks = json.load(file)

chunk_lookup = {
    chunk["chunk_id"]: chunk
    for chunk in chunks
}


# =====================================
# QUERY ENTITY EXTRACTION
# =====================================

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


# =====================================
# VECTOR RETRIEVAL
# =====================================

def vector_retrieval(question):

    embedding = embedding_model.encode(
        question,
        normalize_embeddings=True
    ).tolist()

    results = collection.query(
        query_embeddings=[embedding],
        n_results=TOP_K
    )

    retrieved = []

    for rank, chunk_id in enumerate(
        results["ids"][0],
        start=1
    ):

        retrieved.append({
            "chunk_id": chunk_id,
            "rank": rank
        })

    return retrieved


# =====================================
# GRAPH RETRIEVAL
# =====================================

def graph_retrieval(question):

    entities = extract_query_entities(question)

    print("Extracted Entities:", entities)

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
    seen = set()

    for record in records:

        for chunk_id in record["chunk_ids"]:

            if chunk_id and chunk_id in chunk_lookup:
                if chunk_id not in seen:

                    seen.add(chunk_id)

                    retrieved.append({
                        "chunk_id": chunk_id
                    })

    return retrieved[:TOP_K]


# =====================================
# RECIPROCAL RANK FUSION
# =====================================

def reciprocal_rank_fusion(vector_results, graph_results):

    scores = {}

    vector_ids = set()
    graph_ids = set()

    for result in vector_results:

        chunk_id = result["chunk_id"]
        vector_ids.add(chunk_id)

        scores[chunk_id] = scores.get(chunk_id, 0) + (
            1 / (RRF_K + result["rank"])
        )

    for rank, result in enumerate(graph_results, start=1):

        chunk_id = result["chunk_id"]
        graph_ids.add(chunk_id)

        scores[chunk_id] = scores.get(chunk_id, 0) + (
            1 / (RRF_K + rank)
        )

    ranked_ids = sorted(
        scores,
        key=scores.get,
        reverse=True
    )

    return [
        {
            "chunk_id": chunk_id,
            "rrf_score": scores[chunk_id],
            "source": (
                "Vector + Graph"
                if chunk_id in vector_ids and chunk_id in graph_ids
                else "Vector"
                if chunk_id in vector_ids
                else "Graph"
            )
        }
        for chunk_id in ranked_ids[:TOP_K]
    ]


# =====================================
# HYBRID RETRIEVAL
# =====================================

def hybrid_retrieval(question):

    print("\nRunning Vector Retrieval...")

    vector_results = vector_retrieval(question)

    print("Vector Results:", len(vector_results))

    print("\nRunning Graph Retrieval...")

    graph_results = graph_retrieval(question)

    print("Graph Results:", len(graph_results))

    print("\nCombining Results using RRF...")

    final_results = reciprocal_rank_fusion(
        vector_results,
        graph_results
    )

    return final_results


# =====================================
# LLM ANSWER GENERATION
# =====================================

def generate_answer(question, retrieved_results):

    context_parts = []

    for index, result in enumerate(
        retrieved_results,
        start=1
    ):

        chunk = chunk_lookup.get(
            result["chunk_id"]
        )

        if not chunk:
            continue

        context_parts.append(
            f"""
            Evidence {index}
            Source: {chunk['file_name']}
            Page: {chunk['page_number']}
            Retrieval: {result['source']}

            Content:
            {chunk['text']}
            """
        )

    context = "\n\n".join(context_parts)

    prompt = f"""
    You are a research assistant.

    Answer the user's question using ONLY the
    provided research evidence.

    Instructions:
    1. Do not invent facts.
    2. If evidence is insufficient, clearly say so.
    3. Explain the answer in simple academic language.
    4. Add source filename and page number for
       important claims.
    5. Clearly distinguish evidence from inference.

    RESEARCH EVIDENCE:

    {context}

    USER QUESTION:

    {question}

    Provide a structured answer with:
    - Direct Answer
    - Explanation
    - Evidence and Citations
    - Limitations
    """

    response = ollama.chat(
        model=OLLAMA_MODEL,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        options={
            "temperature": 0.1,
            "num_predict": 1000
        }
    )

    return response["message"]["content"]


# =====================================
# MAIN EXECUTION
# =====================================

if __name__ == "__main__":

    question = input(
        "\nEnter your research question: "
    )

    retrieved_results = hybrid_retrieval(question)

    print("\nGenerating Answer using Llama 3.2...")

    answer = generate_answer(
        question,
        retrieved_results
    )

    print("\n====================================")
    print("FINAL HYBRID RAG ANSWER")
    print("====================================")

    print(answer)