import json
import re
from pathlib import Path

from neo4j import GraphDatabase
import ollama


# -------------------------------
# CONFIGURATION
# -------------------------------

NEO4J_URI = "bolt://localhost:7687"
NEO4J_USERNAME = "neo4j"
NEO4J_PASSWORD = "Yadav@118"

OLLAMA_MODEL = "llama3.2:3b"

BASE_DIR = Path(__file__).resolve().parent.parent
CHUNKS_FILE = BASE_DIR / "dataset" / "processed" / "chunks.json"


# -------------------------------
# LOAD CHUNKS
# -------------------------------

with open(CHUNKS_FILE, "r", encoding="utf-8") as file:
    chunks = json.load(file)

chunk_lookup = {
    chunk["chunk_id"]: chunk
    for chunk in chunks
}


# -------------------------------
# EXTRACT QUERY ENTITIES
# -------------------------------

def extract_query_entities(question):

    prompt = f"""
    Extract important technical entities and keywords
    from the following research question.

    Return ONLY valid JSON in this format:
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

    result = json.loads(response["message"]["content"])

    entities = result.get("entities", [])

    return [
        str(entity).lower().strip()
        for entity in entities
        if str(entity).strip()
    ]


# -------------------------------
# GRAPH RETRIEVAL
# -------------------------------

def graph_retrieval(question):

    entities = extract_query_entities(question)

    print("\nExtracted Query Entities:")
    print(entities)

    if not entities:
        print("No entities extracted.")
        return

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

    OPTIONAL MATCH (e)-[r:RELATED_TO]-(other:Entity)
    OPTIONAL MATCH (c:DocumentChunk)-[:MENTIONS]->(e)

    RETURN
        e.name AS entity,
        e.entity_type AS entity_type,
        collect(DISTINCT {
            relation: r.relation_type,
            related_entity: other.name
        }) AS relationships,
        collect(DISTINCT c.chunk_id) AS chunk_ids

    LIMIT 20
    """

    with driver.session(database="neo4j") as session:

        results = session.run(
            query,
            terms=entities
        )

        records = list(results)

    driver.close()

    print("\n========== GRAPH SEARCH RESULTS ==========")

    if not records:
        print("No matching graph entities found.")
        return

    for record in records:

        print("\nEntity:", record["entity"])
        print("Type:", record["entity_type"])

        print("Relationships:")

        for relation in record["relationships"]:
            if relation["related_entity"]:
                print(
                    relation["relation"],
                    "->",
                    relation["related_entity"]
                )

        print("\nSource Chunks:")

        for chunk_id in record["chunk_ids"]:

            if chunk_id and chunk_id in chunk_lookup:

                chunk = chunk_lookup[chunk_id]

                print("Chunk ID:", chunk_id)
                print("Source:", chunk["file_name"])
                print("Page:", chunk["page_number"])
                print("Text:", chunk["text"][:500])
                print("-" * 50)


# -------------------------------
# MAIN
# -------------------------------

if __name__ == "__main__":

    question = input(
        "\nEnter your research question: "
    )

    graph_retrieval(question)