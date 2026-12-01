import json
from pathlib import Path
from neo4j import GraphDatabase

# Configuration
BASE_DIR = Path(__file__).resolve().parent.parent

CHUNKS_FILE = (
    BASE_DIR / "dataset" / "processed" / "chunks.json"
)

NEO4J_URI = "bolt://localhost:7687"
NEO4J_USERNAME = "neo4j"
NEO4J_PASSWORD = "Yadav@118"


# Load all chunks
with open(CHUNKS_FILE, "r", encoding="utf-8") as file:
    chunks = json.load(file)

total_chunks = len(chunks)

# Connect to Neo4j
driver = GraphDatabase.driver(
    NEO4J_URI,
    auth=(NEO4J_USERNAME, NEO4J_PASSWORD)
)

try:
    with driver.session(database="neo4j") as session:

        graph_chunks = session.run("""
            MATCH (c:DocumentChunk)
            RETURN count(DISTINCT c) AS total
        """).single()["total"]

        entities = session.run("""
            MATCH (e:Entity)
            RETURN count(DISTINCT e) AS total
        """).single()["total"]

        relationships = session.run("""
            MATCH ()-[r:RELATED_TO]->()
            RETURN count(r) AS total
        """).single()["total"]

finally:
    driver.close()


# Calculate coverage
coverage = (
    (graph_chunks / total_chunks) * 100
    if total_chunks else 0
)

print("\n========== GRAPH COVERAGE REPORT ==========")

print("Total Corpus Chunks:", total_chunks)
print("Graph Chunks:", graph_chunks)
print("Total Entities:", entities)
print("Total Relationships:", relationships)

print("Graph Coverage:", round(coverage, 2), "%")

print("\n===========================================")

if graph_chunks == total_chunks:
    print("SUCCESS: All chunks are represented in the graph.")
else:
    print("NOTICE: Knowledge Graph construction is incomplete.")
    print("Remaining chunks:", total_chunks - graph_chunks)