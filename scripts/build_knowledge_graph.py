
import json
import re
import time
from pathlib import Path

import ollama
from neo4j import GraphDatabase


# ==========================================
# CONFIGURATION
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

CHUNKS_FILE = PROJECT_DIR / "dataset" / "processed" / "chunks.json"

OLLAMA_MODEL = "llama3.2:3b"

NEO4J_URI = "bolt://localhost:7687"
NEO4J_USERNAME = "neo4j"
NEO4J_PASSWORD = "Yadav@118"  # Enter your actual Neo4j password
NEO4J_DATABASE = "neo4j"

# Process only 25 chunks in one batch
MAX_CHUNKS = 25

VALID_TYPES = {
    "Concept",
    "Technology",
    "Method",
    "Model",
    "Database",
    "Metric"
}


# ==========================================
# LOAD DATA
# ==========================================

def load_chunks():

    if not CHUNKS_FILE.exists():
        raise FileNotFoundError(
            f"Chunks file not found: {CHUNKS_FILE}"
        )

    with open(CHUNKS_FILE, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    print("Total corpus chunks:", len(chunks), flush=True)

    return chunks


# ==========================================
# EXTRACT GRAPH DATA USING OLLAMA
# ==========================================

def extract_graph_data(text):

    prompt = f"""
You are a technical knowledge graph extraction system.

Extract technical entities and relationships from the given text.

Return valid JSON only in this format:

{{
    "entities": [
        {{"name": "name", "type": "Concept"}}
    ],
    "relationships": [
        {{"source": "A", "relation": "RELATED_TO", "target": "B"}}
    ]
}}

STRICT RULES:

1. Extract only explicitly mentioned technical entities.
2. Do not invent information.
3. Use only these entity types:
   Concept, Technology, Method, Model, Database, Metric.
4. Relationship endpoints must match extracted entity names.
5. Maximum 12 entities.
6. Maximum 15 relationships.
7. If no entities or relationships exist, return empty lists.
8. Avoid duplicate entities.
9. Keep entity names concise.

TEXT:
{text[:2500]}
"""

    response = ollama.chat(
        model=OLLAMA_MODEL,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        format="json",
        options={
            "temperature": 0,
            "num_predict": 500
        }
    )

    result = json.loads(
        response["message"]["content"]
    )

    if not isinstance(result, dict):
        raise ValueError("Invalid extraction response")

    if not isinstance(result.get("entities", []), list):
        raise ValueError("Invalid entities format")

    if not isinstance(result.get("relationships", []), list):
        raise ValueError("Invalid relationships format")

    return result


# ==========================================
# PREPARE GRAPH DATA
# ==========================================

def prepare_graph_data(graph_data, chunk):

    entities = {}
    relationships = []

    for entity in graph_data.get("entities", []):

        if not isinstance(entity, dict):
            continue

        name = str(
            entity.get("name", "")
        ).strip()

        if not name or len(name) > 150:
            continue

        entity_type = str(
            entity.get("type", "Concept")
        ).strip()

        if entity_type not in VALID_TYPES:
            entity_type = "Concept"

        name_key = name.casefold()

        entities[name_key] = {
            "name_key": name_key,
            "name": name,
            "entity_type": entity_type
        }

    for relation in graph_data.get("relationships", []):

        if not isinstance(relation, dict):
            continue

        source = str(
            relation.get("source", "")
        ).strip().casefold()

        target = str(
            relation.get("target", "")
        ).strip().casefold()

        relation_type = str(
            relation.get("relation", "RELATED_TO")
        ).strip().upper()

        if source not in entities or target not in entities:
            continue

        if source == target:
            continue

        if not re.fullmatch(
            r"[A-Z][A-Z0-9_]{0,49}",
            relation_type
        ):
            relation_type = "RELATED_TO"

        relationships.append({
            "source_key": source,
            "target_key": target,
            "relation_type": relation_type,
            "chunk_id": chunk["chunk_id"]
        })

    return list(entities.values()), relationships


# ==========================================
# SAVE GRAPH DATA TO NEO4J
# ==========================================

def save_graph_data(session, entities, relationships, chunk):

    # Create or update DocumentChunk node
    session.run(
        """
        MERGE (c:DocumentChunk {chunk_id: $chunk_id})

        SET c.document_id = $document_id,
            c.file_name = $file_name,
            c.page_number = $page_number,
            c.processed = false
        """,
        chunk_id=chunk["chunk_id"],
        document_id=chunk["document_id"],
        file_name=chunk["file_name"],
        page_number=int(chunk["page_number"])
    ).consume()

    # Save entities and MENTIONS relationships
    if entities:

        session.run(
            """
            UNWIND $entities AS item

            MERGE (e:Entity {name_key: item.name_key})

            ON CREATE SET
                e.name = item.name,
                e.entity_type = item.entity_type

            WITH e, item

            MATCH (c:DocumentChunk {chunk_id: $chunk_id})

            MERGE (c)-[:MENTIONS]->(e)
            """,
            entities=entities,
            chunk_id=chunk["chunk_id"]
        ).consume()

    # Save entity-to-entity relationships
    if relationships:

        session.run(
            """
            UNWIND $relationships AS item

            MATCH (a:Entity {name_key: item.source_key})
            MATCH (b:Entity {name_key: item.target_key})

            MERGE (a)-[r:RELATED_TO {
                relation_type: item.relation_type,
                chunk_id: item.chunk_id
            }]->(b)
            """,
            relationships=relationships
        ).consume()

    # Mark chunk as completely processed
    session.run(
        """
        MATCH (c:DocumentChunk {chunk_id: $chunk_id})
        SET c.processed = true,
            c.processed_at = datetime()
        """,
        chunk_id=chunk["chunk_id"]
    ).consume()


# ==========================================
# GET UNPROCESSED CHUNKS
# ==========================================

def get_remaining_chunks(session, chunks):

    # Only chunks explicitly marked as processed are skipped.
    result = session.run(
        """
        MATCH (c:DocumentChunk)
        WHERE c.processed = true
        RETURN c.chunk_id AS chunk_id
        """
    )

    processed_ids = {
        record["chunk_id"]
        for record in result
    }

    remaining_chunks = [
        chunk
        for chunk in chunks
        if chunk["chunk_id"] not in processed_ids
    ]

    print("\n========== BATCH STATUS ==========", flush=True)
    print("Total chunks:", len(chunks), flush=True)
    print("Already processed:", len(processed_ids), flush=True)
    print("Remaining chunks:", len(remaining_chunks), flush=True)

    selected_chunks = remaining_chunks[:MAX_CHUNKS]

    print(
        "Selected for this batch:",
        len(selected_chunks),
        flush=True
    )

    return selected_chunks, len(processed_ids), len(remaining_chunks)


# ==========================================
# MAIN GRAPH CONSTRUCTION
# ==========================================

def build_knowledge_graph():

    chunks = load_chunks()

    driver = GraphDatabase.driver(
        NEO4J_URI,
        auth=(
            NEO4J_USERNAME,
            NEO4J_PASSWORD
        )
    )

    successful = 0
    failed = 0

    try:

        driver.verify_connectivity()

        print(
            "\nNeo4j connected successfully!",
            flush=True
        )

        with driver.session(
            database=NEO4J_DATABASE
        ) as session:

            # Unique entity constraint
            session.run(
                """
                CREATE CONSTRAINT entity_name_key IF NOT EXISTS
                FOR (e:Entity)
                REQUIRE e.name_key IS UNIQUE
                """
            ).consume()

            # Unique chunk constraint
            session.run(
                """
                CREATE CONSTRAINT document_chunk_id IF NOT EXISTS
                FOR (c:DocumentChunk)
                REQUIRE c.chunk_id IS UNIQUE
                """
            ).consume()

            # Find only unprocessed chunks
            selected_chunks, processed_count, remaining_count = (
                get_remaining_chunks(session, chunks)
            )

            if not selected_chunks:

                print(
                    "\nAll corpus chunks are already processed!",
                    flush=True
                )

                return

            # Process selected batch
            for index, chunk in enumerate(
                selected_chunks,
                start=1
            ):

                start_time = time.time()

                print(
                    f"\nProcessing chunk {index}/{len(selected_chunks)}",
                    flush=True
                )

                try:

                    graph_data = extract_graph_data(
                        chunk["text"]
                    )

                    entities, relationships = prepare_graph_data(
                        graph_data,
                        chunk
                    )

                    save_graph_data(
                        session,
                        entities,
                        relationships,
                        chunk
                    )

                    successful += 1

                    print(
                        "Entities extracted:",
                        len(entities),
                        flush=True
                    )

                    print(
                        "Relationships extracted:",
                        len(relationships),
                        flush=True
                    )

                except Exception as error:

                    failed += 1

                    print(
                        "Chunk processing failed:",
                        error,
                        flush=True
                    )

                elapsed = time.time() - start_time

                print(
                    f"Processing time: {elapsed:.2f} seconds",
                    flush=True
                )

        print("\n====================================")
        print("KNOWLEDGE GRAPH BATCH REPORT")
        print("====================================")

        print("Previously processed:", processed_count)
        print("Selected this batch:", len(selected_chunks))
        print("Successful chunks:", successful)
        print("Failed chunks:", failed)

        print(
            "Estimated remaining after this batch:",
            max(0, remaining_count - successful)
        )

        print("====================================")

    finally:

        driver.close()


# ==========================================
# RUN
# ==========================================

if __name__ == "__main__":

    build_knowledge_graph()
