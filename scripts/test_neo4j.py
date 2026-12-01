from neo4j import GraphDatabase

# ==========================================
# NEO4J DATABASE CONFIGURATION
# ==========================================

URI = "bolt://localhost:7687"
USERNAME = "neo4j"
PASSWORD = "Yadav@118"
DATABASE = "neo4j"


# ==========================================
# NEO4J CONNECTION
# ==========================================

driver = GraphDatabase.driver(
    URI,
    auth=(USERNAME, PASSWORD)
)


def test_connection():

    try:
        # Verify database connection
        driver.verify_connectivity()

        print("\nNeo4j Connection Successful!")

        with driver.session(database=DATABASE) as session:

            # Check total nodes
            result = session.run("""
                MATCH (n)
                RETURN count(n) AS total_nodes
            """)

            record = result.single()

            print("Total Nodes:", record["total_nodes"])

            # Check total relationships
            result = session.run("""
                MATCH ()-[r]->()
                RETURN count(r) AS total_relationships
            """)

            record = result.single()

            print("Total Relationships:", record["total_relationships"])

            # Display graph data
            result = session.run("""
                MATCH (n)-[r]->(m)
                RETURN n.name AS source,
                       type(r) AS relationship,
                       m.name AS target
            """)

            print("\n========== KNOWLEDGE GRAPH ==========")

            for record in result:
                print(
                    record["source"],
                    "-->",
                    record["relationship"],
                    "-->",
                    record["target"]
                )

    except Exception as e:
        print("\nNeo4j Connection Failed!")
        print("Error:", e)

    finally:
        driver.close()


if __name__ == "__main__":
    test_connection()