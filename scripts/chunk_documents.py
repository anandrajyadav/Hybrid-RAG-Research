import json
import hashlib
from pathlib import Path


# ==========================================
# PROJECT CONFIGURATION
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = PROJECT_DIR / "dataset" / "processed" / "documents.json"

OUTPUT_FILE = PROJECT_DIR / "dataset" / "processed" / "chunks.json"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150


# ==========================================
# TEXT CHUNKING FUNCTION
# ==========================================

def split_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):

    if chunk_size <= 0:
        raise ValueError("Chunk size must be positive.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("Overlap must be smaller than chunk size.")

    chunks = []
    start = 0

    while start < len(text):

        end = min(start + chunk_size, len(text))

        chunk = text[start:end].strip()

        if chunk:
            chunks.append({
                "text": chunk,
                "start_char": start,
                "end_char": end
            })

        if end == len(text):
            break

        start = end - overlap

    return chunks


# ==========================================
# GENERATE DOCUMENT CHUNKS
# ==========================================

def create_chunks():

    if not INPUT_FILE.exists():
        print("ERROR: documents.json not found!")
        return

    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        documents = json.load(file)

    all_chunks = []
    seen_hashes = set()

    for document in documents:

        document_id = document["document_id"]

        print(f"\nProcessing: {document['file_name']}")

        # Process each page separately to preserve page references
        for page in document.get("pages", []):

            page_number = page["page"]
            page_text = page["text"]

            page_chunks = split_text(page_text)

            for index, item in enumerate(page_chunks, start=1):

                chunk_text = item["text"]

                chunk_hash = hashlib.sha256(
                    chunk_text.encode("utf-8")
                ).hexdigest()

                # Avoid identical chunks
                if chunk_hash in seen_hashes:
                    continue

                seen_hashes.add(chunk_hash)

                chunk_id = (
                    f"{document_id}_page_{page_number}_chunk_{index}"
                )

                all_chunks.append({
                    "chunk_id": chunk_id,
                    "document_id": document_id,
                    "file_name": document["file_name"],
                    "page_number": page_number,
                    "chunk_number": index,
                    "start_char": item["start_char"],
                    "end_char": item["end_char"],
                    "text": chunk_text,
                    "chunk_hash": chunk_hash
                })

        print("Chunks created:", sum(
            1 for chunk in all_chunks
            if chunk["document_id"] == document_id
        ))

    # ======================================
    # SAVE CHUNKS
    # ======================================

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:

        json.dump(
            all_chunks,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\n================================")
    print("TEXT CHUNKING COMPLETED")
    print("================================")

    print("Total Documents:", len(documents))
    print("Total Chunks:", len(all_chunks))
    print("Chunk Size:", CHUNK_SIZE)
    print("Chunk Overlap:", CHUNK_OVERLAP)
    print("Output:", OUTPUT_FILE)


# ==========================================
# MAIN
# ==========================================

if __name__ == "__main__":
    create_chunks()