import json
import hashlib
from pathlib import Path
from datetime import datetime, timezone

from pypdf import PdfReader
from docx import Document as DocxDocument
import pandas as pd


# ==========================================
# PROJECT CONFIGURATION
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

RAW_DIR = PROJECT_DIR / "dataset" / "raw"
PROCESSED_DIR = PROJECT_DIR / "dataset" / "processed"

OUTPUT_FILE = PROCESSED_DIR / "documents.json"

SUPPORTED_EXTENSIONS = {
    ".pdf",
    ".docx",
    ".txt",
    ".csv",
    ".xlsx",
    ".xls",
    ".json"
}

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# TEXT CLEANING
# ==========================================

def clean_text(text):

    if not text:
        return ""

    lines = [line.strip() for line in str(text).splitlines()]

    return "\n".join(line for line in lines if line).strip()


# ==========================================
# PDF EXTRACTION
# ==========================================

def extract_pdf(file_path):

    reader = PdfReader(str(file_path))

    pages = []
    full_text = []

    for page_number, page in enumerate(reader.pages, start=1):

        text = clean_text(page.extract_text() or "")

        if text:

            pages.append({
                "page": page_number,
                "text": text
            })

            full_text.append(text)

    return "\n\n".join(full_text), pages, len(reader.pages)


# ==========================================
# DOCX EXTRACTION
# ==========================================

def extract_docx(file_path):

    doc = DocxDocument(str(file_path))

    content = []

    # Extract paragraphs
    for paragraph in doc.paragraphs:

        text = clean_text(paragraph.text)

        if text:
            content.append(text)

    # Extract tables
    for table in doc.tables:

        for row in table.rows:

            row_text = " | ".join(
                clean_text(cell.text)
                for cell in row.cells
            )

            if row_text:
                content.append(row_text)

    text = "\n".join(content)

    return text, [], None


# ==========================================
# TXT EXTRACTION
# ==========================================

def extract_txt(file_path):

    text = file_path.read_text(
        encoding="utf-8",
        errors="replace"
    )

    return clean_text(text), [], None


# ==========================================
# CSV EXTRACTION
# ==========================================

def extract_csv(file_path):

    df = pd.read_csv(file_path)

    text = df.to_string(index=False)

    return clean_text(text), [], None


# ==========================================
# EXCEL EXTRACTION
# ==========================================

def extract_excel(file_path):

    excel_data = pd.read_excel(
        file_path,
        sheet_name=None
    )

    all_sheets = []

    for sheet_name, df in excel_data.items():

        sheet_text = df.to_string(index=False)

        content = f"""
        SHEET: {sheet_name}

        {sheet_text}
        """

        all_sheets.append(clean_text(content))

    text = "\n\n".join(all_sheets)

    return text, [], None


# ==========================================
# JSON EXTRACTION
# ==========================================

def extract_json(file_path):

    with open(file_path, "r", encoding="utf-8") as file:

        data = json.load(file)

    text = json.dumps(
        data,
        indent=2,
        ensure_ascii=False
    )

    return text, [], None


# ==========================================
# UNIVERSAL FILE PROCESSOR
# ==========================================

def extract_document(file_path):

    extension = file_path.suffix.lower()

    print(f"\nProcessing: {file_path.name}")

    try:

        if extension == ".pdf":

            text, pages, total_pages = extract_pdf(file_path)

        elif extension == ".docx":

            text, pages, total_pages = extract_docx(file_path)

        elif extension == ".txt":

            text, pages, total_pages = extract_txt(file_path)

        elif extension == ".csv":

            text, pages, total_pages = extract_csv(file_path)

        elif extension in [".xlsx", ".xls"]:

            text, pages, total_pages = extract_excel(file_path)

        elif extension == ".json":

            text, pages, total_pages = extract_json(file_path)

        else:

            print("Unsupported file format:", extension)

            return None

        if not text:

            print("No content extracted.")

            return None

        document_hash = hashlib.sha256(
            text.encode("utf-8")
            ).hexdigest()

        document = {

            "document_id": file_path.stem,

            "file_name": file_path.name,

            "file_type": extension.replace(".", ""),

            "source_path": str(
                file_path.relative_to(PROJECT_DIR)
            ),

            "total_pages": total_pages,

            "extracted_pages": len(pages),

            "total_characters": len(text),

            "document_hash": document_hash,

            "extraction_date": datetime.now(
                timezone.utc
            ).isoformat(),

            "text": text,

            "pages": pages

        }

        print("Type:", extension)
        print("Characters:", len(text))
        print("Extraction successful!")

        return document

    except Exception as error:

        print("Processing error:", file_path.name)
        print("Error:", error)

        return None


# ==========================================
# LOAD ALL SUPPORTED FILES
# ==========================================

def load_documents():

    if not RAW_DIR.exists():

        print("Raw directory does not exist!")

        return

    files = []

    for file_path in RAW_DIR.rglob("*"):

        if file_path.is_file():

            if file_path.suffix.lower() in SUPPORTED_EXTENSIONS:

                files.append(file_path)

    files = sorted(files)

    print("\n===================================")
    print("UNIVERSAL DATA LOADER")
    print("===================================")

    print("Supported files found:", len(files))

    documents = []

    seen_hashes = set()

    for file_path in files:

        document = extract_document(file_path)

        if document is None:
            continue

        if document["document_hash"] in seen_hashes:

            print("Duplicate skipped:", file_path.name)

            continue

        seen_hashes.add(document["document_hash"])

        documents.append(document)

    # Save documents

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:

        json.dump(
            documents,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\n===================================")
    print("PROCESSING COMPLETED")
    print("===================================")

    print("Total files:", len(files))

    print("Successfully processed:", len(documents))

    print("Output:", OUTPUT_FILE)


# ==========================================
# MAIN
# ==========================================

if __name__ == "__main__":

    load_documents()