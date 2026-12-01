# Hybrid Retrieval for Retrieval-Augmented Generation (RAG) Using Vector and Graph Databases

An academic research and engineering project investigating **Vector-Only**, **Graph-Only**, and **Hybrid (Vector + Graph)** retrieval pipelines using **Reciprocal Rank Fusion (RRF)** and local Large Language Models (LLMs). Currently being expanded into the **Universal Knowledge Intelligence System (UKIS)** supporting multi-format document ingestion, multimodal processing, and intelligent query routing.

---

## Academic Context

* **Degree:** Master of Computer Applications (MCA), Semester III (Academic Year 2026–2027)
* **Institution:** D. Y. Patil Institute of Master of Computer Applications and Management (DYPIMCAM), Akurdi, Pune
* **University:** Savitribai Phule Pune University (SPPU)
* **Team (RP43):**
  * Anand Raj Yadav (Roll No. 78)
  * Shruti Ravindra Gaikwad (Roll No. 120)
  * Nikhil Shyamlal Yadav (Roll No. 33)
* **Research Guide:** Dr. Vijay Dhawale

---

## System Architecture

```text
Raw Documents (PDF, DOCX, TXT, CSV, XLSX, JSON)
        │
        ▼
┌───────────────────────────────┐
│  Document Loader & Chunking   │  (SHA-256 Deduplication, 1000-char chunks, 150 overlap)
└───────────────┬───────────────┘
                │
       ┌────────┴────────┐
       ▼                 ▼
┌─────────────┐   ┌─────────────┐
│  ChromaDB   │   │    Neo4j    │
│ (384-d Emb) │   │ (KG Graph)  │
└──────┬──────┘   └──────┬──────┘
       │ Top-5           │ Top-5
       └────────┬────────┘
                ▼
┌───────────────────────────────┐
│ Reciprocal Rank Fusion (k=60) │  (Top-10 Fused Context)
└───────────────┬───────────────┘
                ▼
┌───────────────────────────────┐
│   Ollama (llama3.2:3b) LLM    │  (Evidence-Grounded Answer Generation)
└───────────────────────────────┘


Project Structure

Hybrid-RAG-Research/
├── config/                  # Configuration files
├── dataset/
│   ├── raw/                 # Source documents (ignored in Git)
│   └── processed/           # Extracted JSON & chunked outputs (ignored in Git)
├── evaluation/              # Benchmark & evaluation scripts
├── graph_rag/               # Knowledge graph modules
├── hybrid_rag/              # Hybrid retrieval & RRF logic
├── vector_rag/              # Vector search modules
├── scripts/
│   ├── document_loader.py       # Multi-format document extractor & deduplicator
│   ├── chunk_documents.py       # Text chunking with metadata preservation
│   ├── build_vector_index.py    # ChromaDB embedding & indexing pipeline
│   ├── build_knowledge_graph.py # Entity/relationship extraction & Neo4j ingestion
│   ├── check_graph_coverage.py  # Graph coverage diagnostics
│   ├── hybrid_retrieval.py      # Vector + Graph + RRF retrieval engine
│   ├── generate_answer.py       # End-to-end RAG QA pipeline using Ollama
│   └── test_*.py                # Unit & integration verification scripts
├── vector_db/               # Persistent ChromaDB storage (ignored in Git)
├── requirements.txt         # Python dependencies
└── README.md

Setup & Execution
1. Prerequisites
Python 3.10+

Ollama installed locally with llama3.2:3b pulled (ollama pull llama3.2:3b)

Neo4j Desktop running locally on bolt://localhost:7687

2. Environment Setup

python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt


3. Running the Pipeline

# 1. Extract and deduplicate raw documents
python .\scripts\document_loader.py

# 2. Chunk extracted documents
python .\scripts\chunk_documents.py

# 3. Build ChromaDB vector index
python .\scripts\build_vector_index.py

# 4. Build Neo4j knowledge graph (requires Neo4j running)
python .\scripts\build_knowledge_graph.py

# 5. Run Hybrid RAG question answering
python .\scripts\generate_answer.py

3. Running the Pipeline
# 1. Extract and deduplicate raw documents
python .\scripts\document_loader.py

# 2. Chunk extracted documents
python .\scripts\chunk_documents.py

# 3. Build ChromaDB vector index
python .\scripts\build_vector_index.py

# 4. Build Neo4j knowledge graph (requires Neo4j running)
python .\scripts\build_knowledge_graph.py

# 5. Run Hybrid RAG question answering
python .\scripts\generate_answer.py

Expansion Roadmap: Universal Knowledge Intelligence System (UKIS)
[x] Baseline Hybrid RAG: PDF ingestion, ChromaDB indexing, Neo4j KG construction, RRF fusion, and Ollama generation

[ ] Phase 1 — Universal Data Loader: Multi-format ingestion (PDF, DOCX, TXT, CSV, XLSX, XLS, JSON) with metadata preservation

[ ] Phase 2 — Multimodal Processing: Image OCR/captioning, audio transcription, and video frame indexing

[ ] Phase 3 — Knowledge Graph Expansion: Multi-hop graph traversal, entity disambiguation, and source traceability

[ ] Phase 4 — Intelligent Query Router: Automated routing across semantic, relational, and tabular/numerical queries

[ ] Phase 5 — Evaluation & Benchmarking: Standardized comparison of Vector-Only, Graph-Only, and Hybrid retrieval

[ ] Phase 6 — Full-Stack Interface: FastAPI backend and React + TypeScript + Tailwind CSS dashboard


### Important Tip (Sync Local Folder)
Jab aap GitHub website par direct edit karke **Commit changes** karenge, toh aapke local VS Code / PC folder mein purana `README.md` rahega. Isliye agle step mein local folder ko sync rakhne ke liye bas ek baar PowerShell mein `git pull` zaroor run kar lijiyega:

```powershell
git pull
Get-Content .\scripts\chunk_documents.py
