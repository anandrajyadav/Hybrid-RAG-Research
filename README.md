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
