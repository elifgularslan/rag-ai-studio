<div align="center">

# RAG-AI Studio

**Local Retrieval-Augmented Generation (RAG) Platform with Vector DB**  
*SWE 307 Big Data — Project 4*

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![IBM Docling](https://img.shields.io/badge/IBM-Docling-052FAD?style=flat-square)](https://github.com/DS4SD/docling)
[![LangChain](https://img.shields.io/badge/LangChain-Chunking-1C3C3C?style=flat-square)](https://www.langchain.com/)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector_DB-FF6F00?style=flat-square)](https://www.trychroma.com/)
[![Ollama](https://img.shields.io/badge/Ollama-Llama_3.2_%7C_Qwen3--Embedding-000000?style=flat-square)](https://ollama.com/)

[English](#-english) · [Türkçe](#-türkçe)

</div>

---

## Interface Preview / Arayüz Görselleri

### 1. RAG Chat Workspace
*Streaming Q&A with inline source citations, expandable retrieved context chunks, cosine similarity scores, and latency metrics.*

![RAG Chat Workspace](docs/screenshots/chat-ui.png)

### 2. Live Pipeline Visualizer
*Real-time interactive block diagram mirroring the ingestion & retrieval architecture alongside an execution activity log.*

![Pipeline Visualizer](docs/screenshots/pipeline-visualizer.png)

### 3. Document Inspector
*Side-by-side inspection of the IBM Docling Markdown conversion output and all searchable LangChain chunks stored in ChromaDB.*

![Document Inspector](docs/screenshots/document-inspector.png)

---

# 🇬🇧 English

## Overview

**RAG-AI Studio** is a local, privacy-first **Retrieval-Augmented Generation (RAG)** web platform built for **SWE 307 Big Data Project 4**. It allows users to upload PDF documents—such as Sakarya University's `SAU-EğitimÖğretimYönetmeliği.pdf`—convert them into structured Markdown, split and embed them into a persistent vector database, and ask grounded questions answered by a local LLM with inline citations.

### Architecture

```mermaid
flowchart LR
    subgraph Ingestion ["Ingestion Pipeline (Vectorization & Indexing)"]
        A[PDF Files] --> B[IBM Docling<br/>PDF → Markdown]
        B --> C[LangChain<br/>Header + Recursive Chunking]
        C --> D[Ollama<br/>qwen3-embedding]
        D --> E[(ChromaDB<br/>Cosine Vector Store)]
    end

    subgraph Query ["Query & Generation Pipeline"]
        F[User Query] --> G[Ollama<br/>qwen3-embedding]
        G --> E
        E -->|Top-K Relevant Chunks| H[Ollama<br/>Llama 3.2]
        H --> I[Streamed Cited Response]
    end
```

### Technology Stack

| Pipeline Stage | Technology | Purpose |
| :--- | :--- | :--- |
| **PDF → Markdown** | **IBM Docling** (`docling`) | Preserves document structure, headings, lists, and tables during PDF extraction. |
| **Chunking** | **LangChain** (`langchain-text-splitters`) | Two-stage splitting: `MarkdownHeaderTextSplitter` + `RecursiveCharacterTextSplitter` with configurable overlap. |
| **Embeddings** | **Ollama · `qwen3-embedding`** | Generates dense vector embeddings for document chunks and user queries via `/api/embed`. |
| **Vector Database** | **ChromaDB** (`chromadb`) | Persistent local vector store with cosine similarity search (`hnsw:space: cosine`). |
| **LLM Server & Model** | **Ollama · `llama3.2`** | Streams grounded answers with inline `[1]`, `[2]` citations via `/api/chat`. |
| **Web Server & UI** | **FastAPI + Vanilla JS SPA** | Real-time Server-Sent Events (SSE) for live ingestion progress, chat streaming, pipeline monitoring, and chunk inspection. |

### Key Features

- **Drag-and-Drop PDF Ingestion**: Upload PDFs directly from the sidebar and monitor every stage (`Docling → LangChain → Qwen3-Embedding → ChromaDB`) live.
- **Grounded Streaming RAG Chat**: Token-by-token responses from `llama3.2` with clickable `[1]`, `[2]` citation badges and an expandable **Retrieved Context** drawer showing similarity percentages.
- **Live Pipeline Visualizer**: Mirrors the architectural block diagram and highlights active/completed stages in real time.
- **Document Inspector**: Inspect the exact Docling Markdown output next to every LangChain chunk with section breadcrumbs, token estimates, and keyword filtering.
- **Tunable Pipeline Parameters**: Adjust `LLM Model`, `Embedding Model`, `Chunk Size`, `Chunk Overlap`, `Top-K`, and `Temperature` live in the UI.
- **CLI Ingestion Support**: Batch-ingest PDFs from the command line using `scripts/ingest_cli.py`.

---

## Requirements (Prerequisites)

Before running the project, make sure you have:

1. **Python 3.10+** (tested on Python 3.13)
2. **Ollama** installed on your machine ([ollama.com/download](https://ollama.com/download))
3. **Required Ollama Models** pulled locally:

```bash
ollama pull llama3.2
ollama pull qwen3-embedding
```

> **Tip:** If you prefer a specific Qwen3 embedding size (e.g., `qwen3-embedding:0.6b`, `qwen3-embedding:4b`, or `qwen3-embedding:8b`), pull that tag and update `EMBEDDING_MODEL` in `.env` or directly inside the UI sidebar.

---

## Installation & How to Run

### 1. Clone the Repository

```bash
git clone https://github.com/elifgularslan/rag-ai-studio.git
cd rag-ai-studio
```

### 2. Create a Virtual Environment & Install Dependencies

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. (Optional) Configure Environment Variables

Copy `.env.example` to `.env` to customize ports, models, or chunking defaults:

```powershell
Copy-Item .env.example .env
```

### 4. Start Ollama

Open the **Ollama** desktop application, or start the server from a terminal:

```bash
ollama serve
```

### 5. Launch RAG-AI Studio

```bash
python app.py
```

Open **[http://127.0.0.1:8000](http://127.0.0.1:8000)** in your browser.

---

## Using the Project Dataset (`SAU-EğitimÖğretimYönetmeliği.pdf`)

1. Download **`SAU-EğitimÖğretimYönetmeliği.pdf`** from:  
   `https://kms.kaysis.gov.tr/Home/Goster/151552?AspxAutoDetectCookieSupport=1`
2. Drag and drop the PDF into the **Upload PDF Document** box in the left sidebar — or ingest via CLI:
   ```bash
   python scripts/ingest_cli.py "path/to/SAU-EğitimÖğretimYönetmeliği.pdf"
   ```
3. Check the **Pipeline Visualizer** and **Document Inspector** tabs to verify the Markdown conversion and chunks.
4. Ask questions in **RAG Chat** (English or Turkish).

---

## Project Structure

```text
├── app.py                          # FastAPI / Uvicorn entry point
├── requirements.txt                # Python dependencies
├── .env.example                    # Environment configuration template
├── backend/
│   ├── config.py                   # Pydantic settings
│   ├── main.py                     # REST & SSE API routes + static UI serving
│   └── pipeline/
│       ├── converter.py            # IBM Docling (PDF → Markdown)
│       ├── chunker.py              # LangChain (Markdown + Recursive chunking)
│       ├── embeddings.py           # Ollama qwen3-embedding client
│       ├── vectordb.py             # ChromaDB persistent cosine vector store
│       ├── llm.py                  # Ollama Llama 3.2 streaming generator
│       └── rag_engine.py           # Ingestion & query pipeline orchestrator
├── frontend/
│   ├── index.html                  # Studio SPA markup
│   ├── styles.css                  # Editorial dark theme
│   └── app.js                      # SSE client, chat, visualizer & inspector
├── scripts/
│   └── ingest_cli.py               # CLI PDF ingestion script
├── tests/
│   └── test_pipeline.py            # Pipeline & API verification tests
└── docs/
    └── screenshots/                # UI screenshots for README
```

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Ollama connectivity, installed models, ChromaDB stats, and defaults. |
| `GET` | `/api/documents` | Lists all indexed documents with chunk and character counts. |
| `GET` | `/api/documents/{doc_id}/inspect` | Returns cached Docling Markdown and all LangChain chunks. |
| `DELETE` | `/api/documents/{doc_id}` | Deletes a document's vectors from ChromaDB and removes cached files. |
| `POST` | `/api/ingest` | Multipart PDF upload; streams SSE progress events across all pipeline stages. |
| `POST` | `/api/query` | JSON query payload; streams retrieved chunks and Llama 3.2 response tokens via SSE. |

---

# 🇹🇷 Türkçe

## Proje Hakkında

**RAG-AI Studio**, **SWE 307 Büyük Veri (Big Data) Proje 4** kapsamında geliştirilmiş, tamamen yerel (local) çalışan bir **Retrieval-Augmented Generation (RAG)** platformudur. Yüklenen PDF belgelerini (örneğin Sakarya Üniversitesi `SAU-EğitimÖğretimYönetmeliği.pdf`) **IBM Docling** ile Markdown'a dönüştürür, **LangChain** ile parçalara (chunk) ayırır, **Ollama `qwen3-embedding`** ile vektörleştirip **ChromaDB** vektör veritabanına kaydeder ve **Ollama `llama3.2`** modeliyle kaynak atıflı (`[1]`, `[2]`) yanıtlar üretir.

### Kullanılan Teknolojiler

- **PDF → Markdown Dönüşümü:** IBM Docling (`docling`)
- **Parçalama (Chunking):** LangChain (`MarkdownHeaderTextSplitter` + `RecursiveCharacterTextSplitter`)
- **Embedding Modeli:** Ollama — `qwen3-embedding`
- **Vektör Veritabanı:** ChromaDB (Kalıcı yerel depolama, kosinüs benzerliği)
- **LLM Sunucusu ve Modeli:** Ollama — `llama3.2`
- **Backend & Arayüz:** FastAPI (SSE canlı akış) + modern karanlık tema web arayüzü

### Öne Çıkan Özellikler

- **Sürükle-Bırak PDF Yükleme:** PDF dosyalarını doğrudan sol panelden yükleyip tüm aşamaları canlı olarak takip edebilirsiniz.
- **Kaynak Atıflı Canlı RAG Sohbeti:** `llama3.2` yanıtları kelime kelime akarken her yanıtın altında ChromaDB'den çekilen ilgili metin parçaları ve benzerlik yüzdeleri (`% match`) görüntülenir.
- **Canlı Pipeline Görselleştirici:** PDF yükleme ve sorgulama sırasında mimari diyagramdaki her adım (`Docling → LangChain → Qwen3-Embedding → ChromaDB → Llama 3.2`) anlık olarak vurgulanır.
- **Belge İnceleyici (Document Inspector):** IBM Docling tarafından üretilen Markdown çıktısını ve LangChain chunk'larını yan yana inceleyebilir, anahtar kelimeyle filtreleyebilirsiniz.
- **Ayarlanabilir Parametreler:** `LLM Model`, `Embedding Model`, `Chunk Size`, `Overlap`, `Top-K` ve `Temperature` değerleri arayüzden anında değiştirilebilir.

---

## Gereksinimler

Projeyi çalıştırmadan önce sisteminizde aşağıdakilerin kurulu olması gerekir:

1. **Python 3.10 veya üzeri** (Python 3.13 ile test edilmiştir)
2. **Ollama** ([ollama.com/download](https://ollama.com/download))
3. Aşağıdaki iki Ollama modelinin indirilmiş olması:

```bash
ollama pull llama3.2
ollama pull qwen3-embedding
```

---

## Kurulum ve Çalıştırma

### 1. Projeyi İndirin

```bash
git clone https://github.com/elifgularslan/rag-ai-studio.git
cd rag-ai-studio
```

### 2. Sanal Ortam (venv) Oluşturun ve Paketleri Kurun

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. (İsteğe Bağlı) Ortam Değişkenlerini Ayarlayın

Varsayılan port veya model adlarını değiştirmek için `.env.example` dosyasını `.env` olarak kopyalayabilirsiniz:

```powershell
Copy-Item .env.example .env
```

### 4. Ollama'yı Başlatın

Ollama masaüstü uygulamasını açın veya terminalde şu komutu çalıştırın:

```bash
ollama serve
```

### 5. Uygulamayı Başlatın

```bash
python app.py
```

Tarayıcınızdan **[http://127.0.0.1:8000](http://127.0.0.1:8000)** adresine gidin.

---

## Ödev Veri Seti (`SAU-EğitimÖğretimYönetmeliği.pdf`) ile Kullanım

1. **`SAU-EğitimÖğretimYönetmeliği.pdf`** dosyasını indirin:  
   `https://kms.kaysis.gov.tr/Home/Goster/151552?AspxAutoDetectCookieSupport=1`
2. Dosyayı sol menüdeki **Upload PDF Document** alanına sürükleyip bırakın (veya terminalden `python scripts/ingest_cli.py "dosya\yolu\SAU-EğitimÖğretimYönetmeliği.pdf"` komutuyla ekleyin).
3. **Pipeline Visualizer** sekmesinden dönüşüm ve indeksleme adımlarını, **Document Inspector** sekmesinden ise oluşturulan Markdown ve chunk'ları kontrol edin.
4. **RAG Chat** sekmesinden Türkçe veya İngilizce sorular sorarak kaynak atıflı yanıtlar alın.

---

## Sorun Giderme / Troubleshooting

- **Ollama "Offline" görünüyor:** Ollama uygulamasının açık olduğundan veya `ollama serve` komutunun `http://localhost:11434` üzerinde çalıştığından emin olun.
- **Model bulunamadı (`404`) hatası:** Terminalde `ollama pull llama3.2` ve `ollama pull qwen3-embedding` komutlarını çalıştırıp arayüzdeki yenile butonuna tıklayın.
- **İlk PDF dönüşümü yavaş sürüyor:** IBM Docling ilk çalışmada gerekli OCR/düzen ağırlıklarını Hugging Face'ten indirip yerel önbelleğe alır; sonraki PDF dönüşümleri çok daha hızlı tamamlanır.
