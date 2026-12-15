# RAG Project (LangChain + ChromaDB + HuggingFace + Groq)

A complete **Retrieval-Augmented Generation (RAG)** project built with Python, LangChain, Hugging Face embeddings, ChromaDB, and Groq LLM. It ingests PDF documents into a persistent local vector database (`Supain_chromadb`) and provides an interactive **console-based similarity search retriever and Q&A interface** (`main.py`).

---

## Table of Contents

- [Architecture Overview](#architecture-overview)
- [Project Structure](#project-structure)
- [Prerequisites](#prerequisites)
- [Installation (Step-by-Step)](#installation-step-by-step)
- [Environment Setup (`.env`)](#environment-setup-env)
- [Detailed Explanation of What Was Built](#detailed-explanation-of-what-was-built)
  - [1. Vector Database Ingestion (`create_databse.py`)](#1-vector-database-ingestion-create_databsepy)
  - [2. Console Similarity Retriever & RAG (`main.py`)](#2-console-similarity-retriever--rag-mainpy)
  - [3. Learning & Practice Modules (`document_loader/`)](#3-learning--practice-modules-document_loader)
- [How to Run](#how-to-run)
- [Troubleshooting](#troubleshooting)

---

## Architecture Overview

The project is divided into two main stages: **Offline Indexing** (`create_databse.py`) and **Online Retrieval & Generation** (`main.py`).

```text
[1] OFFLINE INDEXING (create_databse.py)
────────────────────────────────────────
document_loader/deeplearning.pdf
        │
        ▼  PyPDFLoader
  Loaded Pages (Document objects)
        │
        ▼  RecursiveCharacterTextSplitter (chunk_size=1000, chunk_overlap=200)
  Overlapping Text Chunks
        │
        ▼  HuggingFaceEmbeddings (sentence-transformers/all-mpnet-base-v2)
  Vector Embeddings ──► Persisted in ChromaDB (Supain_chromadb/)


[2] ONLINE CONSOLE RETRIEVAL & Q&A (main.py)
────────────────────────────────────────────
User Question (Console input)
        │
        ▼  Chroma Retriever (search_type="similarity", k=4)
  Top 4 Most Similar Chunks + Metadata (source, page)
        │
        ▼  ChatPromptTemplate + ChatGroq (openai/gpt-oss-120b)
  Grounded Answer Printed to Console
```

---

## Project Structure

| Path | Purpose |
| :--- | :--- |
| `main.py` | Interactive console application: loads `Supain_chromadb`, runs similarity search retrieval (`k=4`), prints matching chunks, and generates an answer with `ChatGroq`. |
| `create_databse.py` | Loads `document_loader/deeplearning.pdf`, splits it into chunks, creates embeddings, and persists them into `Supain_chromadb/` (skips re-indexing if already populated). |
| `requirements.txt` | All Python dependencies for LangChain, Groq, Hugging Face embeddings, ChromaDB, document loaders, and utilities. |
| `.env` | Stores secret environment variables such as `GROQ_API_KEY` (not committed to version control). |
| `Supain_chromadb/` | Persistent ChromaDB directory created by `create_databse.py` and queried by `main.py`. |
| `chroma_db/` | Persistent ChromaDB directory created by the practice script `document_loader/vector_store/db.py`. |
| `GenAIpart2.pdf` | Sample PDF stored in the project root. |
| `document_loader/` | Practice scripts for document loading (`TextLoader`, `PyPDFLoader`, `WebBaseLoader`), text splitting, and vector store experiments. See [document_loader/README.md](document_loader/README.md). |

---

## Prerequisites

- **Python 3.10+** (tested on Python 3.14 on Windows)
- **Groq API Key** (free or paid key from [console.groq.com](https://console.groq.com)) for LLM answer generation in `main.py`
- **Internet connection** on first run to download the Hugging Face embedding model (`sentence-transformers/all-mpnet-base-v2`) and call the Groq API

---

## Installation (Step-by-Step)

Run all commands from the project root directory (`Rag_project/`).

### 1. Create a Virtual Environment

```powershell
python -m venv .venv
```

### 2. Activate the Virtual Environment

On Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

*(If PowerShell blocks script execution, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` first, or call `.\.venv\Scripts\python.exe` directly without activating.)*

### 3. Upgrade `pip` (Optional, Recommended)

```powershell
python -m pip install --upgrade pip
```

### 4. Install Project Dependencies

```powershell
pip install -r requirements.txt
```

Key packages installed from `requirements.txt`:

- **Core & Orchestration:** `langchain`, `langchain-core`, `langchain-community`, `langchain-text-splitters`, `langchain-classic`
- **LLM Provider:** `langchain-groq`, `groq`
- **Embeddings:** `langchain-huggingface`, `huggingface-hub`, `sentence-transformers`
- **Vector Store:** `langchain-chroma`, `chromadb`
- **Document Loaders:** `pypdf`, `docx2txt`, `unstructured`, `beautifulsoup4`, `requests`
- **Environment & Utilities:** `python-dotenv`, `numpy`, `pydantic`, `tiktoken`, `tqdm`

---

## Environment Setup (`.env`)

Create a `.env` file in the root folder (`Rag_project/.env`) and add your Groq API key:

```env
GROQ_API_KEY=your_groq_api_key_here
```

Both `create_databse.py` and `main.py` call `load_dotenv()` at startup to load variables from `.env` automatically.

---

## Detailed Explanation of What Was Built

### 1. Vector Database Ingestion (`create_databse.py`)

`create_databse.py` builds the local knowledge base once and saves it to disk so you do not have to re-embed the PDF every time you ask a question.

- **Persistence Directory:** `PERSIST_DIR = "Supain_chromadb"`
- **Embedding Model:** `HuggingFaceEmbeddings(model_name="sentence-transformers/all-mpnet-base-v2")` converts text chunks into dense semantic vectors.
- **Idempotency Guard:**
  ```python
  if not vector_store.get(limit=1)["ids"]:
  ```
  Before loading the PDF, the script checks if `Supain_chromadb` already has stored chunks. If it is empty, it:
  1. Loads `document_loader/deeplearning.pdf` page-by-page using `PyPDFLoader`.
  2. Splits pages into chunks using `RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)`.
  3. Embeds and persists all chunks into `Supain_chromadb` via `Chroma.from_documents(...)`.
- **Verification Query:** Runs `vector_store.as_retriever().invoke("What is python")` at the end to verify retrieval works.

### 2. Console Similarity Retriever & RAG (`main.py`)

`main.py` provides the interactive console interface for querying `Supain_chromadb` with **similarity search** and generating grounded answers.

- **`build_retriever(persist_dir="Supain_chromadb", k=4)`**
  - Loads the exact same embedding model (`sentence-transformers/all-mpnet-base-v2`) used during indexing—this is required so query vectors match stored document vectors.
  - Opens the existing `Chroma` store and raises a clear `RuntimeError` if `Supain_chromadb` is empty (reminding you to run `create_databse.py` first).
  - Configures the retriever with similarity search:
    ```python
    vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 4},
    )
    ```
- **`print_retrieved_docs(docs)`**
  - Displays the 4 most similar chunks returned by `retriever.invoke(query)`, including each chunk's `source` file and `page` metadata.
- **`format_context(docs)` & `ChatPromptTemplate`**
  - Joins the retrieved chunks into a `{context}` block and instructs `ChatGroq(model="openai/gpt-oss-120b")` to answer strictly from the provided context.
- **Interactive Console Loop (`main()`)**
  - Prompts `Question:` continuously until you type `exit`, `quit`, `q`, or press `Ctrl+C`.
  - If the LLM call fails (for example, due to a missing `GROQ_API_KEY` or network issue), the script catches the error gracefully while still showing the retrieved similarity-search chunks.

### 3. Learning & Practice Modules (`document_loader/`)

The `document_loader/` folder contains focused scripts built while learning each stage of the RAG pipeline:

- **Loaders:** `test.py` (`TextLoader`), `pdf.py` (`PyPDFLoader`), `page.py` (`WebBaseLoader`)
- **Text Splitters:** `chunk.py` (`CharacterTextSplitter`), `splitting_recurcively.py`, `token_split.py`
- **Vector Store Practice:** `document_loader/vector_store/db.py` (creates sample `Document` objects, embeds them with `sentence-transformers/all-MiniLM-L6-v2`, stores them in `chroma_db/`, and tests `similarity_search` + `as_retriever()`)

For full details on those scripts, see [document_loader/README.md](document_loader/README.md).

---

## How to Run

Always run commands from the **project root (`Rag_project/`)**.

### Step 1: Build the Vector Database (First Time Only)

```powershell
.\.venv\Scripts\python.exe create_databse.py
```

### Step 2: Start the Console Retriever & Q&A

```powershell
.\.venv\Scripts\python.exe main.py
```

Example session:

```text
Loading vector store and retriever...
Ready! Type your question below (type 'exit' or 'quit' to stop).

Question: What is deep learning?

--- Retrieved 4 similar chunk(s) ---
[1] Source: document_loader/deeplearning.pdf | Page: 1
...
=== Answer ===
Deep learning is a subset of machine learning...

Question: exit
Goodbye!
```

---

## Troubleshooting

- **`RuntimeError: Vector store at 'Supain_chromadb' is empty. Run create_databse.py first.`**
  Run `.\.venv\Scripts\python.exe create_databse.py` before running `main.py`.
- **`Could not generate LLM answer` / Groq authentication error**
  Verify that `.env` exists in `Rag_project/` and contains a valid `GROQ_API_KEY=...`. Note that similarity search retrieval still displays matching chunks even if the LLM call fails.
- **`FileNotFoundError` for `document_loader/deeplearning.pdf`**
  Make sure your terminal's working directory is `Rag_project/`, not a subfolder.
- **Slow first startup**
  The first run downloads `sentence-transformers/all-mpnet-base-v2` from Hugging Face Hub and caches it locally; subsequent runs load from cache.
