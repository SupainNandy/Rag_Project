# Document Loader Module

This folder contains the **Document Loading** and **Text Splitting (Chunking)** examples and sample files for this RAG (Retrieval-Augmented Generation) project.

In simple words, **Document Loaders** are the first step of a RAG pipeline. They read raw sources (like `.txt` files, `.pdf` documents, and live web pages) and turn them into a clean, standard Python format (`Document` objects) that LangChain, text splitters, vector databases, and LLMs can easily work with. **Text Splitters** (like `CharacterTextSplitter` in `chunk.py`) then break those loaded documents into smaller overlapping chunks for embeddings and retrieval.

---

## Table of Contents

- [How Document Loaders Fit in the RAG Pipeline](#how-document-loaders-fit-in-the-rag-pipeline)
- [Folder Structure](#folder-structure)
- [Core Concept: What Is a LangChain `Document`?](#core-concept-what-is-a-langchain-document)
- [Detailed Breakdown of What Was Built](#detailed-breakdown-of-what-was-built)
  - [1. Loading a Text File (`test.py` — `TextLoader`)](#1-loading-a-text-file-testpy--textloader)
  - [2. Loading a PDF File (`pdf.py` — `PyPDFLoader`)](#2-loading-a-pdf-file-pdfpy--pypdfloader)
  - [3. Loading a Web Page (`page.py` — `WebBaseLoader`)](#3-loading-a-web-page-pagepy--webbaseloader)
  - [4. Splitting Loaded Documents into Chunks (`chunk.py` — `CharacterTextSplitter`)](#4-splitting-loaded-documents-into-chunks-chunkpy--charactertextsplitter)
- [`TextLoader` vs `PyPDFLoader` vs `WebBaseLoader` at a Glance](#textloader-vs-pypdfloader-vs-webbaseloader-at-a-glance)
- [How This Connects to `main.py`](#how-this-connects-to-mainpy)
- [How to Run the Scripts](#how-to-run-the-scripts)
- [Helpful Tips & Common Mistakes](#helpful-tips--common-mistakes)
- [Next Steps in the Pipeline](#next-steps-in-the-pipeline)

---

## How Document Loaders Fit in the RAG Pipeline

```text
Raw Sources (.txt, .pdf, Web URLs)
        │
        ▼
┌──────────────────────────────────────────┐
│             Document Loader              │  ◄── You are here (document_loader/)
│ (TextLoader / PyPDFLoader / WebBaseLoader)│
└──────────────────────────────────────────┘
        │  Produces LangChain Document objects
        │  [ page_content + metadata ]
        ▼
  Text Splitter (chunk.py) ──► Embeddings ──► Vector DB (ChromaDB) ──► Retriever ──► LLM Answer
```

Without a document loader, an AI pipeline cannot read PDFs or text files in a uniform way. Document loaders convert different file formats into one consistent structure.

---

## Folder Structure

| File | Type | Size / Length | Purpose |
| :--- | :--- | :--- | :--- |
| `test.py` | Python script | 10 lines | Demonstrates loading a `.txt` file (`notes.txt`) with `TextLoader`. |
| `pdf.py` | Python script | 8 lines | Demonstrates loading a `.pdf` file (`GRU.pdf`) page-by-page with `PyPDFLoader`. |
| `page.py` | Python script | 9 lines | Demonstrates loading text from a live web page URL using `WebBaseLoader`. |
| `chunk.py` | Python script | 21 lines | Demonstrates loading `chunk.txt` with `TextLoader` and splitting it into character chunks using `CharacterTextSplitter`. |
| `chunk.txt` | Text file | 5 lines (718 bytes) | Sample paragraphs on AI, Machine Learning, RAG, and LangChain used by `chunk.py`. |
| `notes.txt` | Text file | 509 lines (~11.8 KB) | Study notes on RAG, LangChain, Groq, Hugging Face, and ChromaDB. Used by `test.py` and `../main.py`. |
| `GRU.pdf` | PDF file | 15 pages (~885 KB) | Tutorial & survey paper on RNNs/LSTMs (*Recurrent Neural Networks and Long Short-Term Memory Networks*). Used by `pdf.py`. |
| `GenAIpart2.pdf` | PDF file | 68 pages (~9.3 MB) | Generative AI lecture slides (*Sheryians AI School*) kept as sample PDF data. |
| `deeplearning.pdf` | PDF file | 534 pages (~21.5 MB) | Large deep learning book/study material (*Fundamentals of Deep Learning*) kept for testing large PDF loading. |
| `README.md` | Documentation | — | This guide explaining everything inside `document_loader/`. |

---

## Core Concept: What Is a LangChain `Document`?

No matter which LangChain document loader you use, `.load()` always returns a Python **list of `Document` objects** (`list[Document]`).

Every `Document` object has **two main parts**:

1. **`page_content`** *(string)* — The actual text extracted from the file or page.
2. **`metadata`** *(dictionary)* — Extra information about where the text came from (such as file path, page number, author, or title).

```python
docs = loader.load()

print(type(docs))            # <class 'list'>
print(docs[0].page_content)  # Extracted text
print(docs[0].metadata)      # Source info, e.g. {'source': 'document_loader/notes.txt'}
```

---

## Detailed Breakdown of What Was Built

### 1. Loading a Text File (`test.py` — `TextLoader`)

**Goal:** Read a plain text file (`notes.txt`) and inspect the loaded `Document` object.

**Code (`document_loader/test.py`):**

```python
from langchain_community.document_loaders import TextLoader

data = TextLoader("document_loader/notes.txt")

docs = data.load()

# Any kind of document i load there have 2 options [ Metadata and PageContent ]


print(docs[0])
```

**How it works step by step:**

1. Imports `TextLoader` from `langchain_community.document_loaders`.
2. Creates a loader pointing to `"document_loader/notes.txt"`.
3. Calls `data.load()` to read the file into `docs`.
4. Prints `docs[0]`, which displays both `page_content` and `metadata`.

**Important behavior:**

- `TextLoader` loads the **entire `.txt` file as 1 single `Document`** (`len(docs) == 1`).
- For `notes.txt`, `docs[0].page_content` holds all 11,769 characters (509 lines), and `docs[0].metadata` is:

  ```python
  {'source': 'document_loader/notes.txt'}
  ```

---

### 2. Loading a PDF File (`pdf.py` — `PyPDFLoader`)

**Goal:** Read a multi-page PDF (`GRU.pdf`) using `PyPDFLoader` (powered by the `pypdf` library) and understand how pages are split into `Document` objects.

**Code (`document_loader/pdf.py`):**

```python
from langchain_community.document_loaders import PyPDFLoader

data = PyPDFLoader("document_loader/GRU.pdf")

docs = data.load()

#every one page has become 1 document so that whhy here show the len = 15
print(docs[14])
```

**How it works step by step:**

1. Imports `PyPDFLoader` from `langchain_community.document_loaders`.
2. Creates a loader pointing to `"document_loader/GRU.pdf"`.
3. Calls `data.load()` to extract text from every page.
4. Prints `docs[14]`, which is the **15th (final) page** of `GRU.pdf`.

**Important behavior:**

- Unlike `TextLoader`, **`PyPDFLoader` creates 1 separate `Document` for every page** in the PDF.
- Because `GRU.pdf` has **15 pages**, `len(docs)` equals **15**.
- Python lists start at index `0`:
  - `docs[0]` → Page 1
  - `docs[14]` → Page 15 (the last page)
- `PyPDFLoader` also extracts rich PDF metadata automatically. For `docs[14]` in `GRU.pdf`, the metadata includes:

  ```python
  {
      'source': 'document_loader/GRU.pdf',
      'total_pages': 15,
      'page': 14,          # 0-based page index
      'page_label': '15',  # Human-readable page number
      'title': 'Recurrent Neural Networks and Long Short-Term Memory Networks: Tutorial and Survey',
      'author': 'Benyamin Ghojogh, Ali Ghodsi',
      ...
  }
  ```

---

### 3. Loading a Web Page (`page.py` — `WebBaseLoader`)

**Goal:** Fetch a live webpage from a URL (`https://www.apple.com/in/shop/buy-iphone/iphone-18-pro`) and extract its readable text using `WebBaseLoader` (powered by `requests` and `beautifulsoup4`).

**Code (`document_loader/page.py`):**

```python
from langchain_community.document_loaders import WebBaseLoader

url = "https://www.apple.com/in/shop/buy-iphone/iphone-18-pro"

data = WebBaseLoader(url)

docs=data.load()

print(docs[0].page_content)
```

**How it works step by step:**

1. Imports `WebBaseLoader` from `langchain_community.document_loaders`.
2. Stores the target webpage URL in `url`.
3. Creates a `WebBaseLoader` instance for that URL.
4. Calls `data.load()` to download the page HTML and strip away HTML tags so only readable text remains.
5. Prints `docs[0].page_content` directly (showing only the extracted page text rather than the full `Document(...)` object).

**Important behavior:**

- `WebBaseLoader` creates **1 `Document` per URL** (`len(docs) == 1` when loading a single URL).
- On this Apple India product page, `docs[0].page_content` contains ~30,908 characters of extracted text (product titles, storage options, pricing, footnotes, and navigation/footer links).
- Unlike `test.py` and `pdf.py` (which print the whole `docs[...]` object), `page.py` prints only `.page_content`, so the `metadata` is not printed by default—even though it is still stored in `docs[0].metadata`:

  ```python
  {
      'source': 'https://www.apple.com/in/shop/buy-iphone/iphone-18-pro',
      'title': 'Shop iPhone 18 Pro and iPhone 18 Pro Max - Apple (IN)',
      'description': 'Get the new iPhone 18 Pro or iPhone 18 Pro Max from Apple. Shop online with free shipping.',
      'language': 'en-IN'
  }
  ```

- When running without a `USER_AGENT` environment variable set, `WebBaseLoader` prints a helpful reminder (`USER_AGENT environment variable not set, consider setting it to identify your requests.`), then continues loading the page normally.

---

### 4. Splitting Loaded Documents into Chunks (`chunk.py` — `CharacterTextSplitter`)

**Goal:** Load a short text file (`chunk.txt`) using `TextLoader` and split its `Document` list into smaller overlapping chunks using `CharacterTextSplitter` from `langchain_text_splitters`.

**Code (`document_loader/chunk.py`):**

```python
from langchain_community.document_loaders import TextLoader


from langchain_text_splitters import CharacterTextSplitter

splitter = CharacterTextSplitter(
    separator="",
    chunk_size = 10,
    chunk_overlap=1
)

data = TextLoader("document_loader/chunk.txt")

docs = data.load()

chunks=splitter.split_documents(docs)

print(len(chunks))

for i in chunks:
    print(i.page_content)
```

**How it works step by step:**

1. Imports `TextLoader` (from `langchain_community.document_loaders`) and `CharacterTextSplitter` (from `langchain_text_splitters`).
2. Creates a `CharacterTextSplitter` configured with `separator=""`, `chunk_size=10`, and `chunk_overlap=1`.
3. Loads `"document_loader/chunk.txt"` into `docs` (`list[Document]` with `len(docs) == 1`, holding the 718 bytes / 3 paragraphs from `chunk.txt`).
4. Calls `splitter.split_documents(docs)` to split the loaded `Document` list into smaller `Document` chunks (preserving `metadata` on each chunk).
5. Prints `len(chunks)` (`80` chunks total) and loops through every chunk to print `i.page_content`.

**Important behavior & parameters:**

- **`separator=""`**: Tells `CharacterTextSplitter` to split strictly by character count rather than splitting only on `"\n\n"` or spaces. Because of this, words can be split mid-word to stay within 10 characters.
- **`chunk_size=10`**: Caps each chunk at 10 characters (kept small here so it is easy to see how chunking splits text).
- **`chunk_overlap=1`**: Repeats 1 character from the end of each chunk at the start of the next chunk (for example, `"Artificial"` followed by `"l Intellig"`), helping preserve continuity across chunk boundaries.
- **`split_documents(docs)` expects loaded `Document` objects**: Always pass `docs` (the list returned by `data.load()`), not the `TextLoader` object `data`—passing `data` directly raises `TypeError: 'TextLoader' object is not iterable`.
- **Output on `chunk.txt`**: Running `chunk.py` splits `chunk.txt` into **80 chunks** (`len(chunks) == 80`).

---

## `TextLoader` vs `PyPDFLoader` vs `WebBaseLoader` at a Glance

| Feature | `TextLoader` (`test.py`) | `PyPDFLoader` (`pdf.py`) | `WebBaseLoader` (`page.py`) |
| :--- | :--- | :--- | :--- |
| **Input source** | Plain text file (`.txt`) | PDF file (`.pdf`) | Live webpage URL (`http://` / `https://`) |
| **Sample input used** | `document_loader/notes.txt` | `document_loader/GRU.pdf` (15 pages) | `https://www.apple.com/in/shop/buy-iphone/iphone-18-pro` |
| **Required packages** | `langchain-community` | `langchain-community` + `pypdf` | `langchain-community` + `requests` + `beautifulsoup4` |
| **Documents created** | **1** `Document` for the whole file | **1 `Document` per page** (`15` for `GRU.pdf`) | **1 `Document` per URL** (`1` for this URL) |
| **What script prints** | Full `Document` (`docs[0]`) | Full `Document` for page 15 (`docs[14]`) | Only text (`docs[0].page_content`) |
| **Metadata included** | Basic (`source`) | Detailed (`source`, `page`, `total_pages`, `page_label`, `title`, `author`, etc.) | Web metadata (`source`, `title`, `description`, `language`) |

> **Note on `../requirements.txt`:** `requirements.txt` already includes `langchain-community`, `langchain-text-splitters`, `pypdf`, `requests`, and `beautifulsoup4` used by these scripts, along with `docx2txt` and `unstructured` for future formats like `.docx` or mixed documents.

---

## How This Connects to `main.py`

In the root folder, `../main.py` already uses the exact same `TextLoader` pattern from this folder to summarize `notes.txt` with a Groq LLM:

1. Loads environment variables with `load_dotenv()`.
2. Loads `document_loader/notes.txt` using `TextLoader`.
3. Passes `docs[0].page_content` into a `ChatPromptTemplate`.
4. Sends the prompt to `ChatGroq(model="openai/gpt-oss-120b")` and prints the summary.

---

## How to Run the Scripts

> **Important:** Always run these commands from the **project root folder (`Rag_project/`)**, not from inside `document_loader/`. `test.py`, `pdf.py`, and `chunk.py` reference `"document_loader/..."` using relative paths from the root.

### 1. Install Dependencies (if not already installed)

```powershell
# From Rag_project/
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Run the Text Loader Example

```powershell
python document_loader/test.py
```

Expected result: Prints the full `Document` object for `notes.txt` (`page_content` followed by `metadata={'source': 'document_loader/notes.txt'}`).

### 3. Run the PDF Loader Example

```powershell
python document_loader/pdf.py
```

Expected result: Prints the 15th page (`docs[14]`) of `GRU.pdf` along with its PDF metadata (`total_pages: 15`, `page: 14`, `page_label: '15'`, etc.).

### 4. Run the Web Page Loader Example

```powershell
python document_loader/page.py
```

Expected result: Connects to the Apple URL (requires an active internet connection) and prints the extracted text from `docs[0].page_content`.

### 5. Run the Text Splitting / Chunking Example

```powershell
python document_loader/chunk.py
```

Expected result: Prints `80` (total chunk count) followed by each chunk's `page_content` (up to 10 characters per chunk with 1-character overlap), plus the `DeprecationWarning` for `langchain-community` on line 1.

*(If you have not activated `.venv`, you can run `.venv\Scripts\python.exe document_loader/test.py`, `.venv\Scripts\python.exe document_loader/pdf.py`, `.venv\Scripts\python.exe document_loader/page.py`, and `.venv\Scripts\python.exe document_loader/chunk.py` directly on Windows.)*

---

## Helpful Tips & Common Mistakes

- **`FileNotFoundError` when running the script:**
  Make sure your terminal is inside `Rag_project/`, not inside `Rag_project/document_loader/`, because the scripts look for `"document_loader/notes.txt"`, `"document_loader/GRU.pdf"`, and `"document_loader/chunk.txt"`.
- **Passing the loader instead of loaded documents to a splitter (`TypeError: 'TextLoader' object is not iterable`):**
  In `chunk.py`, always call `docs = data.load()` first and pass `docs` into `splitter.split_documents(docs)`, not `data` (`TextLoader`).
- **Tiny `chunk_size` (`10`) in `chunk.py`:**
  `chunk_size=10`, `chunk_overlap=1`, and `separator=""` are set small in `chunk.py` purely to visualize how character-level chunking and overlap behave. For real RAG applications, larger chunks (for example, `500`–`1000` characters with `50`–`200` overlap) and `RecursiveCharacterTextSplitter` are typically used so sentences and words stay intact.
- **Index confusion (`docs[14]` for a 15-page PDF):**
  Because Python indexing starts at `0`, a 15-page PDF has indices `0` through `14`. Accessing `docs[15]` would raise an `IndexError`.
- **Encoding errors on Windows (`UnicodeDecodeError`) for `.txt` files:**
  If you load other `.txt` files that contain special characters or emojis, pass `encoding="utf-8"` explicitly:
  ```python
  data = TextLoader("document_loader/notes.txt", encoding="utf-8")
  ```
- **Scanned (image-only) PDFs:**
  `PyPDFLoader` reads selectable text stored inside a PDF. If a PDF is purely scanned images with no text layer, `page_content` will come back empty (an OCR-capable loader would be needed for those).
- **`USER_AGENT` warning in `page.py`:**
  `WebBaseLoader` checks for a `USER_AGENT` environment variable to identify HTTP requests. You can optionally add `USER_AGENT=my-rag-app` to your environment or `.env` (loaded via `python-dotenv`) to silence that notice.
- **Static HTML vs. JavaScript-rendered websites (`WebBaseLoader`):**
  `WebBaseLoader` reads the HTML returned by a standard HTTP GET request. If a website relies heavily on client-side JavaScript to load content after the page opens, some text may be missing (a browser-based loader like Playwright/Selenium would be needed for those sites). Also make sure you have internet access before running `page.py`.

---

## Next Steps in the Pipeline

Once files are loaded into `docs`, the typical next stages in a full RAG application (as outlined in `notes.txt`) are:

1. **Chunking larger documents (`langchain-text-splitters`):** Expand from basic `CharacterTextSplitter` in `chunk.py` to `RecursiveCharacterTextSplitter` on larger `Document` lists (like `GenAIpart2.pdf` or `deeplearning.pdf`).
2. **Embeddings (`langchain-huggingface`):** Convert chunks into numerical vectors.
3. **Vector Storage (`langchain-chroma`):** Save vectors and text inside ChromaDB for semantic search.
4. **Retrieval & Generation (`langchain-groq`):** Retrieve relevant chunks for a user question and send them to the LLM.
