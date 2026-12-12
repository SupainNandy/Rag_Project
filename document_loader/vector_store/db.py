from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

from dotenv import load_dotenv

from langchain_core.documents import Document

docs = [
    Document(
        page_content="Python widely used in Artificial Intelligencce",
        metadata={"source": "ai_notes", "topic": "Python"},
    ),
    Document(
        page_content="Machine learning allows computers to learn patterns from data without explicit programming.",
        metadata={"source": "ml_notes", "topic": "Machine Learning"},
    ),
    Document(
        page_content="LangChain is a Python framework used to build applications powered by large language models.",
        metadata={"source": "langchain_docs", "topic": "LangChain"},
    ),
    Document(
        page_content="ChromaDB is an open-source vector database that stores embeddings for semantic similarity search.",
        metadata={"source": "chromadb_docs", "topic": "ChromaDB"},
    ),
    Document(
        page_content="Java is widely used for enterprise backend development and Android applications.",
        metadata={"source": "backend_notes", "topic": "Java"},
    ),
    Document(
        page_content="RAG retrieves relevant context from external documents before generating an answer with an LLM.",
        metadata={"source": "rag_notes", "topic": "RAG"},
    ),
]

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vector_store = Chroma.from_documents(
    documents=docs,
    embedding=embedding_model,
    persist_directory="chroma_db"
)

result=vector_store.similarity_search("what is RAG",k=2)

for i in result:
    print(i.page_content)
    print(i.metadata)

retriver = vector_store.as_retriever()

docs = retriver.invoke("Explain deep learning")
for d in docs:
    print(d.page_content)
