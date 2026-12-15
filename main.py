from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings

PERSIST_DIR = "Supain_chromadb"
EMBEDDING_MODEL = "sentence-transformers/all-mpnet-base-v2"
LLM_MODEL = "openai/gpt-oss-120b"


def build_retriever(persist_dir: str = PERSIST_DIR, k: int = 4):
    """Load the persisted Chroma vector store and return a similarity retriever."""
    embedding_model = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    vector_store = Chroma(
        persist_directory=persist_dir,
        embedding_function=embedding_model,
    )

    if not vector_store.get(limit=1)["ids"]:
        raise RuntimeError(
            f"Vector store at '{persist_dir}' is empty. Run create_databse.py first."
        )

    return vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k},
    )


def format_context(docs) -> str:
    """Format retrieved documents into a single context string for the prompt."""
    return "\n\n".join(doc.page_content for doc in docs)


def print_retrieved_docs(docs) -> None:
    """Display retrieved chunks and their metadata in the console."""
    print(f"\n--- Retrieved {len(docs)} similar chunk(s) ---")
    for idx, doc in enumerate(docs, start=1):
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", "?")
        print(f"[{idx}] Source: {source} | Page: {page}")
        print(doc.page_content.strip())
        print("-" * 40)


def main() -> None:
    load_dotenv()

    print("Loading vector store and retriever...")
    retriever = build_retriever()
    model = ChatGroq(model=LLM_MODEL)

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a helpful AI assistant. Answer the user's question using only "
                "the provided context. If the answer is not in the context, say so.\n\n"
                "Context:\n{context}",
            ),
            ("human", "{question}"),
        ]
    )

    print("Ready! Type your question below (type 'exit' or 'quit' to stop).")

    while True:
        try:
            query = input("\nQuestion: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting.")
            break

        if not query:
            continue
        if query.lower() in {"exit", "quit", "q"}:
            print("Goodbye!")
            break

        docs = retriever.invoke(query)
        if not docs:
            print("No matching documents found.")
            continue

        print_retrieved_docs(docs)

        try:
            messages = prompt.format_messages(
                context=format_context(docs),
                question=query,
            )
            response = model.invoke(messages)
            print("\n=== Answer ===")
            print(response.content)
        except Exception as exc:
            print(f"\nCould not generate LLM answer: {exc}")


if __name__ == "__main__":
    main()
