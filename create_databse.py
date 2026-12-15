#load the pdf
#split into the chunks
#create the embedding
#store into the choradb
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

from dotenv import load_dotenv

load_dotenv()

PERSIST_DIR = "Supain_chromadb"
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-mpnet-base-v2"
)

vector_store = Chroma(
    persist_directory=PERSIST_DIR,
    embedding_function=embedding_model,
)

# Only load, split, and embed the PDF if the vector store has no chunks yet.
if not vector_store.get(limit=1)["ids"]:
    loader = PyPDFLoader("document_loader/deeplearning.pdf")
    docs = loader.load()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
    )
    chunks = splitter.split_documents(docs)
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory=PERSIST_DIR,
    )

retriever = vector_store.as_retriever()

results = retriever.invoke("What is python")

for d in results:
    print(d)




