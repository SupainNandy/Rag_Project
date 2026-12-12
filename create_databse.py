#load the pdf
#split into the chunks
#create the embedding
#store into the choradb
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from dotenv import load_dotenv

load_dotenv()

loader = PyPDFLoader("document_loader/deeplearning.pdf")
docs =loader.load()
splliter = RecursiveCharacterTextSplitter(
    chunk_size = 1000,
    chunk_overlap = 200
)

chunk = splliter.split_documents(docs)

embedding_model = HuggingFaceEmbeddings()

vector_store = Chroma.from_documents(
    documents=chunk,
    embedding=embedding_model,
    persist_directory="Supain_chromadb"
)





