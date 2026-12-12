from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

data = PyPDFLoader("document_loader/deeplearning.pdf")

docs = data.load()

splitter = RecursiveCharacterTextSplitter(
    chunk_size = 1000,
    chunk_overlap=200
)

chunks = splitter.split_documents(docs)


Temp=ChatPromptTemplate.from_messages(
    [
        ('system',"You are a Ai that summarized the txt"),
        ('human',"{data}")
    ]
)


final_prompt = Temp.format_messages(data=chunks[0].page_content)

model = ChatGroq(model="openai/gpt-oss-120b")

result=model.invoke(final_prompt)

print(result.content)




