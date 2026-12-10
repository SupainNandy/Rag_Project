from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_community.document_loaders import TextLoader
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

data = TextLoader("document_loader/notes.txt")

docs = data.load()

Temp=ChatPromptTemplate.from_messages(
    [
        ('system',"You are a Ai that summarized the txt"),
        ('human',"{data}")
    ]
)


final_prompt = Temp.format_messages(data=docs[0].page_content)

model = ChatGroq(model="openai/gpt-oss-120b")

result=model.invoke(final_prompt)

print(result.content)




