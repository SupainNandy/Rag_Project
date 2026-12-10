from langchain_community.document_loaders import PyPDFLoader

data = PyPDFLoader("document_loader/GRU.pdf")

docs = data.load()

#every one page has become 1 document so that whhy here show the len = 15
print(docs[14])