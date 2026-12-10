from langchain_community.document_loaders import TextLoader

data = TextLoader("document_loader/notes.txt")

docs = data.load()

# Any kind of document i load there have 2 options [ Metadata and PageContent ]


print(docs[0])
