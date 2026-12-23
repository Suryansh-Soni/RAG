from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter,TokenTextSplitter
from langchain_community.document_loaders import PyPDFLoader
# character text splitter for splitting the text into chunks
splitter=CharacterTextSplitter(
    chunk_size=10,
    chunk_overlap=1
)

data=TextLoader("Document_loaders/note.txt")
docs=data.load()
chunks=splitter.split_documents(docs)
print(len(chunks)) 

# token based splitting
data2=PyPDFLoader("Document_loaders/genai-principles.pdf")
docs2=data2.load()
splitter2=TokenTextSplitter(
    chunk_size=1000,
    chunk_overlap=10
)

chunks2=splitter2.split_documents(docs2)

print(chunks2[0].page_content)

# sementic based splitting

