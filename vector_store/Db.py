from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv
from langchain_core.documents import Document

load_dotenv()

docs = [
    Document(
        page_content="LangChain is a framework for building applications powered by language models.",
        metadata={"source": "langchain_intro.txt", "topic": "LangChain"}
    ),
    Document(
        page_content="RAG stands for Retrieval-Augmented Generation. It retrieves relevant information before generating an answer.",
        metadata={"source": "rag_intro.txt", "topic": "RAG"}
    ),
    Document(
        page_content="Vector databases store embeddings and enable semantic similarity search.",
        metadata={"source": "vector_db.txt", "topic": "Vector Database"}
    )
]


embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vectorstore=Chroma.from_documents(
    documents=docs,
    embedding=embeddings,
    persist_directory="chroma_db",
)

result=vectorstore.similarity_search("What is LangChain?", k=2)
for r in result:
    print(r.page_content)

retriver=vectorstore.as_retriver()
docs=retriver.get_relevant_documents("What is RAG?") 