
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_classic.retrievers import MultiQueryRetriever
from langchain_groq import ChatGroq
from dotenv import load_dotenv
load_dotenv()

# similarity retrival , mmr retrival ,multiqueryretrival , hybrid retrival , vectorstore retrival , keyword retrival , keyword + vectorstore retrival 

# 1. Create sample documents
documents = [
    Document(page_content="Climate change increases global temperatures and affects agriculture."),
    Document(page_content="Rising temperatures reduce crop yields and affect food production."),
    Document(page_content="Climate change causes droughts, floods and unpredictable rainfall."),
    Document(page_content="AI and machine learning help farmers predict crop diseases."),
    Document(page_content="Agriculture contributes to the global economy and provides employment."),
    Document(page_content="Water scarcity due to climate change creates irrigation challenges."),
    Document(page_content="Higher temperatures can increase pest attacks on agricultural crops."),
    Document(page_content="Precision farming uses sensors to optimize water and fertilizer usage.")
]

embedding = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorstore = Chroma.from_documents(documents, embedding)
retriever = vectorstore.as_retriever()

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0
)

multi_query_retriever = MultiQueryRetriever.from_llm(
    retriever=retriever,
    llm=llm
)

docs = multi_query_retriever.invoke(
    "What are the effects of climate change on agriculture?"
)

print("\n===== MULTI QUERY RETRIEVAL =====")

for doc in docs:
    print(doc.page_content)
