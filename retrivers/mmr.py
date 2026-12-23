
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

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

# 2. Create embeddings
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# 3. Create Chroma vector store
vectorstore = Chroma.from_documents(
    documents=documents,
    embedding=embedding_model,
)

query = "What are the effects of climate change on agriculture?"

# ==================================
# 4. Similarity Search Retriever
# ==================================

similarity_retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 3}
)

similarity_docs = similarity_retriever.invoke(query)

print("\n===== SIMILARITY SEARCH =====")

for doc in similarity_docs:
    print(doc.page_content)


# ==================================
# 5. MMR Search Retriever
# ==================================

mmr_retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 3,
        "fetch_k": 6,
        "lambda_mult": 0.5
    }
)

mmr_docs = mmr_retriever.invoke(query)

print("\n===== MMR SEARCH =====")

for doc in mmr_docs:
    print(doc.page_content)
