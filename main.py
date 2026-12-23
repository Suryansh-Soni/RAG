# textloader for txt file  , for pdf pypdf , webbasloader 


from langchain_community.document_loaders import TextLoader,PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from dotenv import load_dotenv
import os

# Load environment variables
load_dotenv()

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorstore=Chroma(
    persist_directory="chroma_db",
    embedding_function=embedding_model
)

retriver=vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={"k": 3, "fetch_k": 10, "lambda_mult": 0.5}
)

# Initialize Groq LLM
llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0.9,
    groq_api_key=os.getenv("GROQ_API_KEY")
)

# Create prompt template
template = ChatPromptTemplate.from_messages(
    [
        ("system", """You are an helpfull ai assistant , USE ONLY provided context to answer the question .
        If the asnwer is not present in the context say:"I could not find the answer in the documnents" """),
        ("human", """{context}
        Question:{question}""")
    ]
)

print("rag system created")
print ("press 0 to exit")
while True:
    query = input("Enter your question: ")
    if query == "0":
        break

    # Retrieve relevant documents
    docs = retriver.invoke(query)

    # Format prompt with retrieved documents
    context = "\n".join([doc.page_content for doc in docs])
    prompt = template.format_messages(
        context=context,
        question=query
    )

    # Generate response from LLM
    result = llm.invoke(prompt)

    print("\n===== RESPONSE =====")
    print(result.content)

# # Load text document
# data = PyPDFLoader("Document_loaders/genai-principles.pdf")
# docs = data.load()

# # chunking
# splitter=RecursiveCharacterTextSplitter(
#     chunk_size=1000,
#     chunk_overlap=200
# )

# # embeddings


# chunks=splitter.split_documents(docs)





# # Format prompt
# prompt = template.format_messages( 
#     data=docs[0].page_content
# )

# # Generate response
# result = llm.invoke(prompt)

# print(result.content)
