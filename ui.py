
import streamlit as st
import os
from dotenv import load_dotenv

from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

# Page configuration
st.set_page_config(
    page_title="RAG Document Chatbot",
    page_icon="📚",
    layout="centered"
)

# Initialize RAG components
@st.cache_resource
def initialize_rag():

    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vectorstore = Chroma(
        persist_directory="chroma_db",
        embedding_function=embedding_model
    )

    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": 3,
            "fetch_k": 10,
            "lambda_mult": 0.5
        }
    )

    llm = ChatGroq(
        model="openai/gpt-oss-20b",
        temperature=0.9,
        groq_api_key=os.getenv("GROQ_API_KEY")
    )

    template = ChatPromptTemplate.from_messages([
        ("system", """
        You are a helpful AI assistant.
        Use ONLY the provided context to answer the question.
        If the answer is not present in the context, say:
        I could not find the answer in the documents.
        """),
        ("human", """
        Context:
        {context}

        Question:
        {question}
        """)
    ])

    return retriever, llm, template


# Load components
try:
    retriever, llm, template = initialize_rag()
except Exception as e:
    st.error(f"Error initializing RAG system: {e}")
    st.stop()


# UI HEADER
st.title("📚 RAG Document Chatbot")
st.caption("Ask questions about your uploaded research documents.")

st.divider()

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []


# Sidebar
with st.sidebar:
    st.title("⚙️ Settings")

    st.success("RAG System Connected")

    st.write("**Vector Database:** ChromaDB")
    st.write("**Retrieval Strategy:** MMR")
    st.write("**Embedding:** MiniLM")
    st.write("**LLM:** Groq GPT-OSS-20B")

    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.rerun()


# Display previous messages
for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# User input
query = st.chat_input("Ask something about your document...")

if query:

    # Display user message
    st.session_state.messages.append({
        "role": "user",
        "content": query
    })

    with st.chat_message("user"):
        st.markdown(query)

    # Generate AI response
    with st.chat_message("assistant"):

        with st.spinner("Searching documents and generating answer..."):

            try:
                # Retrieve relevant documents
                docs = retriever.invoke(query)

                # Format context
                context = "\n\n".join(
                    [doc.page_content for doc in docs]
                )

                # Create prompt
                prompt = template.format_messages(
                    context=context,
                    question=query
                )

                # Generate response
                result = llm.invoke(prompt)

                answer = result.content

                st.markdown(answer)

                # Show retrieved documents
                with st.expander("View retrieved documents"):

                    for i, doc in enumerate(docs):
                        st.write(f"Document {i+1}")
                        st.write(doc.page_content)
                        st.divider()

                # Save response
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer
                })

            except Exception as e:
                st.error(f"Something went wrong: {e}")
