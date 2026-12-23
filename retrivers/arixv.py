
from langchain_community.retrievers import ArxivRetriever

retriever = ArxivRetriever(
    load_max_docs=2,
    load_all_available_meta=True
)

docs = retriever.invoke(
    "What is the impact of climate change on agriculture?"
)

for doc in docs:
    print(doc.page_content)
    print(doc.metadata)
