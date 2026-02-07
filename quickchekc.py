from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

embedding_model = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2"
)

db = FAISS.load_local(
    "D:/assignment/vectordb",
    embedding_model,
    allow_dangerous_deserialization=True
)

results = db.similarity_search("What is CET1 capital?", k=3)

for r in results:
    print(r.page_content[:200])
    print(r.metadata)
    print("------")
