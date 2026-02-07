import os
from tqdm import tqdm  # Progress bar library
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

# --- PATH SETUP ---
# Get the parent directory (D:\assignment) - The ROOT
project_root = "D:/assignment"

# Define paths relative to the ROOT folder
pdf_folder = os.path.join(project_root, "data")
vector_db_path = os.path.join(project_root, "vectordb")

# List your PDF files here
pdf_filenames = [
    "corep-own-funds-instructions.pdf",
    "pra.pdf"
]

all_documents = []

print(f"--- 1. Loading PDFs from: {pdf_folder} ---")

for filename in pdf_filenames:
    full_path = os.path.join(pdf_folder, filename)
    
    if not os.path.exists(full_path):
        print(f"❌ Error: File not found: {full_path}")
        continue
        
    loader = PyPDFLoader(full_path)
    docs = loader.load()
    
    # Add cleaner source metadata
    for doc in docs:
        doc.metadata["source"] = filename
    
    all_documents.extend(docs)
    print(f"   ✓ Loaded {len(docs)} pages from {filename}")

# -------- CHUNKING --------
print(f"--- 2. Splitting {len(all_documents)} pages ---")

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50,
    separators=["\n\n", "\n", " ", ""]
)

chunked_docs = splitter.split_documents(all_documents)
print(f"   ✓ Total chunks created: {len(chunked_docs)}")

# -------- EMBEDDINGS & VECTOR STORE (WITH PROGRESS BAR) --------
print("--- 3. Ingesting into FAISS ---")

embedding_model = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2",
    model_kwargs={'device': 'cpu'},
    encode_kwargs={'normalize_embeddings': True} 
)

# BATCH PROCESSING
# processing all at once can freeze the screen. We process in batches to show a progress bar.
batch_size = 32
total_chunks = len(chunked_docs)

# Initialize vector store with the first batch
if total_chunks > 0:
    # Create the DB with the first batch
    vector_store = FAISS.from_documents(
        documents=chunked_docs[:batch_size], 
        embedding=embedding_model
    )
    
    # Add the rest in a loop with a progress bar
    # We start the range from 'batch_size' because we already did the first batch
    if total_chunks > batch_size:
        for i in tqdm(range(batch_size, total_chunks, batch_size), desc="Embedding Chunks"):
            batch = chunked_docs[i : i + batch_size]
            vector_store.add_documents(batch)

    # -------- SAVING TO ROOT --------
    print(f"--- 4. Saving to {vector_db_path} ---")
    vector_store.save_local(vector_db_path)
    print("✅ Ingestion complete.")

else:
    print("❌ No documents were processed.")