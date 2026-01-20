import os
from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
import shutil

# Configuration
DATA_DIR = "../data"
DB_DIR = "../data/chroma_db"
MANUAL_PATH = os.path.join(DATA_DIR, "manual.txt")

def ingest_manual():
    print(f"Loading manual from: {MANUAL_PATH}")
    
    # Load document
    if MANUAL_PATH.endswith(".pdf"):
        loader = PyPDFLoader(MANUAL_PATH)
    else:
        loader = TextLoader(MANUAL_PATH)
    
    documents = loader.load()
    print(f"Loaded {len(documents)} document(s).")
    
    # Split text
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    chunks = text_splitter.split_documents(documents)
    print(f"Split into {len(chunks)} chunks.")
    
    # Create Embeddings and Store in Chroma
    # Using a lightweight local embedding model
    embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    
    # Clean existing DB if needed (optional, for MVP dev)
    if os.path.exists(DB_DIR):
        print("Removing existing ChromaDB...")
        shutil.rmtree(DB_DIR)

    print("Creating ChromaDB vector store...")
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory=DB_DIR
    )
    
    print("Ingestion complete. Vector store persisted.")

if __name__ == "__main__":
    ingest_manual()
