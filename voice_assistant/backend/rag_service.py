import os
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.llms import Ollama
from langchain_core.prompts import PromptTemplate
try:
    from langchain.chains import RetrievalQA
except ImportError:
    try:
        from langchain_classic.chains import RetrievalQA
    except ImportError:
        # Fallback or re-raise if neither exists
        raise ImportError("Could not import RetrievalQA from langchain.chains or langchain_classic.chains")

# Configuration
DB_DIR = "../data/chroma_db"
OLLAMA_MODEL = "phi3"
OLLAMA_BASE_URL = "http://localhost:11434"

class RAGService:
    def __init__(self):
        print("Initializing RAG Service...")
        self.embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        
        if not os.path.exists(DB_DIR):
            raise ValueError(f"ChromaDB not found at {DB_DIR}. Run ingestion first.")
            
        self.vector_store = Chroma(
            persist_directory=DB_DIR,
            embedding_function=self.embedding_model
        )
        self.retriever = self.vector_store.as_retriever(search_kwargs={"k": 3})
        
        self.llm = Ollama(
            model=OLLAMA_MODEL,
            base_url=OLLAMA_BASE_URL,
            temperature=0.1 # Low temperature for factual consistency
        )
        
        self.prompt_template = PromptTemplate(
            template="""You are a helpful customer support agent. Answer the question specifically using the provided context. 
If the answer is not in the context, you MUST say exactly: "Sorry, that information is not available in the manual."
Do not make up facts. Keep answers concise and conversational.

Context:
{context}

Question:
{question}

Answer:""",
            input_variables=["context", "question"]
        )
        
        self.qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=self.retriever,
            chain_type_kwargs={"prompt": self.prompt_template},
            return_source_documents=True
        )
        print("RAG Service Initialized.")

    def query(self, question: str):
        try:
            result = self.qa_chain.invoke({"query": question})
            return result["result"]
        except Exception as e:
            print(f"RAG Error: {e}")
            return "I am sorry, I cannot access my knowledge base at the moment. Please ensure Ollama is running."

if __name__ == "__main__":
    # Test
    rag = RAGService()
    print("Test Query: How do I turn it on?")
    print(rag.query("How do I turn it on?"))
    
    print("\nTest Query: how to fly to the moon?")
    print(rag.query("how to fly to the moon?"))
