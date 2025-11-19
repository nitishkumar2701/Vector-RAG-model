import json
import os
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import OllamaEmbeddings
from langchain_ollama import OllamaLLM
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain.docstore.document import Document


DATA_FILE = "./corpus.json"
FAISS_INDEX_PATH = "faiss_ollama_index"
EMBEDDING_MODEL = "nomic-embed-text" 
LLM_MODEL = "llama3.1:8b"                  

def load_json_documents(file_path):
    """Loads and converts JSON data (list of articles) into LangChain Document objects."""
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    documents = []
    for item in data:
        # Combine the title and the main body for the primary content
        content = f"Title: {item.get('title', '')}\n\nBody: {item.get('body', '')}"
        
        # Extract metadata fields
        metadata = {
            "source": item.get('source', 'Unknown'),
            "category": item.get('category', 'Unknown'),
            "published_at": item.get('published_at', 'Unknown'),
            "url": item.get('url', 'Unknown'),
            "title": item.get('title', 'Unknown')
        }
        
        # Create a LangChain Document object
        documents.append(Document(page_content=content, metadata=metadata))
        
    return documents

# --- 1. Indexing Pipeline: Create/Load FAISS Index ---

def create_or_load_vector_store():
    """Loads the JSON document, chunks it, and creates or loads a FAISS index."""
    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)

    if os.path.exists(FAISS_INDEX_PATH):
        print(f"Loading existing FAISS index from {FAISS_INDEX_PATH}...")
        vector_store = FAISS.load_local(FAISS_INDEX_PATH, embeddings, allow_dangerous_deserialization=True)
        return vector_store

    print(f"Creating new FAISS index from {DATA_FILE}...")
    
    # 1. Load Document (MODIFIED to use JSON loader)
    try:
        documents = load_json_documents(DATA_FILE)
    except FileNotFoundError:
        print(f"Error: {DATA_FILE} not found. Ensure the file is present.")
        return None
    except json.JSONDecodeError:
        print(f"Error: Could not decode JSON from {DATA_FILE}. Check file format.")
        return None


    # 2. Split Document into Chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len
    )
    docs = text_splitter.split_documents(documents)

    # 3. Create FAISS Vector Store
    print(f"Embedding {len(docs)} chunks with {EMBEDDING_MODEL}...")
    vector_store = FAISS.from_documents(docs, embeddings)

    # 4. Save the Index (for faster loading next time)
    vector_store.save_local(FAISS_INDEX_PATH)
    print(f"FAISS index saved locally to {FAISS_INDEX_PATH}.")
    return vector_store

# --- 2. Retrieval and Generation Pipeline ---

def run_rag_query(query: str, vector_store: FAISS):
    """Performs the RAG search and generates the final answer."""
    if vector_store is None:
        return "Vector store creation failed. Cannot run query."

    # 1. Initialize Ollama LLM for Generation
    llm = OllamaLLM(model=LLM_MODEL)

    # 2. Configure Retriever
    retriever = vector_store.as_retriever(search_kwargs={"k": 3})

    # 3. Create the RAG Chain
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True
    )

    # 4. Run the Query
    print(f"\n--- Running RAG Query ---")
    print(f"Question: {query}")
    result = qa_chain.invoke({"query": query})

    # 5. Output Result
    print("-" * 30)
    print("ANSWER:")
    print(result['result'])
    print("-" * 30)
    print("SOURCES (Retrieved Documents):")
    for doc in result['source_documents']:
        # Retrieve rich metadata
        source_title = doc.metadata.get('title', 'N/A')
        source_category = doc.metadata.get('category', 'N/A')
        source_url = doc.metadata.get('url', 'N/A')
        
        print(f"- Source Title: {source_title}")
        print(f"  Category: {source_category}")
        print(f"  URL: {source_url}")
        print(f"  Snippet: {doc.page_content[:150]}...")
    print("-" * 30)


# --- Main Execution ---
if __name__ == "__main__":
    faiss_db = create_or_load_vector_store()
    
    # Example query based on the content:
    test_query = "What was the main reaction of Amazon third-party sellers to the FTC antitrust case?"
    
    if faiss_db:
        run_rag_query(test_query, faiss_db)