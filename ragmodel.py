import json
import os
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import OllamaEmbeddings
from langchain_ollama import OllamaLLM
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain.docstore.document import Document

DATA_FILE = "/Users/nitishkumar/Projects/Thesis/RAG Model/medquad.csv"
FAISS_INDEX_PATH = "faiss_ollama_medquad_index" 
EMBEDDING_MODEL = "nomic-embed-text" 

# Three LLMs to compare
LLM_MODELS = {
    "Llama3.1": "llama3.1:8b",
    "Mistral": "mistral:7b",
    "Gemma": "gemma:7b"
}

def load_csv_documents(file_path):
    print(f"Loading data from {file_path} using pandas...")
    try:
        df = pd.read_csv(file_path)
    except FileNotFoundError:
        print(f"Error: {file_path} not found.")
        return []

    documents = []
    for index, row in df.iterrows():
        content = f"Question: {row.get('question', '')}\n\nAnswer: {row.get('answer', '')}"
        
        metadata = {
            "source": row.get('source', 'Unknown'),
            "focus_area": row.get('focus_area', 'Unknown'),
            "original_question": row.get('question', 'Unknown'),
            "original_answer": row.get('answer', 'Unknown')
        }
        
        documents.append(Document(page_content=content, metadata=metadata))
        
    return documents

def create_or_load_vector_store():
    """Loads the CSV document, chunks it, and creates or loads a FAISS index."""
    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)

    if os.path.exists(FAISS_INDEX_PATH):
        print(f"Loading existing FAISS index from {FAISS_INDEX_PATH}...")
        vector_store = FAISS.load_local(FAISS_INDEX_PATH, embeddings, allow_dangerous_deserialization=True)
        return vector_store

    print(f"Creating new FAISS index from {DATA_FILE}...")
    
    documents = load_csv_documents(DATA_FILE)
    if not documents:
        print("No documents loaded. Aborting index creation.")
        return None

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=600,
        chunk_overlap=150,
        length_function=len
    )
    docs = text_splitter.split_documents(documents)

    print(f"Embedding {len(docs)} chunks with {EMBEDDING_MODEL}...")
    vector_store = FAISS.from_documents(docs, embeddings)

    vector_store.save_local(FAISS_INDEX_PATH)
    print(f"FAISS index saved locally to {FAISS_INDEX_PATH}.")
    return vector_store

def rephrase_question(original_question: str, llm: OllamaLLM) -> str:
    """Uses LLM to rephrase the question in a different way."""
    prompt = f"""Rephrase the following question with ONLY minor changes. Use simple variations like:
- Changing word order slightly
- Converting to passive voice or active voice
- Replacing "what" with "what are" or vice versa
- Small grammatical variations

Keep the question simple and close to the original. Do NOT use complex synonyms or medical terms.
Only return the rephrased question, nothing else.

Examples:
- "What causes high blood pressure?" → "What are the reasons for causing high blood pressure?"
- "How to prevent High Blood Pressure ?" → "What can you do to prevent high blood pressure?"

Original question: {original_question}

Rephrased question:"""
    
    rephrased = llm.invoke(prompt).strip()
    return rephrased

def calculate_cosine_similarity(text1: str, text2: str, embeddings: OllamaEmbeddings) -> float:
    """Calculates cosine similarity between two texts using embeddings."""
    emb1 = embeddings.embed_query(text1)
    emb2 = embeddings.embed_query(text2)
    
    emb1_array = np.array(emb1).reshape(1, -1)
    emb2_array = np.array(emb2).reshape(1, -1)
    
    similarity = cosine_similarity(emb1_array, emb2_array)[0][0]
    return similarity

def run_rag_single_llm(original_question: str, llm_name: str, llm_model: str, vector_store: FAISS, embeddings: OllamaEmbeddings):
    """
    Run RAG with a single LLM and return results.
    """
    print(f"\n{'='*70}")
    print(f"TESTING WITH {llm_name} ({llm_model})")
    print(f"{'='*70}")
    
    # Initialize LLM
    llm = OllamaLLM(model=llm_model)
    
    # Step 1: Rephrase the question
    rephrased_question = rephrase_question(original_question, llm)
    print(f"Rephrased Question: {rephrased_question}")
    
    # Step 2: Run RAG with rephrased question
    retriever = vector_store.as_retriever(search_kwargs={"k": 3})
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True
    )
    
    result = qa_chain.invoke({"query": rephrased_question})
    
    llm_answer = result['result']
    retrieved_doc = result['source_documents'][0]
    dataset_answer = retrieved_doc.metadata.get('original_answer', '')
    
    print(f"\nLLM Generated Answer:")
    print(llm_answer[:200] + "..." if len(llm_answer) > 200 else llm_answer)
    
    # Step 3: Calculate cosine similarity
    similarity_score = calculate_cosine_similarity(llm_answer, dataset_answer, embeddings)
    
    print(f"\nCosine Similarity Score: {similarity_score:.4f}")
    print(f"Similarity Percentage: {similarity_score * 100:.2f}%")
    print(f"{'='*70}\n")
    
    return {
        'llm_name': llm_name,
        'llm_model': llm_model,
        'rephrased_question': rephrased_question,
        'llm_answer': llm_answer,
        'dataset_answer': dataset_answer,
        'similarity_score': similarity_score
    }

def compare_three_llms(original_question: str, vector_store: FAISS):
    """
    Compare three different LLMs on the same question.
    """
    if vector_store is None:
        print("Vector store creation failed. Cannot run query.")
        return None

    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
    
    print(f"\n{'#'*70}")
    print(f"COMPARING 3 LLMs FOR RAG")
    print(f"{'#'*70}")
    print(f"\nORIGINAL QUESTION: {original_question}")
    print(f"{'#'*70}")
    
    # Store results for all LLMs
    all_results = []
    
    # Test each LLM
    for llm_name, llm_model in LLM_MODELS.items():
        try:
            result = run_rag_single_llm(
                original_question=original_question,
                llm_name=llm_name,
                llm_model=llm_model,
                vector_store=vector_store,
                embeddings=embeddings
            )
            all_results.append(result)
        except Exception as e:
            print(f"Error testing {llm_name}: {e}")
            continue
    
    # Display comparison summary
    print_comparison_summary(original_question, all_results)
    
    return all_results

def print_comparison_summary(original_question: str, results: list):
    """
    Print a detailed comparison summary of all three LLMs.
    """
    print("\n" + "="*70)
    print("COMPARISON SUMMARY - ALL LLMs")
    print("="*70)
    print(f"\nOriginal Question: {original_question}\n")
    
    # Create comparison table
    print(f"{'LLM Model':<20} {'Rephrased Question':<35} {'Cosine Score':<15}")
    print("-" * 70)
    
    for result in results:
        rephrased_short = result['rephrased_question'][:32] + "..." if len(result['rephrased_question']) > 32 else result['rephrased_question']
        print(f"{result['llm_name']:<20} {rephrased_short:<35} {result['similarity_score']:.4f}")
    
    print("\n" + "-" * 70)
    
    # Find best performing LLM
    if results:
        best_llm = max(results, key=lambda x: x['similarity_score'])
        worst_llm = min(results, key=lambda x: x['similarity_score'])
        avg_score = np.mean([r['similarity_score'] for r in results])
        
        print(f"\n🏆 BEST PERFORMING LLM: {best_llm['llm_name']}")
        print(f"   Cosine Similarity: {best_llm['similarity_score']:.4f}")
        
        print(f"\n📊 AVERAGE SIMILARITY: {avg_score:.4f}")
        
        print(f"\n📉 LOWEST PERFORMING LLM: {worst_llm['llm_name']}")
        print(f"   Cosine Similarity: {worst_llm['similarity_score']:.4f}")
        
        # Performance gap
        gap = best_llm['similarity_score'] - worst_llm['similarity_score']
        print(f"\n📈 PERFORMANCE GAP: {gap:.4f} ({gap*100:.2f}%)")
    
    print("\n" + "="*70)
    
    # Detailed rephrasing comparison
    print("\nREPHRASING COMPARISON:")
    print("-" * 70)
    for result in results:
        print(f"\n{result['llm_name']}:")
        print(f"  Original:  {original_question}")
        print(f"  Rephrased: {result['rephrased_question']}")
    
    print("\n" + "="*70 + "\n")

def batch_compare_llms(questions_list: list, vector_store: FAISS):
    """
    Compare all three LLMs across multiple questions.
    """
    all_batch_results = {llm_name: [] for llm_name in LLM_MODELS.keys()}
    
    for question in questions_list:
        print(f"\n{'*'*70}")
        print(f"Processing Question: {question}")
        print(f"{'*'*70}")
        
        results = compare_three_llms(question, vector_store)
        
        # Organize results by LLM
        for result in results:
            all_batch_results[result['llm_name']].append(result)
    
    # Print batch summary
    print_batch_comparison_summary(all_batch_results, questions_list)
    
    return all_batch_results

def print_batch_comparison_summary(all_results: dict, questions_list: list):
    """
    Print summary statistics for batch testing across all LLMs.
    """
    print("\n" + "="*70)
    print("BATCH TEST SUMMARY - ALL LLMs")
    print("="*70)
    print(f"Total Questions Tested: {len(questions_list)}\n")
    
    # Calculate statistics for each LLM
    stats = {}
    for llm_name, results in all_results.items():
        if results:
            similarities = [r['similarity_score'] for r in results]
            stats[llm_name] = {
                'average': np.mean(similarities),
                'min': np.min(similarities),
                'max': np.max(similarities),
                'std': np.std(similarities)
            }
    
    # Print statistics table
    print(f"{'LLM Model':<20} {'Avg Score':<12} {'Min Score':<12} {'Max Score':<12} {'Std Dev':<12}")
    print("-" * 70)
    
    for llm_name, stat in stats.items():
        print(f"{llm_name:<20} {stat['average']:.4f}       {stat['min']:.4f}       {stat['max']:.4f}       {stat['std']:.4f}")
    
    print("\n" + "-" * 70)
    
    # Overall winner
    if stats:
        best_llm = max(stats.items(), key=lambda x: x[1]['average'])
        print(f"\n🏆 OVERALL BEST LLM: {best_llm[0]}")
        print(f"   Average Cosine Similarity: {best_llm[1]['average']:.4f}")
        
        most_consistent = min(stats.items(), key=lambda x: x[1]['std'])
        print(f"\n📊 MOST CONSISTENT LLM: {most_consistent[0]}")
        print(f"   Standard Deviation: {most_consistent[1]['std']:.4f}")
    
    print("\n" + "="*70)
    
    # Detailed per-question breakdown
    print("\nPER-QUESTION BREAKDOWN:")
    print("="*70)
    
    for idx, question in enumerate(questions_list):
        print(f"\nQuestion {idx+1}: {question}")
        print("-" * 70)
        print(f"{'LLM':<20} {'Cosine Score':<15}")
        
        for llm_name, results in all_results.items():
            if idx < len(results):
                print(f"{llm_name:<20} {results[idx]['similarity_score']:.4f}")
        print()
    
    print("="*70 + "\n")

def export_comparison_to_csv(all_results: dict, filename="llm_comparison_results.csv"):
    """
    Export comparison results to CSV for further analysis.
    """
    data = []
    
    for llm_name, results in all_results.items():
        for result in results:
            data.append({
                'llm_name': result['llm_name'],
                'llm_model': result['llm_model'],
                'original_question': result.get('original_question', 'N/A'),
                'rephrased_question': result['rephrased_question'],
                'cosine_similarity': result['similarity_score']
            })
    
    df = pd.DataFrame(data)
    df.to_csv(filename, index=False)
    print(f"✅ Results exported to {filename}")

# --- Main Execution ---
if __name__ == "__main__":
    # Create/load vector store
    faiss_db = create_or_load_vector_store()
    
    if faiss_db:
        # Single question test - Compare all 3 LLMs
        test_question = "What are the treatments for Diabetes?"
        single_results = compare_three_llms(test_question, faiss_db)
        
        # Uncomment below for batch testing
        # test_questions = [
        #     "What to do for Cyclic Vomiting Syndrome ?",
        #     "What are the symptoms of Childhood Nephrotic Syndrome ?",
        #     "Who is at risk for Respiratory Distress Syndrome?",
        #     "What are the treatments for Heart Valve Disease ?",
        #     "What causes Angina ?",
        #     "Who is at risk for Smoking and Your Heart?",
        #     "How to prevent Thrombocytopenia ?",
        # ]
        # 
        # batch_results = batch_compare_llms(test_questions, faiss_db)
        # 
        # # Export results to CSV
        # export_comparison_to_csv(batch_results, "llm_comparison_results.csv")
