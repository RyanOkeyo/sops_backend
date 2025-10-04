import argparse
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

CHROMA_PATH = "chroma"

PROMPT_TEMPLATE = """
Answer the question based only on the following context. Be detailed and provide a comprehensive answer. If the answer is long, do not truncate:

{context}

---

Answer the question based on the above context: {question}
"""

def initialize_chatbot():
    """Initialize the chatbot components once"""
    print(" Initializing RAG Chatbot...")
    embedding_function = OpenAIEmbeddings()
    db = Chroma(persist_directory=CHROMA_PATH, embedding_function=embedding_function)
    model = ChatOpenAI(max_tokens=1024)
    prompt_template = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
    print(" Chatbot ready! Type 'quit', 'exit', or 'q' to stop.\n")
    return db, model, prompt_template

def query_chatbot(query_text, db, model, prompt_template):
    """Process a single query"""
    # Search the DB
    results = db.similarity_search_with_relevance_scores(query_text, k=3)
    if len(results) == 0 or results[0][1] < 0.7:
        return " Unable to find matching results.", []

    context_text = "\n\n---\n\n".join([doc.page_content for doc, _score in results])
    prompt = prompt_template.format(context=context_text, question=query_text)
    
    response_text = model.predict(prompt)
    sources = [doc.metadata.get("source", None) for doc, _score in results]
    
    return response_text, sources

def main():
    try:
        # Initialize chatbot once
        db, model, prompt_template = initialize_chatbot()
        
        while True:
            # Get user input
            query_text = input(" Ask your question: ").strip()
            
            # Check for exit commands
            if query_text.lower() in ['quit', 'exit', 'q', '']:
                print("👋 Goodbye!")
                break
            
            print("\n Searching documents...")
            
            # Get response
            response, sources = query_chatbot(query_text, db, model, prompt_template)
            
            # Display response
            print(f"\n Response:")
            print(f"{response}")
            
            if sources:
                print(f"\n Sources:")
                for i, source in enumerate(sources, 1):
                    if source:
                        filename = source.split('\\')[-1]  # Get just the filename
                        print(f"  {i}. {filename}")
            
            print("\n" + "="*60 + "\n")
            
    except KeyboardInterrupt:
        print("\n\n👋 Goodbye!")
    except Exception as e:
        print(f" Error: {e}")

if __name__ == "__main__":
    main()