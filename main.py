import os
import argparse

from dotenv import load_dotenv

from src.document_loader import load_documents
from src.chunker import chunk_documents
from src.embedder import get_embedding_model, embed_text
from src.vector_store import get_or_create_vector_store
from src.retriever import get_retriever, retrieve_chunks
from src.generator import build_qa_chain


def parse_args():
   
    parser = argparse.ArgumentParser(
        description="RAG from Scratch — Ask questions about your documents using AI.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py
  python main.py --question "What are the main topics?"
  python main.py --model ollama/llama3 --question "Summarize the documents"
  python main.py --debug --question "What is the refund policy?"
  python main.py --data-dir /path/to/docs --index-path /path/to/index
        """,
    )

    parser.add_argument(
        "--data-dir",
        default="data/sample_docs",
        help="Path to folder containing .pdf, .txt, or .docx files. "
             "Default: data/sample_docs",
    )

    parser.add_argument(
        "--index-path",
        default="faiss_index",
        help="Path to save/load the FAISS vector index. "
             "Default: faiss_index (created automatically on first run).",
    )

    parser.add_argument(
        "--model",
        default="gpt-3.5-turbo",
        help="LLM to use for answer generation. "
             "Options: gpt-3.5-turbo, gpt-4, ollama/llama3, ollama/mistral. "
             "Default: gpt-3.5-turbo",
    )

    parser.add_argument(
        "--question",
        default=None,
        help="A single question to answer and exit. "
             "If omitted, starts an interactive Q&A loop.",
    )

    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug mode: print the full prompt sent to LLM and "
             "detailed chain steps.",
    )

    parser.add_argument(
        "--k",
        type=int,
        default=3,
        help="Number of chunks to retrieve per query (top-k). Default: 3.",
    )

    return parser.parse_args()


def run_pipeline(args):
    """
    Execute the full RAG pipeline end-to-end.

    This function orchestrates all 6 steps, printing clear separators between
    each phase so you can follow along and understand what's happening.
    """

    print("=" * 60)
    print("  RAG FROM SCRATCH — PIPELINE STARTING")
    print("=" * 60)

    load_dotenv()


    if not args.model.startswith("ollama/") and not os.getenv("OPENAI_API_KEY"):
        print(
            "\n⚠️  WARNING: OPENAI_API_KEY is not set in your environment.\n"
            "   Either:\n"
            "     1. Copy .env.example to .env and add your API key, OR\n"
            "     2. Use a local model with --model ollama/llama3\n"
        )


    print("\n" + "─" * 60)
    print("STEP 1/6: Loading documents")
    print("─" * 60)
    print(f"  Source directory: {args.data_dir}")

    documents = load_documents(args.data_dir)


    if not documents:
        print(
            "\n❌ No documents loaded. Please add .pdf, .txt, or .docx files to:\n"
            f"   {args.data_dir}\n"
            "\nThen re-run: python main.py"
        )
        return

  
    print("\n" + "─" * 60)
    print("STEP 2/6: Chunking documents")
    print("─" * 60)

    chunks = chunk_documents(
        documents,
        chunk_size=500,  
        chunk_overlap=50,
    )


    print("\n" + "─" * 60)
    print("STEP 3/6: Loading embedding model")
    print("─" * 60)
    print("  Model: all-MiniLM-L6-v2 (free, local, no API key needed)")

    embedding_model = get_embedding_model("all-MiniLM-L6-v2")


    if args.debug and chunks:
        embed_text(chunks[0].page_content[:100], embedding_model)


    print("\n" + "─" * 60)
    print("STEP 4/6: Building / loading FAISS vector store")
    print("─" * 60)
    print(f"  Index location: {args.index_path}/")
    print(f"  Tip: Delete '{args.index_path}/' to force a full rebuild.")

    vector_store = get_or_create_vector_store(
        chunks=chunks,
        embedding_model=embedding_model,
        path=args.index_path,
    )

    print("\n" + "─" * 60)
    print("STEP 5/6: Configuring retriever")
    print("─" * 60)
    print(f"  Retrieval strategy: cosine similarity, top-k={args.k}")

    retriever = get_retriever(vector_store, k=args.k)


    print("\n" + "─" * 60)
    print("STEP 6/6: Building QA chain (LLM + Retriever)")
    print("─" * 60)

    qa_chain = build_qa_chain(
        retriever=retriever,
        model_name=args.model,
        debug=args.debug,
    )

    print("\n" + "=" * 60)
    print("  PIPELINE READY — Let's ask some questions!")
    print("=" * 60)



    if args.question:
 
        ask_question(qa_chain, args.question, args.debug)
    else:
   
        print("\n💬 Interactive Q&A Mode")
        print("   Type your question and press Enter.")
        print("   Type 'quit' or 'exit' to stop.\n")


        sample_question = "What are the main topics covered in these documents?"
        print(f"   💡 Sample question: {sample_question}\n")

        while True:
            try:
                question = input("Your question: ").strip()
            except (KeyboardInterrupt, EOFError):
   
                print("\n\nGoodbye! 👋")
                break

            if not question:
                print("   (Please type a question, or 'quit' to exit)")
                continue

            if question.lower() in ("quit", "exit", "q"):
                print("Goodbye! 👋")
                break

            ask_question(qa_chain, question, args.debug)


def ask_question(qa_chain, question: str, debug: bool = False):
   

    print(f"\n❓ Question: {question}")
    print("   (Retrieving relevant chunks and generating answer...)\n")

    try:
       
        result = qa_chain.invoke({"query": question})

       
        answer = result["result"]
        source_docs = result.get("source_documents", [])

        print(f"💡 Answer:\n{answer}")

     
        if source_docs:
            print("\n📚 Sources used:")
            seen_sources = set()
            for doc in source_docs:
                source = doc.metadata.get("source", "unknown")
                page = doc.metadata.get("page", "")
                page_info = f", page {page}" if page != "" else ""
                source_key = f"{source}{page_info}"

              
                if source_key not in seen_sources:
                    print(f"   • {source_key}")
                    seen_sources.add(source_key)

                    
                    if debug:
                        print(f"     Context: {doc.page_content[:150]}...")

    except Exception as e:
        print(f"\n❌ Error generating answer: {e}")
        print(
            "\nCommon causes:\n"
            "  • Missing OPENAI_API_KEY (check your .env file)\n"
            "  • Ollama not running (start with: ollama serve)\n"
            "  • Model not pulled (run: ollama pull llama3)\n"
            "  • Network connectivity issues\n"
        )

    print()  


if __name__ == "__main__":
    args = parse_args()
    run_pipeline(args)