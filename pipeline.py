"""
Unified Pipeline Runner for BASIC-TUTOR (PDF RAG System).

Provides automated end-to-end document ingestion, querying, and interactive chat.
"""

import argparse
from pathlib import Path
import sys

from load_document import load_document
from clean_document import clean_document
from chunk_document import create_chunks
from vector_database import store_vectors, retrieve_documents
from cross_encoder import rerank_documents
from chatbot import ask_question


def run_ingestion():
    """Executes the complete document ingestion pipeline."""
    print("\n" + "=" * 50)
    print("🚀 BASIC-TUTOR: Ingestion Pipeline")
    print("=" * 50)

    print("\n[1/4] Loading PDF Document...")
    load_document()

    print("\n[2/4] Cleaning Extracted Text...")
    clean_document()

    print("\n[3/4] Creating Text Chunks with Overlap...")
    create_chunks()

    print("\n[4/4] Generating Embeddings & Storing in ChromaDB...")
    store_vectors()

    print("\n✅ Document ingestion completed successfully!\n")


def run_interactive_chat():
    """Launches an interactive terminal-based chat session."""
    print("\n" + "=" * 55)
    print("🎓 BASIC-TUTOR: Document Q&A Assistant")
    print("Type your questions below. Type 'exit' or 'quit' to stop.")
    print("=" * 55 + "\n")

    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not question:
            continue
        if question.lower() in {"exit", "quit"}:
            print("Exiting tutor. Happy learning!")
            break

        try:
            answer = ask_question(question)
            print(f"\nTutor: {answer}\n")
        except Exception as error:
            print(f"\n❌ Error: {error}\n")
        print("-" * 55)


def main():
    parser = argparse.ArgumentParser(
        description="BASIC-TUTOR: PDF RAG System Orchestrator"
    )
    parser.add_argument(
        "--ingest",
        action="store_true",
        help="Run the complete document ingestion pipeline (load -> clean -> chunk -> vectorize)"
    )
    parser.add_argument(
        "--chat",
        action="store_true",
        help="Start the interactive terminal Q&A chatbot session"
    )
    parser.add_argument(
        "--query",
        type=str,
        help="Ask a single question and display answer directly"
    )

    args = parser.parse_args()

    if args.ingest:
        run_ingestion()
    elif args.query:
        print(f"\nQuestion: {args.query}")
        try:
            answer = ask_question(args.query)
            print(f"\nAnswer:\n{answer}\n")
        except Exception as error:
            print(f"Error: {error}")
    elif args.chat:
        run_interactive_chat()
    else:
        # Default behavior: run ingestion if chunks do not exist yet, then launch chat
        chunks_file = Path("data/chunks.json")
        if not chunks_file.exists():
            print("No indexed data found. Running ingestion first...")
            run_ingestion()
        run_interactive_chat()


if __name__ == "__main__":
    main()
