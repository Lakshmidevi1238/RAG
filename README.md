# RAG From Scratch 

This project implements a **Retrieval-Augmented Generation (RAG) pipeline from scratch** using Python and LangChain.

The system allows users to **ask questions about their own documents**. Instead of relying only on an LLM’s training data, the system retrieves relevant information from documents and uses that context to generate grounded answers.

This architecture is commonly used in **AI assistants, enterprise knowledge bases, and document search systems**.

---

#  RAG Architecture

```
YOUR DOCUMENTS (PDF / TXT / DOCX)
        |
        v
+--------------------+
| 1. LOAD            |
| Read files into    |
| LangChain Documents|
+--------------------+
        |
        v
+--------------------+
| 2. CHUNK           |
| Split documents    |
| into ~500 char     |
| overlapping pieces |
+--------------------+
        |
        v
+--------------------+
| 3. EMBED           |
| Convert chunks →   |
| 384-dim vectors    |
| (all-MiniLM-L6-v2) |
+--------------------+
        |
        v
+--------------------+
| 4. INDEX           |
| Store vectors in   |
| FAISS database     |
+--------------------+

USER QUESTION
        |
        v
+--------------------+
| 5. EMBED QUESTION  |
| Convert question   |
| into vector        |
+--------------------+
        |
        v
+-----------------------------+
| FAISS SIMILARITY SEARCH     |
| Retrieve top-k relevant     |
| document chunks             |
+-----------------------------+
        |
        v
+-----------------------------+
| 6. GENERATE ANSWER          |
| LLM reads chunks + question |
+-----------------------------+
        |
        v
GROUNDED ANSWER
```

---

#  Project Structure

```
RAG/
│
├── data/sample_docs/        # Example documents
├── faiss_index/             # Stored FAISS vector index
│
├── src/
│   ├── __init__.py
│   ├── document_loader.py
│   ├── chunker.py
│   ├── embedder.py
│   ├── vector_store.py
│   ├── retriever.py
│   └── generator.py
│
├── main.py
├── .env.example
├── .gitignore
└── README.md
```

---

#  Technologies Used

* Python
* LangChain
* FAISS (Vector Database)
* Sentence Transformers
* OpenAI API
* Ollama (Local LLM support)

---

#  How the System Works

## 1. Document Loading

Documents are loaded from the `data/sample_docs` directory and converted into **LangChain Document objects**.

## 2. Document Chunking

Large documents are split into smaller chunks to improve retrieval.

Example:

```
chunk_size = 500
chunk_overlap = 50
```

## 3. Embedding Generation

Each chunk is converted into a vector embedding using:

```
all-MiniLM-L6-v2
```

Each vector contains **384 dimensions** representing the semantic meaning of the text.

## 4. Vector Storage

Embeddings are stored inside a **FAISS vector database** for fast similarity search.

## 5. Retrieval

When a user asks a question:

1. The question is embedded
2. FAISS finds the most similar chunks
3. Those chunks are returned as context

## 6. Answer Generation

The retrieved chunks are passed to the LLM, which generates a grounded answer.

---

#  Running the Project

## Install dependencies

```
pip install -r requirements.txt
```

---

## Run with OpenAI

Create a `.env` file:

```
OPENAI_API_KEY=your_api_key_here
```

Run:

```
python main.py
```

---

## Run with Local LLM (Ollama)

Install Ollama from:

https://ollama.com

Pull a model:

```
ollama pull llama3
```

Run the project:

```
python main.py --model ollama/llama3
```

---

#  Example Question

```
Who established the Zorbax Protocol?
```

The system retrieves the most relevant document chunks and generates a grounded answer based on them.

---

#  Future Improvements

* Add Streamlit UI
* Hybrid search (keyword + vector)
* Better ranking of retrieved chunks
* Support larger document datasets
* Deploy as an API

---

