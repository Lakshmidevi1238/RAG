import os

from langchain_community.vectorstores import FAISS

def create_vector_store(chunks: list, embedding_model) -> FAISS:
    print(f"\n🗄️  Building FAISS vector store from {len(chunks)} chunks...")
    print(f"   (Embedding each chunk — this may take a moment on first run)")

    vector_store = FAISS.from_documents(
        documents=chunks,
        embedding=embedding_model,
    )

    print(f" Vector store created with {len(chunks)} vectors")
    return vector_store



def save_vector_store(vector_store:FAISS, path:str ="faiss_index") -> None:
    os.makedirs(path, exist_ok= True)

    vector_store.save_local(path)

    print(f" Vector store saved to '{path}/'")
    print(f" Files: {path}/index.faiss, {path}/index.pkl")


def load_vector_store(path: str, embedding_model) -> FAISS:

    print(f"\n Loading existing FAISS index from '{path}/...")

    vector_store = FAISS.load_local(
        folder_path=path,
        embeddings=embedding_model,
        allow_dangerous_deserialization=True,

    )

    print(f" Vector store loaded from disk")
    return vector_store

def get_or_create_vector_store(
        chunks: list,
        embedding_model,
        path: str = "faiss_index",

) -> FAISS:
    

    index_file = os.path.join(path, "index.faiss")

    if os.path.exists(index_file):
        print(f"\n♻️  Found existing FAISS index at '{path}/' — loading from disk")
        print(f"   (Skipping re-embedding. Delete '{path}/' to force rebuild.)")
        return load_vector_store(path, embedding_model)
    
    else:
        print(f"\n🆕 No existing index found at '{path}/' — building from scratch")
        vector_store = create_vector_store(chunks, embedding_model)
        save_vector_store(vector_store, path)
        return vector_store






