from langchain_community.embeddings import HuggingFaceBgeEmbeddings

def get_embedding_model(model_name: str = "all-MiniLM-L6-v2") -> HuggingFaceBgeEmbeddings:

    print(f"\n Loading embedding model: '{model_name}'")
    print(f"  (First run will download ~80MB - subsequent runs use cache)")


    embedding_model = HuggingFaceBgeEmbeddings(
        model_name=model_name,
        model_kwargs={"device": "cpu"},

        encode_kwargs={"normalize_embeddings": True},
    )

    print("f   Embedding model loaded successfully")
    return embedding_model


def embed_text(text: str, model) -> list:
    vector = model.embed_query(text)

    print(f"\n Embedding demo for: '{text[:60]}{'...' if len(text) > 60 else ''}'")
    print(f"    Vector shape:    {len(vector)} dimensions")
    print(f"    First 5 values: {[round(v, 4) for v in vector[:5]]}")
    print("     (Each number encodes a tiny aspects of the text's meaning)")


    return vector