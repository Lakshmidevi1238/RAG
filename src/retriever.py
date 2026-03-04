def get_retriever(vector_store, k: int = 3):

    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k},
    )

    print(f"\n Retriever configured (top-k={k}, search_type=similarity)")
    return retriever



def retrieve_chunks(question: str, retriever) -> list:

    print(f"\n Retrieving relevant chunks for: '{question}'")

    relevant_chunks = retriever.invoke(question)

    print(f"\n Top {len(relevant_chunks)} retrieved chunk(s):")
    print("-" * 60)

    for i, chunk in enumerate(relevant_chunks, 1):
        source = chunk.metadata.get("source", "unknown")
        page = chunk.metadata.get("page", "")
        page_info = f" (page {page})" if page != "" else ""

        print(f"\n[Chunk {i}] Source: {source}{page_info}")
        print(f"Content preview: {chunk.page_content[:200]}...")

    print("-" * 60)

    return relevant_chunks