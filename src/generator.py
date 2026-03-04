from langchain_openai import ChatOpenAI
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate


RAG_PROMPT_TEMPLATE = """you are a helpful assistant. Answer the question based ONLY on the following context.
If the answer is not in the context, say "I dont know based on the provided documents."
Context:
{context}

Question: {question}

Answer:"""

def build_qa_chain(
        retriever,
        model_name: str = "gpt-3.5-turbo",
        debug: bool = False,
):
    print(f"\n🤖 Building QA chain with model: '{model_name}'")

    if model_name.startswith("ollama/"):

        import os
        from langchain_community.llms import Ollama

        ollama_model = model_name.split("/", 1)[1]
        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

        print(f"  Using local Ollama model '{ollama_model}' at {base_url}")
        llm = Ollama(model=ollama_model, base_url=base_url)


    else:

        llm = ChatOpenAI(
            model_name=model_name,
            temperature=0,
        )
        print(f"   Using OpenAI model '{model_name} (ensure OPENAI_API_KEY is set)")

    prompt = PromptTemplate(
        template=RAG_PROMPT_TEMPLATE,
        input_variables=["context", "question"],

    )

    if debug:
        print("\n DEBUG: prompt template being used:")
        print("-"  * 60)
        print(RAG_PROMPT_TEMPLATE)
        print("-" * 60)

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={
            "prompt": prompt,
            "verbose": debug,
        },
    )

    print(f" QA chain ready")
    return qa_chain

