import os
from typing import List

import streamlit as st
from dotenv import load_dotenv

from rag.embed import embed_query, embed_texts, load_embedding_model
from rag.generate import generate_answer
from rag.ingest import ingest_documents
from rag.retrieve import (
    build_faiss_index,
    filter_documents_by_asset_id,
    retrieve_top_k,
)
from rag.assets import extract_asset_from_query


load_dotenv(dotenv_path=".env", override=True)

st.set_page_config(page_title="Local RAG PDF QA", page_icon="📄")


@st.cache_resource
def get_embedding_model():
    return load_embedding_model()

def build_citation_map(chunks: List[dict]) -> List[str]:
    citations = []
    for chunk in chunks:
        source = chunk.get("source", "Unknown")
        page = chunk.get("page", "N/A")
        citations.append(f"{source} (Page {page})")
    return citations


def main():
    st.title("RAG PDF QA — Local Retrieval with FAISS")

    st.markdown(
        "Upload 1–3 PDF documents, then ask a question about their content. "
        "Answers are generated with GROQ and grounded in retrieved document passages."
    )

    uploaded_files = st.file_uploader(
        "Upload PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        help="Upload one to three PDF documents.",
    )

    if uploaded_files and len(uploaded_files) > 3:
        st.warning("Please upload at most 3 PDF files.")
        return

    api_key = os.getenv("GROQ_API_KEY")
    model_name = os.getenv("GROQ_MODEL")

    if not api_key:
        st.error("❌ GROQ API key is missing. Add it to .env as GROQ_API_KEY.")
        return

    if not model_name:
        st.error("❌ GROQ_MODEL is missing in .env.")
        return

    if uploaded_files:
        with st.spinner("Extracting text and building embeddings..."):
            document_chunks = ingest_documents(uploaded_files)

            if not document_chunks:
                st.error("No text could be extracted from the uploaded PDF files.")
                return

            texts = [chunk["text"] for chunk in document_chunks]

            model = get_embedding_model()
            embeddings = embed_texts(model, texts)

            index = build_faiss_index(embeddings)

        st.success(f"Ingested {len(document_chunks)} chunks from {len(uploaded_files)} documents.")

        query = st.text_input("Ask a question about the uploaded documents")

        if st.button("Search"):
            if not query or not query.strip():
                st.warning("Please enter a question before searching.")
                return

            asset_id = extract_asset_from_query(query)
            if asset_id:
                st.info(f"Detected asset reference: {asset_id}. Filtering retrieval to matching documents.")

            with st.spinner("Retrieving relevant document passages..."):
                query_embedding = embed_query(model, query)

                if asset_id:
                    filtered_embeddings, filtered_chunks = filter_documents_by_asset_id(
                        document_chunks,
                        embeddings,
                        asset_id,
                    )
                    if filtered_chunks:
                        filtered_index = build_faiss_index(filtered_embeddings)
                        top_chunks = retrieve_top_k(
                            filtered_index,
                            query_embedding,
                            filtered_chunks,
                            top_k=7,
                        )
                    else:
                        st.warning(
                            "Asset was detected in the query, but no uploaded documents matched that asset. "
                            "Searching across all documents instead."
                        )
                        top_chunks = retrieve_top_k(
                            index,
                            query_embedding,
                            document_chunks,
                            top_k=7,
                        )
                else:
                    top_chunks = retrieve_top_k(
                        index,
                        query_embedding,
                        document_chunks,
                        top_k=7,
                    )

            if not top_chunks:
                st.info("No relevant document passages were found.")
                return

            citations = build_citation_map(top_chunks)
            st.markdown("**Retrieved citations:**")
            for citation in citations:
                st.write(f"- {citation}")

            with st.spinner("Generating answer from GROQ..."):
                try:
                    answer = generate_answer(
                        query,
                        top_chunks,
                        api_key=api_key,
                        model=model_name,
                        asset_id=asset_id,
                    )
                except Exception as e:
                    st.error(f"❌ Error while generating answer: {str(e)}")
                    return

            st.markdown("---")
            st.subheader("Answer")
            st.write(answer)

    else:
        st.info("Upload PDF files to begin. The app accepts up to 3 documents.")


if __name__ == "__main__":
    main()