import streamlit as st
from dotenv import load_dotenv

from rag import answer_question, build_vectorstore, extract_pdf_text, get_hf_token, split_text


def main():
    load_dotenv()
    st.set_page_config(page_title="Chat with multiple PDFs", page_icon=":books:")
    st.header("Chat with multiple PDFs :books:")

    st.session_state.setdefault("vectorstore", None)
    st.session_state.setdefault("chat_history", [])

    with st.sidebar:
        st.subheader("Your documents")
        pdf_docs = st.file_uploader(
            "Upload your PDFs and click Process", type="pdf", accept_multiple_files=True
        )
        if st.button("Process"):
            if not pdf_docs:
                st.warning("Upload at least one PDF first.")
            else:
                with st.spinner("Reading and indexing your PDFs..."):
                    raw_text = extract_pdf_text(pdf_docs)
                    if not raw_text:
                        st.error("No extractable text found. Scanned PDFs need OCR first.")
                    else:
                        chunks = split_text(raw_text)
                        st.session_state.vectorstore = build_vectorstore(chunks)
                        st.session_state.chat_history = []
                        st.success(f"Indexed {len(chunks)} chunks. Ask away!")
        if not get_hf_token():
            st.info("Set HF_TOKEN in a .env file to enable answers.")

    for role, message in st.session_state.chat_history:
        with st.chat_message(role):
            st.markdown(message)

    question = st.chat_input("Ask a question about your documents")
    if not question:
        return
    if st.session_state.vectorstore is None:
        st.warning("Please upload and process PDFs before asking questions.")
        return

    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                answer, sources = answer_question(
                    question, st.session_state.vectorstore, st.session_state.chat_history
                )
            except Exception as e:  # network/auth/model errors from the inference API
                st.error(f"Could not get an answer from Hugging Face: {e}")
                return
        st.markdown(answer)
        with st.expander("Sources"):
            for i, chunk in enumerate(sources, 1):
                st.caption(f"Chunk {i}")
                st.text(chunk[:800])

    st.session_state.chat_history += [("user", question), ("assistant", answer)]


if __name__ == "__main__":
    main()
