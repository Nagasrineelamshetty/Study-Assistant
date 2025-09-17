"""
streamlit_app.py
A simple UI to upload files, ingest them, summarize and ask questions.
Run with:
    streamlit run app/streamlit_app.py
"""

import streamlit as st
from pathlib import Path
from app.services.pdf_processor import extract_text_from_pdf
from app.services.audio_processor import transcribe_audio  # you already made this
from app.services.image_processor import extract_text_from_image  # you already made this
from app.services.summarizer import summarize_text
from app.services.rag import RAGPipeline

# Initialize RAG pipeline once
rag = RAGPipeline(dim=384, k=5)

st.set_page_config(page_title="📚 Multimodal Study Assistant", layout="wide")
st.title("📚 Multimodal Study Assistant")

st.sidebar.header("Upload Files")
uploaded_pdfs = st.sidebar.file_uploader("Upload PDFs", type=["pdf"], accept_multiple_files=True)
uploaded_images = st.sidebar.file_uploader("Upload Images", type=["png", "jpg", "jpeg"], accept_multiple_files=True)
uploaded_audios = st.sidebar.file_uploader("Upload Audio", type=["mp3", "wav", "m4a"], accept_multiple_files=True)

# Create storage dirs
Path("data/uploads").mkdir(parents=True, exist_ok=True)

# --- Process PDFs ---
if uploaded_pdfs:
    st.subheader("📄 Processing PDFs...")
    for pdf_file in uploaded_pdfs:
        save_path = Path("data/uploads") / pdf_file.name
        with open(save_path, "wb") as f:
            f.write(pdf_file.read())
        text = extract_text_from_pdf(str(save_path))
        # Split into chunks (simple split, you can improve)
        chunks = [text[i:i+500] for i in range(0, len(text), 500)]
        metas = [{"source": pdf_file.name, "text": c} for c in chunks]
        rag.add_documents(chunks, metas)
    st.success("PDFs processed and added to vector store!")

# --- Process Images ---
if uploaded_images:
    st.subheader("🖼 Processing Images...")
    for img_file in uploaded_images:
        save_path = Path("data/uploads") / img_file.name
        with open(save_path, "wb") as f:
            f.write(img_file.read())
        text = extract_text_from_image(str(save_path))  # from your image_processor
        if text.strip():
            rag.add_documents([text], [{"source": img_file.name, "text": text}])
    st.success("Images processed and added to vector store!")

# --- Process Audio ---
if uploaded_audios:
    st.subheader("🎵 Processing Audio...")
    for audio_file in uploaded_audios:
        save_path = Path("data/uploads") / audio_file.name
        with open(save_path, "wb") as f:
            f.write(audio_file.read())
        transcript = transcribe_audio(str(save_path))  # from your audio_processor
        chunks = [transcript[i:i+500] for i in range(0, len(transcript), 500)]
        metas = [{"source": audio_file.name, "text": c} for c in chunks]
        rag.add_documents(chunks, metas)
    st.success("Audio processed and added to vector store!")

st.markdown("---")

# --- Summarize ---
st.subheader("📝 Summarize Content")
if st.button("Summarize All Stored Content"):
    # Gather all texts from the vector store metadata
    all_texts = [m["text"] for m in rag.store.metadata]
    joined_text = " ".join(all_texts)
    summary = summarize_text(joined_text)
    st.text_area("Summary", summary, height=200)

st.markdown("---")

# --- Ask Questions ---
st.subheader("❓ Ask a Question")
user_question = st.text_input("Enter your question about the uploaded content:")
if user_question:
    context = rag.build_context(user_question)
    st.write("**Retrieved Context:**")
    st.text_area("", context, height=150)

    # For now just echo context + question as answer
    # Later you can integrate OpenAI or a local LLM here
    st.write("**Answer (basic):**")
    st.write("Pretend answer based on context above")

    # Example integration with OpenAI (requires OPENAI_API_KEY in env):
    # from openai import OpenAI
    # client = OpenAI()
    # def openai_llm(prompt):
    #     response = client.chat.completions.create(
    #         model="gpt-4o-mini",
    #         messages=[{"role": "user", "content": prompt}]
    #     )
    #     return response.choices[0].message.content
    #
    # answer = rag.answer_with_context(user_question, openai_llm)
    # st.write(answer)
