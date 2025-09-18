"""
streamlit_app.py
A simple UI to upload files, ingest them, summarize and ask questions.
Run with:
    streamlit run app/streamlit_app.py
"""
import asyncio
import nest_asyncio

nest_asyncio.apply()
import streamlit as st
from pathlib import Path
from services.pdf_processor import extract_text_from_pdf
from services.audio_processor import transcribe_audio
from services.image_processor import extract_text_from_image
from services.summarizer import summarize_text
from services.rag import RAGPipeline

# Initialize RAG pipeline once
rag = RAGPipeline(dim=384, k=5)

# Streamlit page setup
st.set_page_config(page_title="📚 Multimodal Study Assistant", layout="wide")
st.title("📚 Multimodal Study Assistant")

# Initialize session state for summary
if "summary_text" not in st.session_state:
    st.session_state.summary_text = ""

# Sidebar file upload
st.sidebar.header("Upload Files")
uploaded_pdfs = st.sidebar.file_uploader("Upload PDFs", type=["pdf"], accept_multiple_files=True)
uploaded_images = st.sidebar.file_uploader("Upload Images", type=["png", "jpg", "jpeg"], accept_multiple_files=True)
uploaded_audios = st.sidebar.file_uploader("Upload Audio", type=["mp3", "wav", "m4a"], accept_multiple_files=True)

# Create storage dirs
Path("data/uploads").mkdir(parents=True, exist_ok=True)

# --- Process PDFs ---
if uploaded_pdfs:
    st.subheader("📄 Processing PDFs...")
    progress_bar = st.progress(0)
    total = len(uploaded_pdfs)

    for i, pdf_file in enumerate(uploaded_pdfs, start=1):
        with st.spinner(f"Extracting text from {pdf_file.name}..."):
            save_path = Path("data/uploads") / pdf_file.name
            with open(save_path, "wb") as f:
                f.write(pdf_file.read())
            text = extract_text_from_pdf(str(save_path))
            chunks = [text[j:j+500] for j in range(0, len(text), 500)]
            metas = [{"source": pdf_file.name, "text": c} for c in chunks]
            rag.add_documents(chunks, metas)
        progress_bar.progress(i / total)

    st.success("✅ PDFs processed and added to vector store!")

# --- Process Images ---
if uploaded_images:
    st.subheader("🖼 Processing Images...")
    progress_bar = st.progress(0)
    total = len(uploaded_images)

    for i, img_file in enumerate(uploaded_images, start=1):
        with st.spinner(f"Extracting text from {img_file.name}..."):
            save_path = Path("data/uploads") / img_file.name
            with open(save_path, "wb") as f:
                f.write(img_file.read())
            text = extract_text_from_image(str(save_path))
            if text.strip():
                rag.add_documents([text], [{"source": img_file.name, "text": text}])
        progress_bar.progress(i / total)

    st.success("✅ Images processed and added to vector store!")

# --- Process Audio ---
if uploaded_audios:
    st.subheader("🎵 Processing Audio...")
    progress_bar = st.progress(0)
    total = len(uploaded_audios)

    for i, audio_file in enumerate(uploaded_audios, start=1):
        with st.spinner(f"Transcribing {audio_file.name}..."):
            save_path = Path("data/uploads") / audio_file.name
            with open(save_path, "wb") as f:
                f.write(audio_file.read())
            transcript = transcribe_audio(str(save_path))
            chunks = [transcript[j:j+500] for j in range(0, len(transcript), 500)]
            metas = [{"source": audio_file.name, "text": c} for c in chunks]
            rag.add_documents(chunks, metas)
        progress_bar.progress(i / total)

    st.success("✅ Audio processed and added to vector store!")

st.markdown("---")

# --- Summarize ---
st.subheader("📝 Summarize Content")
if st.button("Summarize All Stored Content"):
    all_texts = [m["text"] for m in rag.store.metadata]
    joined_text = " ".join(all_texts).strip()

    if joined_text:
        with st.spinner("Generating summary..."):
            chunk_size = 1000  # adjust for large PDFs
            chunks = [joined_text[i:i+chunk_size] for i in range(0, len(joined_text), chunk_size)]
            summaries = []
            progress_bar = st.progress(0)

            for i, chunk in enumerate(chunks, start=1):
                summary_chunk = summarize_text(chunk)
                summaries.append(summary_chunk)
                progress_bar.progress(i / len(chunks))

            st.session_state.summary_text = " ".join(summaries)
        st.success("✅ Summary generated!")
    else:
        st.session_state.summary_text = "No content to summarize."

# Display summary if available
if st.session_state.summary_text:
    st.text_area("Summary", st.session_state.summary_text, height=300)

st.markdown("---")

# --- Ask Questions ---
st.subheader("❓ Ask a Question")
user_question = st.text_input("Enter your question about the uploaded content:")
if user_question:
    context = rag.build_context(user_question)
    st.write("**Retrieved Context:**")
    st.text_area("", context, height=150)

    st.write("**Answer (basic):**")
    st.write("Pretend answer based on context above")
