import streamlit as st
import pdfplumber

from models.bart_model import BartSummarizer
from models.pegasus_model import PegasusSummarizer
from models.flant5_model import FlanT5Summarizer
from preprocessing.video_transcription import transcribe_video

st.title("Lecture Summarization System")

uploaded_file = st.file_uploader(
    "Upload Lecture File (.txt / .pdf / .mp4)",
    type=["txt","pdf","mp4"]
)

text_input = ""

if uploaded_file is not None:

    # TEXT FILE
    if uploaded_file.type == "text/plain":
        text_input = uploaded_file.read().decode("utf-8", errors="ignore")

    # PDF FILE
    elif uploaded_file.type == "application/pdf":

        with open("temp.pdf","wb") as f:
            f.write(uploaded_file.read())

        with pdfplumber.open("temp.pdf") as pdf:
            for page in pdf.pages:
                text_input += page.extract_text() or ""

    # VIDEO FILE
    elif uploaded_file.type == "video/mp4":

        with open("temp_video.mp4","wb") as f:
            f.write(uploaded_file.read())

        st.write("Transcribing video...")
        text_input = transcribe_video("temp_video.mp4")

    st.subheader("Extracted Text / Transcript")
    st.write(text_input[:1500])


# Run summarization if text exists
if text_input:

    bart = BartSummarizer()
    pegasus = PegasusSummarizer()
    flant5 = FlanT5Summarizer()

    st.subheader("BART Summary")
    st.write(bart.summarize(text_input))

    st.subheader("PEGASUS Summary")
    st.write(pegasus.summarize(text_input))

    st.subheader("FLAN-T5 Summary")
    st.write(flant5.summarize(text_input))