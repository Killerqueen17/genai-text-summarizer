import streamlit as st
from transformers import pipeline

st.set_page_config(page_title="GenAI Text Summarizer")

st.title("🧠 GenAI Text Summarizer")
st.write("Summarize long text using Generative AI")

@st.cache_resource
def load_model():
    return pipeline("summarization", model="facebook/bart-large-cnn")

summarizer = load_model()

input_text = st.text_area(
    "Enter text to summarize:",
    height=200
)

if st.button("Summarize"):
    if input_text.strip() == "":
        st.warning("Please enter some text")
    else:
        with st.spinner("Generating summary..."):
            summary = summarizer(
                input_text,
                max_length=80,
                min_length=30,
                do_sample=False
            )

        st.subheader("Summary")
        st.success(summary[0]["summary_text"])
