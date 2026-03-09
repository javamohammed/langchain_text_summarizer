import os
import uuid
import tempfile
from pathlib import Path

import gradio as gr
from dotenv import load_dotenv
from pypdf import PdfReader

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI


# =========================
# Setup
# =========================
load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
if not GOOGLE_API_KEY:
    raise ValueError("Please add GOOGLE_API_KEY to your .env file")

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.2,
    google_api_key=GOOGLE_API_KEY,
)

parser = StrOutputParser()


# =========================
# Helpers
# =========================
def count_words(text: str) -> int:
    if not text or not text.strip():
        return 0
    return len(text.strip().split())


def read_txt_file(file_path: str) -> str:
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read()


def read_pdf_file(file_path: str) -> str:
    reader = PdfReader(file_path)
    pages = []
    for page in reader.pages:
        pages.append(page.extract_text() or "")
    return "\n".join(pages).strip()


def load_file_content(uploaded_file):
    if uploaded_file is None:
        return "", "Input Words: 0"

    file_path = uploaded_file
    suffix = Path(file_path).suffix.lower()

    try:
        if suffix == ".txt":
            text = read_txt_file(file_path)
        elif suffix == ".pdf":
            text = read_pdf_file(file_path)
        else:
            return "", "Unsupported file type. Please upload TXT or PDF."

        return text, f"Input Words: {count_words(text)}"
    except Exception as e:
        return "", f"Error while reading file: {str(e)}"


def build_prompt(summary_language: str, summary_length: str) -> ChatPromptTemplate:
    language_map = {
        "English": "English",
        "Arabic": "Arabic",
        "French": "French",
    }

    length_map = {
        "Short": "Create a short summary in about 3 to 5 lines.",
        "Medium": "Create a medium-length summary in one clear paragraph.",
        "Long": "Create a more detailed summary while staying concise.",
    }

    chosen_language = language_map.get(summary_language, "English")
    chosen_length = length_map.get(
        summary_length,
        "Create a medium-length summary in one clear paragraph."
    )

    return ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a professional text summarization assistant.\n"
                f"Write the summary in {chosen_language}.\n"
                f"{chosen_length}\n"
                "Focus only on the key ideas.\n"
                "Make the summary clear and accurate.\n"
                "Do not add information that is not in the source text."
            ),
            (
                "human",
                "Summarize the following text:\n\n{text}"
            ),
        ]
    )


def save_summary_to_file(summary_text: str):
    if not summary_text or not summary_text.strip():
        return None

    filename = f"summary_{uuid.uuid4().hex[:8]}.txt"
    file_path = os.path.join(tempfile.gettempdir(), filename)

    with open(file_path, "w", encoding="utf-8") as f:
        f.write(summary_text)

    return file_path


def summarize_text(user_text: str, summary_language: str, summary_length: str):
    if not user_text or not user_text.strip():
        return (
            "Please enter text or upload a file first.",
            [],
            "Input Words: 0",
            "Summary Words: 0",
            None,
        )

    try:
        prompt = build_prompt(summary_language, summary_length)
        chain = prompt | llm | parser
        summary = chain.invoke({"text": user_text}).strip()

        input_words = count_words(user_text)
        summary_words = count_words(summary)
        download_file = save_summary_to_file(summary)

        chat_history = [
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": summary},
        ] 

        return (
            summary,
            chat_history,
            f"Input Words: {input_words}",
            f"Summary Words: {summary_words}",
            download_file,
        )

    except Exception as e:
        return (
            f"Error while summarizing: {str(e)}",
            [
                {"role": "user", "content": user_text},
                {"role": "assistant", "content": f"Error: {str(e)}"},
            ],
            f"Input Words: {count_words(user_text)}",
            "Summary Words: 0",
            None,
        )


def update_input_word_count(text: str):
    return f"Input Words: {count_words(text)}"


def clear_all():
    return "", None, "Input Words: 0", "Summary Words: 0", "", [], None, ""


# =========================
# CSS
# =========================
custom_css = """
body {
    background: #0b1220;
}

.gradio-container {
    max-width: 1250px !important;
    margin: auto !important;
}

.app-shell {
    padding: 12px;
}

.topbar {
    border: 1px solid #243041;
    border-radius: 18px;
    padding: 18px 22px;
    margin-bottom: 16px;
    background: linear-gradient(90deg, #111827, #172033);
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.25);
}

.topbar h1 {
    margin: 0;
    color: #f9fafb;
    font-size: 30px;
}

.topbar p {
    margin: 8px 0 0 0;
    color: #9ca3af;
    font-size: 15px;
}

.glass-card {
    border: 1px solid #243041;
    border-radius: 20px;
    background: rgba(17, 24, 39, 0.95);
    padding: 16px;
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.25);
}

.section-title {
    color: #f3f4f6;
    margin-bottom: 8px;
    font-size: 18px;
    font-weight: 700;
}

.footer {
    text-align: center;
    color: #94a3b8;
    margin-top: 12px;
    font-size: 13px;
}
"""


# =========================
# UI
# =========================
with gr.Blocks(title="AI Text Summarizer") as demo:
    gr.HTML(
        """
        <div class="app-shell">
            <div class="topbar">
                <h1>AI Text Summarizer</h1>
                <p>Summarize text with LangChain + Gemini Flash</p>
            </div>
        </div>
        """
    )

    with gr.Row():
        with gr.Column(scale=1):
            gr.HTML('<div class="glass-card">')
            gr.Markdown('<div class="section-title">Settings</div>')

            summary_language = gr.Dropdown(
                choices=["English", "Arabic", "French"],
                value="English",
                label="Summary Language",
            )

            summary_length = gr.Radio(
                choices=["Short", "Medium", "Long"],
                value="Medium",
                label="Summary Length",
            )

            uploaded_file = gr.File(
                label="Upload TXT or PDF",
                file_types=[".txt", ".pdf"],
                type="filepath",
            )

            input_word_count = gr.Textbox(
                value="Input Words: 0",
                label="Input Word Count",
                interactive=False,
            )

            summary_word_count = gr.Textbox(
                value="Summary Words: 0",
                label="Summary Word Count",
                interactive=False,
            )

            download_file = gr.File(
                label="Download Summary",
                interactive=False,
            )

            copy_status = gr.Textbox(
                value="",
                label="Copy Status",
                interactive=False,
            )

            gr.HTML("</div>")

        with gr.Column(scale=2):
            gr.HTML('<div class="glass-card">')
            gr.Markdown('<div class="section-title">Input</div>')

            input_text = gr.Textbox(
                label="Source Text",
                placeholder="Paste your text here or upload a TXT/PDF file...",
                lines=12,
            )

            with gr.Row():
                summarize_btn = gr.Button("Summarize", variant="primary")
                copy_btn = gr.Button("Copy Summary")
                clear_btn = gr.Button("Clear")

            gr.Markdown('<div class="section-title" style="margin-top:14px;">Chat View</div>')
            chat_view = gr.Chatbot(
                label="Conversation",
                height=320,
            )

            gr.Markdown('<div class="section-title" style="margin-top:14px;">Summary Output</div>')
            summary_output = gr.Textbox(
                label="Summary",
                placeholder="Your summary will appear here...",
                lines=10,
                interactive=False,
            )

            gr.Examples(
                examples=[
                    [
                        "Artificial intelligence is transforming healthcare, education, finance, and customer service. It helps organizations automate repetitive tasks, analyze large datasets, improve decision-making, and personalize user experiences."
                    ],
                    [
                        "Digital transformation has become essential for modern businesses. Companies use digital tools to improve operations, enhance customer experience, reduce costs, and remain competitive."
                    ],
                ],
                inputs=input_text,
            )

            gr.HTML("</div>")

    gr.HTML(
        """
        <div class="footer">
            Built with Python, Gradio, LangChain, and Gemini Flash
        </div>
        """
    )

    uploaded_file.change(
        fn=load_file_content,
        inputs=uploaded_file,
        outputs=[input_text, input_word_count],
    )

    input_text.change(
        fn=update_input_word_count,
        inputs=input_text,
        outputs=input_word_count,
    )

    summarize_btn.click(
        fn=summarize_text,
        inputs=[input_text, summary_language, summary_length],
        outputs=[
            summary_output,
            chat_view,
            input_word_count,
            summary_word_count,
            download_file,
        ],
    )

    copy_btn.click(
        fn=lambda text: "Summary copied to clipboard." if text else "Nothing to copy.",
        inputs=summary_output,
        outputs=copy_status,
    )

    clear_btn.click(
        fn=clear_all,
        inputs=[],
        outputs=[
            input_text,
            uploaded_file,
            input_word_count,
            summary_word_count,
            summary_output,
            chat_view,
            download_file,
            copy_status,
        ],
    )


if __name__ == "__main__":
    demo.launch(
        server_name="127.0.0.1",
        server_port=8500,
        css=custom_css,
    )