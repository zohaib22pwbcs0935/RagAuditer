# RAG Auditor - Strict Compliance Chatbot

A specialized Retrieval-Augmented Generation (RAG) system designed for strict auditing and compliance checking. This chatbot answers questions **ONLY** based on the provided PDF document, providing exact citations, page numbers, and quote evidence. It explicitly refuses to answer questions not found in the text.

## 🌟 Key Features

- **Strict Auditing**: Refuses to hallucinate or answer from general knowledge if the information is not in the PDF ("AUDIT_FAILED").
- **Exact Evidence**: Provides the exact sentence/paragraph from the PDF used to generate the answer.
- **Page-Level Citations**: cites the specific page number from the PDF.
- **Multi-Source Evidence**: Can synthesize answers from multiple different pages if the information is spread out.
- **Multilingual Support**: Uses `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` for embeddings to support query understanding in multiple languages (though primarily optimized for English documents).
- **In-Memory Vector Search**: Uses FAISS for fast, on-the-fly vector search (rebuilds index on startup).

## 🛠 Tech Stack

- **Backend**: Python, FastAPI
- **LLM**: Meta-Llama-3-8B-Instruct (via HuggingFace Hub)
- **Vector Store**: FAISS (Facebook AI Similarity Search)
- **Embeddings**: Sentence-Transformers (`paraphrase-multilingual-MiniLM-L12-v2`)
- **Frontend**: Lightweight HTML/JS interface

---

## 🚀 Quick Start (Local)

### 1. Prerequisites
- Python 3.8+
- [HuggingFace API Token](https://huggingface.co/settings/tokens) (Read permission)

### 2. Installation

1.  **Clone the repository** (if you haven't already):
    ```powershell
    git clone <your-repo-url>
    cd semester_chatbot
    ```

2.  **Create a Virtual Environment** (Recommended):
    ```powershell
    python -m venv venv
    venv\Scripts\activate
    ```

3.  **Install Dependencies**:
    ```powershell
    pip install -r requirements.txt
    ```

### 3. Configuration

1.  **Environment Variables**:
    Create a `.env` file in the root directory:
    ```env
    HUGGINGFACEHUB_API_TOKEN=your_hf_token_here
    ```

2.  **PDF Document**:
    - Place your PDF file in the `data/` directory.
    - **Important**: By default, the system looks for a file named `good-medical-practice-2024---english_pdf-102607294.pdf`.
    - *To change the target PDF*: Open `database_engine.py` and modify the `pdf_file` variable in the `_build_database` method to match your filename.

### 4. Running the Application

run the server:
```powershell
python app_api.py
```

- The server will start at `http://127.0.0.1:8000`.
- The browser should open automatically to the chat interface.

---

## 🐳 Quick Start (Docker)

To run the application in a containerized environment:

1.  **Build and Run**:
    ```powershell
    docker-compose up --build
    ```

2.  **Access**:
    Open `http://localhost:8000` in your browser.

3.  **Stop**:
    Press `Ctrl+C` or run:
    ```powershell
    docker-compose down
    ```

---

## 💡 Usage Guide

1.  **Ask a Question**: Enter a query related to your PDF document.
2.  **Review the Response**:
    - **Answer**: The synthesized response based on the text.
    - **Page Source**: The page number(s) where the info was found.
    - **Evidence**: The raw text excerpt from the PDF.
    - **Confidence**: High/Medium/Low rating.
3.  **Audit Failures**:
    - If you ask something unrelated (e.g., "Who won the World Cup?"), the system will respond with **AUDIT_FAILED** and clearly state that the information is not in the document.

## 📂 Project Structure

- **`ai_controller.py`**: Manages the prompt engineering, strict RAG rules, and LLM interaction.
- **`app_api.py`**: The FastAPI server handling HTTP requests and serving the frontend.
- **`database_engine.py`**: Handles loading the PDF, splitting text, and building the FAISS vector index.
- **`data/`**: Directory for the source PDF file.
- **`index.html`**: The web interface.
