# 📚 AI Study Notes RAG Assistant

An AI-powered study assistant that uses **Retrieval-Augmented Generation (RAG)** to answer questions from uploaded PDF study notes.

Users can upload lecture notes or study material, ask questions about the content, generate flashcards, and create practice quizzes based on the uploaded document.

The project combines **Gemini, embeddings, ChromaDB, and Streamlit** to demonstrate a complete beginner-friendly RAG pipeline.

---

## ✨ Features

- 📄 Upload PDF lecture notes
- 🔎 Extract text from PDF documents
- ✂️ Split documents into overlapping chunks
- 🧠 Generate text embeddings using Gemini
- 🗄️ Store embeddings in ChromaDB
- 🔍 Retrieve relevant document chunks using semantic similarity
- 🤖 Generate answers using Gemini
- 📌 Display retrieved source pages
- 🗂️ Generate AI-powered flashcards
- 📝 Generate multiple-choice practice quizzes
- 📊 Automatically calculate quiz scores
- 💬 Maintain chat history during the session
- 🎓 Designed specifically for studying from personal notes

---

## 🧠 How RAG Works

The application follows this pipeline:

```text
                 PDF Study Notes
                       │
                       ▼
                Text Extraction
                       │
                       ▼
                  Text Chunking
                       │
                       ▼
                Gemini Embeddings
                       │
                       ▼
                   ChromaDB
                Vector Database
                       │
                       │
              User asks a question
                       │
                       ▼
                Query Embedding
                       │
                       ▼
             Similarity Retrieval
                       │
                       ▼
              Relevant PDF Chunks
                       │
                       ▼
                  Gemini LLM
                       │
                       ▼
              Grounded Answer
                       │
                       ▼
               Page Citations
```

Instead of asking the language model to answer directly from its general knowledge, the application first retrieves relevant information from the uploaded document and provides that information as context to the model.

---

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Web interface |
| Google Gemini | Embeddings and answer generation |
| ChromaDB | Vector database |
| PyPDF | PDF text extraction |
| python-dotenv | Environment variable management |

---

## 📁 Project Structure

```text
ai-study-notes-rag/
│
├── app.py
├── requirements.txt
├── .env
├── .gitignore
└── README.md
```

> `.env` should remain local and must **not** be uploaded to GitHub.

---

## ⚙️ Requirements

Before running the project, make sure you have:

- Python 3.10+
- A Google Gemini API key
- Internet connection
- Git (optional, for GitHub)

Python 3.12 is recommended for this project.

---

## 🚀 Installation

### 1. Clone the repository

```bash
git clone https://github.com/YOUR-USERNAME/ai-study-notes-rag.git
cd ai-study-notes-rag
```

Replace `YOUR-USERNAME` with your GitHub username.

---

### 2. Create a virtual environment

Windows:

```powershell
python -m venv venv
```

Activate it:

```powershell
venv\Scripts\activate
```

If PowerShell blocks activation, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Then activate again:

```powershell
venv\Scripts\activate
```

---

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

---

## 🔑 Configure Gemini API

Create a `.env` file in the project root:

```text
GEMINI_API_KEY=your_api_key_here
```

Do not share or upload your API key.

The application loads the key using `python-dotenv`.

---

## ▶️ Run the Application

Start Streamlit with:

```bash
streamlit run app.py
```

The application will be available locally at:

```text
http://localhost:8501
```

---

## 📖 How to Use

### 1. Upload a PDF

Open the application and upload a lecture note or study PDF from the sidebar.

### 2. Process the Document

Click:

```text
Process Document
```

The application will:

1. Extract text from the PDF.
2. Split the text into chunks.
3. Generate embeddings.
4. Store the embeddings in ChromaDB.

### 3. Ask Questions

Open the **Chat** tab and ask questions about your notes.

Example:

```text
What is backpropagation?
```

The application retrieves relevant chunks from the PDF and uses Gemini to generate an answer.

Retrieved sources can be viewed using the **View Retrieved Sources** section.

### 4. Generate Flashcards

Open the **Flashcards** tab and enter a topic.

Example:

```text
Neural Networks
```

The application generates questions and answers based on the uploaded notes.

### 5. Practice with Quizzes

Open the **Practice Quiz** tab and enter a topic.

The application generates multiple-choice questions and calculates your final score.

---

## 🔐 Security

Never upload your Gemini API key to GitHub.

The project uses environment variables:

```text
.env
```

Make sure `.env` is included in `.gitignore`:

```text
.env
venv/
.venv/
__pycache__/
*.pyc
.vscode/
```

If an API key is accidentally pushed to GitHub, revoke it immediately and generate a new one.

---

## ⚠️ Limitations

This is a small educational RAG project and has some limitations:

- It currently works best with text-based PDFs.
- Scanned/image-only PDFs require OCR.
- Chunking is currently character-based.
- The vector database is stored in the current application session.
- The application is designed for personal study rather than large-scale production use.
- Embedding and generation model availability may change over time.

---

## 🔮 Future Improvements

Possible future improvements include:

- 🔹 Better sentence/paragraph-based chunking
- 🔹 Support for multiple documents
- 🔹 Persistent ChromaDB storage
- 🔹 OCR for scanned PDFs
- 🔹 Hybrid keyword + semantic retrieval
- 🔹 Reranking retrieved documents
- 🔹 Improved RAG evaluation
- 🔹 User authentication
- 🔹 Persistent chat history
- 🔹 Deployment to a cloud platform

---

## 🎯 Learning Objectives

This project was built to understand the fundamentals of **Retrieval-Augmented Generation (RAG)**.

Through this project, the following concepts are demonstrated:

- Document preprocessing
- Text chunking
- Embeddings
- Vector databases
- Semantic similarity search
- Context retrieval
- Prompt engineering
- Grounded LLM generation
- Structured LLM output
- Streamlit application development

---

## 📌 RAG Pipeline in Simple Terms

A traditional LLM answers a question using information learned during training.

RAG adds an external knowledge source:

```text
Question
   ↓
Retrieve relevant information
   ↓
Give retrieved information to LLM
   ↓
Generate answer
```

For this project:

```text
Your PDF
   ↓
ChromaDB
   ↓
Relevant chunks
   ↓
Gemini
   ↓
Answer based on your notes
```

This reduces the need for the model to rely only on its general knowledge and allows the application to answer questions about documents that were not part of the model's original training data.

---

## 👩‍💻 Author

**Mariha Javed**

BS Computer Science Student

GitHub:  
https://github.com/marihajaved33

---

## ⭐ Project Status

**Completed — Educational/Portfolio Project**

This project is intended to demonstrate the fundamentals of building a small Retrieval-Augmented Generation application using Python and modern AI tools.