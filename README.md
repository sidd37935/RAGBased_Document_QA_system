# 🤖 RAG Bot – Intelligent PDF Question Answering Assistant

An AI-powered **Retrieval-Augmented Generation (RAG) application** that allows users to interact with their PDF documents through natural language conversations.

Built using **Python, Streamlit, LangChain, FAISS, Hugging Face Embeddings, and Groq-hosted Large Language Models (LLMs)**, this application transforms static PDF documents into an interactive knowledge base.

Upload one or multiple PDF files, ask questions in English, Hindi, or Hinglish, and receive contextual, AI-generated answers backed by relevant document excerpts and page-level source citations.

---

## 📌 Table of Contents

1. [Project Overview](#-project-overview)
2. [Problem Statement](#-problem-statement)
3. [Key Features](#-key-features)
4. [How RAG Works](#-how-rag-works)
5. [System Architecture](#-system-architecture)
6. [Complete Workflow](#-complete-workflow)
7. [Technology Stack](#-technology-stack)
8. [Project Structure](#-project-structure)
9. [Installation and Setup](#-installation-and-setup)
10. [Environment Configuration](#-environment-configuration)
11. [How to Use](#-how-to-use-the-application)
12. [Testing and Code Quality](#-testing-and-code-quality)
13. [Docker Deployment](#-docker-deployment)
14. [CI/CD Pipeline](#-cicd-pipeline)
15. [Security Implementation](#-security-implementation)
16. [Project Status and Roadmap](#-project-status-and-roadmap)
17. [Limitations](#-current-limitations)
18. [Troubleshooting](#-troubleshooting)
19. [Future Enhancements](#-future-enhancements)
20. [Contributing](#-contributing)
21. [Author](#-author)

---

## 🚀 Project Overview

The RAG Bot is a document-based AI assistant that uses Retrieval-Augmented Generation to answer questions directly from uploaded PDF documents.

Instead of manually searching through lengthy documents, users can simply upload their PDFs and interact with their content using a conversational interface.

The application combines two major capabilities:

- **Information Retrieval:** Finds the most relevant information from uploaded documents using vector embeddings and FAISS.
- **Generative AI:** Uses Groq-hosted LLMs to generate meaningful, context-aware responses based on the retrieved information.

### What makes this project useful?

- Ask questions across multiple PDF documents.
- Get answers based on the uploaded document content.
- Continue conversations using previous chat context.
- Receive source references with filenames and page numbers.
- Get responses in English, Hindi, or Hinglish.
- View automatic document summaries and suggested questions.
- Export conversations for future reference.

**Project Type:** Generative AI / Retrieval-Augmented Generation (RAG)

**Application:** Intelligent Document Question Answering System

---

## 🎯 Problem Statement

Reading and extracting information from large PDF documents can be time-consuming and inefficient.

Traditional keyword-based searching also has limitations because it cannot always understand the context or meaning behind a question.

For example:

Imagine uploading a 100-page technical document and asking:

- What is the main purpose of this document?
- Explain the architecture discussed in Chapter 3.
- What technologies are mentioned in this PDF?
- Summarize the key findings.
- What did I ask about the authentication process earlier?

A traditional PDF reader requires users to search and manually understand the information.

The RAG Bot solves this problem by combining semantic search with Large Language Models to provide an interactive document-questioning experience.

---

## ✨ Key Features

### 1. Multi-PDF Upload and Processing

- Upload multiple PDF documents simultaneously.
- Extract readable text from uploaded PDFs.
- Split large documents into smaller, manageable text chunks.
- Preserve document metadata such as filename and page number.
- Prepare documents for semantic search and retrieval.

### 2. Semantic Search with FAISS

- Convert text chunks into numerical vector embeddings.
- Store embeddings in a FAISS vector index.
- Retrieve relevant document chunks based on the meaning of a question.
- Use Maximum Marginal Relevance (MMR) to balance relevance and diversity.
- Support top-k retrieval configuration.

### 3. AI-Powered Question Answering

- Generate answers using Groq-hosted LLMs.
- Use retrieved document content as contextual information.
- Support natural-language questions.
- Stream responses token by token.
- Maintain conversation context for follow-up questions.

### 4. History-Aware Conversations

The application understands follow-up questions by considering previous conversation history.

Example:

**User:** What is machine learning?

**Bot:** Machine learning is a branch of AI that enables systems to learn from data.

**User:** Explain its types.

**Bot:** Here are the major types of machine learning...

The second question is interpreted using the previous conversation context.

### 5. Source Citations

Every answer can display relevant source information, including:

- Original PDF filename.
- Page number.
- Relevant text excerpt.
- Expandable source details.

This helps users verify the information instead of blindly trusting AI-generated responses.

### 6. Smart Chat Experience

- Automatic document summary after processing.
- Suggested starter questions.
- Hindi, Hinglish, and English response support.
- Regenerate the last answer.
- 👍 / 👎 feedback for AI responses.
- Downloadable chat transcript.
- Clear chat without removing uploaded documents.
- Reset all to remove the current document session.

### 7. Analytics and Interaction Logging

The application uses SQLite to record user interactions.

Logged information includes:

- User question.
- Generated answer.
- Selected LLM model.
- Response latency.
- Retrieved sources.
- User feedback.

This information can support future analytics and performance improvements.

### 8. Customizable Settings

Users can configure important RAG parameters through the Streamlit sidebar:

- LLM model selection.
- Temperature.
- Retrieval top-k value.
- Chunk size.
- Chunk overlap.

The model, temperature, and retrieval settings can be changed without reprocessing uploaded PDFs.

### 9. Developer and DevOps Features

The project also includes development and deployment practices:

- Docker containerization.
- Docker Compose configuration.
- Automated GitHub Actions workflow.
- Python unit testing with pytest.
- Test coverage with pytest-cov.
- Code linting using Ruff.
- Static Application Security Testing (SAST) using Semgrep.
- Secret detection using TruffleHog.

---

## 🧠 How RAG Works

RAG stands for **Retrieval-Augmented Generation**.

It is an approach that combines information retrieval with generative AI.

Rather than depending only on the knowledge already available inside an LLM, RAG retrieves relevant information from an external knowledge source and provides it to the model before generating an answer.

### Main Components of RAG

**1. Document Loading**

PDF documents are loaded and their text is extracted using LangChain's PyPDFLoader.

**2. Text Chunking**

Large documents are divided into smaller text sections using RecursiveCharacterTextSplitter.

Chunking helps the retrieval system find relevant information without processing the entire document for every question.

**3. Embedding Generation**

Each text chunk is converted into a numerical vector using the Hugging Face `all-MiniLM-L6-v2` embedding model.

These vectors represent the semantic meaning of the text.

**4. Vector Storage**

The generated embeddings are stored in a FAISS vector index.

FAISS makes it possible to perform efficient similarity searches over document embeddings.

**5. Information Retrieval**

When a user asks a question, the system converts the query into an embedding and searches for relevant document chunks.

MMR retrieval is used to select relevant and diverse chunks.

**6. Answer Generation**

The retrieved information and conversation context are passed to a Groq-hosted LLM.

The LLM generates a natural-language response using the provided context.

**7. Source Attribution**

The application formats the retrieved document metadata to display source filenames, page numbers, and relevant excerpts.

---

## 🏗️ System Architecture

The application follows a document ingestion and question-answering pipeline.

### Document Ingestion Pipeline

```text
         User Uploads PDF Files
                  |
                  v
          PyPDFLoader
                  |
                  v
          Text Extraction
                  |
                  v
    RecursiveCharacterTextSplitter
                  |
                  v
           Text Chunks
                  |
                  v
       Hugging Face Embeddings
        (all-MiniLM-L6-v2)
                  |
                  v
             FAISS Index
                  |
                  v
        Document Knowledge Base
```

### Question Answering Pipeline

```text
          User Question
                |
                v
      Conversation History
                |
                v
      History-Aware Retriever
                |
                v
        Query Understanding
                |
                v
        MMR Vector Retrieval
                |
                v
       Relevant Document Chunks
                |
                v
       Groq-hosted LLM
                |
                v
       Streamed AI Response
                |
                v
       Source Citations
                |
                v
        User Interface
```

### Interaction Logging

```text
 User Question + AI Answer
           |
           v
      Analytics Module
           |
           v
         SQLite
           |
           v
  Question / Answer / Model /
  Latency / Sources / Feedback
```

---

## 🔄 Complete Workflow

The application works in two major stages.

### Stage 1: Document Processing

1. The user uploads one or more PDF files.
2. PyPDFLoader extracts text from the documents.
3. RecursiveCharacterTextSplitter divides the extracted content into smaller chunks.
4. Hugging Face generates embeddings for each chunk.
5. FAISS stores the embeddings in an in-memory vector index.
6. The application generates an automatic document summary.
7. Suggested questions are displayed to help users explore the uploaded documents.

### Stage 2: Question Answering

1. The user enters a question.
2. The application considers previous conversation history.
3. A history-aware retriever interprets follow-up questions.
4. The query is converted into an embedding.
5. FAISS retrieves relevant document chunks using MMR.
6. Retrieved context is passed to the selected Groq LLM.
7. The LLM generates a contextual answer.
8. The response is streamed to the Streamlit interface.
9. Relevant source citations are displayed.
10. Interaction details and feedback are recorded in SQLite.

---

## 🛠️ Technology Stack

| Category                | Technology                      | Purpose                                   |
| ----------------------- | ------------------------------- | ----------------------------------------- |
| Programming Language    | Python                          | Application development and backend logic |
| Frontend                | Streamlit                       | Interactive web interface                 |
| LLM Framework           | LangChain                       | RAG pipeline and LLM orchestration        |
| LLM Provider            | Groq                            | Fast LLM inference                        |
| Language Models         | GPT-OSS 20B/120B, Llama 3.3 70B | Natural-language answer generation        |
| Embeddings              | Hugging Face                    | Text-to-vector conversion                 |
| Embedding Model         | all-MiniLM-L6-v2                | Semantic text embeddings                  |
| Vector Database         | FAISS                           | Similarity search and vector retrieval    |
| PDF Processing          | PyPDF / PyPDFLoader             | PDF text extraction                       |
| Text Splitting          | RecursiveCharacterTextSplitter  | Document chunking                         |
| Database                | SQLite                          | Interaction and feedback logging          |
| Testing                 | pytest                          | Automated unit testing                    |
| Coverage                | pytest-cov                      | Test coverage measurement                 |
| Linting                 | Ruff                            | Python code quality                       |
| Containerization        | Docker                          | Application packaging                     |
| Container Orchestration | Docker Compose                  | Local container management                |
| CI/CD                   | GitHub Actions                  | Automated build and validation            |
| Security Scanning       | Semgrep                         | Static Application Security Testing       |
| Secret Scanning         | TruffleHog                      | Detection of exposed credentials          |

### Important Libraries

- `langchain`
- `langchain-classic`
- `langchain-core`
- `langchain-text-splitters`
- `sentence-transformers`
- `faiss-cpu`
- `streamlit`
- `pypdf`
- `pytest`
- `pytest-cov`
- `ruff`

---

## 📁 Project Structure

```text
RAG-Based-Document-QA-System/
│
├── app.py
│
├── src/
│   ├── document_loader.py
│   ├── vectorstore.py
│   ├── rag_chain.py
│   ├── chat_features.py
│   ├── analytics_db.py
│   └── utils.py
│
├── tests/
│   └── ...                  # Automated test suite
│
├── .github/
│   └── workflows/
│       └── ci.yml           # GitHub Actions CI pipeline
│
├── requirements.txt         # Runtime dependencies
├── requirements-dev.txt     # Development dependencies
├── pyproject.toml           # Ruff and pytest configuration
├── Dockerfile               # Docker image configuration
├── docker-compose.yml       # Docker Compose configuration
├── .env                     # Environment variables (not committed)
└── README.md
```

### Responsibilities of Important Files

| File                 | Responsibility                                                    |
| -------------------- | ----------------------------------------------------------------- |
| `app.py`             | Main Streamlit application, UI and application orchestration      |
| `document_loader.py` | Loads PDF documents and creates text chunks                       |
| `vectorstore.py`     | Generates and manages FAISS vector indexes                        |
| `rag_chain.py`       | Handles retrieval, conversation context and LLM answer generation |
| `chat_features.py`   | Document summaries and suggested questions                        |
| `analytics_db.py`    | SQLite interaction and feedback logging                           |
| `utils.py`           | Source formatting, chat history management and error handling     |
| `ci.yml`             | Automated linting, testing and Docker build                       |
| `Dockerfile`         | Defines the application container                                 |
| `docker-compose.yml` | Runs the application using Docker Compose                         |
| `pyproject.toml`     | Configures development tools and test settings                    |

---

## 💻 Installation and Setup

### Prerequisites

Before running the project, make sure you have:

- Python 3.10 or higher.
- Git installed.
- pip package manager.
- A Groq API key.
- Internet connection for downloading dependencies and accessing the Groq API.

### Step 1: Clone the Repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
```

Navigate into the project directory:

```bash
cd RAG-Based-Document-QA-System
```

### Step 2: Create a Virtual Environment

```bash
python -m venv venv
```

Activate the virtual environment.

**macOS / Linux:**

```bash
source venv/bin/activate
```

**Windows:**

```bash
venv\Scripts\activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Configure API Key

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key_here
```

Get your API key from:

[https://console.groq.com](https://console.groq.com)

### Step 5: Run the Application

```bash
streamlit run app.py
```

Open the application in your browser:

```text
http://localhost:8501
```

The application is now ready to process PDF documents and answer questions.

---

## ⚙️ Environment Configuration

The application uses environment variables to manage configuration and sensitive information.

| Variable       | Required | Description                      | Default             |
| -------------- | -------- | -------------------------------- | ------------------- |
| `GROQ_API_KEY` | Yes\*    | API key used for Groq LLM access | None                |
| `ANALYTICS_DB` | No       | SQLite analytics database path   | `data/analytics.db` |

\*The application can also use a user-provided API key when a server-side key is not configured.

### Application Settings

The following settings are configurable through the Streamlit sidebar:

| Setting       | Description                                         |
| ------------- | --------------------------------------------------- |
| LLM Model     | Select the available Groq-hosted model              |
| Temperature   | Controls the randomness of generated responses      |
| Chunk Size    | Controls the approximate size of document chunks    |
| Chunk Overlap | Defines overlapping text between consecutive chunks |
| Retrieval K   | Controls the number of relevant chunks retrieved    |

**Note:** Changing model, temperature, or retrieval settings does not require reprocessing the uploaded PDFs.

---

## 📖 How to Use the Application

### Step 1: Upload Documents

Upload one or multiple PDF files through the Streamlit interface.

### Step 2: Process Documents

Click the **🚀 Process Documents** button.

The application extracts text, creates chunks, generates embeddings and builds a FAISS index.

### Step 3: Explore the Summary

After processing, the application displays an automatic summary of the uploaded documents.

Suggested starter questions are also provided.

### Step 4: Ask Questions

Enter your question in the chat interface.

You can ask questions in:

- English
- Hindi
- Hinglish

The application retrieves relevant document information and generates an answer.

### Step 5: Verify Sources

Expand the source section to view:

- PDF filename.
- Page number.
- Relevant text excerpt.

### Step 6: Provide Feedback

Use 👍 or 👎 to rate generated responses.

### Step 7: Manage Conversations

Available chat controls:

- **Regenerate:** Generate the previous answer again.
- **Clear Chat:** Clear the conversation while keeping processed documents.
- **Reset All:** Remove the current document session.
- **Download Chat:** Export the conversation transcript.

---

## 🧪 Testing and Code Quality

The project includes automated tests to improve reliability and maintainability.

### Install Development Dependencies

```bash
pip install -r requirements-dev.txt
```

### Run Tests

```bash
pytest
```

### Run Tests with Coverage

```bash
pytest --cov=src --cov-report=term-missing
```

### Run Ruff Linter

```bash
ruff check .
```

### What is Tested?

The automated test suite validates application components and their expected behavior, including document processing, retrieval-related functionality, utilities and other implemented modules.

---

## 🐳 Docker Deployment

Docker is used to package the application and its dependencies into a portable container.

### Features of Docker Configuration

- CPU-only PyTorch installation.
- Non-root container execution.
- Docker health check.
- Reproducible application environment.
- Docker Compose support.

### Run Using Docker Compose

Make sure your `.env` file contains the required Groq API key.

Run:

```bash
docker compose up --build
```

Access the application:

```text
http://localhost:8501
```

To stop the containers:

```bash
docker compose down
```

---

## 🔁 CI/CD Pipeline

The project uses GitHub Actions to automate code quality checks, testing and Docker image building.

### CI Pipeline Workflow

```text
       Developer Push / Pull Request
                    |
                    v
             GitHub Actions
                    |
                    v
              Ruff Linting
                    |
                    v
              Pytest Suite
                    |
                    v
               Docker Build
                    |
                    v
             Pipeline Result
```

### Pipeline Stages

**1. Linting**

Ruff checks the Python codebase for code quality and formatting-related issues.

**2. Automated Testing**

Pytest executes the project's automated test suite.

**3. Docker Build**

Docker builds the application image to validate the container configuration.

### Security Scanning

Additional security checks run on pull requests:

- **Semgrep:** Static Application Security Testing (SAST) to identify potentially insecure code patterns.
- **TruffleHog:** Scans for exposed secrets and credentials.

---

## 🔐 Security Implementation

Security is considered throughout the development and deployment process.

### API Key Protection

- API keys are stored in environment variables.
- Local development uses a `.env` file.
- Cloud deployment uses platform-managed secrets.
- API keys are not hardcoded into application source code.
- Users can provide their own API key if a server-side key is unavailable.

### Secret Management

The `.env` file should never be committed to GitHub.

### Automated Security Checks

- Semgrep scans application code.
- TruffleHog checks for exposed credentials.
- Docker uses a non-root user to reduce container privileges.

**Important:** These measures provide basic security safeguards. They do not mean that the application already has complete authentication, multi-user isolation, or production-grade prompt-injection protection.

---

## 📊 Project Status and Roadmap

### ✅ Phase 0 – Core RAG Application

- [x] Multi-PDF upload and processing.
- [x] PDF text extraction.
- [x] Recursive text chunking.
- [x] Local Hugging Face embeddings.
- [x] FAISS vector indexing.
- [x] Top-k document retrieval.
- [x] History-aware retriever.
- [x] Source citations.
- [x] Light and dark themes.
- [x] Chat export and reset controls.
- [x] Safe API key handling.

### ✅ Phase 1 – Quality, Testing and DevOps

- [x] Token-by-token response streaming.
- [x] MMR retrieval.
- [x] Correct page numbering in citations.
- [x] Duplicate source handling.
- [x] Dynamic sidebar settings without PDF reprocessing.
- [x] Chat history trimming.
- [x] User-friendly API error handling.
- [x] Pytest and coverage.
- [x] Ruff linting.
- [x] Docker and Docker Compose.
- [x] GitHub Actions CI.
- [x] Semgrep security scanning.
- [x] TruffleHog secret scanning.

### ✅ Phase 2 – Enhanced Chat Experience

- [x] Hindi, Hinglish and English responses.
- [x] Automatic document summaries.
- [x] Suggested starter questions.
- [x] Answer feedback (👍 / 👎).
- [x] Regenerate previous answers.
- [x] SQLite interaction logging.
- [x] Response latency tracking.
- [x] Source and feedback tracking.

### 🚧 Phase 3 – Improvements in Progress

- [ ] Persistent chat history.
- [ ] Edit and regenerate previous questions.
- [ ] Analytics dashboard.
- [ ] Hybrid search (BM25 + vector search).
- [ ] Local cross-encoder reranking.
- [ ] RAGAS-style evaluation dataset integrated into CI.

### 📋 Future Enhancements

- [ ] Clickable source citations that open the relevant PDF page with highlighted passages.
- [ ] Per-document retrieval filters.
- [ ] DOCX and TXT document support.
- [ ] Web URL ingestion.
- [ ] OCR for scanned PDFs.
- [ ] FastAPI backend with a separate frontend.
- [ ] Persistent vector database using Qdrant or pgvector.
- [ ] Background document ingestion jobs.
- [ ] Authentication and per-user document collections.
- [ ] Rate limiting.
- [ ] Prompt-injection defence.
- [ ] PII masking.
- [ ] Prometheus and Grafana monitoring.
- [ ] Langfuse LLM tracing.
- [ ] Kubernetes deployment manifests and Helm charts.
- [ ] Automated continuous deployment.
- [ ] Ollama fallback models.
- [ ] Answer caching.

---

## ⚠️ Current Limitations

The current implementation has some limitations:

1. **PDF Format:** The application currently focuses on PDF documents.
2. **Scanned Documents:** Image-only PDFs require OCR, which is not yet implemented.
3. **Vector Storage:** FAISS indexing is currently in-memory.
4. **Chat Persistence:** Previous conversations cannot yet be resumed as persistent chat sessions.
5. **Database:** SQLite is used for interaction logging, not as a persistent multi-user conversation management system.
6. **Authentication:** Dedicated user authentication and per-user document isolation are not implemented.
7. **Internet Dependency:** Groq-hosted LLM inference requires API access and an internet connection.
8. **Hosting Storage:** Streamlit Community Cloud uses ephemeral storage, so locally stored indexes and SQLite data may be lost after a restart.

---

## 🚨 Troubleshooting

| Problem                              | Possible Cause                                         | Solution                                                                     |
| ------------------------------------ | ------------------------------------------------------ | ---------------------------------------------------------------------------- |
| `No module named 'langchain.chains'` | LangChain 1.0 changed legacy chain imports             | The project uses `langchain-classic` for legacy chain functionality          |
| Groq rate-limit error                | Free-tier API limits reached                           | Wait before retrying or select another available model                       |
| Invalid API key                      | Incorrect or expired Groq API key                      | Verify the key in `.env` or platform secrets                                 |
| No readable text found in PDF        | Scanned or image-only PDF                              | Use OCR before uploading                                                     |
| Slow first document upload           | Embedding model downloading for the first time         | Allow the initial download to complete; subsequent use benefits from caching |
| No document summary                  | Summary generation failed, possibly due to rate limits | Retry processing; normal document chat may still work                        |
| Incorrect page references            | PDF metadata or page mapping issue                     | Verify the original PDF and source metadata                                  |
| Browser styling issues               | Cached browser CSS                                     | Perform a hard refresh using Ctrl/Cmd + Shift + R                            |
| Docker application not starting      | Missing environment configuration or container issue   | Verify `.env` and inspect Docker logs                                        |

---

## ☁️ Deploying on Streamlit Community Cloud

The application can be deployed using Streamlit Community Cloud.

### Deployment Steps

**1. Push the Repository to GitHub**

Make sure the `.env` file is excluded from the repository.

**2. Open Streamlit Community Cloud**

[https://share.streamlit.io](https://share.streamlit.io)

**3. Create a New Application**

Connect your GitHub repository and select:

```text
Main file path: app.py
```

**4. Configure Secrets**

Open the application's Advanced Settings and add:

```toml
GROQ_API_KEY = "your_groq_api_key"
```

**5. Deploy**

Streamlit will install the dependencies and launch the application.

### Deployment Note

Streamlit Community Cloud uses ephemeral disk storage. Therefore, SQLite logs and saved local indexes may not survive application restarts.

---

## 🤝 Contributing

Contributions, suggestions and improvements are welcome.

If you want to contribute:

1. Fork the repository.
2. Create a new feature branch.
3. Make your changes.
4. Run the test suite.
5. Run Ruff linting.
6. Submit a pull request.

Example:

```bash
git checkout -b feature/new-feature

git add <your-changed-files>

git commit -m "Add new feature"

git push origin feature/new-feature
```

Please ensure that API keys, credentials and other sensitive information are never included in commits.

---

## ⭐ Support

If you find this project useful or interesting, consider giving the repository a ⭐ on GitHub.

Your feedback and suggestions are always welcome!

**Built with Python, LangChain, FAISS, Hugging Face and Groq.**
