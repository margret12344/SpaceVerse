# SpaceVerse AI

**An AI-Powered Educational Space Science Chatbot**

SpaceVerse AI is an educational chatbot designed to help users explore space science topics through natural language conversations. It uses Retrieval-Augmented Generation (RAG) to retrieve relevant information from a scientific knowledge base and generate context-aware answers with supporting source references.

The project combines a FastAPI backend, a Streamlit interface, vector search, and multiple LLM providers to deliver an interactive educational experience.

---

## Features

- **RAG-Based Question Answering:** Retrieves relevant scientific information from the indexed knowledge base before generating answers.
- **Source References:** Provides supporting source information to improve answer traceability.
- **Multiple LLM Providers:** Supports Gemini, Groq, and OpenRouter integrations.
- **Provider Configuration:** Allows selecting an available language model provider.
- **Multilingual Interaction:** Supports English and Arabic queries.
- **Conversation History:** Maintains the latest 10 messages within the current session to provide conversational context.
- **Speech-to-Text:** Supports voice input through a locally configured Whisper model.
- **Image Gallery:** Displays available explanatory illustrations related to space science.
- **REST API:** Exposes backend functionality through FastAPI endpoints.

---

## Tech Stack

### Programming Language
- Python 3.11

### Backend
- FastAPI
- Pydantic
- Uvicorn

### Frontend
- Streamlit

### AI and LLM Integration
- Google Gemini API
- Groq API
- OpenRouter API

### RAG and Vector Search
- ChromaDB
- FastEmbed
- Google EmbeddingGemma (300M)

### Document Processing
- PyMuPDF
- Pandas
- NumPy
- PyArrow

### Voice Processing
- Faster-Whisper

---

## Project Architecture

The project follows a modular architecture that separates the backend, frontend, data ingestion, processing, and configuration components.

```text
SpaceVerse-AI/
│
├── backend/
│   └── app/
│       ├── api/
│       │   └── routes/
│       ├── core/
│       ├── database/
│       │   └── repositories/
│       ├── schemas/
│       ├── services/
│       │   ├── chat/
│       │   ├── llm/
│       │   ├── rag/
│       │   └── voice/
│       └── utils/
│
├── frontend/
│   └── streamlit_app.py
│
├── ingestion/
│   ├── collectors/
│   ├── extractors/
│   ├── processors/
│   ├── rag_pipeline/
│   └── utils/
│
├── data/
│   ├── raw/
│   ├── interim/
│   ├── processed/
│   └── metadata/
│
├── vector_store/
│   └── chroma/
│
├── models/
│   ├── embeddings/
│   ├── whisper/
│   └── piper/
│
├── config/
│   ├── settings.yaml
│   ├── categories.yaml
│   ├── sources.yaml
│   └── llm_providers.yaml
│
├── scripts/
│   ├── collect_data.py
│   ├── process_data.py
│   ├── build_index.py
│   └── run_backend.py
│
├── docs/
│   └── data_collection.md
│
├── tests/
│
├── .env.example
├── .gitignore
├── README.md
└── requirements.txt
```

---

## RAG Pipeline

The chatbot uses a Retrieval-Augmented Generation workflow:

1. **User Query:** The user submits a question through the Streamlit interface.
2. **Query Processing:** The backend prepares the query for retrieval.
3. **Embedding Generation:** FastEmbed generates a query embedding.
4. **Vector Retrieval:** ChromaDB searches the indexed scientific knowledge base for relevant chunks.
5. **Context Preparation:** Retrieved information is prepared as context for the language model.
6. **Answer Generation:** The selected LLM provider generates a response based on the retrieved context.
7. **Source References:** Relevant source information is returned with the answer.

The project uses Google EmbeddingGemma (300M) with a 768-dimensional embedding space.

---

## Supported LLM Providers

The backend supports three LLM provider integrations:

| Provider | Integration |
|---|---|
| Google Gemini | Gemini API |
| Groq | Groq API |
| OpenRouter | OpenRouter API |

Each provider requires its corresponding API key to be configured.

---

## Voice Input

SpaceVerse AI includes a Speech-to-Text pipeline using Faster-Whisper.

- Supports audio uploads through the voice API.
- Uses a locally configured Whisper model.
- Runs with CPU inference using INT8 computation.
- Converts recognized speech into text for further processing.

**Note:** The Whisper model files must be available locally. They are not included in this repository.

Text-to-Speech is not currently implemented.

---

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/SpaceVerse-AI.git
cd SpaceVerse-AI
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the project root using `.env.example` as a template.

Configure the required API keys:

```env
GEMINI_API_KEY=
GROQ_API_KEY=
OPENROUTER_API_KEY=
```

Do not commit your `.env` file or expose API keys publicly.

### 5. Prepare Local Resources

The following resources are not included in the repository and must be prepared separately:

- Scientific documents and processed data.
- The existing ChromaDB vector database.
- The embedding model files when required.
- The local Whisper model.
- Available image assets used by the frontend.

The ChromaDB collection must be available at the configured location and must contain the expected collection before running the application.

Refer to `config/settings.yaml` for the project configuration.

### 6. Run the Backend

From the project root:

```bash
uvicorn backend.app.main:app --reload
```

The backend will be available at:

```text
http://127.0.0.1:8000
```

### 7. Run the Frontend

Open another terminal, activate the virtual environment, and run:

```bash
streamlit run frontend/streamlit_app.py
```

---

## API

The backend exposes REST API endpoints for the main application functionalities.

Main endpoint groups include:

| Endpoint | Purpose |
|---|---|
| `/health` | Backend health information |
| `/chat/` | Chat and question answering |
| `/sources/` | Source-related functionality |
| `/voice/speech-to-text` | Speech-to-text processing |
| `/voice/text-to-speech` | Not implemented (HTTP 501) |

For interactive API exploration, open:

```text
http://127.0.0.1:8000/docs
```

---

## Configuration

Application settings are managed through:

- `.env` for environment variables and API credentials.
- `config/settings.yaml` for application and pipeline settings.
- `config/llm_providers.yaml` for LLM provider configuration.
- `config/categories.yaml` for topic categories.
- `config/sources.yaml` for data source configuration.

Use `.env.example` as the environment configuration template.

---

## Documentation

The currently available documentation includes:

- `docs/data_collection.md` — Data collection information.

Additional technical documentation can be added as the project develops.

---

## Current Project Status

SpaceVerse AI is an ongoing development project.

The current implementation includes:

- FastAPI backend.
- Streamlit frontend.
- RAG-based question answering.
- ChromaDB vector retrieval.
- Multiple LLM provider integrations.
- Source references.
- Session-based conversation history.
- Whisper-based Speech-to-Text functionality.
- Space science image gallery.

Some components remain under development, including Text-to-Speech and additional technical documentation.

---

## Future Improvements

Potential future improvements include:

- Completing Text-to-Speech functionality.
- Expanding technical documentation.
- Improving conversational retrieval and context handling.
- Further testing of multilingual question answering.
- Improving error handling and provider reliability.

---

## License

No license has been specified yet.

---

**SpaceVerse AI** — Exploring the universe through AI-powered conversations.