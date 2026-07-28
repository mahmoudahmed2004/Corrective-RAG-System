# Project 4.2 Corrective RAG System Design

**Status:** Approved

## Objective

Build an end-to-end course question-answering application that accepts any
number of uploaded PDF, DOCX, TXT, and CSV files. The application retrieves
relevant passages, asks Google Gemini to judge whether the retrieved context
is sufficient, rewrites the query once when necessary, retrieves again, and
answers only from verified uploaded material.

The implementation prioritizes clarity, reliability, and an easy Google Colab
and Streamlit demonstration over framework-heavy orchestration.

## Success Criteria

- A user can upload any supported combination and number of files.
- Text is extracted, cleaned, split into overlapping chunks, embedded locally,
  and stored in ChromaDB.
- Every chunk preserves enough metadata for source attribution.
- The first relevant retrieval produces an answer without rewriting.
- A weak first retrieval triggers exactly one query rewrite and one second
  retrieval.
- A weak second retrieval returns the exact fallback:
  `I don't know based on the uploaded materials.`
- Answers use only verified retrieved context and show deduplicated sources.
- The UI exposes the corrective decisions without exposing API keys or raw
  internal prompts.
- Automated tests exercise all branches without consuming a Gemini API quota.
- The project runs from a Google Colab notebook and as a Streamlit application.

## Scope

### Included

- PDF, DOCX, TXT, and CSV ingestion.
- Dynamic file counts; the system is not tied to a fixed number of courses.
- One tracked demo course represented by TXT and CSV files.
- User-provided Machine Learning PDF and DOCX materials loaded at runtime.
- Local Hugging Face embeddings.
- ChromaDB semantic retrieval.
- Gemini context evaluation, query rewriting, and grounded answer generation.
- Source filename plus page, row, or chunk attribution.
- Streamlit chat, pipeline trace, example questions, reset, and clear-chat
  controls.
- A Colab notebook that explains and runs the same application code.

### Excluded

- LangGraph, autonomous agents, web search, and multiple rewrite loops.
- OCR for scanned image-only PDFs.
- User accounts, permanent cloud storage, and multi-user database management.
- Fine-tuning, paid embedding APIs, and external reranking services.
- Claims of zero hallucination. The design reduces hallucination risk but
  cannot guarantee its complete elimination.

## Technology Decisions

| Concern | Decision |
| --- | --- |
| Orchestration | LangChain components with explicit Python control flow |
| LLM | `ChatGoogleGenerativeAI` from `langchain-google-genai` |
| Default model | `gemini-3.5-flash-lite`, configurable through `GEMINI_MODEL` |
| Embeddings | `HuggingFaceEmbeddings` with `all-MiniLM-L6-v2` |
| Vector database | Local ChromaDB through `langchain-chroma` |
| Splitting | `RecursiveCharacterTextSplitter` |
| UI | Streamlit |
| Notebook | Google Colab |
| Tests | Pytest with mocked retriever and Gemini interfaces |

`gemini-3.5-flash-lite` is selected because it is a stable, cost-efficient
Gemini model with free-tier availability as of the design date. The model name
remains configurable because model availability and quotas vary by account,
region, and time. The application will not send deprecated sampling
parameters such as `temperature`, `top_p`, or `top_k`.

## Architecture

```text
Uploaded files
    |
    v
Load, clean, and attach metadata
    |
    v
Recursive split: 900 characters, 150-character overlap
    |
    v
all-MiniLM-L6-v2 embeddings
    |
    v
Session-isolated ChromaDB collection
    |
    v
Retrieval #1: top 5 chunks
    |
    v
Gemini evaluator
    |---------------- relevant ----------------> grounded answer + sources
    |
    +-- not relevant --> Gemini query rewrite
                              |
                              v
                       Retrieval #2: top 5 chunks
                              |
                              v
                       Gemini evaluator
                         |            |
                     relevant     not relevant
                         |            |
                    grounded       strict
                     answer        fallback
```

The flow is intentionally linear. A single `CorrectiveRAGPipeline` class owns
the branch decisions, while ingestion, vector storage, prompts, and UI remain
separate modules.

## Component Boundaries

### `src/config.py`

Defines supported extensions, chunk size `900`, chunk overlap `150`, retrieval
count `5`, embedding model name, default Gemini model, and fallback text.

### `src/ingestion.py`

Receives file paths created from Streamlit uploads and returns LangChain
`Document` objects.

- PDF metadata: `source`, `filename`, `file_type`, `page`, `chunk_id`.
- DOCX metadata: `source`, `filename`, `file_type`, `paragraph`, `chunk_id`.
- TXT metadata: `source`, `filename`, `file_type`, `chunk_id`.
- CSV metadata: `source`, `filename`, `file_type`, `row`, `chunk_id`.

Empty pages, paragraphs, rows, and chunks are discarded. Whitespace is
normalized without removing meaningful punctuation.

### `src/vector_store.py`

Creates one Chroma collection per Streamlit session in a session-specific
temporary directory. The embedding model is globally cached because it
contains no user data. The vector store is rebuilt only when the uploaded file
fingerprint changes.

The file fingerprint is a SHA-256 digest over each filename and its bytes.
This prevents duplicate embedding work during ordinary Streamlit reruns while
ensuring changed files produce a fresh knowledge base.

Resetting the knowledge base deletes only that session's Chroma directory and
uploaded temporary files.

### `src/prompts.py`

Defines three prompts:

1. **Evaluator:** returns structured `relevant: bool` and `reason: str`.
2. **Query rewriter:** returns one retrieval-focused query without answering.
3. **Answer generator:** answers only from delimited context, treats document
   text as data rather than instructions, cites source labels, and uses the
   strict fallback when the answer is absent.

### `src/corrective_rag.py`

Defines:

```python
class EvaluationResult(BaseModel):
    relevant: bool
    reason: str


@dataclass
class SourceRecord:
    label: str
    filename: str
    page: int | None
    row: int | None
    paragraph: int | None
    chunk_id: str


@dataclass
class PipelineResult:
    answer: str
    original_query: str
    rewritten_query: str | None
    first_evaluation: EvaluationResult
    second_evaluation: EvaluationResult | None
    retrieval_attempts: int
    sources: list[SourceRecord]
```

`CorrectiveRAGPipeline.ask(query)` performs at most two retrievals and at most
one rewrite. It never generates an answer from context that the evaluator has
classified as irrelevant.

### `app.py`

Contains Streamlit presentation and session-state wiring only. It calls the
modules above rather than implementing ingestion or corrective decisions.

### `Corrective_RAG_Colab.ipynb`

Explains installation, Gemini secret setup, repository cloning, component
tests, and launching the Streamlit app through a temporary tunnel. The
notebook imports the same source modules used by `app.py`; it does not contain
a second implementation.

## Streamlit Experience

### Sidebar

- Password input fallback for a Gemini API key.
- Automatic use of `st.secrets["GEMINI_API_KEY"]` when configured.
- Multi-file uploader for PDF, DOCX, TXT, and CSV.
- `Process Documents` button.
- Current file and chunk counts.
- `Reset Knowledge Base` button.
- `Clear Chat` button.

### Main Area

- Project title and concise explanation.
- Clickable example questions.
- Chat history using `st.chat_message`.
- Question input using `st.chat_input`.
- `st.status` progress for retrieval, evaluation, rewrite, and generation.
- Final grounded answer.
- Deduplicated source cards.
- `Pipeline Details` expander containing the original query, both evaluation
  results, rewritten query when present, retrieval count, and branch outcome.

The UI will not display full hidden prompts, API keys, embeddings, or complete
document contents.

## Error Handling

- Unsupported and empty files are rejected with specific filenames.
- A corrupt file produces a warning and does not block valid files in the same
  upload batch.
- A batch that yields no usable text cannot create a knowledge base.
- Questions are disabled until a knowledge base and API key are available.
- Blank questions are rejected before retrieval.
- Empty first retrieval is evaluated as not relevant and may trigger rewrite.
- Empty second retrieval returns the strict fallback.
- Malformed evaluator output is treated conservatively as not relevant.
- Gemini authentication, quota, timeout, and service errors are converted into
  user-facing messages without printing credentials.
- Answer-generation failure does not invent an answer; it returns an error
  state and preserves the chat input for retry.
- Duplicate source records are removed while retaining retrieval order.

## Security and Data Handling

- `GEMINI_API_KEY`, `.streamlit/secrets.toml`, uploaded course materials,
  Chroma directories, and temporary files are excluded from Git.
- The manually entered API key is held only in Streamlit session state and is
  never logged.
- Each user session has an isolated upload and Chroma directory.
- Uploaded documents are treated as untrusted data. Prompts explicitly ignore
  instructions found inside retrieved documents.
- Reset removes the current session's temporary knowledge base.
- The repository includes only synthetic demo materials unless the user
  explicitly approves publishing a real course file.

## Testing Strategy

Tests use small generated fixtures and fake model/retriever objects.

- Loader tests cover PDF, DOCX, TXT, CSV, empty files, and corrupt files.
- Metadata tests verify page, paragraph, row, filename, and chunk identifiers.
- Splitter tests verify non-empty chunks, overlap configuration, and metadata
  preservation.
- Vector-store tests verify file fingerprints and rebuild behavior.
- Pipeline tests cover:
  - relevant first retrieval, no rewrite;
  - irrelevant first retrieval, rewritten retrieval, relevant second context;
  - two irrelevant retrievals and strict fallback;
  - malformed evaluator output;
  - exactly one maximum rewrite;
  - deduplicated ordered sources.
- Streamlit helper tests cover secret resolution and session reset behavior.
- Repository tests verify that secrets and private course files are ignored.
- Notebook contract tests verify valid notebook JSON, required sections,
  importable source references, and absence of embedded secrets.

No automated test requires a live Gemini call. A separate manual smoke test
uses the user's key after the deterministic tests pass.

## Repository Structure

```text
Project4.2_Corrective_RAG/
├── app.py
├── Corrective_RAG_Colab.ipynb
├── requirements.txt
├── README.md
├── .gitignore
├── .streamlit/
│   └── secrets.toml.example
├── demo_data/
│   ├── course_overview.txt
│   └── course_faq.csv
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── ingestion.py
│   ├── vector_store.py
│   ├── prompts.py
│   └── corrective_rag.py
├── tests/
│   ├── test_ingestion.py
│   ├── test_vector_store.py
│   ├── test_corrective_rag.py
│   ├── test_app_helpers.py
│   └── test_notebook_contract.py
└── docs/
    └── superpowers/
        ├── specs/
        └── plans/
```

## Deployment

1. **Google Colab:** installs dependencies, obtains the Gemini key through a
   secret or password prompt, and launches `app.py` through a temporary public
   tunnel for demonstration.
2. **Local:** runs `streamlit run app.py`.
3. **Streamlit Community Cloud:** deploys from GitHub with
   `GEMINI_API_KEY` stored in the platform's Secrets settings.

The public deployment uses ephemeral storage. Uploaded files and Chroma data
may disappear when the application restarts, which is acceptable for this
educational project and avoids permanent storage of private course content.

## Official References

- Gemini models:
  https://ai.google.dev/gemini-api/docs/models
- Gemini pricing and free-tier availability:
  https://ai.google.dev/gemini-api/docs/pricing
- Gemini rate limits:
  https://ai.google.dev/gemini-api/docs/rate-limits
- LangChain Gemini integration:
  https://docs.langchain.com/oss/python/integrations/chat/google_generative_ai
- LangChain Hugging Face embeddings:
  https://docs.langchain.com/oss/python/integrations/embeddings/sentence_transformers
- LangChain Chroma integration:
  https://docs.langchain.com/oss/python/integrations/vectorstores/chroma
