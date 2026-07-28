# Corrective RAG System Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and publish a tested Corrective RAG course Q&A system that ingests PDF, DOCX, TXT, and CSV files, evaluates retrieved context with Gemini, rewrites once when necessary, answers only from verified context, and exposes the full flow through Streamlit and Colab.

**Architecture:** Focused source modules handle configuration, ingestion, Chroma storage, Gemini prompts, corrective orchestration, and Streamlit state. `CorrectiveRAGPipeline` uses explicit Python branching rather than LangGraph, accepts mockable interfaces, performs at most two retrievals and one rewrite, and returns a typed trace for the UI.

**Tech Stack:** Python 3.11+, LangChain, Google Gemini through `langchain-google-genai`, Hugging Face `all-MiniLM-L6-v2`, ChromaDB, Streamlit, PyPDF, python-docx, Pytest, Google Colab.

## Global Constraints

- Accept any number of PDF, DOCX, TXT, and CSV files.
- Use `gemini-3.5-flash-lite` by default and allow `GEMINI_MODEL` override.
- Do not send deprecated Gemini sampling parameters.
- Split text at 900 characters with 150-character overlap.
- Retrieve five chunks per attempt.
- Perform at most one query rewrite and two retrievals.
- Return exactly `I don't know based on the uploaded materials.` after two irrelevant retrievals.
- Preserve filename, file type, page, row, paragraph, and chunk identifiers where applicable.
- Never commit API keys, private course files, Chroma data, or temporary uploads.
- Automated tests must not make live Gemini calls.
- Keep user upload storage isolated per Streamlit session.

---

### Task 1: Repository Foundation and Configuration

**Files:**
- Create: `.gitignore`
- Create: `.streamlit/secrets.toml.example`
- Create: `requirements.txt`
- Create: `requirements-dev.txt`
- Create: `src/__init__.py`
- Create: `src/config.py`
- Create: `tests/test_config.py`

**Interfaces:**
- Consumes: approved constants from the design specification.
- Produces: `SUPPORTED_EXTENSIONS`, `CHUNK_SIZE`, `CHUNK_OVERLAP`, `RETRIEVAL_K`, `EMBEDDING_MODEL`, `DEFAULT_GEMINI_MODEL`, and `FALLBACK_ANSWER`.

- [ ] **Step 1: Write the failing configuration contract**

```python
from src import config


def test_locked_configuration():
    assert config.SUPPORTED_EXTENSIONS == {".pdf", ".docx", ".txt", ".csv"}
    assert (config.CHUNK_SIZE, config.CHUNK_OVERLAP) == (900, 150)
    assert config.RETRIEVAL_K == 5
    assert config.EMBEDDING_MODEL == "all-MiniLM-L6-v2"
    assert config.DEFAULT_GEMINI_MODEL == "gemini-3.5-flash-lite"
    assert config.FALLBACK_ANSWER == (
        "I don't know based on the uploaded materials."
    )
```

- [ ] **Step 2: Run the test and confirm the missing module failure**

Run: `python -m pytest tests/test_config.py -q`  
Expected: FAIL because `src.config` does not exist.

- [ ] **Step 3: Implement the configuration and repository safety files**

```python
# src/config.py
SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".csv"}
CHUNK_SIZE = 900
CHUNK_OVERLAP = 150
RETRIEVAL_K = 5
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
FALLBACK_ANSWER = "I don't know based on the uploaded materials."
```

`.gitignore` must exclude `.env`, `.streamlit/secrets.toml`, `private_data/`,
`uploads/`, `chroma_db/`, `.chroma/`, `*.sqlite3`, Python caches, virtual
environments, and notebook checkpoints. `secrets.toml.example` contains only
`GEMINI_API_KEY = "replace-with-your-key"`.

- [ ] **Step 4: Install the locked dependency set and rerun the test**

Run: `python -m pip install -r requirements-dev.txt`  
Run: `python -m pytest tests/test_config.py -q`  
Expected: PASS.

- [ ] **Step 5: Commit the foundation**

```bash
git add .gitignore .streamlit/secrets.toml.example requirements.txt requirements-dev.txt src/__init__.py src/config.py tests/test_config.py
git commit -m "chore: establish corrective RAG foundation"
```

### Task 2: Multi-Format Ingestion and Chunking

**Files:**
- Create: `src/ingestion.py`
- Create: `tests/test_ingestion.py`

**Interfaces:**
- Consumes: `SUPPORTED_EXTENSIONS`, `CHUNK_SIZE`, and `CHUNK_OVERLAP`.
- Produces: `IngestionIssue`, `IngestionResult`, `load_documents(paths)`, and `split_documents(documents)`.

- [ ] **Step 1: Write failing tests using temporary PDF, DOCX, TXT, and CSV fixtures**

```python
def test_loads_all_formats_and_preserves_locations(sample_files):
    result = load_documents(sample_files)
    assert result.files_processed == 4
    assert not result.issues
    assert {doc.metadata["file_type"] for doc in result.documents} == {
        "pdf", "docx", "txt", "csv"
    }
    assert any(doc.metadata.get("page") == 1 for doc in result.documents)
    assert any(doc.metadata.get("paragraph") == 1 for doc in result.documents)
    assert any(doc.metadata.get("row") == 1 for doc in result.documents)


def test_split_documents_adds_stable_chunk_ids(sample_files):
    chunks = split_documents(load_documents(sample_files).documents)
    assert chunks
    assert all(chunk.page_content.strip() for chunk in chunks)
    assert all(chunk.metadata["chunk_id"] for chunk in chunks)
```

Also test an empty TXT file, an unsupported extension, and one corrupt PDF
beside one valid file.

- [ ] **Step 2: Run the ingestion tests and confirm import failures**

Run: `python -m pytest tests/test_ingestion.py -q`  
Expected: FAIL because `src.ingestion` does not exist.

- [ ] **Step 3: Implement loaders and splitter**

```python
@dataclass(frozen=True)
class IngestionIssue:
    filename: str
    message: str


@dataclass
class IngestionResult:
    documents: list[Document]
    issues: list[IngestionIssue]
    files_processed: int


def load_documents(paths: Sequence[Path]) -> IngestionResult:
    documents, issues, processed = [], [], 0
    for path in paths:
        try:
            loaded = _load_one(path)
            if not loaded:
                raise ValueError("No usable text was found.")
            documents.extend(loaded)
            processed += 1
        except (OSError, ValueError, UnicodeError) as exc:
            issues.append(IngestionIssue(path.name, str(exc)))
    return IngestionResult(documents, issues, processed)


def split_documents(documents: Sequence[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = splitter.split_documents(list(documents))
    for index, chunk in enumerate(chunks):
        identity = (
            f"{chunk.metadata.get('filename')}|"
            f"{chunk.metadata.get('page')}|"
            f"{chunk.metadata.get('row')}|"
            f"{chunk.metadata.get('paragraph')}|{index}|{chunk.page_content}"
        )
        chunk.metadata["chunk_id"] = hashlib.sha256(
            identity.encode("utf-8")
        ).hexdigest()[:16]
    return [chunk for chunk in chunks if chunk.page_content.strip()]
```

Use `PyPDFLoader` for PDF, python-docx paragraphs for DOCX, UTF-8 text loading
for TXT, and `csv.DictReader` for one document per CSV row. Convert all
human-facing page, paragraph, and row values to one-based integers.

- [ ] **Step 4: Run ingestion tests**

Run: `python -m pytest tests/test_ingestion.py -q`  
Expected: PASS for all formats and error-isolation cases.

- [ ] **Step 5: Commit ingestion**

```bash
git add src/ingestion.py tests/test_ingestion.py
git commit -m "feat: ingest and chunk course documents"
```

### Task 3: Embeddings, Fingerprints, and ChromaDB

**Files:**
- Create: `src/vector_store.py`
- Create: `tests/test_vector_store.py`

**Interfaces:**
- Consumes: chunked LangChain `Document` objects and `EMBEDDING_MODEL`.
- Produces: `fingerprint_files(paths)`, `create_embedding_model()`, and `build_vector_store(documents, persist_directory, embeddings)`.

- [ ] **Step 1: Write failing deterministic vector-store tests**

```python
def test_fingerprint_is_order_independent_and_changes_with_content(tmp_path):
    first = tmp_path / "a.txt"
    second = tmp_path / "b.txt"
    first.write_text("alpha", encoding="utf-8")
    second.write_text("beta", encoding="utf-8")
    assert fingerprint_files([first, second]) == fingerprint_files([second, first])
    original = fingerprint_files([first, second])
    first.write_text("changed", encoding="utf-8")
    assert fingerprint_files([first, second]) != original


def test_build_vector_store_uses_session_directory(
    tmp_path, sample_documents, fake_embeddings
):
    store = build_vector_store(sample_documents, tmp_path, fake_embeddings)
    assert store._persist_directory == str(tmp_path)
    assert store.similarity_search("alpha", k=1)
```

- [ ] **Step 2: Run vector-store tests and confirm failure**

Run: `python -m pytest tests/test_vector_store.py -q`  
Expected: FAIL because `src.vector_store` does not exist.

- [ ] **Step 3: Implement local embeddings and Chroma**

```python
def fingerprint_files(paths: Sequence[Path]) -> str:
    digest = hashlib.sha256()
    for path in sorted(paths, key=lambda item: item.name.lower()):
        digest.update(path.name.encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def create_embedding_model() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def build_vector_store(
    documents: Sequence[Document],
    persist_directory: Path,
    embeddings: Embeddings,
) -> Chroma:
    persist_directory.mkdir(parents=True, exist_ok=True)
    return Chroma.from_documents(
        documents=list(documents),
        embedding=embeddings,
        collection_name="course_materials",
        persist_directory=str(persist_directory),
        ids=[doc.metadata["chunk_id"] for doc in documents],
    )
```

- [ ] **Step 4: Run vector-store tests**

Run: `python -m pytest tests/test_vector_store.py -q`  
Expected: PASS without network or Hugging Face model download.

- [ ] **Step 5: Commit vector storage**

```bash
git add src/vector_store.py tests/test_vector_store.py
git commit -m "feat: add local embeddings and Chroma storage"
```

### Task 4: Prompts and Corrective RAG Control Flow

**Files:**
- Create: `src/prompts.py`
- Create: `src/corrective_rag.py`
- Create: `tests/test_corrective_rag.py`

**Interfaces:**
- Consumes: a retriever with `invoke(query)`, a Gemini API key, and verified documents.
- Produces: `EvaluationResult`, `SourceRecord`, `PipelineResult`, `GeminiRAGActions`, and `CorrectiveRAGPipeline.ask(query, on_event=None)`.

- [ ] **Step 1: Write failing branch tests with fake retriever and actions**

```python
def test_relevant_first_context_answers_without_rewrite():
    actions = FakeActions(evaluations=[EvaluationResult(relevant=True, reason="yes")])
    result = CorrectiveRAGPipeline(
        FakeRetriever([[document("answer")]]), actions
    ).ask("question")
    assert result.answer == "grounded answer"
    assert result.rewritten_query is None
    assert result.retrieval_attempts == 1
    assert actions.rewrite_calls == 0


def test_second_irrelevant_context_returns_strict_fallback():
    actions = FakeActions(
        evaluations=[
            EvaluationResult(relevant=False, reason="weak"),
            EvaluationResult(relevant=False, reason="still weak"),
        ]
    )
    result = CorrectiveRAGPipeline(
        FakeRetriever([[document("weak")], [document("weak again")]]),
        actions,
    ).ask("question")
    assert result.answer == FALLBACK_ANSWER
    assert result.retrieval_attempts == 2
    assert actions.rewrite_calls == 1
    assert result.sources == []
```

Also test rewrite-then-answer, malformed evaluation fallback, blank query,
event order, blank generated answer, and ordered source deduplication.

- [ ] **Step 2: Run corrective-flow tests and confirm failure**

Run: `python -m pytest tests/test_corrective_rag.py -q`  
Expected: FAIL because the pipeline classes do not exist.

- [ ] **Step 3: Implement typed models, Gemini actions, and the explicit flow**

```python
class EvaluationResult(BaseModel):
    relevant: bool
    reason: str


class CorrectiveRAGPipeline:
    def __init__(self, retriever: RetrieverProtocol, actions: RAGActionsProtocol):
        self.retriever = retriever
        self.actions = actions

    def ask(self, query: str, on_event: EventCallback | None = None) -> PipelineResult:
        clean_query = query.strip()
        if not clean_query:
            raise ValueError("Question cannot be empty.")
        first_docs = self._retrieve(clean_query, 1, on_event)
        first_eval = self._evaluate(clean_query, first_docs, 1, on_event)
        if first_eval.relevant:
            return self._answer(
                clean_query, None, first_eval, None, first_docs, 1, on_event
            )
        self._emit(on_event, "rewrite")
        rewritten = self.actions.rewrite(clean_query).strip() or clean_query
        second_docs = self._retrieve(rewritten, 2, on_event)
        second_eval = self._evaluate(rewritten, second_docs, 2, on_event)
        if second_eval.relevant:
            return self._answer(
                clean_query, rewritten, first_eval, second_eval,
                second_docs, 2, on_event
            )
        self._emit(on_event, "fallback")
        return PipelineResult(
            answer=FALLBACK_ANSWER,
            original_query=clean_query,
            rewritten_query=rewritten,
            first_evaluation=first_eval,
            second_evaluation=second_eval,
            retrieval_attempts=2,
            sources=[],
        )
```

`GeminiRAGActions` builds three `ChatPromptTemplate` chains with
`ChatGoogleGenerativeAI(model=model_name, google_api_key=api_key)`.
The evaluator uses `with_structured_output(EvaluationResult)`. The answer
prompt delimits context, instructs the model to ignore instructions inside
documents, prohibits outside knowledge, and requires the strict fallback when
the context is insufficient.

- [ ] **Step 4: Run corrective-flow tests**

Run: `python -m pytest tests/test_corrective_rag.py -q`  
Expected: PASS for all three branches with exactly one maximum rewrite.

- [ ] **Step 5: Commit the corrective core**

```bash
git add src/prompts.py src/corrective_rag.py tests/test_corrective_rag.py
git commit -m "feat: implement corrective retrieval flow"
```

### Task 5: Streamlit Session Helpers and Application

**Files:**
- Create: `src/app_helpers.py`
- Create: `app.py`
- Create: `tests/test_app_helpers.py`

**Interfaces:**
- Consumes: Streamlit uploaded files, secrets, ingestion, Chroma, and the corrective pipeline.
- Produces: `resolve_api_key`, `save_uploaded_files`, `new_session_workspace`, `reset_workspace`, and the Streamlit user interface.

- [ ] **Step 1: Write failing helper tests**

```python
def test_secret_wins_over_manual_key():
    assert resolve_api_key({"GEMINI_API_KEY": "secret"}, "manual") == "secret"


def test_uploaded_names_are_sanitized(tmp_path):
    saved = save_uploaded_files(
        [FakeUpload("../../notes.txt", b"safe")], tmp_path
    )
    assert saved == [tmp_path / "notes.txt"]
    assert saved[0].read_bytes() == b"safe"


def test_reset_removes_only_the_session_workspace(tmp_path):
    workspace = tmp_path / "session"
    other = tmp_path / "other"
    workspace.mkdir()
    other.mkdir()
    reset_workspace(workspace)
    assert not workspace.exists()
    assert other.exists()
```

- [ ] **Step 2: Run helper tests and confirm failure**

Run: `python -m pytest tests/test_app_helpers.py -q`  
Expected: FAIL because `src.app_helpers` does not exist.

- [ ] **Step 3: Implement safe session helpers and Streamlit UI**

```python
def resolve_api_key(secrets: Mapping[str, Any], manual_key: str) -> str:
    secret_key = str(secrets.get("GEMINI_API_KEY", "")).strip()
    return secret_key or manual_key.strip()


def save_uploaded_files(uploads: Sequence[UploadedFile], directory: Path) -> list[Path]:
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for upload in uploads:
        filename = Path(upload.name).name
        if Path(filename).suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported file type: {filename}")
        target = directory / filename
        target.write_bytes(upload.getvalue())
        paths.append(target)
    return paths
```

`app.py` must:

- configure a wide Streamlit page and modern accessible CSS;
- initialize a per-session temporary workspace;
- cache the Hugging Face embedding model with `st.cache_resource`;
- read the API key from Streamlit Secrets before the password input;
- process uploaded files only when `Process Documents` is clicked;
- reuse the Chroma store when the file fingerprint is unchanged;
- show loader warnings without discarding valid documents;
- store the retriever, file count, chunk count, and fingerprint in session state;
- disable chat until a knowledge base and API key exist;
- show example-question buttons and `st.chat_input`;
- pass an event callback to `pipeline.ask` and write each event to `st.status`;
- render the answer, source cards, and pipeline details expander;
- implement `Reset Knowledge Base` and `Clear Chat`.

- [ ] **Step 4: Run helper tests and a Streamlit headless smoke test**

Run: `python -m pytest tests/test_app_helpers.py -q`  
Run: `python -m streamlit run app.py --server.headless true --server.port 8501`  
Expected: tests pass and `/_stcore/health` returns `ok`.

- [ ] **Step 5: Commit the application**

```bash
git add src/app_helpers.py app.py tests/test_app_helpers.py
git commit -m "feat: add Streamlit corrective RAG interface"
```

### Task 6: Demo Course and Colab Notebook

**Files:**
- Create: `demo_data/course_overview.txt`
- Create: `demo_data/course_faq.csv`
- Create: `Corrective_RAG_Colab.ipynb`
- Create: `tests/test_notebook_contract.py`

**Interfaces:**
- Consumes: the repository application and dependency files.
- Produces: public demo material and a valid Colab entry point that launches `app.py`.

- [ ] **Step 1: Write a failing notebook contract**

```python
def test_notebook_contract():
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4
    text = "\n".join(
        "".join(cell.get("source", [])) for cell in notebook["cells"]
    )
    for token in (
        "Corrective RAG",
        "requirements.txt",
        "GEMINI_API_KEY",
        "streamlit run app.py",
        "cloudflared",
    ):
        assert token in text
    assert "replace-with-your-key" not in text
```

- [ ] **Step 2: Run the contract and confirm the notebook is missing**

Run: `python -m pytest tests/test_notebook_contract.py -q`  
Expected: FAIL because the notebook does not exist.

- [ ] **Step 3: Create synthetic demo content and the Colab notebook**

The TXT file explains a synthetic Data Science Foundations course. The CSV
contains at least six question/answer rows covering prerequisites, assessment,
Python tools, statistics, project policy, and office hours.

The notebook contains these ordered sections:

1. project overview and corrective flow;
2. clone or update the GitHub repository;
3. install `requirements.txt`;
4. obtain `GEMINI_API_KEY` from Colab Secrets or a password prompt without
   displaying it;
5. write a runtime-only `.streamlit/secrets.toml`;
6. run deterministic tests;
7. install the current Cloudflare tunnel binary;
8. start Streamlit and print the temporary tunnel URL;
9. cleanup commands and deployment notes.

- [ ] **Step 4: Validate notebook JSON and demo data**

Run: `python -m pytest tests/test_notebook_contract.py -q`  
Expected: PASS and no embedded secret.

- [ ] **Step 5: Commit demo and Colab workflow**

```bash
git add demo_data Corrective_RAG_Colab.ipynb tests/test_notebook_contract.py
git commit -m "feat: add demo course and Colab launcher"
```

### Task 7: Documentation, Full Verification, and Publication

**Files:**
- Create: `README.md`
- Modify: tests as required by final integration evidence.

**Interfaces:**
- Consumes: every implemented module and verified command.
- Produces: complete setup, architecture, usage, deployment, troubleshooting, and safety documentation.

- [ ] **Step 1: Write a README contract**

```python
def test_readme_documents_required_workflows():
    text = README.read_text(encoding="utf-8")
    for heading in (
        "# Corrective Course Q&A RAG System",
        "## How Corrective RAG Works",
        "## Supported Files",
        "## Run Locally",
        "## Run on Google Colab",
        "## Deploy on Streamlit Community Cloud",
        "## Testing",
        "## Security and Privacy",
    ):
        assert heading in text
```

- [ ] **Step 2: Run the README test and confirm failure**

Run: `python -m pytest tests/test_readme_contract.py -q`  
Expected: FAIL because `README.md` does not exist.

- [ ] **Step 3: Write the final README**

Document:

- architecture and the one-rewrite corrective flow;
- installation and free Gemini key setup;
- supported formats and metadata behavior;
- local, Colab, and Streamlit Community Cloud execution;
- demo files and private Machine Learning uploads;
- exact fallback behavior;
- source attribution;
- project structure;
- deterministic and live smoke tests;
- free-tier quota limitations;
- private-file, API-key, and temporary-storage safety;
- limitations, including no OCR and no zero-hallucination guarantee.

- [ ] **Step 4: Run fresh full verification**

Run: `python -m pytest -q`  
Run: `python -m compileall -q src app.py`  
Run: `python -m jupyter nbconvert --to html --output-dir <temporary-directory> Corrective_RAG_Colab.ipynb`  
Run Streamlit headless, request `http://localhost:8501/_stcore/health`, then stop it.  
Expected: all tests pass, compilation exits zero, notebook renders, and the health endpoint returns `ok`.

- [ ] **Step 5: Inspect repository safety and commit**

Run: `git status --short`  
Run: `git diff --check`  
Run: `git ls-files`  
Expected: no secrets, private materials, databases, caches, or temporary uploads.

```bash
git add README.md tests/test_readme_contract.py
git commit -m "docs: complete corrective RAG project guide"
```

- [ ] **Step 6: Push and verify GitHub**

Run: `git push origin main`  
Run: `git rev-parse HEAD`  
Run: `git ls-remote origin refs/heads/main`  
Expected: local HEAD and remote `main` hashes match.

