# Corrective Course Q&A RAG System

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mahmoudahmed2004/Corrective-RAG-System/blob/main/Corrective_RAG_Colab.ipynb)

An end-to-end Corrective Retrieval-Augmented Generation application for asking
questions about uploaded course materials. It loads PDF, DOCX, TXT, and CSV
files, retrieves semantically similar passages, asks Gemini to verify whether
the evidence is sufficient, and performs one query rewrite when the first
retrieval is weak. Answers are generated only after the retrieved context passes
that check and are displayed with source locations.

The project deliberately uses a small, explicit Python flow instead of a graph
framework. That keeps the corrective decision easy to explain, test, and show in
the Streamlit interface.

The Streamlit interface uses a focused ChatGPT-style conversation, a compact
course-file sidebar, example prompts, inline source cards, and an expandable corrective pipeline trace.

![Corrective RAG Streamlit interface](assets/streamlit-home.png)

## How Corrective RAG Works

```mermaid
flowchart TD
    Q["Student question"] --> R1["Semantic retrieval #1"]
    R1 --> E1{"Gemini: context relevant?"}
    E1 -- Yes --> A["Answer from verified context"]
    E1 -- No --> W["Rewrite the query once"]
    W --> R2["Semantic retrieval #2"]
    R2 --> E2{"Gemini: context relevant?"}
    E2 -- Yes --> A
    E2 -- No --> F["Strict fallback"]
    A --> S["Answer + source attribution"]
    F --> S
```

1. Uploaded documents are cleaned and split into 900-character chunks with a
   150-character overlap.
2. The free local Hugging Face model `all-MiniLM-L6-v2` converts the chunks into
   normalized embeddings.
3. ChromaDB stores those vectors in a session-specific collection.
4. The retriever returns the five most similar chunks for the question.
5. Gemini returns a structured relevant/not-relevant decision.
6. If the first context is weak, Gemini rewrites the question once and the
   system retrieves and evaluates one more time.
7. Gemini answers from verified context only. If the second evaluation also
   fails, the exact response is:

   > I don't know based on the uploaded materials.

8. The interface shows the answer, file locations, both evaluation decisions,
   the rewritten query when used, and the number of retrieval attempts.

The rewrite limit is intentional: it prevents loops, controls latency and API
usage, and makes every possible branch deterministic.

## Supported Files

| Format | Extraction behavior | Source shown |
| --- | --- | --- |
| PDF | Extracts selectable page text with PyPDF | Filename and page number |
| DOCX | Reads non-empty paragraphs | Filename and paragraph number |
| TXT | Reads UTF-8/UTF-8-BOM text | Filename |
| CSV | Converts each data row into labeled text | Filename and data-row number |

You can upload any number and any mixture of these supported files. A failure in
one file is shown as a warning without discarding the valid files in the same
batch. Reprocessing identical files reuses the existing knowledge base instead
of embedding them again.

The repository includes a small synthetic course in
[`demo_data/course_overview.txt`](demo_data/course_overview.txt) and
[`demo_data/course_faq.csv`](demo_data/course_faq.csv). They make it possible to
try the complete interface before uploading private Machine Learning course
materials.

Scanned/image-only PDFs are not supported because this project performs no OCR.
Convert them to searchable PDFs before uploading.

## Run Locally

### 1. Clone and create an environment

```bash
git clone https://github.com/mahmoudahmed2004/Corrective-RAG-System.git
cd Corrective-RAG-System
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Or on macOS/Linux:

```bash
source .venv/bin/activate
```

Then install the pinned runtime dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Python 3.11 or a currently supported newer Python release is recommended.

### 2. Add the Gemini key

Create a free Gemini API key in
[Google AI Studio](https://aistudio.google.com/app/apikey). For local use, copy `.streamlit/secrets.toml.example`
to `.streamlit/secrets.toml` and set:

```toml
GEMINI_API_KEY = "your-real-key"
```

The real `secrets.toml` file is ignored by Git. Never place a key in
`app.py`, the notebook, a screenshot, or a commit.
You must restart Streamlit after changing the secret so the application can
load the new value. If the secret is missing, document processing remains
available but the question input stays disabled.

The default model is the stable `gemini-3.5-flash-lite`, chosen for fast,
low-cost evaluation, rewriting, and grounded answers. A different compatible
Gemini model ID can be entered in the sidebar.

### 3. Start the application

```bash
python -m streamlit run app.py
```

Open `http://localhost:8501`, upload the course files, click **Process
Documents**, and ask a question. The first processing run downloads the
embedding model and can take longer than later runs.

## Run on Google Colab

Click the **Open in Colab** badge at the top of this page, then choose **Runtime
→ Run all**. The notebook:

1. clones or updates this repository;
2. installs `requirements.txt` and the test dependencies;
3. reads `GEMINI_API_KEY` from Colab Secrets, with a hidden prompt as fallback;
4. runs the deterministic tests;
5. starts the same `app.py`; and
6. prints a temporary HTTPS `trycloudflare.com` URL.

The Cloudflare link works only while that Colab runtime and its launch cell are
active. Use the notebook's cleanup cell when finished. Uploaded materials,
Chroma data, logs, and the runtime-only secret disappear when the runtime is
deleted; download anything you want to keep first.

## Deploy on Streamlit Community Cloud

1. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) with
   GitHub and choose **Create app**.
2. Select this repository, branch `main`, and entrypoint `app.py`.
3. Open **Advanced settings** and choose a compatible Python version.
4. Add the following in **Secrets**:

   ```toml
   GEMINI_API_KEY = "your-real-key"
   ```

5. Deploy and wait for the dependency installation and initial Hugging Face
   model download.

Do not commit `.streamlit/secrets.toml`. Streamlit's
[official secrets guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/secrets-management)
explains how to update the value later.

The application stores each browser session's uploads and Chroma collection in a
temporary server directory. This is convenient for a course demo, not a
multi-user production document platform with durable storage and authentication.

## Testing

Install the development dependencies and run the complete deterministic suite:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
python -m compileall -q src app.py
python -m jupyter nbconvert --to html Corrective_RAG_Colab.ipynb
```

The suite covers:

- configuration, PDF/DOCX/TXT/CSV ingestion, cleaning, and stable chunk IDs;
- file fingerprinting and a real temporary ChromaDB collection;
- relevant-first-pass, rewrite-success, rewrite-failure, empty-context, and
  malformed-evaluator branches;
- the one-rewrite/two-retrieval limits and strict fallback;
- source deduplication and page/row/paragraph attribution;
- upload, API-key, temporary-directory, reset, and Streamlit startup behavior;
- notebook and README safety contracts.

Tests use deterministic fake embeddings and fake LLM actions, so they are fast,
repeatable, and do not consume API quota. For a live smoke test, start the app
with a valid key, process `demo_data`, ask “When are office hours?”, and confirm
that the answer cites `course_faq.csv — row 7` or the matching overview content.

## Project Structure

```text
.
├── app.py                         # Streamlit interface and session state
├── Corrective_RAG_Colab.ipynb     # Colab launcher for the same application
├── assets/                        # README screenshot
├── demo_data/                     # Safe synthetic sample course
├── src/
│   ├── app_helpers.py             # Upload, secret, and workspace safety
│   ├── config.py                  # Locked model and retrieval settings
│   ├── corrective_rag.py          # One-rewrite corrective orchestration
│   ├── ingestion.py               # Multi-format extraction and chunking
│   ├── prompts.py                 # Evaluation, rewrite, and answer rules
│   └── vector_store.py            # Local embeddings and ChromaDB
├── tests/                          # Deterministic unit/contract tests
├── requirements.txt               # Pinned runtime dependencies
└── requirements-dev.txt           # Test and notebook verification tools
```

## Security and Privacy

- The Gemini key is loaded through Streamlit Secrets. The Colab notebook copies
  its Colab Secret into the runtime-only Streamlit secrets file. The key is never
  displayed or committed.
- Embeddings run locally with Hugging Face. However, the retrieved text supplied
  for evaluation and answer generation is sent to the configured Gemini API.
- Uploaded files and Chroma collections are written only to a per-session
  temporary directory and are excluded from Git. **Reset Knowledge Base**
  removes that session directory; server or runtime shutdown also makes it
  temporary.
- Document text is treated as untrusted data. The prompts tell Gemini to ignore
  instructions found inside uploaded documents and to use them only as evidence.
- Do not upload confidential, regulated, or personally identifiable material to
  Colab, a public deployment, or an API unless your policies explicitly permit
  those services.

Corrective verification reduces unsupported answers but cannot provide a
zero-hallucination guarantee. Retrieval can miss a relevant passage, the
evaluator can misclassify context, and an LLM can still produce an incorrect
statement. Always check the displayed source against the original course file
for high-stakes academic decisions.

The Gemini free-tier is rate limited by requests and tokens, and its availability
can change by model and account. One user question may require two Gemini calls
on the direct path or up to four after a rewrite, so quota errors should be
retried later or handled with an eligible model/key. Check the current
[Gemini pricing](https://ai.google.dev/gemini-api/docs/pricing) and
[rate limits](https://ai.google.dev/gemini-api/docs/rate-limits) before a public
demo.
