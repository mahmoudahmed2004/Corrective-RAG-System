# ChatGPT-Style Streamlit UI Design

## Goal

Redesign the Corrective RAG Streamlit interface into a focused chat experience
inspired by ChatGPT. The redesign must make the application easier to use while
preserving the existing ingestion, retrieval, correction, answer generation,
source attribution, session state, and Gemini configuration behavior.

## Selected Direction

The approved direction is **Option A: Clean ChatGPT Experience**.

The interface will prioritize the conversation. Technical RAG details will
remain available on demand instead of occupying permanent screen space.

## Application Shell

### Sidebar

Use a compact dark sidebar similar to ChatGPT's navigation:

- project identity and a prominent **New chat** action;
- file uploader for PDF, DOCX, TXT, and CSV course materials;
- concise knowledge-base status showing indexed files and chunks;
- document processing action and clear success, warning, and error feedback;
- **Reset knowledge base** and **Clear chat** actions near the bottom;
- no Gemini API key input;
- no prominent model field in the normal chat workflow.

The sidebar must remain collapsible and usable on narrow screens. Existing file
processing and reset behavior must not change.

### Main Chat Area

Use a calm light surface with a narrow, readable conversation column:

- a minimal top bar with the assistant name and a small grounded-answer label;
- an empty state centered vertically when no conversation exists;
- the empty state contains a simple assistant mark, the heading
  **How can I help with your course?**, a short explanation, and example prompt
  cards;
- a fixed rounded composer at the bottom with a clear send action;
- enough bottom padding so messages never sit behind the composer.

The existing Streamlit toolbar and deployment chrome remain hidden without
hiding the sidebar collapse control.

## Conversation Design

- User questions appear in a subtle light-gray rounded bubble aligned toward
  the end of the row.
- Assistant answers appear directly on the page without a large enclosing
  bubble, using an assistant icon and comfortable reading width.
- Arabic and English text use `unicode-bidi: plaintext` and start alignment so
  mixed-language questions remain readable.
- Loading uses a compact inline status that reports the current stage without
  dominating the conversation.
- Completed answers stay visible after the status container collapses.

## Sources and Corrective Trace

- Sources appear immediately below the answer as compact cards or chips.
- Each source shows the filename plus page, row, or paragraph metadata when
  available.
- Corrective retrieval details stay inside a collapsed **Pipeline details**
  expander.
- The expander continues to show the original query, evaluation decisions,
  rewritten query when used, and retrieval count.

This keeps the default interface simple while preserving the project's main
technical value for demos and assessment.

## Application States

### No Knowledge Base

The composer is disabled and explains that course files must be processed.
Example prompts may populate the composer, but they must not bypass readiness
checks.

### Missing Gemini Secret

Show one concise sidebar warning directing the developer to
`.streamlit/secrets.toml`. Do not expose a key input in the UI.

### Processing

Show clear progress while documents are extracted, chunked, embedded, and
indexed. Keep the existing safeguards for empty, unsupported, duplicate, or
partially invalid uploads.

### Retrieval or API Failure

Display a readable assistant-side error without losing the indexed knowledge
base or earlier messages.

## Visual System

- Sidebar: near-black `#171717` with soft neutral borders.
- Main background: white or very light neutral.
- Primary accent: green close to `#10A37F`, used sparingly for the assistant
  mark, active states, focus rings, and send action.
- Typography: system sans-serif for fast loading and a familiar product feel.
- Corners: rounded but restrained; the composer is the most prominent rounded
  surface.
- Shadows: subtle and limited to the composer and floating interactive states.
- Motion: short hover and focus transitions, disabled when reduced motion is
  requested.

The result should feel inspired by ChatGPT without copying logos, product names,
or branded assets.

## Responsive Behavior

- Desktop uses the dark sidebar and centered chat column.
- On tablet and mobile, the sidebar collapses and the chat uses the full width.
- Example cards stack or wrap without horizontal overflow.
- Source cards and long filenames wrap safely.
- The fixed composer remains reachable above the viewport edge.

## Implementation Boundaries

The redesign may reorganize Streamlit rendering helpers and scoped CSS in
`app.py`, plus the native theme in `.streamlit/config.toml`. It must not alter:

- document extraction or chunking;
- Hugging Face embeddings or ChromaDB behavior;
- corrective retrieval decisions or rewrite limits;
- Gemini prompts or model calls;
- source attribution rules;
- temporary workspace security.

Existing unrelated working-tree changes and user files must be preserved.

## Verification

Implementation is complete only when:

1. automated tests confirm the ChatGPT-style shell, secret-only configuration,
   source display, pipeline expander, and chat controls;
2. the full existing test suite passes;
3. the application is tested live with demo documents;
4. an English and an Arabic question both remain readable;
5. the empty state, processing state, completed answer, sources, errors, and
   responsive layout are visually inspected;
6. the local application is left running on its normal Streamlit URL.
