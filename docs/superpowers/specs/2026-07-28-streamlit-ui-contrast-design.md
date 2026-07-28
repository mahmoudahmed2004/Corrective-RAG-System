# Streamlit UI Contrast and Secret-Only Key Design

**Date:** 2026-07-28
**Status:** Approved design, awaiting written-spec review

## Context

The application uses a light paper-like main canvas beside a dark knowledge
sidebar. Streamlit's active theme still supplies dark default surfaces for
secondary buttons, chat controls, and status widgets. The resulting dark text on
dark backgrounds makes example questions, Arabic chat text, and corrective
pipeline events difficult to read. The built-in Streamlit toolbar also occupies
an empty dark strip and exposes a Deploy control that is not useful inside this
course application.

The Gemini API key is already configured through
`.streamlit/secrets.toml`. Displaying a disabled API-key field therefore adds
visual noise and suggests that students need to manage the credential through
the interface.

## Goals

- Make every interactive label and message readable at desktop and narrow
  viewport widths.
- Remove the Gemini API-key input from the interface while continuing to read
  `GEMINI_API_KEY` from Streamlit Secrets.
- Hide Streamlit's toolbar, Deploy control, main menu, decoration, and unused
  header strip.
- Preserve the existing verified-study-desk identity and corrective decision
  rail.
- Improve long uploaded filenames, example-question buttons, corrective status,
  chat messages, and the fixed chat composer.
- Keep keyboard focus visible and preserve reduced-motion support.

## Non-Goals

- No changes to ingestion, chunking, embeddings, ChromaDB, retrieval, Gemini
  prompts, source attribution, or the one-rewrite corrective flow.
- No custom JavaScript components and no replacement of Streamlit's uploader or
  chat widgets.
- No new theme framework and no redesign of the application's information
  architecture.
- The Gemini model selector remains available.

## Visual Direction

The application remains a quiet study desk with one structural signature: the
ordered Retrieve → Verify → Correct → Answer rail.

| Token | Value | Use |
| --- | --- | --- |
| Paper | `#F4F7FB` | Main application and chat dock |
| Surface | `#FFFFFF` | Cards, controls, status, and uploader surfaces |
| Ink | `#172033` | Primary text on light surfaces |
| Muted | `#65718A` | Supporting and placeholder text |
| Cobalt | `#3157D5` | Focus, selected actions, and process rail |
| Sidebar | `#121B2F` | Knowledge controls |
| Sidebar surface | `#202A40` | Uploaded files and secondary sidebar buttons |
| Teal | `#0F8B8D` | Verified/source accents |
| Action red | `#E5484D` | Primary Process documents action only |

Space Grotesk remains the display face, Source Sans 3 the interface/body face,
and IBM Plex Mono the pipeline/data face.

## Component Design

### Streamlit chrome

Hide the toolbar, Deploy control, main menu, decoration, and the empty header
background. The sidebar collapse/expand affordance must remain usable. Removing
the header must also remove its unused vertical space so the hero starts near
the top of the canvas.

### Sidebar and uploaded files

- Use a stable width of 320 pixels on desktop.
- Keep white sidebar labels on the dark background.
- Render uploaded-file rows on the lighter sidebar surface with clear filename,
  size, and remove-icon contrast.
- Allow long filenames to use up to two readable lines instead of clipping their
  meaningful suffix.
- Keep Process documents visually dominant in action red.
- Keep Reset knowledge base and Clear chat secondary with a visible border and
  white text.

### Gemini configuration

Remove the Gemini API-key password input and its help affordance completely.
Resolve the key only from `st.secrets`.

If `GEMINI_API_KEY` is missing:

- show a compact sidebar warning explaining that the secret must be added to
  `.streamlit/secrets.toml`;
- keep processing available because indexing is local;
- disable asking questions until the secret exists;
- do not reveal an alternative manual key input.

The Gemini model input remains visible so a compatible model can be selected.

### Example questions

Example buttons use white surfaces, ink text, a light blue-grey border, and a
small cobalt hover/focus treatment. Text may wrap to two lines and remains
centered and readable. These rules apply only to the main question buttons and
must not override the sidebar primary action.

### Corrective status and chat messages

- Status containers use a white surface with ink labels and muted event lines.
- User and assistant messages have explicit foreground colors rather than
  inheriting Streamlit's active theme.
- Arabic and English text use `unicode-bidi: plaintext` and `text-align: start`
  so direction follows the first strong character.
- Source cards remain white and keep teal source labels.
- The collapsed completed status remains visible above the answer without
  containing or hiding the answer.

### Chat composer

Replace the dark footer appearance with a paper-colored dock separated by a
light border. The input is white with ink text and a readable muted placeholder.
The send button uses cobalt with a white icon when enabled and a clearly muted
state when disabled. Focus uses the existing three-pixel cobalt ring.

## Responsive Behavior

- Desktop keeps the 320-pixel knowledge sidebar and three example columns.
- At narrow widths the example buttons stack, the hero rail wraps, and the
  sidebar continues to use Streamlit's collapsible behavior.
- The fixed chat dock stays within the content width and does not cover the last
  chat message.

## Testing and Acceptance

1. Add a failing application contract proving that no `Gemini API key` input is
   rendered and that missing-secret guidance replaces it.
2. Add a failing style contract for the semantic UI regions: Streamlit chrome,
   main buttons, uploader rows, status widget, chat messages, and chat input.
3. Implement the secret-only key behavior and scoped CSS.
4. Run the full Pytest suite and Python compilation.
5. Start the live Streamlit app with the ignored local secret, upload the demo
   TXT and CSV files, process them, and ask an English question.
6. Verify visually at desktop width that:
   - the toolbar/Deploy strip is absent;
   - the API-key field is absent;
   - filenames, example buttons, status events, and chat input are readable;
   - the final answer and sources remain outside the completed status panel.
7. Enter an Arabic question and verify that the composer and rendered user
   message follow RTL direction without reducing contrast.
8. Confirm `.streamlit/secrets.toml` remains ignored and untracked.

## Completion Criteria

The two supplied problem screenshots can no longer be reproduced: all circled
controls have readable contrast or are intentionally removed, the key is
secret-only, the application flow is unchanged, tests pass, and the local
browser smoke test completes with visible answer and source attribution.
