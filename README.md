# AI Meeting Assistant

A command-line meeting assistant that turns a YouTube video or local audio/video file into a transcript, summary, action items, decisions, and open questions. It also provides a transcript-grounded chat experience using retrieval-augmented generation (RAG).

## What it does

1. Accepts a YouTube URL or a local media file.
2. Downloads YouTube audio, or converts local media to WAV, then splits the audio into 10-minute chunks.
3. Transcribes each chunk with local Whisper for English or Sarvam AI's batch speech-to-text API for Hinglish. Hinglish selection uses Sarvam's `translate` mode, so returned text is translated.
4. Uses Mistral to generate a short title and a map-then-combine meeting summary.
5. Uses Google Gemini to extract action items (including owner and deadline where available), key decisions, and unresolved questions.
6. Builds a local Chroma vector store from transcript chunks, retrieves the four most similar chunks per query, and asks Gemini to answer using only that context.

## Project structure

```text
.
├── main.py                 # CLI entry point and end-to-end pipeline
├── core/
│   ├── transcriber.py      # Whisper and Sarvam batch transcription
│   ├── summarize.py        # Mistral title and summary generation
│   ├── extractor.py        # Gemini extraction of meeting details
│   ├── rag_engine.py       # Gemini RAG question-answering chain
│   └── vector_store.py     # Transcript chunking, embeddings, and Chroma
├── utils/
│   └── audio_processor.py  # Download, convert, and chunk media
├── requirements.txt
└── .env                    # Local API keys (create this; do not commit it)
```

## Requirements

- Python 3.10 or newer
- FFmpeg installed and available on `PATH` (used by `pydub` and `yt-dlp`)
- A Mistral API key for title and summary generation
- A Gemini API key for extraction and RAG chat
- A Sarvam API key only when using Hinglish transcription
- Sufficient local storage and memory for Whisper, PyTorch, and the embedding model

## Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```

Create a `.env` file in the project root:

```dotenv
MISTRAL_API_KEY=your_mistral_api_key
GEMINI_API_KEY=your_google_gemini_api_key
GOOGLE_API_KEY=your_google_gemini_api_key
SARVAM_API_KEY=your_sarvam_api_key
# Optional: Whisper model name (defaults to small)
WHISPER_MODEL=small
# Optional: Sarvam model (defaults to saaras:v3)
SARVAM_STT_MODEL=saaras:v3
```

The code currently reads `GEMINI_API_KEY` in `core/extractor.py` and `GOOGLE_API_KEY` in `core/rag_engine.py`, so set both names to the same Gemini key. `python-dotenv` loads `.env` when `main.py` starts.

## Run

```bash
python main.py
```

Enter a YouTube URL or a path to a local audio/video file, then choose `english` or `hinglish`. After processing, the CLI prints the generated title, summary, action items, decisions, and open questions, then starts an interactive Q&A session. Enter `exit`, `quit`, or `q` to leave chat.

You can also call the pipeline from Python:

```python
from main import run_pipeline
from core.rag_engine import ask_question

result = run_pipeline("/path/to/meeting.mp4", language="english")
print(result["summary"])
print(ask_question(result["rag_chain"], "What deadlines were discussed?"))
```

`run_pipeline` returns a dictionary with `title`, `transcript`, `summary`, `action_items`, `key_decisions`, `open_questions`, and `rag_chain`.

## Data and processing notes

- Local media is converted to mono 16 kHz WAV before being split into 10-minute chunks. YouTube audio is downloaded under `downloads/` and extracted as WAV.
- Whisper runs locally; Sarvam, Mistral, and Gemini calls require network access and their respective credentials.
- The RAG pipeline embeds transcript sections using `all-MiniLM-L6-v2` on CPU and persists Chroma data under `vector_db/`.
- Sarvam batch jobs accept up to 20 chunks each. Their downloaded result JSON files are stored under `sarvam_outputs/`.
- The generated outputs are printed in the CLI; the current `main.py` does not include a web/Streamlit interface or export workflow.

## Current implementation details

- Summary generation splits transcripts into 3,000-character chunks with 200-character overlap, summarizes each chunk, then combines the partial summaries.
- RAG indexing splits the transcript into 500-character chunks with 50-character overlap and retrieves the top four chunks for each question.
- `load_rag_chain()` is available for reconnecting to a persisted vector store, although its current retriever construction does not pass the loaded store explicitly. The primary CLI flow builds and uses a fresh store for the current transcript.