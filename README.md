# YouTube Playlist RAG

Hey! This is a project I built to turn any YouTube playlist (like a lecture series or a course) into an interactive Q&A assistant. It downloads the audio, runs speech-to-text locally, and sets up a hybrid vector search with reranking so you can search through hours of videos and get exact timestamps.

---

## What's inside the repo?

- `download_playlist.py` - Grabs the audio from your target YouTube playlist.
- `transcribe.py` - Transcribes the audio locally using `faster-whisper`.
- `make.py` - Chunks the transcribed segments.
- `chunk_and_index.py` - Chunks up the transcripts and pushes them into a local Qdrant database using dense + sparse embeddings.
- `app.py` - The Gradio web interface where you actually ask questions and see the video embed pop up at the right timestamp.

---

## Hardware Requirements

Since it runs transcription and cross-encoder reranking locally, here's roughly what you need depending on your setup:

| Setup | CPU | GPU | RAM / VRAM | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **Basic (CPU only)** | i5 / Ryzen 5 | None (Integrated) | 8GB+ | Works fine, but transcription and embedding will take a bit longer. |
| **Good (Entry GPU)** | i5 / Ryzen 5 | RTX 3050 / 4050 | 16GB | Sweet spot for smooth local inference. |
| **Fast (Ideal)** | i7 / Ryzen 7+ | RTX 3060 / 4060+ | 16GB+ | Blazing fast transcription and instant reranking responses. |

---

## Getting Started

### 1. Clone & Install dependencies

```bash
git clone https://github.com/ark-coded/revision.git
cd revision

# Set up virtual environment
python -m venv .venv
.venv\Scripts\activate  # On Windows
# source .venv/bin/activate  # On Mac/Linux

pip install -r requirements.txt
```

### 2. Set up your API key

Create a `.env` file in the root folder and add your Groq API key:

```env
GROQ_API_KEY=your_groq_api_key_here
```

---

## How to run it

Just follow these steps in order:

1. **Download audio from your playlist:**
   ```bash
   python download_playlist.py
   ```
2. **Transcribe everything:**
   ```bash
   python transcribe.py
   ```
3. **Chunk the transcripts:**
   ```bash
   python make.py
   ```
4. **Build the search index:**
   ```bash
   python chunk_and_index.py
   ```
5. **Fire up the web UI:**
   ```bash
   python app.py
   ```

Open up the localhost link shown in your terminal, type in whatever question you have (English or Hinglish), and it’ll give you the exact timestamped answers along with the video player.
