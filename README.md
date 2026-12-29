# VidSeek – RAG-Powered Video Search & Analysis

VidSeek is a Retrieval-Augmented Generation (RAG) system that enables semantic search and question answering over video content. It processes video audio into timestamped transcripts, retrieves relevant segments using vector similarity search, and generates context-grounded responses using large language models.

## Key Features

- **Video Transcription:** Extracts audio and generates timestamped transcripts using OpenAI Whisper.
- **Semantic Chunking:** Organizes transcripts into searchable segments while preserving timestamp information.
- **Vector Search:** Uses Hugging Face sentence embeddings and FAISS for efficient semantic retrieval.
- **Context-Grounded Q&A:** Integrates Gemma 2B with LangChain to answer natural-language queries using retrieved video context.
- **Timestamp-Based Retrieval:** Identifies relevant video segments, enabling users to navigate directly to specific portions of the content.
- **Video Summarization:** Generates concise summaries and insights from video transcripts.

## Architecture

```text
             Video Input
                  |
                  v
          Audio Extraction
                  |
                  v
       Whisper Transcription
                  |
                  v
      Timestamped Transcripts
                  |
                  v
          Semantic Chunking
                  |
                  v
       Hugging Face Embeddings
                  |
                  v
           FAISS Index
                  |
                  v
          User Query
                  |
                  v
        Semantic Retrieval
                  |
                  v
       Relevant Video Context
                  |
                  v
          Gemma 2B + LangChain
                  |
                  v
       Grounded Answer / Summary
```

## Tech Stack

| Component | Technologies |
|---|---|
| Language | Python |
| Speech Recognition | OpenAI Whisper |
| Embeddings | Hugging Face |
| Vector Database | FAISS |
| LLM | Gemma 2B |
| Orchestration | LangChain |
| Development | Jupyter Notebook |

## Project Structure

```text
VidSeek/
├── RAG - General Video Project.ipynb
├── RAG - Youtube video Project.ipynb
├── RAG - Youtube video Project.py
├── RAG-General Video Project.py
└── README.md
```

## Use Cases

- Search for specific information within long videos.
- Ask questions about video content using natural language.
- Retrieve relevant segments with timestamps.
- Generate concise summaries of video content.
- Explore educational lectures, tutorials, and YouTube videos.

## Getting Started

Clone the repository:

```bash
git clone https://github.com/praveenkanchari/VidSeek.git
cd VidSeek
```

Install the required dependencies:

```bash
pip install openai-whisper langchain faiss-cpu sentence-transformers transformers
```

For YouTube video processing, install the relevant audio/video extraction dependencies used in the notebooks.

Run the notebooks:

```bash
jupyter notebook
```

Choose either the general video or YouTube video notebook to explore the pipeline.

## Future Improvements

- Support video frame extraction and visual embeddings.
- Enable multimodal retrieval across audio, transcripts, and video frames.
- Add a web interface for interactive video search.
- Improve retrieval through reranking and metadata filtering.

---

**VidSeek** – Making video content searchable through semantic retrieval and generative AI.
