```python
# -*- coding: utf-8 -*-

"""
RAG Video Project
-----------------
Video -> Audio -> Whisper Transcription -> Chunking -> FAISS
-> Semantic Retrieval -> FLAN-T5 Answer/Summary
"""

# ============================================================
# INSTALLATION
# Run these separately in Google Colab if required:
# ============================================================
# !pip install sounddevice numpy
# !pip install faster-whisper ffmpeg-python sentence-transformers faiss-cpu transformers torch
# !apt update
# !apt install -y ffmpeg
# !pip install -U langchain langchain-community langchain-core langchain-text-splitters
# !pip install -U langchain-huggingface
# !pip install streamlit faster-whisper faiss-cpu sentence-transformers


# ============================================================
# IMPORTS
# ============================================================

import os
import shutil
import subprocess
from datetime import datetime

import faiss
import numpy as np

from faster_whisper import WhisperModel
from transformers import pipeline

from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings


# ============================================================
# OPTIONAL HUGGING FACE TOKEN
# ============================================================
# Do NOT put your Hugging Face token directly in this file.
#
# If a private Hugging Face model is used, set the token as an
# environment variable before running the program:
#
# os.environ["HF_TOKEN"] = "your_token"
#
# For the public models used below, a token is normally not
# required.


# ============================================================
# LANGUAGE MODEL
# ============================================================

llm = pipeline(
    "text2text-generation",
    model="google/flan-t5-base",
    max_new_tokens=200
)


# ============================================================
# RESET PREVIOUS DATA
# ============================================================

if os.path.exists("faiss_index"):
    shutil.rmtree("faiss_index")

print("✅ Old video data cleared")


# ============================================================
# PATHS
# ============================================================

VIDEO_PATH = "/content/Feature Construction _ Feature Splitting.mp4"


# ============================================================
# AUDIO EXTRACTION
# ============================================================

def extract_audio(video_path, audio_path):
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            video_path,
            "-ar",
            "16000",
            "-ac",
            "1",
            audio_path
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True
    )


def get_audio_path(video_path):
    name = os.path.splitext(os.path.basename(video_path))[0]
    name = name.replace(" ", "_")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    return f"audio_{name}_{timestamp}.wav"


# ============================================================
# WHISPER MODEL
# ============================================================

whisper_model = WhisperModel(
    "medium",
    compute_type="int8"
)


# ============================================================
# TRANSCRIPTION
# ============================================================

def transcribe_audio(audio_path):

    segments, info = whisper_model.transcribe(
        audio_path,
        language=None
    )

    transcript = []

    for segment in segments:

        transcript.append(
            {
                "text": segment.text.strip(),
                "start": segment.start,
                "end": segment.end
            }
        )

    return transcript


# ============================================================
# CHUNK TRANSCRIPT
# ============================================================

def chunk_transcript(transcript, chunk_size=3):

    chunks = []

    for i in range(0, len(transcript), chunk_size):

        group = transcript[i:i + chunk_size]

        if not group:
            continue

        text = " ".join(
            item["text"]
            for item in group
        )

        start = group[0]["start"]
        end = group[-1]["end"]

        chunks.append(
            {
                "text": text,
                "start": start,
                "end": end
            }
        )

    return chunks


# ============================================================
# EMBEDDING MODEL
# ============================================================

embedder = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# ============================================================
# BUILD FAISS INDEX
# ============================================================

def build_faiss_index(chunks):

    documents = [
        Document(
            page_content=chunk["text"],
            metadata={
                "start": chunk["start"],
                "end": chunk["end"]
            }
        )
        for chunk in chunks
    ]

    return FAISS.from_documents(
        documents,
        embedder
    )


# ============================================================
# PROCESS NEW VIDEO
# ============================================================

def process_new_video(video_path):

    audio_path = get_audio_path(video_path)

    print("🔊 Extracting audio...")

    extract_audio(
        video_path,
        audio_path
    )

    if not os.path.exists(audio_path):

        raise FileNotFoundError(
            f"Audio extraction failed: {audio_path}"
        )

    print("🗣️ Transcribing...")

    transcript = transcribe_audio(
        audio_path
    )

    print("🧩 Chunking...")

    chunks = chunk_transcript(
        transcript
    )

    print("📦 Building FAISS index...")

    index = build_faiss_index(
        chunks
    )

    return transcript, chunks, index


# ============================================================
# CHECK VIDEO
# ============================================================

if not os.path.exists(VIDEO_PATH):

    raise FileNotFoundError(
        f"Video not found: {VIDEO_PATH}"
    )


# ============================================================
# RUN PIPELINE
# ============================================================

transcript, chunks, index = process_new_video(
    VIDEO_PATH
)


# ============================================================
# DISPLAY TRANSCRIPT
# ============================================================

print("\n===== TRANSCRIPT =====\n")

print(transcript)


# ============================================================
# CREATE EMBEDDINGS
# ============================================================

texts = [
    chunk["text"]
    for chunk in chunks
]

embeddings = embedder.embed_documents(
    texts
)

embeddings = np.array(
    embeddings,
    dtype="float32"
)


# ============================================================
# CREATE FAISS INDEX
# ============================================================

dimension = embeddings.shape[1]

index = faiss.IndexFlatL2(
    dimension
)

index.add(
    embeddings
)


# ============================================================
# QUESTION ANSWERING / RETRIEVAL
# ============================================================

def ask_question(
    query,
    index,
    chunks,
    embedder,
    k=3,
    threshold=0.7
):

    query_embedding = embedder.embed_query(
        query
    )

    query_embedding = np.array(
        [query_embedding],
        dtype="float32"
    )

    distances, indices = index.search(
        query_embedding,
        k
    )

    results = []

    for distance, idx in zip(
        distances[0],
        indices[0]
    ):

        if idx < 0 or idx >= len(chunks):
            continue

        similarity = 1 / (1 + distance)

        if similarity >= threshold:

            results.append(
                {
                    "text": chunks[idx]["text"],
                    "start": chunks[idx]["start"],
                    "end": chunks[idx]["end"],
                    "similarity": similarity
                }
            )

    return results


# ============================================================
# GENERATE ANSWER
# ============================================================

def generate_answer(
    query,
    retrieved_chunks
):

    if not retrieved_chunks:
        return "No relevant information was found."

    context = "\n".join(
        chunk["text"]
        for chunk in retrieved_chunks
    )

    prompt = f"""
Answer the question using ONLY the context below.

Context:
{context}

Question:
{query}

Answer:
"""

    result = llm(
        prompt
    )

    return result[0]["generated_text"]


# ============================================================
# SUMMARIZE VIDEO
# ============================================================

def summarize_video(chunks):

    if not chunks:
        return "No transcript available."

    full_text = " ".join(
        chunk["text"]
        for chunk in chunks
    )

    prompt = f"""
Summarize the following video transcript clearly
and concisely.

Transcript:
{full_text}

Summary:
"""

    result = llm(
        prompt
    )

    return result[0]["generated_text"]


# ============================================================
# ASK QUESTION
# ============================================================

query = (
    "What topic about feature engineering is explained "
    "in the video? Summarize it."
)

retrieved = ask_question(
    query=query,
    index=index,
    chunks=chunks,
    embedder=embedder,
    k=3,
    threshold=0.5
)


# ============================================================
# DISPLAY RESULTS
# ============================================================

if len(retrieved) == 0:

    print(
        "Sorry, no relevant content was found."
    )

else:

    answer = generate_answer(
        query,
        retrieved
    )

    print("\n✅ Answer:")
    print(answer)

    print("\n📌 Retrieved Text:")

    for result in retrieved:

        print(
            result["text"]
        )

    print("\n⏱️ Timestamps:")

    for result in retrieved:

        print(
            f"{result['start']:.1f}s → "
            f"{result['end']:.1f}s"
        )


# ============================================================
# OPTIONAL: VIDEO SUMMARY
# ============================================================

summary = summarize_video(
    chunks
)

print("\n===== VIDEO SUMMARY =====\n")
print(summary)
```
