# -*- coding: utf-8 -*-
"""RAG - YouTube Video Project

RAG pipeline:
YouTube Transcript → Chunking → Embeddings → FAISS
→ Retrieval → Prompt → Hugging Face LLM → Answer
"""

# ============================================================
# 1. Authentication and Imports
# ============================================================

import os

# If Hugging Face authentication is required, set HF_TOKEN
# securely in your environment/Colab Secrets.
#
# DO NOT hardcode your token here.
#
# In Google Colab:
# from google.colab import userdata
# os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")

if os.getenv("token = "YOUR_HUGGINGFACE_TOKEN""):
    from huggingface_hub import login
    login(token=os.environ["token = "YOUR_HUGGINGFACE_TOKEN""])


# ============================================================
# 2. Install Libraries
# ============================================================

!pip install -q youtube-transcript-api langchain-community langchain-huggingface faiss-cpu tiktoken python-dotenv
!pip install -q -U langchain-text-splitters


# ============================================================
# 3. Imports
# ============================================================

from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import (
    RunnableParallel,
    RunnablePassthrough,
    RunnableLambda
)
from langchain_core.output_parsers import StrOutputParser

from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace


# ============================================================
# 4. Hugging Face LLM
# ============================================================

llm = HuggingFaceEndpoint(
    repo_id="google/gemma-2-2b-it",
    task="text-generation",
    max_new_tokens=512,
    temperature=0.5
)

chat_model = ChatHuggingFace(llm=llm)


# ============================================================
# 5. Step 1a - Document Ingestion
# ============================================================

video_id = "6S59Y0ckTm4"

api = YouTubeTranscriptApi()

transcript_with_timestamps = []

try:
    transcript_list = api.fetch(
        video_id,
        languages=["en"]
    )

    for chunk in transcript_list:
        transcript_with_timestamps.append({
            "text": chunk.text,
            "start": chunk.start,
            "end": chunk.start + chunk.duration
        })

    print("Transcript successfully fetched.")
    print(f"Total transcript segments: {len(transcript_with_timestamps)}")

    # Display first 10 segments
    for item in transcript_with_timestamps[:10]:
        print(
            f"[{item['start']:.2f}s → "
            f"{item['end']:.2f}s] {item['text']}"
        )

except TranscriptsDisabled:
    print("No captions available for this video.")

except Exception as e:
    print(f"An error occurred: {e}")


# ============================================================
# 6. Step 1b - Text Splitting / Chunking
# ============================================================

def seconds_to_timestamp(seconds):
    minutes = int(seconds // 60)
    secs = int(seconds % 60)
    return f"{minutes:02d}:{secs:02d}"


CHUNK_CHAR_LIMIT = 800
CHUNK_OVERLAP = 200

documents = []

current_text = ""
current_start = None

for item in transcript_with_timestamps:

    # Start a new chunk
    if current_start is None:
        current_start = item["start"]

    current_text += " " + item["text"]

    # Create a document when chunk size is reached
    if len(current_text) >= CHUNK_CHAR_LIMIT:

        documents.append(
            Document(
                page_content=current_text.strip(),
                metadata={
                    "start": current_start,
                    "end": item["end"]
                }
            )
        )

        # Keep overlap for the next chunk
        current_text = current_text[-CHUNK_OVERLAP:]

        current_start = item["start"]


# Handle remaining text
if current_text.strip() and transcript_with_timestamps:

    documents.append(
        Document(
            page_content=current_text.strip(),
            metadata={
                "start": current_start,
                "end": transcript_with_timestamps[-1]["end"]
            }
        )
    )


print(f"Total chunks created: {len(documents)}")

if documents:
    print("\nSample chunk:")
    print(documents[0])


# ============================================================
# 7. Step 1c & 1d - Embeddings and FAISS
# ============================================================

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

if not documents:
    raise ValueError("No documents were created from the transcript.")

vector_store = FAISS.from_documents(
    documents,
    embeddings
)

print("FAISS vector store created successfully.")


# ============================================================
# 8. Step 2 - Retrieval
# ============================================================

retriever = vector_store.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 4}
)

retrieved_docs = retriever.invoke(
    "explain how many models Quantization"
)

print("\nRetrieved Documents:")
for doc in retrieved_docs:
    print(doc.page_content[:500])
    print("-" * 50)


# ============================================================
# 9. Step 3 - Augmentation
# ============================================================

prompt = PromptTemplate(
    template="""
You are a video transcript analysis assistant.

Answer STRICTLY using the transcript context below.
Do NOT use outside knowledge.

TASK:

1. Decide whether the user's topic is discussed in the video.

2. If YES:
   - Clearly explain what is discussed.
   - Give a short summary relevant to the question.
   - List the EXACT video timestamps where it is discussed.

3. If NO:
   - Say only:
     "NO. Sorry, the topic is not discussed in this video."

RULES:

- Start your answer with YES or NO.
- Timestamps MUST be in MM:SS format.
- Use ONLY timestamps present in the context.
- Do NOT invent timestamps.
- Do NOT use information outside the transcript.

Transcript context:

{context}

Question:

{question}
""",
    input_variables=["context", "question"]
)


# ============================================================
# 10. Question
# ============================================================

question = "Is the topic about plastic discussed?"


# ============================================================
# 11. Retrieve Relevant Documents
# ============================================================

retrieved_docs = retriever.invoke(question)


# ============================================================
# 12. Build Timestamp-Aware Context
# ============================================================

context_text = "\n\n".join(
    f"[Timestamp: "
    f"{seconds_to_timestamp(doc.metadata['start'])} "
    f"to "
    f"{seconds_to_timestamp(doc.metadata['end'])}]\n"
    f"{doc.page_content}"
    for doc in retrieved_docs
)

print("\nRetrieved Context:")
print(context_text)


# ============================================================
# 13. Generate Prompt
# ============================================================

final_prompt = prompt.format(
    context=context_text,
    question=question
)

print("\nFinal Prompt:")
print(final_prompt)


# ============================================================
# 14. Step 4 - Generation
# ============================================================

answer = chat_model.invoke(final_prompt)

print("\n================ ANSWER ================\n")
print(answer.content)


# ============================================================
# 15. Building a RAG Chain
# ============================================================

def format_docs(retrieved_docs):

    context_text = "\n\n".join(
        f"[Timestamp: "
        f"{seconds_to_timestamp(doc.metadata['start'])} "
        f"to "
        f"{seconds_to_timestamp(doc.metadata['end'])}]\n"
        f"{doc.page_content}"
        for doc in retrieved_docs
    )

    return context_text


# ============================================================
# 16. Parallel Retrieval Chain
# ============================================================

parallel_chain = RunnableParallel({
    "context": retriever | RunnableLambda(format_docs),
    "question": RunnablePassthrough()
})


# Test retrieval chain
test_result = parallel_chain.invoke(
    "Is the topic about plastic discussed?"
)

print("\n================ RETRIEVAL RESULT ================\n")
print(test_result)


# ============================================================
# 17. Output Parser
# ============================================================

parser = StrOutputParser()


# ============================================================
# 18. Complete RAG Chain
# ============================================================

main_chain = (
    parallel_chain
    | prompt
    | chat_model
    | parser
)


# ============================================================
# 19. Test the Complete RAG System
# ============================================================

question = "Is the topic about mobile discussed?"

result = main_chain.invoke(question)

print("\n================ FINAL RAG ANSWER ================\n")
print(result)