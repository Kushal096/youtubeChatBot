from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from youtube_transcript_api import YouTubeTranscriptApi

from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableLambda, RunnableSequence, RunnableParallel
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.output_parsers import StrOutputParser
import os
import socket
import requests


old_getaddrinfo = socket.getaddrinfo
def getaddrinfo_ipv4(host, port, *args, **kwargs):
    return [x for x in old_getaddrinfo(host, port, *args, **kwargs) if x[0] == socket.AF_INET]

socket.getaddrinfo = getaddrinfo_ipv4

FAISS_DIR = "faiss_indexes"
os.makedirs(FAISS_DIR, exist_ok=True)

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

llm = ChatOllama(
    model="llama3.1:8b",
    temperature=0.2,
    top_p=0.9,
    num_predict=512,
    repeat_penalty=1.1,
    num_ctx=4096,
    num_gpu=1
)


video_stores: dict[str, FAISS] = {}


session_histories: dict[str, ChatMessageHistory] = {}


def get_transcript(video_id: str) -> str:
    try:
        transcript = YouTubeTranscriptApi().fetch(video_id)
        return " ".join([t.text for t in transcript])
    except Exception as e:
        raise ValueError(f"Error fetching transcript: {str(e)}")


def split_text(text: str, chunk_size: int = 1000, overlap: int = 200):
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=overlap)
    return splitter.split_text(text)


def create_vector_store(transcript: str, video_id: str) -> str:
    """Creates and saves a FAISS vector store to disk."""
    chunks = split_text(transcript)
    embeddings = OllamaEmbeddings(model="qwen3-embedding:4b", num_gpu=1)
    vector_store = FAISS.from_texts(chunks, embeddings)

    index_path = os.path.join(FAISS_DIR, f"{video_id}.faiss")
    vector_store.save_local(index_path)
    return index_path


def get_session_history(session_id: str) -> ChatMessageHistory:
    if session_id not in session_histories:
        session_histories[session_id] = ChatMessageHistory()
    return session_histories[session_id]


@app.post("/chat")
def chat(video_id: str, query: str, session_id: str):
    if video_id not in video_stores:
        transcript = get_transcript(video_id)
        video_stores[video_id] = create_vector_store(transcript, video_id)


    index_path = video_stores[video_id]
    vector_store = FAISS.load_local(index_path, OllamaEmbeddings(model="qwen3-embedding:4b", num_gpu=1), allow_dangerous_deserialization=True)

    retriever = vector_store.as_retriever(search_kwargs={"k": 4})


    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful assistant. Use the following context from a YouTube video transcript to answer the question.\n\nContext:\n{context}"),
        MessagesPlaceholder(variable_name="history"),
        ("human", "{query}"),
    ])


    parallel_step = RunnableParallel(
        context=RunnableLambda(lambda x: "\n\n".join([doc.page_content for doc in retriever.invoke(x["query"])])),
        query=RunnableLambda(lambda x: x["query"]),
        history=RunnableLambda(lambda x: x.get("history", [])),
    )


    chain = RunnableSequence(
        parallel_step,
        prompt,
        llm,
        StrOutputParser()
    )


    chain_with_history = RunnableWithMessageHistory(
        chain,
        get_session_history,
        input_messages_key="query",
        history_messages_key="history",
    )

    response = chain_with_history.invoke(
        {"query": query},
        config={"configurable": {"session_id": session_id}}
    )

    return {"answer": response}