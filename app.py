from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from youtube_transcript_api import YouTubeTranscriptApi
from langchain_ollama import ChatOllama, OllamaEmbeddings


app = FastAPI()
vector_store = None
llm = ChatOllama(
    model="llama3.1:8b",
    temperature=0.2,
    top_p=0.9,
    num_predict=512,
    repeat_penalty=1.1,
    num_ctx=4096
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/transcript/{video_id}")
def get_transcript(video_id: str):

    try:
        ytt = YouTubeTranscriptApi()

        transcript = ytt.fetch(video_id)

        text = " ".join([t.text for t in transcript])

        return {
            "video_id": video_id,
            "transcript": text
        }

    except Exception as e:
        return {"error": str(e)}