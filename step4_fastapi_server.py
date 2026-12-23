from fastapi import FastAPI
from pydantic import BaseModel
from step3_agent_tools import run_agent

app = FastAPI(title="星辰科技 AI Agent 后端接口", version="1.0.0")


class ChatRequest(BaseModel):
    question: str


@app.get("/")
def health_check():
    return {"status": "ok", "service": "xingchen-ai-agent"}


@app.post("/chat")
def chat(req: ChatRequest):
    answer = run_agent(req.question)
    return {"question": req.question, "answer": answer}