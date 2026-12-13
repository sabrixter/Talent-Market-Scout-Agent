import uuid

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from langgraph.types import Command
from pydantic import BaseModel

from graph import build_graph

app = FastAPI(title="Talent Market Scout")
graph = build_graph()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://talent-market-scout-agent-pi.vercel.app"],  # Vite dev server
    allow_methods=["*"],
    allow_headers=["*"],
)

class RunRequest(BaseModel):
    role: str
    location: str
    details: str = ""


class ResumeRequest(BaseModel):
    thread_id: str
    answer: str


def to_response(thread_id: str, result: dict):
    if "__interrupt__" in result:
        return {"thread_id": thread_id, "status": "needs_input",
                "questions": result["__interrupt__"][0].value["questions"]}
    return {"thread_id": thread_id, "status": "done",
            "stats": result.get("stats"), "brief": result.get("brief"),
            # every posting, with its id (= index). Descriptions are dropped to keep the response small.
            "jobs": [{"id": i, **{k: v for k, v in j.items() if k != "desc"}}
                     for i, j in enumerate(result.get("jobs", []))]}


@app.post("/run")
def run(req: RunRequest):
    thread_id = str(uuid.uuid4())
    result = graph.invoke({**req.model_dump(), "answers": [], "rounds": 0},
                          {"configurable": {"thread_id": thread_id}})
    return to_response(thread_id, result)


@app.post("/resume")
def resume(req: ResumeRequest):
    result = graph.invoke(Command(resume=req.answer),
                          {"configurable": {"thread_id": req.thread_id}})
    return to_response(req.thread_id, result)
