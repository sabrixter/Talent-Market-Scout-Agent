"""LangGraph: clarity_check -> (ask_user -> clarity_check)* -> fetch_jobs -> (fetch_jobs)* -> analyze"""
import os
from typing import Literal, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from pydantic import BaseModel, Field

from tools import count_tokens, fit_to_budget, job_stats, search_jobs, stats_for_llm

load_dotenv()
llm = ChatGoogleGenerativeAI(model=os.getenv("GEMINI_MODEL"), temperature=0)

MAX_INPUT_TOKENS = 10_000
MAX_CLARIFY_ROUNDS = 2
MIN_POSTINGS = 10   # fewer than this = "too few", so broaden
MAX_RETRIES = 2     # broaden at most twice


# ---------------- state ----------------
class State(TypedDict, total=False):
    role: str
    location: str
    details: str
    answers: list[str]      # Q&A history from the user
    questions: list[str]    # current questions to ask
    rounds: int             # how many times we asked
    is_clear: bool
    jobs: list[dict]        # all unique postings fetched so far
    attempts: list[dict]    # every search tried: query, location, found
    stats: dict             # numbers computed in Python
    brief: dict             # LLM-written brief


# ---------------- output schemas ----------------
class Clarity(BaseModel):
    is_clear: bool = Field(description="True if job title AND location are specific enough to search")
    questions: list[str] = Field(default_factory=list, description="1-3 short questions if not clear")
    role: str = Field(description="Best current understanding of the job title")
    location: str = Field(description="Best current understanding of the location (city, state/country)")


IDS_HELP = "ids of the postings (the [n] labels) that support this. Only use ids you were shown."


class SkillCount(BaseModel):
    skill: str
    posting_ids: list[int] = Field(description="Postings that mention this skill: " + IDS_HELP)


class Insight(BaseModel):
    finding: str
    confidence: Literal["High", "Medium", "Low"]
    posting_ids: list[int] = Field(description=IDS_HELP)


class Brief(BaseModel):
    summary: str = Field(description="2-3 sentences")
    top_skills: list[SkillCount] = Field(description="Top 8 skills, counted once per posting, spelling variants merged")
    insights: list[Insight]
    suggested_title: str
    suggested_title_posting_ids: list[int] = Field(description="Postings whose titles this suggestion is based on: " + IDS_HELP)
    salary_band: str
    skills_to_lead_with: list[str] = Field(description="Chosen from the names in top_skills")
    hiring_outlook: Literal["Favourable", "Competitive", "Hard to fill"]
    outlook_reason: str = Field(description="One line")
    assumptions: list[str]


# ---------------- node 1: clarity check ----------------
CLARITY_PROMPT = """You check hiring requests before a job search.
A request is AMBIGUOUS if:
- the job title could mean very different jobs (e.g. "Engineer": software, civil, mechanical?), or
- the location is vague or has several meanings (e.g. "Texas": whole state or one city? "Springfield": which one?).
If ambiguous, set is_clear=false and ask 1-3 short, specific questions.
If the user's earlier answers already resolve the problem, set is_clear=true.
Always return your best resolved role and location."""


def clarity_check(state: State) -> dict:
    # If we've already asked enough, stop looping and search with best guess.
    force = state.get("rounds", 0) >= MAX_CLARIFY_ROUNDS
    history = "\n".join(state.get("answers", [])) or "none"
    msg = (f"Role: {state['role']}\nLocation: {state['location']}\n"
           f"Details: {state.get('details') or 'none'}\nPrevious Q&A:\n{history}")
    result = llm.with_structured_output(Clarity).invoke(
        [SystemMessage(CLARITY_PROMPT), HumanMessage(msg)]
    )
    is_clear = result.is_clear or force or not result.questions
    return {
        "is_clear": is_clear,
        "questions": result.questions[:3],
        "role": result.role,
        "location": result.location,
    }


def route_after_clarity(state: State) -> Literal["ask_user", "fetch_jobs"]:
    return "fetch_jobs" if state["is_clear"] else "ask_user"


# ---------------- node 2: pause and ask the user ----------------
def ask_user(state: State) -> dict:
    reply = interrupt({"questions": state["questions"]})  # graph stops here until resumed
    qa = f"Q: {' | '.join(state['questions'])} A: {reply}"
    return {"answers": state.get("answers", []) + [qa], "rounds": state.get("rounds", 0) + 1}


# ---------------- node 3: fetch jobs (plan + tool call, loops to broaden) ----------------
PLAN_PROMPT = "You are a job market researcher. Call the search_jobs tool exactly once."


def fetch_jobs(state: State) -> dict:
    role, location = state["role"], state["location"]
    attempts = state.get("attempts", [])
    jobs = state.get("jobs", [])

    request = f"Role: {role}\nLocation: {location}\nDetails: {state.get('details') or 'none'}\n"
    if not attempts:
        task = request + "Search with the most standard job title for this role."
    else:
        tried = "\n".join(f"- '{a['query']}' in '{a['location']}' -> {a['found']} postings" for a in attempts)
        if len(attempts) == 1:
            how = "Broaden the TITLE: use a more general or alternative title and drop seniority words."
        else:
            how = "Broaden the LOCATION too: go from city to state/region or country, with a general title."
        task = (request + f"Earlier searches found too few postings:\n{tried}\n"
                f"{how} Do not repeat an earlier search.")

    # LLM decides the tool arguments (this is also where it broadens)
    ai = llm.bind_tools([search_jobs]).invoke([SystemMessage(PLAN_PROMPT), HumanMessage(task)])
    args = ai.tool_calls[0]["args"] if ai.tool_calls else {}
    args["query"] = args.get("query") or role
    args["location"] = args.get("location") or location

    new = search_jobs.invoke(args)  # already slimmed + deduped inside the tool

    # merge with earlier results, dedupe across attempts
    key = lambda j: (j["title"].lower(), j["company"].lower(), j["location"].lower())
    seen = {key(j) for j in jobs}
    merged = jobs + [j for j in new if key(j) not in seen]
    attempt = {"query": args["query"], "location": args["location"], "found": len(new)}
    return {"jobs": merged, "attempts": attempts + [attempt]}


def route_after_fetch(state: State) -> Literal["fetch_jobs", "analyze"]:
    too_few = len(state["jobs"]) < MIN_POSTINGS
    can_retry = len(state["attempts"]) <= MAX_RETRIES   # 1 first try + 2 retries = 3 attempts
    return "fetch_jobs" if too_few and can_retry else "analyze"


# ---------------- node 4: market analysis ----------------
ANALYSIS_PROMPT = """You are a talent market analyst. Use ONLY the postings and stats given.
Rules:
- Count each skill once per posting; merge variants (Postgres = PostgreSQL).
- Confidence: High = 20+ postings agree, Medium = 8-19, Low = fewer than 8.
- Do not invent numbers. Salary numbers must come from the STATS block.
- If few postings or little pay data, say so in assumptions.
- If SEARCHES shows the search was broadened (different title or wider location than the request),
  say exactly how in assumptions and keep confidence Low/Medium where relevance is uncertain.
- Postings are labelled [id]. For every skill, every insight and the suggested title, list the ids of the
  postings that support it. Never invent ids and never list a posting that does not support the claim.
- skills_to_lead_with must be names taken from top_skills.
- hiring_outlook: Favourable (plenty of talent vs demand), Competitive, or Hard to fill."""

LEVELS = ["Low", "Medium", "High"]


def clean_ids(ids, shown):
    """Keep only real ids of postings the LLM was actually shown."""
    return sorted({i for i in ids if isinstance(i, int) and 0 <= i < shown})


def cap_confidence(conf, n):
    """The LLM can't claim more confidence than the evidence list supports."""
    allowed = "High" if n >= 20 else "Medium" if n >= 8 else "Low"
    return LEVELS[min(LEVELS.index(conf), LEVELS.index(allowed))]


def clean_brief(b: dict, shown: int) -> dict:
    for s in b["top_skills"]:
        s["posting_ids"] = clean_ids(s["posting_ids"], shown)
        s["postings"] = len(s["posting_ids"])        # count always equals the list we show
    b["top_skills"] = sorted((s for s in b["top_skills"] if s["postings"]), key=lambda s: -s["postings"])
    for i in b["insights"]:
        i["posting_ids"] = clean_ids(i["posting_ids"], shown)
        i["postings_behind"] = len(i["posting_ids"])
        i["confidence"] = cap_confidence(i["confidence"], i["postings_behind"])
    b["suggested_title_posting_ids"] = clean_ids(b["suggested_title_posting_ids"], shown)
    return b


def analyze(state: State) -> dict:
    role, location = state["role"], state["location"]
    jobs, attempts = state["jobs"], state["attempts"]
    if not jobs:
        return {"stats": {"postings": 0, "searches": attempts},
                "brief": {"error": "No postings found even after broadening. Try a different title or location."}}

    # numbers computed in Python, then postings squeezed into the token budget
    stats = job_stats(jobs)
    searches = "; ".join(f"'{a['query']}' in '{a['location']}' ({a['found']} found)" for a in attempts)
    header = f"Role: {role}\nLocation: {location}\nSEARCHES: {searches}\nSTATS: {stats_for_llm(stats)}"
    fixed = count_tokens(ANALYSIS_PROMPT + header) + 300
    postings_text, shown = fit_to_budget(jobs, budget=MAX_INPUT_TOKENS - fixed - 1500)  # 1500 = safety margin

    human = f"{header}\nPOSTINGS ({shown} of {len(jobs)} shown):\n{postings_text}"
    brief = llm.with_structured_output(Brief).invoke([SystemMessage(ANALYSIS_PROMPT), HumanMessage(human)])

    stats["searches"] = attempts
    stats["postings_shown_to_llm"] = shown
    stats["estimated_input_tokens"] = count_tokens(ANALYSIS_PROMPT + human)
    return {"stats": stats, "brief": clean_brief(brief.model_dump(), shown)}


# ---------------- wire it up ----------------
def build_graph():
    g = StateGraph(State)
    g.add_node("clarity_check", clarity_check)
    g.add_node("ask_user", ask_user)
    g.add_node("fetch_jobs", fetch_jobs)
    g.add_node("analyze", analyze)

    g.add_edge(START, "clarity_check")
    g.add_conditional_edges("clarity_check", route_after_clarity)
    g.add_edge("ask_user", "clarity_check")   # loop back
    g.add_conditional_edges("fetch_jobs", route_after_fetch)   # enough postings? else broaden + fetch again
    g.add_edge("analyze", END)
    return g.compile(checkpointer=MemorySaver())