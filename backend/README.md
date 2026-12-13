# Talent Market Scout

An AI agent that turns a hiring request ("Data Analyst, Bangalore") into a short, evidence-backed
market brief: how many jobs are open, what they pay, which skills employers ask for, and how hard
the role will be to hire. Every skill, employer, insight and recommendation links back to the real
job postings it is based on.

Built with **LangGraph + LangChain**, **Gemini** (LLM), **SerpAPI `google_jobs`** (job data),
**FastAPI** (backend) and **React** (frontend).

## What it does

1. Takes a role, a location and optional details.
2. Asks Gemini whether the title or location is ambiguous ("Engineer"? "Texas"?). If so, the graph
   **pauses**, asks the user 1-3 questions, then resumes with the answers.
3. Lets Gemini call a `search_jobs` tool (SerpAPI) to fetch real postings. If there are too few
   (fewer than 10), it broadens the search (title first, then location), at most twice.
4. Computes salary, employer and recency numbers in Python, then has Gemini write a structured
   brief (Pydantic schema): summary, top skills, insights with confidence tags, recommended
   title / salary band / skills, hiring outlook, and assumptions.
5. The UI shows the brief; clicking any skill, employer, insight or recommendation lists the
   job openings behind it (with links).

## How the graph works

```
START
  |
clarity_check  --not clear-->  ask_user (pause: interrupt)  --answer-->  clarity_check
  |
 clear
  |
fetch_jobs  --fewer than 10 postings and retries left-->  fetch_jobs (broader search)
  |
 enough, or retries used up
  |
analyze  -->  END
```

| Node | What it does |
|---|---|
| `clarity_check` | Gemini (structured output) decides if the request is clear; returns questions if not. Stops asking after 2 rounds and proceeds with its best guess. |
| `ask_user` | Calls `interrupt()` and waits. Resumed with `Command(resume=answer)` on the same `thread_id`. |
| `fetch_jobs` | Gemini picks the `search_jobs` tool arguments (and broadens on retries); the tool fetches, trims and dedupes postings. |
| `analyze` | Python computes the numbers; Gemini writes the brief from a token-limited view of the postings. |

State (`State` in `graph.py`): `role`, `location`, `details`, `answers`, `questions`, `rounds`,
`is_clear`, `jobs`, `attempts`, `stats`, `brief`. A `MemorySaver` checkpointer stores paused runs.

### Keeping the LLM input under 10k tokens

1. The tool keeps only title, company, location, posted date, salary, link and the first 400
   characters of each description. Duplicates are removed.
2. Salary median / quartiles, pay-disclosure share, top employers and recency are computed in
   Python, so the LLM never does arithmetic on raw data.
3. `fit_to_budget()` shrinks descriptions (400 -> 200 -> 0 chars), then drops postings, to fit
   about 7k tokens. The prompt and a safety margin make up the rest of the 10k.
4. The response reports how many postings the LLM saw and the estimated token count.

## Project structure

```
.env.example        example environment variables (copy to .env)
requirements.txt    Python dependencies
main.py             FastAPI app: POST /run, POST /resume
graph.py            LangGraph state, nodes, routing, Pydantic schemas, prompts
tools.py            SerpAPI search tool, salary parsing, stats, token budget helper
frontend/           React (Vite) UI
```

## Setup

**Requirements:** Python 3.10+, Node.js 18+, a Gemini API key and a SerpAPI key.

```bash
# 1. Backend
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. Environment variables
cp .env.example .env               # then edit .env and add your keys

# 3. Frontend
cd frontend
npm install
cd ..
```

Set `GEMINI_MODEL` in `.env` to a model your key can use.

## Run

```bash
# terminal 1 - backend (http://localhost:8000)
uvicorn main:app --reload

# terminal 2 - frontend (http://localhost:5173)
cd frontend
npm run dev
```

Open http://localhost:5173, enter a role and location, and click **Analyse**. If the request is
ambiguous, answer the questions that appear and click **Continue**.

### Using the API directly

```bash
# start a run
curl -X POST localhost:8000/run -H "Content-Type: application/json" \
  -d '{"role":"Engineer","location":"Texas"}'
# -> {"thread_id":"...","status":"needs_input","questions":["..."]}

# answer the questions
curl -X POST localhost:8000/resume -H "Content-Type: application/json" \
  -d '{"thread_id":"...","answer":"Software engineer in Austin"}'
# -> {"status":"done","stats":{...},"brief":{...},"jobs":[...]}
```

A clear request such as `{"role":"Data Analyst","location":"Bangalore"}` returns `status: "done"`
straight from `/run`. `/resume` may return `needs_input` again if the answer is still vague.

## Secrets

API keys live only in `.env`, which is listed in `.gitignore`. `.env.example` contains
placeholders only. Do not commit `.env`.

## Known limitations

- **Paused runs are in memory.** `MemorySaver` loses paused runs if the server restarts. Use
  `SqliteSaver` / `PostgresSaver` for real deployments.
- **"Enough postings" is a count, not relevance.** The threshold is 10 postings; the agent does
  not check that postings actually match the role, so broadened searches can bring in loosely
  related jobs. The brief states when a search was broadened.
- **Skill counts come from limited text.** The LLM sees only the first 400 characters of each
  description, and only the postings that fit the token budget. Skills mentioned later in a
  description, or in postings that were cut, are missed. Employer, salary and recency numbers
  cover all fetched postings.
- **The LLM can attach a wrong posting to a skill or insight.** The code removes ids that do not
  exist and caps confidence by the number of supporting postings, but cannot verify that a
  listed posting really mentions the skill.
- **Salary parsing is regex-based.** It handles formats like `$20-$25 an hour` or `5L-8L a year`
  and uses the midpoint of a range. Unusual formats are skipped, and only the most common
  currency is used for the statistics. Many postings do not disclose pay, so salary figures can
  rest on few postings (the number is shown).
- **Token counting is an estimate** (about 4 characters per token), not an exact count.
- **Google Jobs data limits.** Each SerpAPI page returns about 10 postings, there is no date-range
  filter, and location names must be ones SerpAPI recognises. One run can use up to about 9
  SerpAPI searches (3 attempts x 3 pages), which counts against your plan.
- **No LLM retry or fallback model.** If Gemini returns malformed output or errors, the request
  fails. SerpAPI errors are handled (the tool keeps whatever it already fetched).
- **Not production-hardened.** No authentication or rate limiting, and CORS only allows
  `http://localhost:5173`. Edit `allow_origins` in `main.py` for other frontends.
- **Not included yet:** Markdown version of the brief, automated tests, sample run files,
  long-term memory of user preferences.
