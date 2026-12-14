import { useState } from "react";
import { Analytics } from "@vercel/analytics/react";

const API = "https://talent-market-scout-agent-backend-phi.vercel.app";

async function post(path, body) {
  const res = await fetch(API + path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) throw new Error(`Server error (${res.status})`);
  return res.json();
}

const money = (n, cur) => `${cur}${Number(n).toLocaleString()}`;

export default function App() {
  const [form, setForm] = useState({ role: "", location: "", details: "" });
  const [threadId, setThreadId] = useState(null);
  const [questions, setQuestions] = useState([]);
  const [answer, setAnswer] = useState("");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  // handles both /run and /resume responses
  function handle(res) {
    setThreadId(res.thread_id);
    if (res.status === "needs_input") {
      console.log("questions", res.questions);
      setQuestions(res.questions);
      setAnswer("");
      setResult(null);
    } else {
      setQuestions([]);
      console.log("result", res);
      setResult(res);
    }
  }

  async function call(fn) {
    setLoading(true);
    setError("");
    try {
      handle(await fn());
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  }

  const run = (e) => {
    e.preventDefault();
    setResult(null);
    call(() => post("/run", form));
  };

  const resume = (e) => {
    e.preventDefault();
    call(() => post("/resume", { thread_id: threadId, answer }));
  };

  const set = (k) => (e) => setForm({ ...form, [k]: e.target.value });
  const paused = questions.length > 0;

  return (
    <>
      <main>
        <div className="narrow">
          <h1>Talent Market Scout</h1>
          <p className="muted">Enter a role and location to get a market brief.</p>

          <form onSubmit={run}>
            <input placeholder="Role (e.g. Data Analyst)" value={form.role} onChange={set("role")} required disabled={loading || paused} />
            <input placeholder="Location (e.g. Bangalore)" value={form.location} onChange={set("location")} required disabled={loading || paused} />
            <input placeholder="Details (optional)" value={form.details} onChange={set("details")} disabled={loading || paused} />
            <button disabled={loading || paused}>{loading && !paused ? "Working…" : "Analyse"}</button>
          </form>

          {error && <p className="error">{error}</p>}

          {paused && (
            <form onSubmit={resume} className="card">
              <h2>A few quick questions</h2>
              <ul>{questions.map((q, i) => <li key={i}>{q}</li>)}</ul>
              <input placeholder="Your answer" value={answer} onChange={(e) => setAnswer(e.target.value)} required autoFocus disabled={loading} />
              <button disabled={loading}>{loading ? "Working…" : "Continue"}</button>
            </form>
          )}

          {loading && !paused && <p className="muted">Searching jobs and analysing… this can take a minute.</p>}
        </div>

        {result && <Result data={result} />}
      </main>
      <Analytics />
    </>
  );
}

function Result({ data }) {
  const { brief, stats, jobs } = data;
  const [sel, setSel] = useState(null); // { key, label, ids }

  if (!brief || brief.error) return <p className="error">{brief?.error || "No result."}</p>;

  const s = stats.salary;
  const byId = Object.fromEntries(jobs.map((j) => [j.id, j]));
  const selected = sel ? sel.ids.map((id) => byId[id]).filter(Boolean) : [];

  // a clickable item that fills the right-hand list
  function Pick({ kind, label, ids, children, className = "" }) {
    const key = `${kind}:${label}`;
    const active = sel?.key === key;
    return (
      <button
        type="button"
        className={`pick ${className} ${active ? "active" : ""}`}
        disabled={!ids || ids.length === 0}
        onClick={() => setSel({ key, label, ids })}
      >
        {children}
      </button>
    );
  }

  // "skills to lead with" reuse the posting ids of the matching top skill
  const skillIds = (name) =>
    brief.top_skills.find((k) => k.skill.toLowerCase() === name.toLowerCase())?.posting_ids;

  return (
    <div className="layout">
      <section className="card">
        <div className="row">
          <h2>Market brief</h2>
          <span className={`badge ${brief.hiring_outlook.replace(/\s/g, "").toLowerCase()}`}>{"Hiring outlook: " + brief.hiring_outlook}</span>
        </div>
        <p>{brief.summary}</p>
        <p className="muted">{brief.outlook_reason}</p>

        <div className="stats">
          <div><b>{stats.postings}</b><span>postings</span></div>
          <div><b>{stats.posted_last_7_days}</b><span>last 7 days</span></div>
          <div><b>{stats.pay_disclosed_pct}%</b><span>show pay</span></div>
          <div><b>{s ? money(s.median, s.currency) : "—"}</b><span>median / yr</span></div>
        </div>
        {s && <p className="muted">Middle 50%: {money(s.p25, s.currency)} – {money(s.p75, s.currency)} (from {s.n} postings)</p>}

        <h3>Top employers</h3>
        <div className="tags">
          {stats.top_employers.map((e) => (
            <Pick key={e.name} kind="employer" label={e.name} ids={e.job_ids} className="tag">
              {e.name} · {e.count}
            </Pick>
          ))}
        </div>

        <h3>Top skills</h3>
        <div className="tags">
          {brief.top_skills.map((k) => (
            <Pick key={k.skill} kind="skill" label={k.skill} ids={k.posting_ids} className="tag">
              {k.skill} · {k.postings}
            </Pick>
          ))}
        </div>

        <h3>Insights</h3>
        <ul className="plain">
          {brief.insights.map((i, idx) => (
            <li key={idx}>
              <Pick kind="insight" label={i.finding} ids={i.posting_ids} className="block">
                {i.finding} <span className="muted">[{i.confidence} · {i.postings_behind} postings]</span>
              </Pick>
            </li>
          ))}
        </ul>

        <h3>Recommendations</h3>
        <ul className="plain">
          <li>
            Title:{" "}
            <Pick kind="title" label={`Title: ${brief.suggested_title}`} ids={brief.suggested_title_posting_ids} className="inline">
              {brief.suggested_title}
            </Pick>
          </li>
          <li>
            Salary band:{" "}
            <Pick kind="salary" label={`Salary band: ${brief.salary_band}`} ids={s?.job_ids} className="inline">
              {brief.salary_band}
            </Pick>
          </li>
          <li>
            Lead with:{" "}
            {brief.skills_to_lead_with.map((name) => (
              <Pick key={name} kind="skill" label={name} ids={skillIds(name)} className="inline comma">
                {name}
              </Pick>
            ))}
          </li>
        </ul>

        {brief.assumptions.length > 0 && (
          <>
            <h3>Assumptions</h3>
            <ul className="muted">{brief.assumptions.map((a, i) => <li key={i}>{a}</li>)}</ul>
          </>
        )}
        <p className="muted small">
          LLM saw {stats.postings_shown_to_llm} of {stats.postings} postings (~{stats.estimated_input_tokens} tokens).
          Searches: {stats.searches.map((x) => `${x.query} in ${x.location} (${x.found})`).join("; ")}
        </p>
      </section>

      <aside className="card panel">
        {!sel ? (
          <p className="muted">Click a skill, employer, insight or recommendation to see the job openings behind it.</p>
        ) : (
          <>
            <h3 className="first">Job openings ({selected.length})</h3>
            <p className="panel-label">{sel.label}</p>
            <ul className="jobs">
              {selected.map((j) => (
                <li key={j.id}>
                  {j.link ? (
                    <a href={j.link} target="_blank" rel="noopener noreferrer">{j.title}</a>
                  ) : (
                    <span className="title">{j.title}</span>
                  )}
                  <div className="muted small">{[j.company, j.location].filter(Boolean).join(" · ")}</div>
                  <div className="muted small">{[j.salary, j.posted, j.via && `via ${j.via}`].filter(Boolean).join(" · ")}</div>
                </li>
              ))}
            </ul>
          </>
        )}
      </aside>
    </div>
  );
}
