"""SerpAPI google_jobs tool + helpers that keep the LLM input small."""
import os, re, statistics
from collections import Counter, defaultdict

import requests
from langchain_core.tools import tool

DESC_CHARS = 400  # per-posting description kept at the source


# ---------- token helpers ----------
def count_tokens(text: str) -> int:
    """Cheap estimate: ~4 characters per token."""
    return len(text) // 4 + 1


# ---------- salary parsing ----------
PERIOD = {"hour": 2080, "day": 260, "week": 52, "month": 12, "year": 1}
MULT = {"k": 1e3, "l": 1e5, "m": 1e6}


def parse_salary(text):
    """'₹5L–₹8L a year' / '$20–$25 an hour' -> {'annual': float, 'currency': str} or None."""
    if not text:
        return None
    t = text.lower()
    cur = re.search(r"[$€£₹]|usd|inr|eur|gbp", t)
    nums = re.findall(r"(\d[\d,]*(?:\.\d+)?)\s*([klm])?\b", t)[:2]
    if not nums:
        return None
    vals = [float(n.replace(",", "")) * MULT.get(s, 1) for n, s in nums]
    mid = sum(vals) / len(vals)
    factor = next((f for p, f in PERIOD.items() if p in t), 1)  # default: yearly
    annual = mid * factor
    if annual < 1000:  # junk
        return None
    return {"annual": annual, "currency": cur.group(0) if cur else "?"}


def posted_days(text):
    """'3 days ago' -> 3, '5 hours ago' -> 0, '1 month ago' -> 30."""
    m = re.search(r"(\d+)\s*(hour|day|week|month)", (text or "").lower())
    if not m:
        return None
    return int(m.group(1)) * {"hour": 0, "day": 1, "week": 7, "month": 30}[m.group(2)]


# ---------- the tool ----------
def _slim(j):
    """Keep only the fields we need. Drops thumbnails, ids, extra option lists, etc."""
    ext = j.get("detected_extensions", {}) or {}
    apply_link = (j.get("apply_options") or [{}])[0].get("link") or j.get("share_link")
    return {
        "title": j.get("title", ""),
        "company": j.get("company_name", ""),
        "location": j.get("location", ""),
        "posted": ext.get("posted_at"),
        "salary": ext.get("salary"),
        "desc": (j.get("description") or "")[:DESC_CHARS].replace("\n", " "),
        "link": apply_link,
        "via": j.get("via"),
    }


@tool
def search_jobs(query: str, location: str, pages: int = 3) -> list[dict]:
    """Search Google Jobs (via SerpAPI) for current job postings.
    query: job title, e.g. 'Data Analyst'. location: e.g. 'Bangalore, India'.
    pages: how many result pages to fetch (about 10 jobs per page, max 5)."""
    params = {
        "engine": "google_jobs",
        "q": query,
        "location": location,
        "api_key": os.environ["SERPAPI_API_KEY"],
    }
    seen, jobs = set(), []
    for _ in range(min(pages, 5)):
        try:
            r = requests.get("https://serpapi.com/search.json", params=params, timeout=20)
            r.raise_for_status()
            data = r.json()
        except Exception as e:  # rate limit / timeout / bad key -> stop, keep what we have
            print(f"[search_jobs] stopped early: {e}")
            break
        for raw in data.get("jobs_results", []):
            j = _slim(raw)
            key = (j["title"].lower(), j["company"].lower(), j["location"].lower())
            if key not in seen:  # dedupe
                seen.add(key)
                jobs.append(j)
        token = data.get("serpapi_pagination", {}).get("next_page_token")
        if not token:
            break
        params["next_page_token"] = token
    return jobs


# ---------- numbers computed in Python (not by the LLM) ----------
# A posting's "id" is simply its index in the jobs list.
def job_stats(jobs):
    n = len(jobs)
    by_company = defaultdict(list)
    for i, j in enumerate(jobs):
        if j["company"]:
            by_company[j["company"]].append(i)
    top = sorted(by_company.items(), key=lambda kv: -len(kv[1]))[:5]
    ages = [d for d in (posted_days(j["posted"]) for j in jobs) if d is not None]

    parsed = [(i, parse_salary(j["salary"])) for i, j in enumerate(jobs)]
    parsed = [(i, p) for i, p in parsed if p]
    stats = {
        "postings": n,
        "top_employers": [{"name": nm, "count": len(ids), "job_ids": ids} for nm, ids in top],
        "posted_last_7_days": sum(1 for d in ages if d <= 7),
        "pay_disclosed_pct": round(100 * len(parsed) / n, 1) if n else 0,
        "salary": None,
    }
    if parsed:
        cur = Counter(p["currency"] for _, p in parsed).most_common(1)[0][0]  # one currency only
        same = [(i, p) for i, p in parsed if p["currency"] == cur]
        vals = sorted(p["annual"] for _, p in same)
        q = statistics.quantiles(vals, n=4) if len(vals) >= 4 else [vals[0], statistics.median(vals), vals[-1]]
        stats["salary"] = {
            "currency": cur, "period": "year", "n": len(vals),
            "median": round(statistics.median(vals)),
            "p25": round(q[0]), "p75": round(q[2]),
            "job_ids": [i for i, _ in same],   # postings the salary band is based on
        }
    return stats


def stats_for_llm(stats):
    """Same stats without the id lists, so they don't waste tokens."""
    s = {k: v for k, v in stats.items() if k != "top_employers"}
    s["top_employers"] = [(e["name"], e["count"]) for e in stats["top_employers"]]
    if s.get("salary"):
        s["salary"] = {k: v for k, v in s["salary"].items() if k != "job_ids"}
    return s


# ---------- keep the prompt under budget ----------
def fit_to_budget(jobs, budget=7000):
    """Return (text, how_many_jobs_included) that fits in `budget` tokens.
    Step 1: shorten descriptions (400 -> 200 -> 0 chars).
    Step 2: if still too big, drop the last jobs."""
    for chars in (400, 200, 0):
        lines, used = [], 0
        for i, j in enumerate(jobs):
            line = f"[{i}] {j['title']} | {j['company']} | {j['location']} | {j['salary'] or 'no pay'} | {j['desc'][:chars]}"
            t = count_tokens(line)
            if used + t > budget:
                break
            lines.append(line)
            used += t
        if len(lines) == len(jobs):
            break
    return "\n".join(lines), len(lines)