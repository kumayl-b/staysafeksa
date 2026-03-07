"""
Stay Safe KSA — Automated Updater
===================================
Runs every 15 minutes via cron or Railway scheduler.

What it does automatically:
  - Ticker text
  - Airport statuses (from ops.group / Flightradar24 NOTAMs)
  - Situation Updates feed (from NewsAPI + GDELT)
  - Regional callouts (keyword → template lookup)
  - Threat level grade (rubric → Claude → JSON)
  - OSINT confidence ratings (rubric → Claude → JSON)
  - Official Source summaries (official URL → Claude → summary)

Then commits the updated HTML to GitHub, triggering a Netlify/Cloudflare auto-deploy.

Setup
-----
pip install requests anthropic beautifulsoup4 pygithub python-dotenv

Environment variables needed (put in .env or Railway dashboard):
  ANTHROPIC_API_KEY   — your Anthropic API key
  NEWSAPI_KEY         — free at newsapi.org
  GITHUB_TOKEN        — personal access token with repo write access
  GITHUB_REPO         — e.g. "yourusername/staysafeksa"
  GITHUB_FILE_PATH    — e.g. "index.html"
  GITHUB_BRANCH       — e.g. "main"
"""

import os
import re
import json
import datetime
import requests
import anthropic
from bs4 import BeautifulSoup
from github import Github
from dotenv import load_dotenv

load_dotenv()

# ── clients ───────────────────────────────────────────────────────────────────

ANTHROPIC_CLIENT = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
NEWSAPI_KEY      = os.environ["NEWSAPI_KEY"]
GITHUB_TOKEN     = os.environ["GITHUB_TOKEN"]
GITHUB_REPO      = os.environ["GITHUB_REPO"]
GITHUB_FILE_PATH = os.environ.get("GITHUB_FILE_PATH", "index.html")
GITHUB_BRANCH    = os.environ.get("GITHUB_BRANCH", "main")

AST = datetime.timezone(datetime.timedelta(hours=3))   # Arabia Standard Time


# ══════════════════════════════════════════════════════════════════════════════
# 1. FETCH NEWS
# ══════════════════════════════════════════════════════════════════════════════

SEARCH_QUERIES = [
    "Saudi Arabia missile strike",
    "Saudi Arabia drone intercept",
    "Saudi Arabia Iran attack",
    "KSA air defense",
    "Saudi Civil Defence",
    "Prince Sultan Air Base",
    "Ras Tanura attack",
    "Saudi Arabia airport closure",
]

def fetch_newsapi_articles() -> list[dict]:
    """Pull recent articles from NewsAPI matching our keywords."""
    articles = []
    seen_urls = set()
    cutoff = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(hours=24)

    for query in SEARCH_QUERIES:
        try:
            resp = requests.get(
                "https://newsapi.org/v2/everything",
                params={
                    "q": query,
                    "language": "en",
                    "sortBy": "publishedAt",
                    "from": cutoff.strftime("%Y-%m-%dT%H:%M:%S"),
                    "pageSize": 10,
                    "apiKey": NEWSAPI_KEY,
                },
                timeout=10,
            )
            resp.raise_for_status()
            for a in resp.json().get("articles", []):
                url = a.get("url", "")
                if url and url not in seen_urls:
                    seen_urls.add(url)
                    articles.append({
                        "title":       a.get("title", ""),
                        "description": a.get("description", ""),
                        "url":         url,
                        "source":      a.get("source", {}).get("name", ""),
                        "published":   a.get("publishedAt", ""),
                    })
        except Exception as e:
            print(f"[NewsAPI] Query '{query}' failed: {e}")

    # deduplicate and sort newest first
    articles.sort(key=lambda x: x["published"], reverse=True)
    return articles[:40]   # cap at 40 articles fed to the LLM


def fetch_gdelt_articles() -> list[dict]:
    """
    GDELT DOC 2.0 API — completely free, no key needed.
    Returns near-real-time global news matching our keywords.
    """
    articles = []
    seen_urls = set()
    try:
        resp = requests.get(
            "https://api.gdeltproject.org/api/v2/doc/doc",
            params={
                "query": "Saudi Arabia (missile OR drone OR strike OR intercept OR explosion)",
                "mode": "artlist",
                "maxrecords": 25,
                "format": "json",
                "timespan": "1d",
            },
            timeout=15,
        )
        resp.raise_for_status()
        for a in resp.json().get("articles", []):
            url = a.get("url", "")
            if url and url not in seen_urls:
                seen_urls.add(url)
                articles.append({
                    "title":       a.get("title", ""),
                    "description": "",
                    "url":         url,
                    "source":      a.get("domain", ""),
                    "published":   a.get("seendate", ""),
                })
    except Exception as e:
        print(f"[GDELT] Fetch failed: {e}")

    return articles


def fetch_official_source_text(url: str) -> str:
    """
    Fetch raw text from a single official source URL (MoD, Civil Defence, etc.)
    Used for Official Sources summaries — we only summarise from the primary source,
    never from secondary reporting.
    """
    try:
        resp = requests.get(url, timeout=10, headers={"User-Agent": "Mozilla/5.0"})
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        # grab the main text content, strip nav/footer noise
        for tag in soup(["nav", "footer", "script", "style", "header"]):
            tag.decompose()
        return soup.get_text(separator=" ", strip=True)[:4000]
    except Exception as e:
        print(f"[fetch_official] Failed for {url}: {e}")
        return ""


# ══════════════════════════════════════════════════════════════════════════════
# 2. THREAT LEVEL — rubric-based, LLM grades
# ══════════════════════════════════════════════════════════════════════════════

THREAT_RUBRIC = """
You are assessing the threat level for civilians in Saudi Arabia based on recent news.

RUBRIC (assign exactly one level):

Level 1 — ELEVATED
  • Conflict is active in the broader region (Iran, Gulf)
  • No confirmed strikes on Saudi territory in the past 48 hours
  • Saudi air defenses on heightened alert but no engagement reported

Level 2 — HIGH
  • Strikes confirmed on Saudi territory in the past 48 hours
  • All incoming missiles/drones intercepted; no confirmed civilian harm
  • Air defenses functioning normally

Level 3 — SEVERE
  • Active strikes confirmed TODAY, OR
  • Intercept debris has caused civilian impact (injuries, property damage), OR
  • Multiple strike waves in a single day

Level 4 — CRITICAL
  • Strikes hitting civilian infrastructure (power, water, residential areas), OR
  • Confirmed civilian casualties, OR
  • Air defense systems partially overwhelmed (some missiles not intercepted)

Level 5 — EXTREME (reserved)
  • Sustained bombardment with mass civilian casualties
  • Civilian evacuation ordered by Saudi government
  • Air defenses failing to intercept majority of incoming threats

Respond ONLY with valid JSON, no markdown, no explanation outside the JSON:
{
  "level": <1-5>,
  "label": "<ELEVATED|HIGH|SEVERE|CRITICAL|EXTREME>",
  "description": "<one sentence, plain language, describing the current situation for civilians>",
  "bar_segments": <number of filled segments out of 5>
}
"""

def assess_threat_level(articles: list[dict]) -> dict:
    headlines = "\n".join(
        f"- [{a['source']}] {a['title']} ({a['published'][:10]})"
        for a in articles[:20]
    )
    prompt = f"{THREAT_RUBRIC}\n\nRECENT HEADLINES (last 24h):\n{headlines}"

    try:
        msg = ANTHROPIC_CLIENT.messages.create(
            model="claude-opus-4-5",
            max_tokens=300,
            messages=[{"role": "user", "content": prompt}],
        )
        raw = msg.content[0].text.strip()
        return json.loads(raw)
    except Exception as e:
        print(f"[threat_level] LLM call failed: {e}")
        # safe fallback — keeps existing banner rather than crashing
        return None


# ══════════════════════════════════════════════════════════════════════════════
# 3. SITUATION UPDATES — article → event card + regional callout
# ══════════════════════════════════════════════════════════════════════════════

# Regional callout templates.
# Keys are lowercase keywords to look for in article titles/descriptions.
# Values are the callout text that gets appended to the event card.
REGIONAL_CALLOUTS = {
    # Riyadh city / Diplomatic Quarter
    "diplomatic quarter":
        "✔ If you are in or near Riyadh's Diplomatic Quarter: stay away from embassy compounds. Follow @CD_KSA for all-clear.",
    "riyadh":
        "✔ If you are in Riyadh: stay indoors, move to an interior room on a lower floor, and wait for Civil Defence's all-clear.",

    # Riyadh Province south — Al-Kharj / Prince Sultan
    "al-kharj":
        "✔ Residents south of Riyadh (Al-Kharj corridor): loud booms may indicate air defense intercepts. Stay inside; do not approach debris.",
    "prince sultan":
        "✔ If you are in the Al-Kharj or southern Riyadh area: intercept activity near Prince Sultan Air Base can produce debris over a wide area. Stay indoors.",

    # Eastern Province
    "eastern province":
        "✔ If you are in the Eastern Province (Dammam, Dhahran, Al-Khobar): stay indoors and monitor Civil Defence. Air quality may be affected near industrial areas.",
    "ras tanura":
        "✔ Residents near Ras Tanura or Jubail: stay indoors, close windows, and monitor Civil Defence for air quality and safety updates.",
    "dammam":
        "✔ If you are in or near Dammam: the Eastern Province is in an elevated risk zone. Avoid unnecessary outdoor movement.",
    "dhahran":
        "✔ If you are in Dhahran or Al-Khobar: stay alert and follow Civil Defence instructions.",

    # Airports
    "riyadh airport":
        "✔ Do not travel to King Khalid International Airport (RUH) without confirming your flight directly with your airline first.",
    "king khalid":
        "✔ Do not travel to King Khalid International Airport (RUH) without confirming your flight directly with your airline first.",
    "dammam airport":
        "✔ King Fahd International Airport (DMM) is in an elevated risk zone. Verify your flight status directly with your airline before departing.",
    "king fahd":
        "✔ King Fahd International Airport (DMM) is in an elevated risk zone. Verify your flight status directly with your airline before departing.",

    # Western Province (lower risk but worth flagging)
    "jeddah":
        "✔ Jeddah is currently less affected than Riyadh and the Eastern Province, but remain alert and follow Civil Defence guidance.",
    "makkah":
        "✔ Makkah region: no confirmed strikes reported nearby, but stay alert and follow official guidance.",

    # Northern Borders
    "northern":
        "✔ If you are near Saudi Arabia's northern borders: this is a heightened transit risk zone. Avoid unnecessary travel in border areas.",
    "tabuk":
        "✔ If you are in the Tabuk region: stay alert and follow Civil Defence guidance. Northern airspace has partial closures.",
}

SITUATION_UPDATE_PROMPT = """
You are generating structured data for a civilian safety website about Saudi Arabia during an active conflict.

Given the article below, produce a JSON object representing one situation update card.
Be factual, concise, and focused on what civilians need to know.
Do NOT speculate or add information not in the article.

Respond ONLY with valid JSON, no markdown fences:
{
  "headline": "<short factual headline, max 12 words>",
  "detail": "<2-3 sentences of factual detail for civilians>",
  "category": "<one of: strike | interception | travel | official>",
  "severity": "<one of: critical | warning | info>",
  "date": "<date string, e.g. '6 Mar 2026'>",
  "source_name": "<publication name>",
  "source_url": "<article URL>"
}
"""

def article_to_event_card(article: dict) -> dict | None:
    """Convert a raw article into a structured event card via LLM."""
    content = f"Title: {article['title']}\nDescription: {article.get('description','')}\nSource: {article['source']}\nURL: {article['url']}\nPublished: {article['published']}"
    try:
        msg = ANTHROPIC_CLIENT.messages.create(
            model="claude-opus-4-5",
            max_tokens=400,
            messages=[{"role": "user", "content": f"{SITUATION_UPDATE_PROMPT}\n\nARTICLE:\n{content}"}],
        )
        raw = msg.content[0].text.strip()
        card = json.loads(raw)
        card["source_url"] = article["url"]   # always use original URL
        return card
    except Exception as e:
        print(f"[event_card] Failed for '{article['title']}': {e}")
        return None


def get_regional_callout(card: dict) -> str | None:
    """Look up a regional callout based on keywords in the headline/detail."""
    text = (card.get("headline", "") + " " + card.get("detail", "")).lower()
    for keyword, callout in REGIONAL_CALLOUTS.items():
        if keyword in text:
            return callout
    # generic fallback for any confirmed strike
    if card.get("category") in ("strike", "interception"):
        return "✔ Stay indoors, move to an interior room away from windows, and follow @CD_KSA for all-clear guidance."
    return None


SEV_ICON = {
    "critical": ("💥", "sev-critical", "et-critical"),
    "warning":  ("🛡", "sev-warning", "et-warning"),
    "info":     ("📢", "sev-info", "et-info"),
}

CAT_LABEL = {
    "strike":       "Strike",
    "interception": "Interception",
    "travel":       "Travel",
    "official":     "Official",
}

def render_event_card(card: dict, last: bool = False) -> str:
    sev = card.get("severity", "info")
    cat = card.get("category", "info")
    icon, sev_class, et_class = SEV_ICON.get(sev, SEV_ICON["info"])
    cat_label = CAT_LABEL.get(cat, "Update")
    callout = get_regional_callout(card)
    callout_html = f'\n          <div class="action-callout">{callout}</div>' if callout else ""
    border = ' style="border-bottom:none"' if last else ""

    return f"""
        <div class="event-item" data-cat="{cat}"{border}>
          <div class="event-sev {sev_class}">{icon}</div>
          <div class="event-body">
            <div class="event-meta"><span class="event-type {et_class}">{cat_label}</span><span class="event-date">{card.get('date','')}</span></div>
            <div class="event-headline">{card.get('headline','')}</div>
            <div class="event-detail">{card.get('detail','')}</div>{callout_html}
            <div class="event-src">Source: <a href="{card.get('source_url','#')}" target="_blank">{card.get('source_name','')}</a></div>
          </div>
        </div>"""


# ══════════════════════════════════════════════════════════════════════════════
# 4. OSINT CONFIDENCE RATINGS — rubric-based, LLM grades
# ══════════════════════════════════════════════════════════════════════════════

OSINT_RUBRIC = """
You are a conflict analyst grading the credibility of a social media / OSINT report
about events in Saudi Arabia during an active armed conflict.

Use this five-stage rubric:

CONFIRMED
  • An official Saudi source (Ministry of Defence, Civil Defence, state media) has
    explicitly confirmed the specific event.

CORROBORATED
  • No official confirmation YET, but 3 or more independent credible sources
    (wire agencies — AFP, Reuters, AP — verified journalists, or clearly distinct
    eyewitness accounts from different locations) report the same claim consistently.

PLAUSIBLE
  • 1–2 credible sources, OR the claim is physically consistent with officially
    confirmed nearby events, but has not been independently verified.

UNVERIFIED
  • A single source of unclear or low credibility, no corroboration, no official
    comment, and no physical evidence (video/photo with verified geolocation).

DISPUTED
  • The claim is directly contradicted by official sources or by the weight of
    physical evidence.

Respond ONLY with valid JSON, no markdown:
{
  "stage": "<CONFIRMED|CORROBORATED|PLAUSIBLE|UNVERIFIED|DISPUTED>",
  "reason": "<one sentence explaining why this stage was assigned>"
}
"""

def grade_osint_report(report_text: str, sources: str) -> dict | None:
    """Grade an OSINT report using the rubric."""
    prompt = f"{OSINT_RUBRIC}\n\nREPORT:\n{report_text}\n\nSOURCES AVAILABLE:\n{sources}"
    try:
        msg = ANTHROPIC_CLIENT.messages.create(
            model="claude-opus-4-5",
            max_tokens=200,
            messages=[{"role": "user", "content": prompt}],
        )
        raw = msg.content[0].text.strip()
        return json.loads(raw)
    except Exception as e:
        print(f"[osint_grade] Failed: {e}")
        return None


# pip values for each stage
STAGE_PIPS = {
    "CONFIRMED":    ("filled-green",  "filled-green",  "filled-green",  "filled-green",  "filled-green"),
    "CORROBORATED": ("filled-green",  "filled-green",  "filled-amber",  "filled-amber",  ""),
    "PLAUSIBLE":    ("filled-amber",  "filled-amber",  "filled-amber",  "",              ""),
    "UNVERIFIED":   ("filled-red",    "",              "",              "",              ""),
    "DISPUTED":     ("filled-red",    "filled-red",    "",              "",              ""),
}

STAGE_WORD_CLASS = {
    "CONFIRMED":    "csw-confirmed",
    "CORROBORATED": "csw-corroborated",
    "PLAUSIBLE":    "csw-plausible",
    "UNVERIFIED":   "csw-unverified",
    "DISPUTED":     "csw-disputed",
}

CONF_LABEL_CLASS = {
    "CONFIRMED":    "cl-high",
    "CORROBORATED": "cl-high",
    "PLAUSIBLE":    "cl-med",
    "UNVERIFIED":   "cl-low",
    "DISPUTED":     "cl-low",
}

def render_pips(stage: str) -> str:
    pips = STAGE_PIPS.get(stage, STAGE_PIPS["UNVERIFIED"])
    return "\n".join(
        f'              <div class="pip {p}"></div>' if p else '              <div class="pip"></div>'
        for p in pips
    )

def render_osint_item(
    stage: str,
    reason: str,
    headline: str,
    detail: str,
    platforms: list[str],    # e.g. ["op-x", "op-tg"]
    platform_labels: list[str],
    source_icon_text: str,
    time_str: str,
    sources_html: str,
    last: bool = False,
) -> str:
    word_class   = STAGE_WORD_CLASS.get(stage, "csw-unverified")
    label_class  = CONF_LABEL_CLASS.get(stage, "cl-low")
    border       = ' style="border-bottom:none"' if last else ""
    pips_html    = render_pips(stage)
    platform_html = "\n".join(
        f'            <span class="osint-platform {cls}">{lbl}</span>'
        for cls, lbl in zip(platforms, platform_labels)
    )
    stage_display = stage.capitalize()

    return f"""
      <div class="osint-item"{border}>
        <div class="osint-left">
          <div class="conf-stage">
            <div class="conf-stage-pips">
{pips_html}
            </div>
            <div class="conf-stage-word {word_class}">{stage_display}</div>
          </div>
          <div class="osint-source-icon">{source_icon_text}</div>
        </div>
        <div class="osint-body">
          <div class="osint-meta">
{platform_html}
            <span class="osint-time">{time_str}</span>
          </div>
          <div class="osint-headline">{headline}</div>
          <div class="osint-detail">{detail}</div>
          <div class="conf-row">
            <span class="conf-label {label_class}">{stage_display.upper()}</span>
            <span class="conf-reason">{reason}</span>
          </div>
          <div class="osint-src">
            Sources: {sources_html}
          </div>
        </div>
      </div>"""


# ══════════════════════════════════════════════════════════════════════════════
# 5. OFFICIAL SOURCE SUMMARIES
# ══════════════════════════════════════════════════════════════════════════════

OFFICIAL_SOURCES = [
    {
        "name":     "Saudi Civil Defence",
        "platform": "@CD_KSA on X",
        "logo":     "🇸🇦",
        "url":      "https://x.com/CD_KSA",    # fallback link shown to user
        "summary_url": None,                    # set to actual press release URL when available
        "link_text": "→ Follow @CD_KSA on X",
        "class":    "",
    },
    {
        "name":     "Saudi Ministry of Defence",
        "platform": "Official MoD on X",
        "logo":     "🇸🇦",
        "url":      "https://mod.gov.sa",
        "summary_url": "https://mod.gov.sa/en/MediaCenter/News/Pages/default.aspx",
        "link_text": "→ Full MoD newsroom",
        "class":    "",
    },
    {
        "name":     "Saudi Foreign Ministry",
        "platform": "Official Statement",
        "logo":     "🇸🇦",
        "url":      "https://www.mofa.gov.sa/en/pages/default.aspx",
        "summary_url": "https://www.mofa.gov.sa/en/pages/default.aspx",
        "link_text": "→ Foreign Ministry",
        "class":    "amber",
    },
    {
        "name":     "EASA (European Aviation Safety)",
        "platform": "Aviation Advisory",
        "logo":     "🌍",
        "url":      "https://ops.group/blog/middle-east-airspace-update/",
        "summary_url": "https://ops.group/blog/middle-east-airspace-update/",
        "link_text": "→ Full airspace update via ops.group",
        "class":    "amber",
    },
    {
        "name":     "Arab News / Saudi Gazette",
        "platform": "English-language news in KSA",
        "logo":     "📰",
        "url":      "https://www.arabnews.com",
        "summary_url": "https://www.arabnews.com",
        "link_text": "→ Arab News",
        "class":    "ok",
    },
]

OFFICIAL_SUMMARY_PROMPT = """
You are summarising an official statement or news page for civilians in Saudi Arabia
during an active armed conflict. Your job is to extract what is most relevant to
civilian safety: what happened, where, and what civilians should do or know.

Rules:
- Only use information explicitly present in the text below.
- Do NOT speculate or infer beyond what the text states.
- Be direct and plain. No diplomatic hedging.
- Max 2 sentences.
- Highlight the most safety-critical fact in <strong> tags.

TEXT FROM SOURCE:
{text}

Respond with ONLY the summary HTML (2 sentences, may include one <strong> tag). No JSON wrapper.
"""

def summarise_official_source(source: dict) -> str:
    """Fetch and summarise one official source. Returns HTML string for the summary."""
    if not source.get("summary_url"):
        return f"<strong>Follow {source['name']}</strong> for real-time updates and guidance."

    raw_text = fetch_official_source_text(source["summary_url"])
    if not raw_text:
        return f"<strong>Follow {source['name']}</strong> for real-time updates and guidance."

    prompt = OFFICIAL_SUMMARY_PROMPT.format(text=raw_text[:3000])
    try:
        msg = ANTHROPIC_CLIENT.messages.create(
            model="claude-opus-4-5",
            max_tokens=200,
            messages=[{"role": "user", "content": prompt}],
        )
        return msg.content[0].text.strip()
    except Exception as e:
        print(f"[official_summary] Failed for {source['name']}: {e}")
        return f"<strong>Follow {source['name']}</strong> for real-time updates and guidance."


def render_official_channels(sources: list[dict]) -> str:
    """Render the full official channels card body."""
    items = []
    for i, source in enumerate(sources):
        summary_html = summarise_official_source(source)
        border = " style=\"border-bottom:none\"" if i == len(sources) - 1 else ""
        items.append(f"""      <div class="channel-item"{border}>
        <div class="channel-logo">{source['logo']}</div>
        <div class="channel-body">
          <div class="channel-name-row"><span class="channel-name">{source['name']}</span><span class="channel-platform">{source['platform']}</span></div>
          <div class="channel-latest {source['class']}">{summary_html}</div>
          <a class="channel-link" href="{source['url']}" target="_blank">{source['link_text']}</a>
        </div>
      </div>""")
    return "\n".join(items)


# ══════════════════════════════════════════════════════════════════════════════
# 6. AIRPORT STATUSES
# ══════════════════════════════════════════════════════════════════════════════

# These are templated. The script checks the ops.group NOTAM page and looks for
# each airport code; if found in a warning context it flips the status to danger.
# This avoids needing a paid aviation data API.

AIRPORTS = [
    {"code": "RUH", "name": "King Khalid Intl.",         "city": "Riyadh",   "default_status": "partial"},
    {"code": "JED", "name": "King Abdulaziz Intl.",       "city": "Jeddah",   "default_status": "partial"},
    {"code": "DMM", "name": "King Fahd Intl.",            "city": "Dammam",   "default_status": "danger"},
    {"code": "MED", "name": "Prince Mohammad bin Abdulaziz", "city": "Madinah", "default_status": "ok"},
    {"code": "AHB", "name": "Abha International",         "city": "Abha",     "default_status": "ok"},
]

STATUS_CONFIG = {
    "ok":      ("ad-ok",      "ab-ok",      "Operating"),
    "partial": ("ad-partial", "ab-partial", "Delays"),
    "danger":  ("ad-danger",  "ab-danger",  "High Risk"),
}

def fetch_airport_statuses() -> dict[str, str]:
    """
    Scrape ops.group NOTAM page for KSA airport mentions.
    Returns dict of ICAO_code → status ("ok" | "partial" | "danger")
    """
    statuses = {a["code"]: a["default_status"] for a in AIRPORTS}
    try:
        resp = requests.get(
            "https://ops.group/blog/middle-east-airspace-update/",
            timeout=10,
            headers={"User-Agent": "Mozilla/5.0"},
        )
        text = resp.text.lower()
        danger_words = ["closed", "suspended", "prohibited", "no-fly", "danger"]

        for airport in AIRPORTS:
            code = airport["code"]
            # look for airport code or city name near danger words
            snippets = [
                text[max(0, m.start()-200):m.end()+200]
                for m in re.finditer(code.lower() + "|" + airport["city"].lower(), text)
            ]
            for snippet in snippets:
                if any(w in snippet for w in danger_words):
                    statuses[code] = "danger"
                    break
    except Exception as e:
        print(f"[airports] Scrape failed: {e}")
    return statuses


def render_airport_rows(statuses: dict[str, str]) -> str:
    rows = []
    for i, airport in enumerate(AIRPORTS):
        status = statuses.get(airport["code"], airport["default_status"])
        dot_class, badge_class, badge_text = STATUS_CONFIG[status]
        border = ' style="border-bottom:none"' if i == len(AIRPORTS) - 1 else ""
        detail_map = {
            "ok":      "No disruptions reported.",
            "partial": "Open but operating with delays. Verify with your airline before travelling.",
            "danger":  "Elevated risk or partial closure in effect. Check with your airline before travelling.",
        }
        rows.append(f"""      <div class="airport-row"{border}>
        <div class="airport-dot {dot_class}"></div>
        <div class="airport-info">
          <div class="airport-name-row"><span class="airport-name">{airport['name']}</span><span class="airport-code">{airport['code']} · {airport['city']}</span><span class="airport-badge {badge_class}">{badge_text}</span></div>
          <div class="airport-detail">{detail_map[status]}</div>
        </div>
      </div>""")
    return "\n".join(rows)


# ══════════════════════════════════════════════════════════════════════════════
# 7. TICKER
# ══════════════════════════════════════════════════════════════════════════════

def build_ticker_items(cards: list[dict], airport_statuses: dict[str, str]) -> list[str]:
    items = []
    # top 5 news headlines
    for card in cards[:5]:
        items.append(card["headline"])
    # airport status items
    for airport in AIRPORTS:
        status = airport_statuses.get(airport["code"], airport["default_status"])
        if status == "danger":
            items.append(f"{airport['city']} ({airport['code']}) airport — elevated risk, verify with your airline")
        elif status == "partial":
            items.append(f"{airport['city']} ({airport['code']}) airport — open with delays, check before travelling")
    # standing safety reminder
    items.append("If you hear explosions: stay indoors, move to an interior room, follow @CD_KSA for all-clear")
    items.append("Saudi Civil Defence (@CD_KSA on X) is the fastest official source for real-time alerts")
    return items


def render_ticker(items: list[str]) -> str:
    # double the items so the CSS marquee loops seamlessly
    doubled = items * 2
    spans = "\n        ".join(f"<span>{item}</span>" for item in doubled)
    return f'<div class="ticker-inner">\n        {spans}\n      </div>'


# ══════════════════════════════════════════════════════════════════════════════
# 8. HTML INJECTION — replace tagged sections
# ══════════════════════════════════════════════════════════════════════════════

def inject(html: str, tag: str, new_content: str) -> str:
    """
    Replace everything between <!-- AUTO:tag:START --> and <!-- AUTO:tag:END -->
    with new_content. If tags don't exist, returns html unchanged.
    """
    pattern = rf"(<!-- AUTO:{re.escape(tag)}:START -->).*?(<!-- AUTO:{re.escape(tag)}:END -->)"
    replacement = rf"\1\n{new_content}\n\2"
    result, count = re.subn(pattern, replacement, html, flags=re.DOTALL)
    if count == 0:
        print(f"[inject] WARNING: tag '{tag}' not found in HTML")
    return result


def build_timestamp() -> str:
    now = datetime.datetime.now(AST)
    return now.strftime("%-d %B %Y, %-H:%M AST")


# ══════════════════════════════════════════════════════════════════════════════
# 9. GITHUB — fetch current file, push updated file
# ══════════════════════════════════════════════════════════════════════════════

def fetch_html_from_github() -> tuple[str, str]:
    """Returns (html_content, sha)"""
    g    = Github(GITHUB_TOKEN)
    repo = g.get_repo(GITHUB_REPO)
    f    = repo.get_contents(GITHUB_FILE_PATH, ref=GITHUB_BRANCH)
    return f.decoded_content.decode("utf-8"), f.sha


def push_html_to_github(html: str, sha: str) -> None:
    g    = Github(GITHUB_TOKEN)
    repo = g.get_repo(GITHUB_REPO)
    repo.update_file(
        path=GITHUB_FILE_PATH,
        message=f"Auto-update: {build_timestamp()}",
        content=html.encode("utf-8"),
        sha=sha,
        branch=GITHUB_BRANCH,
    )
    print(f"[github] Pushed successfully at {build_timestamp()}")


# ══════════════════════════════════════════════════════════════════════════════
# 10. MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print(f"\n{'='*60}")
    print(f"Stay Safe KSA updater — {build_timestamp()}")
    print(f"{'='*60}\n")

    # ── fetch ─────────────────────────────────────────────────────────────────
    print("[1/7] Fetching news articles...")
    articles  = fetch_newsapi_articles()
    articles += fetch_gdelt_articles()
    articles.sort(key=lambda x: x["published"], reverse=True)
    articles = articles[:40]
    print(f"      {len(articles)} articles fetched")

    # ── threat level ──────────────────────────────────────────────────────────
    print("[2/7] Assessing threat level...")
    threat = assess_threat_level(articles)
    if threat:
        print(f"      Level {threat['level']} — {threat['label']}")

    # ── situation updates ─────────────────────────────────────────────────────
    print("[3/7] Building situation update cards...")
    cards = []
    for article in articles[:10]:   # generate up to 10 cards
        card = article_to_event_card(article)
        if card:
            cards.append(card)
    # deduplicate by headline similarity (simple)
    seen_headlines = set()
    unique_cards = []
    for c in cards:
        key = c["headline"][:40].lower()
        if key not in seen_headlines:
            seen_headlines.add(key)
            unique_cards.append(c)
    cards = unique_cards[:7]   # cap at 7 cards
    print(f"      {len(cards)} cards generated")

    # ── airports ──────────────────────────────────────────────────────────────
    print("[4/7] Fetching airport statuses...")
    airport_statuses = fetch_airport_statuses()

    # ── official channels ─────────────────────────────────────────────────────
    print("[5/7] Summarising official sources...")
    official_html = render_official_channels(OFFICIAL_SOURCES)

    # ── fetch current HTML from GitHub ────────────────────────────────────────
    print("[6/7] Fetching current HTML from GitHub...")
    html, sha = fetch_html_from_github()

    # ── inject all sections ───────────────────────────────────────────────────
    print("[7/7] Injecting updated sections...")

    # timestamp
    html = inject(html, "TIMESTAMP", build_timestamp())

    # ticker
    ticker_items = build_ticker_items(cards, airport_statuses)
    html = inject(html, "TICKER", render_ticker(ticker_items))

    # threat level banner
    if threat:
        level     = threat["level"]
        label     = threat["label"]
        desc      = threat["description"]
        # build severity bar: level segments filled, rest off
        bar_segs  = ""
        colors    = ["on-1", "on-2", "on-3", "on-4", "on-4"]
        for i in range(5):
            cls = colors[i] if i < level else "off"
            bar_segs += f'<div class="tb-seg {cls}"></div>'
        threat_html = f"""      <div class="threat-banner">
        <div class="threat-icon">⚠️</div>
        <div>
          <div class="threat-level">{label.capitalize()} Risk — Active Conflict</div>
          <div class="threat-desc">{desc}</div>
        </div>
        <div class="threat-bar-visual">{bar_segs}</div>
      </div>"""
        html = inject(html, "THREAT", threat_html)

    # situation updates feed
    feed_html = "\n".join(
        render_event_card(c, last=(i == len(cards) - 1))
        for i, c in enumerate(cards)
    )
    html = inject(html, "FEED", feed_html)

    # airports
    html = inject(html, "AIRPORTS", render_airport_rows(airport_statuses))

    # official channels
    html = inject(html, "OFFICIAL", official_html)

    # ── push ──────────────────────────────────────────────────────────────────
    push_html_to_github(html, sha)
    print("\n✓ Done.\n")


if __name__ == "__main__":
    main()
