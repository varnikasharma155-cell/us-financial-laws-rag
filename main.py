from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from typing import Optional
import logging, uvicorn, sys, os

sys.path.insert(0, os.path.dirname(__file__))
from rag_pipeline import RagPipeline

logger = logging.getLogger(__name__)

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

pipeline: RagPipeline = None


@app.on_event("startup")
def startup_event():
    global pipeline
    logger.info("Loading RAG Pipeline...")
    pipeline = RagPipeline()
    logger.info("RAG Pipeline ready!")


def get_pipeline() -> RagPipeline:
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not ready yet.")
    return pipeline


class QueryRequest(BaseModel):
    question: str
    industry: Optional[str] = None


class VerificationResult(BaseModel):
    overlap_score: float
    verified_citation: list
    unverfied_citation: list
    status: str


class ClaimCheckResult(BaseModel):
    verdict: str
    details: str


class QueryResponse(BaseModel):
    question: str
    answer: str
    verification: VerificationResult
    claim_check: Optional[ClaimCheckResult] = None
    sources_used: list[str] = []


@app.get("/health")
def health_check(rag: RagPipeline = Depends(get_pipeline)):
    return {
        "status": "ok",
        "chromadb_records": rag.collection.count(),
        "bm25_chunks": len(rag.bm25_chunks),
    }


@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest, rag: RagPipeline = Depends(get_pipeline)):
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    filters = {"industry": request.industry} if request.industry else None

    result = rag.query(
        question=request.question,
        filters=filters,
        verbose=False,
    )

    if result is None:
        return QueryResponse(
            question=request.question,
            answer="This question is outside the scope of the US Financial Laws dataset. I cannot answer it from the available context.",
            verification=VerificationResult(
                overlap_score=0.0,
                verified_citation=[],
                unverfied_citation=[],
                status="OUT OF SCOPE",
            ),
        )

    return QueryResponse(
        question=result["question"],
        answer=result["answer"],
        verification=VerificationResult(**result["verification"]),
        sources_used=result.get("sources_used", []),
        claim_check=result.get("claim_check"),
    )


@app.get("/", response_class=HTMLResponse)
def home():
    return """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<title>US Financial Laws RAG</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500&display=swap" rel="stylesheet">
<style>
  :root {
    --c1: #a8c7d6; --c2: #84aabc; --c3: #5c93aa; --c4: #4b7a90; --c5: #355c7d;
    --bg: #eef2f5; --surface: #ffffff; --surface-soft: #f6f9fb; --border: #dbe4ea;
    --text-primary: #223138; --text-secondary: #6c7f89; --text-muted: #9fb0ba;
    --font-body: 'Inter', sans-serif; --font-mono: 'IBM Plex Mono', monospace;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: var(--font-body); background: var(--bg); color: var(--text-primary); min-height: 100vh; }

  .topbar {
    display: flex; align-items: center; justify-content: center; gap: 10px;
    padding: 18px 20px; border-bottom: 1px solid var(--border); background: var(--surface);
  }
  .title-mark { width: 30px; height: 30px; border-radius: 8px; background: linear-gradient(155deg, var(--c3), var(--c5)); display: flex; align-items: center; justify-content: center; flex-shrink: 0; }
  .title-mark svg { width: 15px; height: 15px; }
  .brand-title { font-size: 1.3rem; font-weight: 700; background: linear-gradient(135deg, var(--c4), var(--c5)); -webkit-background-clip: text; background-clip: text; color: transparent; }

  .ask-bar { max-width: 1080px; margin: 22px auto 0; padding: 0 20px; }
  .ask-box {
    display: flex; align-items: center; gap: 10px;
    background: var(--surface); border: 1.5px solid var(--border); border-radius: 14px;
    padding: 10px 10px 10px 18px;
    transition: border-color 0.15s, box-shadow 0.15s;
  }
  .ask-box:focus-within { border-color: var(--c3); box-shadow: 0 0 0 4px rgba(92,147,170,0.12); }
  .ask-box input {
    flex: 1; border: none; outline: none; background: transparent;
    font-family: var(--font-body); font-size: 0.95rem; color: var(--text-primary);
  }
  .ask-box input::placeholder { color: var(--text-muted); }
  .pill-row { display: flex; gap: 7px; margin-top: 8px; flex-wrap: wrap; }
  .pill {
    padding: 5px 12px; border-radius: 16px; border: 1.5px solid var(--border);
    background: var(--surface); color: var(--text-secondary); font-size: 0.76rem;
    font-weight: 500; cursor: pointer; transition: all 0.15s; user-select: none;
  }
  .pill:hover { border-color: var(--c2); color: var(--c5); }
  .pill.selected { background: var(--c4); border-color: var(--c4); color: #fff; }

  button#askBtn {
    background: var(--c4); color: #fff; border: none; border-radius: 10px;
    width: 40px; height: 40px; flex-shrink: 0; cursor: pointer;
    display: flex; align-items: center; justify-content: center;
    transition: background 0.15s, transform 0.1s;
  }
  button#askBtn:hover { background: var(--c5); }
  button#askBtn:active { transform: scale(0.94); }
  button#askBtn:disabled { background: var(--border); cursor: not-allowed; }

  button#clearBtn {
    background: var(--surface-soft); border: 1.5px solid var(--border); color: var(--text-secondary);
    border-radius: 10px; width: 40px; height: 40px; flex-shrink: 0; cursor: pointer;
    display: flex; align-items: center; justify-content: center;
    transition: all 0.15s;
  }
  button#clearBtn:hover { border-color: #e39a9a; color: #c94c4c; background: #fbe7e7; }
  button#clearBtn svg { width: 16px; height: 16px; }

  .spinner-dots { display: none; gap: 4px; }
  .spinner-dots .dot { width: 5px; height: 5px; border-radius: 50%; background: #fff; animation: pulse 1s ease-in-out infinite; }
  .spinner-dots .dot:nth-child(2) { animation-delay: 0.15s; }
  .spinner-dots .dot:nth-child(3) { animation-delay: 0.3s; }
  @keyframes pulse { 0%, 100% { opacity: 0.3; } 50% { opacity: 1; } }

  .layout { display: flex; max-width: 1080px; margin: 0 auto; padding: 28px 20px 60px; gap: 28px; align-items: flex-start; }
  .dossier-main { flex: 1.5; min-width: 0; }
  .case-tag {
    font-family: var(--font-mono); font-size: 0.72rem; color: var(--c5);
    background: var(--c1); display: inline-block; padding: 3px 10px; border-radius: 6px; margin-bottom: 14px;
  }
  .dossier-main h2 { font-size: 1.35rem; font-weight: 700; margin-bottom: 18px; color: var(--text-primary); line-height: 1.4; }

  .answer-box {
    font-size: 1.05rem; line-height: 1.9; background: var(--surface);
    border: 1px solid var(--border); border-radius: 14px; padding: 26px;
    opacity: 0; transform: translateY(6px); transition: opacity 0.35s ease, transform 0.35s ease;
  }
  .answer-box.show { opacity: 1; transform: translateY(0); }
  .answer-box .cite {
    font-family: var(--font-mono); font-size: 0.72em; color: var(--c5); background: var(--c1);
    padding: 1px 6px; border-radius: 5px; margin: 0 1px; cursor: pointer; font-weight: 600; transition: background 0.15s;
  }
  .answer-box .cite:hover { background: var(--c2); }
  .answer-box.error-answer { color: #c94c4c; background: #fbe7e7; border-color: #f0bcbc; }

  .placeholder {
    background: var(--surface); border: 1px dashed var(--border); border-radius: 14px;
    padding: 40px 26px; text-align: center; color: var(--text-muted); font-size: 0.9rem;
  }

  .rail { display: flex; align-items: center; gap: 6px; background: var(--surface); border: 1px solid var(--border); border-radius: 14px; padding: 26px; }
  .rail-step { display: flex; align-items: center; gap: 7px; font-size: 0.78rem; color: var(--text-muted); font-weight: 500; }
  .rail-dot { width: 7px; height: 7px; border-radius: 50%; background: var(--border); transition: background 0.3s, transform 0.3s; }
  .rail-line { flex: 1; height: 1px; background: var(--border); position: relative; overflow: hidden; min-width: 30px; }
  .rail-line::after { content: ''; position: absolute; left: 0; top: 0; height: 100%; width: 0%; background: var(--c3); transition: width 0.5s ease; }
  .rail-step.active .rail-dot { background: var(--c3); transform: scale(1.3); }
  .rail-step.done .rail-dot { background: var(--c4); }
  .rail.step-2 .rail-line::after { width: 100%; }

  .dossier-side { flex: 1; min-width: 0; }
  .card { background: var(--surface); border: 1px solid var(--border); border-radius: 14px; padding: 20px; margin-bottom: 16px; }
  .stat-label { font-size: 0.72rem; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.5px; margin-bottom: 10px; font-weight: 600; }

  .badge { display: inline-flex; align-items: center; gap: 6px; padding: 4px 12px; border-radius: 20px; font-size: 0.78rem; font-weight: 700; }
  .badge::before { content: ''; width: 6px; height: 6px; border-radius: 50%; }
  .badge.PASS { background: #e3f3ea; color: #2f9e63; } .badge.PASS::before { background: #2f9e63; }
  .badge.PARTIAL { background: #fbf1de; color: #c68a1f; } .badge.PARTIAL::before { background: #c68a1f; }
  .badge.LOW { background: #fbe7e7; color: #c94c4c; } .badge.LOW::before { background: #c94c4c; }
  .badge.OUT { background: #eaeef1; color: #7b8a95; } .badge.OUT::before { background: #7b8a95; }

  .meter { display: flex; gap: 3px; width: 100%; height: 7px; margin-top: 10px; }
  .meter-seg { flex: 1; background: var(--border); border-radius: 2px; transition: background 0.3s; }
  .meter-seg.filled { background: var(--c3); }
  .meter-value { font-size: 0.82rem; font-weight: 700; color: var(--text-primary); margin-top: 8px; }

  .source-row {
    display: flex; align-items: center; justify-content: space-between; padding: 10px 12px;
    background: var(--surface-soft); border: 1.5px solid transparent; border-radius: 9px;
    margin-bottom: 6px; font-size: 0.82rem; transition: border-color 0.25s, background 0.25s;
  }
  .source-row:last-child { margin-bottom: 0; }
  .source-row.highlight { border-color: var(--c3); background: #eaf2f5; }
  .source-row .file { color: var(--text-primary); font-weight: 500; }
  .source-row .num {
    font-family: var(--font-mono); font-size: 0.72rem; color: var(--c5); background: var(--c1);
    padding: 2px 8px; border-radius: 6px; margin-right: 10px; font-weight: 700;
  }
  .source-row .chunk { font-family: var(--font-mono); font-size: 0.76rem; color: var(--text-secondary); }

  .history-item { padding: 10px 0; border-bottom: 1px solid var(--border); font-size: 0.85rem; color: var(--text-secondary); }
  .history-item:last-child { border-bottom: none; }
  .history-item .meta { font-size: 0.7rem; color: var(--text-muted); margin-top: 3px; }
  .history-empty { font-size: 0.82rem; color: var(--text-muted); }

  .history-row { display: flex; align-items: center; justify-content: space-between; gap: 10px; }
  .arrow-btn { background: none; border: none; cursor: pointer; color: var(--text-muted); padding: 4px; display: flex; align-items: center; transition: transform 0.2s, color 0.15s; }
  .arrow-btn:hover { color: var(--c4); }
  .arrow-btn.open { transform: rotate(90deg); }
  .verdict-panel { margin-top: 8px; padding: 10px 12px; background: var(--surface-soft); border: 1px solid var(--border); border-radius: 9px; font-size: 0.78rem; color: var(--text-secondary); }
  .verdict-panel .line { margin-bottom: 4px; }
  .verdict-panel .details { margin-top: 6px; white-space: pre-wrap; line-height: 1.5; }
</style>
</head>
<body>

<div class="topbar">
  <div class="title-mark">
    <svg viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
      <path d="M12 2L3 7V9H21V7L12 2Z" fill="#fff"/>
      <rect x="4" y="10" width="2.5" height="9" fill="#fff"/>
      <rect x="10.75" y="10" width="2.5" height="9" fill="#fff"/>
      <rect x="17.5" y="10" width="2.5" height="9" fill="#fff"/>
      <rect x="3" y="20" width="18" height="2" fill="#fff"/>
    </svg>
  </div>
  <div class="brand-title">US Financial Laws RAG</div>
</div>

<div class="ask-bar">
  <div class="ask-box">
    <input type="text" id="question" placeholder="Ask about deposit insurance, Reg Z, KYC requirements...">
    <button id="askBtn" onclick="runQuery()">
      <svg id="sendIcon" width="16" height="16" viewBox="0 0 24 24" fill="none"><path d="M4 12L20 4L13 20L11 13L4 12Z" fill="#fff"/></svg>
      <span class="spinner-dots" id="spinnerDots"><span class="dot"></span><span class="dot"></span><span class="dot"></span></span>
    </button>
    <button id="clearBtn" onclick="clearAll()" title="Clear">
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
        <path d="M3 6h18"/><path d="M8 6V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"/><path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6"/>
      </svg>
    </button>
  </div>
  <div class="pill-row" id="industryPills">
    <div class="pill selected" data-value="">All industries</div>
    <div class="pill" data-value="Banking">Banking</div>
    <div class="pill" data-value="Securities">Securities</div>
    <div class="pill" data-value="Consumer Finance">Consumer finance</div>
    <div class="pill" data-value="Commodities">Commodities</div>
    <div class="pill" data-value="Fintech and Payment Processing">Fintech and payments</div>
  </div>
</div>

<div class="layout">
  <div class="dossier-main" id="dossierMain">
    <div class="placeholder">Ask a question above to open a dossier for it.</div>
  </div>

  <div class="dossier-side">
    <div class="card" id="verificationCard" style="display:none;">
      <div class="stat-label">Verification</div>
      <div id="statusBadgeWrap"></div>
      <div class="meter" id="meter"></div>
      <div class="meter-value" id="overlapValue"></div>
    </div>
    <div class="card" id="sourcesCard" style="display:none;">
      <div class="stat-label">Cited sources</div>
      <div id="sourcesList"></div>
    </div>
    <div class="card">
      <div class="stat-label">Recent questions</div>
      <div id="historyList"><div class="history-empty">No questions yet.</div></div>
    </div>
  </div>
</div>

<script>
  let selectedIndustry = '';
  let history = [];

  document.querySelectorAll('.pill').forEach(function(p) {
    p.addEventListener('click', function() {
      document.querySelectorAll('.pill').forEach(function(x) { x.classList.remove('selected'); });
      p.classList.add('selected');
      selectedIndustry = p.dataset.value;
    });
  });

  const input = document.getElementById('question');
  input.addEventListener('keydown', function(e) { if (e.key === 'Enter') runQuery(); });

  function escapeHtml(str) {
    const div = document.createElement('div');
    div.textContent = str;
    return div.innerHTML;
  }

  function meterHtml(score) {
    const filled = Math.round(score * 10);
    let html = '';
    for (let i = 0; i < 10; i++) html += '<div class="meter-seg ' + (i < filled ? 'filled' : '') + '"></div>';
    return html;
  }

  function statusToClass(status) {
    const map = { 'PASS': 'PASS', 'PARTIAL': 'PARTIAL', 'LOW OVERLAP': 'LOW', 'OUT OF SCOPE': 'OUT' };
    return map[status] || 'OUT';
  }

  function attachCiteHandlers() {
    document.querySelectorAll('.cite').forEach(function(c) {
      c.addEventListener('mouseenter', function() {
        document.querySelectorAll('.source-row').forEach(function(r) { r.classList.remove('highlight'); });
        const row = document.querySelector('.source-row[data-src="' + c.dataset.src + '"]');
        if (row) row.classList.add('highlight');
      });
      c.addEventListener('mouseleave', function() {
        document.querySelectorAll('.source-row').forEach(function(r) { r.classList.remove('highlight'); });
      });
    });
  }

  // Small right-pointing arrow icon
  const arrowSvg = '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><path d="M9 6l6 6-6 6"/></svg>';

  // Turn the backend verdict into a readable label
  function claimLabel(cc) {
    if (!cc) return 'Not run';
    const map = {
      'SUPPORTED': 'Supported',
      'CHECK NEEDED': 'Needs review',
      'NO CITATIONS': 'No citations to check',
      'UNAVAILABLE': 'Unavailable'
    };
    return map[cc.verdict] || cc.verdict;
  }

  // Open or close the panel for one history item
  function toggleVerdict(i) {
    history[i].open = !history[i].open;
    renderHistory();
  }

  function renderHistory() {
    const list = document.getElementById('historyList');
    if (history.length === 0) {
      list.innerHTML = '<div class="history-empty">No questions yet.</div>';
      return;
    }
    list.innerHTML = history.map(function(h, i) {
      // The panel is only built when this item is open
      let panel = '';
      if (h.open) {
        panel = '<div class="verdict-panel">' +
          '<div class="line">Overlap check: <b>' + escapeHtml(h.status) + '</b></div>' +
          '<div class="line">Claim check: <b>' + escapeHtml(claimLabel(h.claim)) + '</b></div>';
        // Show the judge's explanation only when it found a problem
        if (h.claim && h.claim.verdict === 'CHECK NEEDED') {
          panel += '<div class="details">' + escapeHtml(h.claim.details) + '</div>';
        }
        panel += '</div>';
      }
      return '<div class="history-item">' +
        '<div class="history-row"><span>' + escapeHtml(h.q) + '</span>' +
        '<button class="arrow-btn ' + (h.open ? 'open' : '') + '" onclick="toggleVerdict(' + i + ')" title="Show verdict">' + arrowSvg + '</button></div>' +
        '<div class="meta">' + escapeHtml(h.industry) + ' &middot; ' + escapeHtml(h.status) + '</div>' +
        panel + '</div>';
    }).join('');
  }

  function setStep(rail, step) {
    rail.className = 'rail step-' + step;
    rail.querySelectorAll('.rail-step').forEach(function(s) {
      const n = parseInt(s.dataset.step);
      s.classList.toggle('active', n === step);
      s.classList.toggle('done', n < step);
    });
  }

  function clearAll() {
    input.value = '';
    history = [];
    renderHistory();
    document.getElementById('verificationCard').style.display = 'none';
    document.getElementById('sourcesCard').style.display = 'none';
    document.getElementById('dossierMain').innerHTML =
      '<div class="placeholder">Ask a question above to open a dossier for it.</div>';
  }

  async function runQuery() {
    const q = input.value.trim();
    if (!q) return;

    const btn = document.getElementById('askBtn');
    const sendIcon = document.getElementById('sendIcon');
    const dots = document.getElementById('spinnerDots');
    const main = document.getElementById('dossierMain');

    btn.disabled = true;
    sendIcon.style.display = 'none';
    dots.style.display = 'flex';

    main.innerHTML =
      '<div class="case-tag">' + escapeHtml(selectedIndustry || 'all industries') + ' &middot; in progress</div>' +
      '<h2>' + escapeHtml(q) + '</h2>' +
      '<div class="rail" id="rail">' +
        '<div class="rail-step active" data-step="1"><span class="rail-dot"></span>Retrieve</div>' +
        '<div class="rail-line"></div>' +
        '<div class="rail-step" data-step="2"><span class="rail-dot"></span>Answer</div>' +
      '</div>';

    try {
      const response = await fetch('/query', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question: q, industry: selectedIndustry || null }),
      });

      if (!response.ok) {
        const err = await response.json();
        main.innerHTML =
          '<div class="case-tag">error</div>' +
          '<h2>' + escapeHtml(q) + '</h2>' +
          '<div class="answer-box show error-answer">' + escapeHtml(err.detail || 'Something went wrong.') + '</div>';
        return;
      }

      const data = await response.json();
      const v = data.verification;
      const badgeClass = statusToClass(v.status);

      const answerHtml = escapeHtml(data.answer).replace(/\\[(\\d+)\\]/g, function(m, n) {
        return '<span class="cite" data-src="' + n + '">' + n + '</span>';
      });

      main.innerHTML =
        '<div class="case-tag">' + escapeHtml(selectedIndustry || 'all industries') + ' &middot; ' + v.status.toLowerCase() + '</div>' +
        '<h2>' + escapeHtml(q) + '</h2>' +
        '<div class="answer-box" id="answerBox">' + answerHtml + '</div>';
      requestAnimationFrame(function() { document.getElementById('answerBox').classList.add('show'); });

      document.getElementById('verificationCard').style.display = 'block';
      document.getElementById('statusBadgeWrap').innerHTML = '<span class="badge ' + badgeClass + '">' + v.status + '</span>';
      document.getElementById('meter').innerHTML = meterHtml(v.overlap_score);
      document.getElementById('overlapValue').textContent = v.overlap_score;

      const sourcesCard = document.getElementById('sourcesCard');
      if (data.sources_used && data.sources_used.length > 0) {
        sourcesCard.style.display = 'block';
        document.getElementById('sourcesList').innerHTML = data.sources_used.map(function(s) {
          const parts = s.split(' | ');
          const num = (parts[0] || '').replace(/[\\[\\]]/g, '');
          const file = parts[1] || '';
          const chunk = parts[2] || '';
          return '<div class="source-row" data-src="' + num + '"><span><span class="num">' + num + '</span><span class="file">' + escapeHtml(file) + '</span></span><span class="chunk">chunk ' + escapeHtml(chunk) + '</span></div>';
        }).join('');
      } else {
        sourcesCard.style.display = 'none';
      }

      attachCiteHandlers();

      history.unshift({ q: q, industry: selectedIndustry || 'all industries', status: v.status, claim: data.claim_check, open: false });
      renderHistory();

    } catch (e) {
      main.innerHTML =
        '<div class="case-tag">error</div>' +
        '<h2>' + escapeHtml(q) + '</h2>' +
        '<div class="answer-box show error-answer">Network error: ' + escapeHtml(e.message) + '</div>';
    } finally {
      btn.disabled = false;
      sendIcon.style.display = 'block';
      dots.style.display = 'none';
      input.value = '';
    }
  }
</script>

</body>
</html>
"""


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8001, reload=False)


#uvicorn main:app --host 0.0.0.0 --port 8001
#http://localhost:8001
