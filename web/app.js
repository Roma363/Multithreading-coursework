const healthBadge = document.getElementById("health-badge");
const ollamaBadge = document.getElementById("ollama-badge");
const statDocs = document.getElementById("stat-docs");
const statTime = document.getElementById("stat-time");
const statThreads = document.getElementById("stat-threads");
const reindexForm = document.getElementById("reindex-form");
const reindexBtn = document.getElementById("reindex-btn");
const threadsInput = document.getElementById("threads-input");

const searchForm = document.getElementById("search-form");
const queryInput = document.getElementById("query-input");
const limitSelect = document.getElementById("limit-select");
const searchBtn = document.getElementById("search-btn");

const pipelinePanel = document.getElementById("pipeline-panel");
const pipelineTiming = document.getElementById("pipeline-timing");
const stageExpansion = document.getElementById("stage-expansion");
const stageSearch = document.getElementById("stage-search");
const stageDone = document.getElementById("stage-done");
const expandedTermsEl = document.getElementById("expanded-terms");
const stageSearchMeta = document.getElementById("stage-search-meta");
const stageDoneMeta = document.getElementById("stage-done-meta");

const resultsSummary = document.getElementById("results-summary");
const resultsList = document.getElementById("results-list");

let activeSocket = null;

function escapeHtml(text) {
  const div = document.createElement("div");
  div.textContent = text;
  return div.innerHTML;
}

function escapeRegExp(text) {
  return text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function highlightSnippet(snippet, terms) {
  let html = escapeHtml(snippet || "");
  const cleanTerms = [...new Set(terms.map((t) => t.trim()).filter((t) => t.length >= 2))];
  if (cleanTerms.length === 0) {
    return html;
  }
  const pattern = new RegExp(`\\b(${cleanTerms.map(escapeRegExp).join("|")})\\b`, "gi");
  html = html.replace(pattern, "<mark>$1</mark>");
  return html;
}

function renderResults(results, timeMs, highlightTerms) {
  resultsList.innerHTML = "";
  if (!Array.isArray(results) || results.length === 0) {
    resultsSummary.textContent = `No matching documents found (${timeMs.toFixed(2)} ms).`;
    return;
  }

  resultsSummary.textContent = `Found ${results.length} result(s) in ${timeMs.toFixed(2)} ms.`;
  results.forEach((item, idx) => {
    const score = Number(item.score || 0);
    const pct = Math.max(2, Math.min(100, Math.round(score * 100)));

    const card = document.createElement("article");
    card.className = "result-card";
    card.innerHTML = `
      <div class="result-header">
        <span class="result-title">#${idx + 1} ${escapeHtml(item.doc_id || "")}</span>
        <div class="score-wrap">
          <div class="score-bar"><div class="score-fill" style="width: ${pct}%"></div></div>
          <span class="score-text">${score.toFixed(4)}</span>
        </div>
      </div>
      <p class="result-snippet">${highlightSnippet(item.snippet || "", highlightTerms)}</p>
    `;
    resultsList.appendChild(card);
  });
}

async function refreshStatus() {
  try {
    const [healthRes, statsRes] = await Promise.all([
      fetch("/api/health"),
      fetch("/api/stats"),
    ]);

    if (healthRes.ok) {
      const health = await healthRes.json();
      healthBadge.textContent = `Server: ${health.status}`;
      healthBadge.className = "badge badge-ok";
      if (health.ollama) {
        ollamaBadge.textContent = "Ollama: online";
        ollamaBadge.className = "badge badge-ok";
      } else {
        ollamaBadge.textContent = "Ollama: fallback";
        ollamaBadge.className = "badge badge-warn";
      }
    } else {
      healthBadge.textContent = "Server: error";
      healthBadge.className = "badge badge-err";
    }

    if (statsRes.ok) {
      const stats = await statsRes.json();
      statDocs.textContent = String(stats.documents ?? "-");
      statTime.textContent = `${Number(stats.index_build_time_ms ?? 0).toFixed(2)} ms`;
      statThreads.textContent = String(stats.threads_used ?? "-");
    }
  } catch {
    healthBadge.textContent = "Server: offline";
    healthBadge.className = "badge badge-err";
    ollamaBadge.textContent = "Ollama: unknown";
    ollamaBadge.className = "badge badge-muted";
  }
}

reindexForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const threads = Number.parseInt(threadsInput.value, 10) || 4;
  reindexBtn.disabled = true;
  reindexBtn.textContent = "Indexing...";
  try {
    const res = await fetch("/api/index", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ threads }),
    });
    const data = await res.json();
    if (!res.ok) {
      resultsSummary.textContent = `Reindex error: ${data.error || res.status}`;
    } else {
      resultsSummary.textContent = `Reindexed ${data.documents_indexed} documents in ${Number(data.time_ms).toFixed(2)} ms.`;
      await refreshStatus();
    }
  } catch (err) {
    resultsSummary.textContent = `Reindex failed: ${err}`;
  } finally {
    reindexBtn.disabled = false;
    reindexBtn.textContent = "Reindex";
  }
});

function resetPipeline() {
  pipelinePanel.classList.remove("hidden");
  pipelineTiming.textContent = "Running...";
  stageExpansion.dataset.state = "active";
  stageSearch.dataset.state = "idle";
  stageDone.dataset.state = "idle";
  expandedTermsEl.innerHTML = '<span class="muted">Expanding query via OllamaQueue...</span>';
  stageSearchMeta.textContent = "Waiting...";
  stageDoneMeta.textContent = "Waiting...";
}

function runRestSearch(query, limit) {
  pipelinePanel.classList.add("hidden");
  resultsSummary.textContent = "Searching...";
  searchBtn.disabled = true;

  fetch("/api/search", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ query, mode: "keyword", limit }),
  })
    .then(async (res) => {
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.error || `HTTP ${res.status}`);
      }
      renderResults(data.results, Number(data.time_ms || 0), query.split(/\s+/));
    })
    .catch((err) => {
      resultsSummary.textContent = `Search failed: ${err.message}`;
      resultsList.innerHTML = "";
    })
    .finally(() => {
      searchBtn.disabled = false;
    });
}

function runWebSocketSearch(query, limit) {
  if (activeSocket) {
    activeSocket.close();
    activeSocket = null;
  }

  resetPipeline();
  resultsSummary.textContent = "Streaming pipeline stages...";
  resultsList.innerHTML = "";
  searchBtn.disabled = true;

  const tStart = performance.now();
  const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
  const ws = new WebSocket(`${proto}//${window.location.host}/ws/search`);
  activeSocket = ws;

  let highlightTerms = query.split(/\s+/);

  ws.addEventListener("open", () => {
    ws.send(JSON.stringify({ query, limit }));
  });

  ws.addEventListener("message", (event) => {
    const msg = JSON.parse(event.data);
    if (msg.stage === "query_expansion") {
      const terms = msg.data?.expanded_terms || [];
      highlightTerms = [...highlightTerms, ...terms];
      stageExpansion.dataset.state = "done";
      stageSearch.dataset.state = "active";
      expandedTermsEl.innerHTML = terms
        .map((t) => `<span class="term-chip">${escapeHtml(t)}</span>`)
        .join("");
      stageSearchMeta.textContent = "Searching inverted index...";
    } else if (msg.stage === "keyword_search") {
      const results = msg.data?.results || [];
      const timeMs = Number(msg.data?.time_ms || 0);
      stageSearch.dataset.state = "done";
      stageDone.dataset.state = "active";
      stageSearchMeta.textContent = `${results.length} hit(s) in ${timeMs.toFixed(2)} ms`;
      renderResults(results, timeMs, highlightTerms);
    } else if (msg.stage === "done") {
      const totalMs = performance.now() - tStart;
      stageDone.dataset.state = "done";
      stageDoneMeta.textContent = "Completed";
      pipelineTiming.textContent = `Total: ${totalMs.toFixed(1)} ms`;
      searchBtn.disabled = false;
      ws.close();
    } else if (msg.stage === "error") {
      stageExpansion.dataset.state = "error";
      resultsSummary.textContent = `WebSocket error: ${msg.error || "Unknown error"}`;
      searchBtn.disabled = false;
      ws.close();
    }
  });

  ws.addEventListener("error", () => {
    stageExpansion.dataset.state = "error";
    resultsSummary.textContent = "WebSocket connection failed.";
    searchBtn.disabled = false;
  });

  ws.addEventListener("close", () => {
    if (activeSocket === ws) {
      activeSocket = null;
    }
    searchBtn.disabled = false;
  });
}

searchForm.addEventListener("submit", (e) => {
  e.preventDefault();
  const query = queryInput.value.trim();
  if (!query) {
    return;
  }
  const limit = Number.parseInt(limitSelect.value, 10) || 10;
  const mode = document.querySelector('input[name="search-mode"]:checked')?.value || "ws";
  if (mode === "ws") {
    runWebSocketSearch(query, limit);
  } else {
    runRestSearch(query, limit);
  }
});

refreshStatus();
