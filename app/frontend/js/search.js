document.addEventListener("DOMContentLoaded", () => {
  const byId = (id) => document.getElementById(id);
  const form = byId("studio-form");
  const input = byId("studio-query-input");
  const submit = byId("btn-studio-search");
  const mode = byId("studio-mode");
  const fusion = byId("studio-fusion-mode");
  const alpha = byId("studio-alpha-slider");
  const index = byId("studio-index");
  const strategyGroup = byId("studio-strategies");
  const state = byId("studio-state");
  const output = byId("studio-output");
  const timing = byId("studio-timing");
  const raw = byId("studio-json");
  const passages = byId("studio-passages");
  const pipeline = byId("studio-pipeline");
  const pipelineDetail = byId("pipeline-detail");
  const labels = { dense: "Dense", bm25: "BM25", hybrid: "Hybrid", rerank: "Rerank" };
  const originalSubmit = submit.innerHTML;
  let activeIndex = null;
  let selected;
  let runs = new Map();

  function element(tag, content, className) {
    const result = document.createElement(tag);
    if (content !== undefined) result.textContent = content;
    if (className) result.className = className;
    return result;
  }

  function syncControls() {
    for (const group of form.querySelectorAll("[data-modes]")) {
      const visible = group.dataset.modes.split(" ").includes(mode.value) &&
        (!group.dataset.index || group.dataset.index === activeIndex) &&
        (!group.dataset.fusion || group.dataset.fusion === fusion.value);
      group.hidden = !visible;
      group.querySelectorAll("select, input").forEach((field) => { field.disabled = !visible; });
    }
    const candidates = byId("studio-candidates");
    candidates.min = byId("studio-k").value || 1;
    if (candidates.value && Number(candidates.value) < Number(candidates.min)) {
      candidates.value = candidates.min;
    }
  }
  mode.addEventListener("change", syncControls);
  fusion.addEventListener("change", syncControls);
  byId("studio-k").addEventListener("input", syncControls);
  document.addEventListener("vectorcore:index", ({ detail }) => {
    activeIndex = detail;
    index.textContent = detail ? detail.toUpperCase() + " · change" : "Unavailable";
    syncControls();
  });
  alpha.addEventListener("input", () => { byId("alpha-val-display").value = alpha.value; });
  byId("studio-example").addEventListener("click", () => {
    input.value = "How does HNSW traverse the graph?";
    input.focus();
  });
  input.addEventListener("input", () => input.setCustomValidity(""));
  syncControls();

  function formatMs(ms) {
    return Number.isFinite(ms) ? ms.toLocaleString(undefined, { maximumFractionDigits: 3 }) + " ms" : "";
  }

  function renderPipeline(strategy, data) {
    const trace = data.pipeline || {};
    const times = data.timing || {};
    const count = data.results.length;
    const stages = {
      query: { label: "Query", detail: data.query },
      embedding: { label: "Embed", ms: trace.embedding?.ms ?? times.embedding_ms, detail: "Convert the query to the vector representation used by the index." },
      dense: { label: "Dense", ms: trace.dense?.ms ?? times.search_ms, count: trace.dense?.count ?? count, detail: "Rank passages by vector similarity." },
      bm25: { label: "BM25", ms: trace.bm25?.ms ?? times.search_ms, count: trace.bm25?.count ?? count, detail: "Rank passages by keyword overlap and term frequency." },
      fusion: { label: trace.fusion?.method === "convex" ? "Weighted fusion" : "RRF fusion", ...trace.fusion, detail: "Merge dense and keyword candidates using the selected fusion strategy." },
      rerank: {
        label: trace.rerank?.method === "cross_encoder" ? "Cross-encoder" : trace.rerank?.method === "lexical" ? "Lexical rerank" : "Rerank",
        ...trace.rerank,
        detail: trace.rerank?.method === "skipped" ? "No candidates were available to rerank." : "Rescore the hybrid candidates before returning the final ranking.",
      },
      results: { label: "Results", count, detail: "These are the ranked passages returned by this request." },
    };
    const activate = (key, button) => {
      pipeline.querySelectorAll("button").forEach((node) => node.setAttribute("aria-pressed", String(node === button)));
      const stage = stages[key];
      const inputs = Number.isInteger(stage.inputs) ? stage.inputs + " input candidates." : "";
      pipelineDetail.textContent = [stage.detail, inputs].filter(Boolean).join(" ");
    };
    const node = (key) => {
      const stage = stages[key];
      const button = element("button", undefined, "pipeline-node");
      button.type = "button";
      button.setAttribute("aria-pressed", "false");
      const info = [formatMs(stage.ms), Number.isInteger(stage.count) ? stage.count + (stage.count === 1 ? " passage" : " passages") : ""].filter(Boolean).join(" · ");
      button.append(element("strong", stage.label));
      if (info) button.append(element("small", info));
      button.addEventListener("click", () => activate(key, button));
      return button;
    };

    const first = node("query");
    const last = node("results");
    const nodes = [first];
    if (strategy === "dense") nodes.push(node("embedding"), node("dense"));
    else if (strategy === "bm25") nodes.push(node("bm25"));
    else {
      const branch = element("div", undefined, "pipeline-branches");
      const dense = element("div", undefined, "pipeline-branch");
      dense.append(node("embedding"), node("dense"));
      const sparse = element("div", undefined, "pipeline-branch");
      sparse.append(node("bm25"));
      branch.append(dense, sparse);
      nodes.push(branch, node("fusion"));
      if (strategy === "rerank") nodes.push(node("rerank"));
    }
    nodes.push(last);
    pipeline.replaceChildren(...nodes);
    activate("results", last);
  }

  function renderPassages(data) {
    passages.replaceChildren();
    if (!data.results.length) {
      passages.append(element("p", "No passages matched this query and its filters.", "search-state"));
      return;
    }

    const head = element("div", undefined, "passage-columns");
    head.append(element("span", "Ranked passages"), element("span", "Score"));
    passages.append(head);
    const results = data.results.map((result, index) => {
      const meta = result.metadata ?? {};
      const score = result.rerank_score ?? result.score;
      const row = element("details", undefined, "passage-row");
      const summary = element("summary");
      const title = element("span", undefined, "passage-title");
      const documentTitle = meta.title || meta.metadata?.title;
      title.append(element("strong", documentTitle || meta.source || result.id));
      const page = meta.page ?? meta.metadata?.page;
      const chunk = result.id?.match(/_sent_(\d+)$/);
      const context = [Number.isInteger(page) ? "Page " + page : null, meta.year ?? meta.metadata?.year,
        meta.metadata?.section || (chunk ? "Chunk " + (Number(chunk[1]) + 1) : null)]
        .filter(Boolean).join(" · ");
      if (context && context !== title.textContent) title.append(element("small", context));
      summary.append(element("span", String(index + 1).padStart(2, "0"), "passage-rank"), title,
        element("span", Number.isFinite(score) ? score.toFixed(4) : "—", "passage-score"));
      row.append(summary);
      row.addEventListener("toggle", () => {
        if (!row.open || row.childElementCount > 1) return;
        const body = element("div", undefined, "passage-body");
        const provenance = [
          Number.isInteger(result.dense_rank) ? "Dense #" + result.dense_rank : null,
          Number.isInteger(result.bm25_rank) ? "BM25 #" + result.bm25_rank : null,
          Number.isInteger(result.original_rank) ? "Before rerank #" + result.original_rank : null,
        ].filter(Boolean);
        if (provenance.length) body.append(element("p", provenance.join(" · "), "mono"));
        body.append(element("p", result.text ?? meta.text ?? "This passage has no text."));
        const metadata = element("details", undefined, "passage-metadata");
        metadata.append(element("summary", "Metadata"), element("pre", JSON.stringify(meta, null, 2)));
        body.append(metadata);
        row.append(body);
      });
      return row;
    });
    passages.append(...results);
  }

  function renderSelected() {
    const run = runs.get(selected);
    const data = run?.data;
    strategyGroup.querySelectorAll("button").forEach((button) => {
      const active = button.dataset.strategy === selected;
      button.setAttribute("aria-pressed", String(active));
    });
    output.hidden = !data;
    state.hidden = Boolean(data);
    if (!data) {
      timing.textContent = "";
      state.textContent = run?.error || ("Running " + labels[selected] + " search…");
      state.classList.toggle("is-error", Boolean(run?.error));
      state.classList.toggle("is-loading", !run?.error);
      return;
    }
    const ms = formatMs(data.timing?.total_ms ?? data.timing?.search_ms);
    timing.textContent = [data.results.length + (data.results.length === 1 ? " result" : " results"), ms].filter(Boolean).join(" · ");
    renderPipeline(selected, data);
    renderPassages(data);
    raw.textContent = JSON.stringify(data, null, 2);
  }

  function setupStrategies(names) {
    strategyGroup.replaceChildren(...names.map((strategy) => {
      const button = element("button", labels[strategy]);
      button.type = "button";
      button.dataset.strategy = strategy;
      button.addEventListener("click", () => {
        if (selected === strategy) return;
        selected = strategy;
        renderSelected();
      });
      return button;
    }));
    strategyGroup.hidden = names.length === 1;
  }

  const value = (id) => Number(byId(id).value);
  function searchBodies(query) {
    const k = value("studio-k");
    const year = value("studio-year-filter");
    const base = { query, k, filter: year ? { year: { $gte: year } } : null };
    const dense = { ...base };
    if (activeIndex === "hnsw" && value("studio-ef")) dense.ef_search = value("studio-ef");
    if (activeIndex === "ivf" && value("studio-nprobe")) dense.nprobe = value("studio-nprobe");
    const hybrid = { ...base, fusion_method: fusion.value, alpha: Number(alpha.value), trace: true };
    if (fusion.value === "rrf" && value("studio-rrf")) hybrid.rrf_k = value("studio-rrf");
    return { dense, bm25: base, hybrid, rerank: { ...hybrid, initial_k: value("studio-candidates") || Math.max(15, k) } };
  }

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (submit.disabled) return;
    const query = input.value.trim();
    if (!query) {
      input.setCustomValidity("Enter a search query.");
      input.reportValidity();
      return;
    }
    const names = mode.value === "compare" ? Object.keys(labels) : [mode.value];
    const bodies = searchBodies(query);
    runs = new Map(names.map((name) => [name, {}]));
    selected = names.includes("hybrid") ? "hybrid" : names[0];
    submit.disabled = true;
    submit.textContent = "Searching…";
    setupStrategies(names);
    renderSelected();
    try {
      await Promise.all(names.map(async (name) => {
        const run = runs.get(name);
        try {
          const response = await fetch("/api/search/" + name, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            signal: AbortSignal.timeout(45000),
            body: JSON.stringify(bodies[name]),
          });
          if (!response.ok) throw new Error("Search failed (HTTP " + response.status + "). Try again.");
          const data = await response.json();
          if (!Array.isArray(data.results)) throw new Error("The engine returned an invalid search response.");
          run.data = data;
          const ms = formatMs(data.timing?.total_ms ?? data.timing?.search_ms);
          if (ms) document.dispatchEvent(new CustomEvent("vectorcore:activity", { detail: { label: labels[name] + " search", value: ms } }));
        } catch (error) {
          run.error = error.name === "TimeoutError" ? "Search timed out. Try again." :
            error instanceof TypeError ? "Could not connect to the search engine. Try again." : error.message;
        }
        if (selected === name) renderSelected();
      }));
    } finally {
      submit.disabled = false;
      submit.innerHTML = originalSubmit;
    }
  });

  byId("studio-copy").addEventListener("click", async () => {
    let message = "Search response copied.";
    try {
      await navigator.clipboard.writeText(raw.textContent);
    } catch {
      const selection = getSelection();
      const range = document.createRange();
      range.selectNodeContents(raw);
      selection.removeAllRanges();
      selection.addRange(range);
      message = "Response selected. Use your system copy shortcut.";
    }
    document.dispatchEvent(new CustomEvent("vectorcore:toast", { detail: message }));
  });
});
