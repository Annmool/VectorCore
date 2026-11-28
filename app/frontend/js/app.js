/**
 * VectorCore Research Console Application Logic
 */

document.addEventListener("DOMContentLoaded", () => {
  const escapeHtml = (value) => String(value ?? "").replace(/[&<>\"']/g, (char) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  })[char]);
  const byId = (id) => document.getElementById(id);
  const navItems = [...document.querySelectorAll(".nav-item[data-tab]")];
  const tabPanes = [...document.querySelectorAll(".tab-pane")];
  const layout = document.querySelector(".app-container");
  const main = byId("main-content");
  const mobile = matchMedia("(max-width: 760px)");
  const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
  const toggle = byId("nav-toggle");
  const scrim = byId("nav-scrim");
  const settings = byId("settings-modal");
  const indexSelect = byId("index-type-select");
  const settingsStatus = byId("settings-status");
  const saveIndex = byId("btn-save-settings");
  const palette = byId("command-palette");
  const commandInput = byId("command-input");
  const commandItems = byId("command-items");
  const toast = byId("console-toast");
  const recent = [];
  let activeTab;
  let toastTimer;
  let activeIndex;
  let statusRequest = 0;
  let commandCursor = 0;

  function showToast(message) {
    clearTimeout(toastTimer);
    toast.hidden = false;
    toast.textContent = message;
    toastTimer = setTimeout(() => { toast.hidden = true; }, 4500);
  }
  document.addEventListener("vectorcore:toast", ({ detail }) => showToast(detail));

  function setNavigation(open) {
    if (mobile.matches) {
      layout.classList.toggle("nav-open", open);
      scrim.hidden = !open;
      byId("console-navigation").inert = !open;
      main.inert = open;
    } else {
      layout.classList.toggle("nav-collapsed", !open);
      localStorage.setItem("vectorcore_nav_collapsed", String(!open));
    }
    toggle.setAttribute("aria-expanded", String(open));
  }

  function syncNavigation() {
    layout.classList.remove("nav-open");
    scrim.hidden = true;
    byId("console-navigation").inert = false;
    main.inert = false;
    setNavigation(!mobile.matches && localStorage.getItem("vectorcore_nav_collapsed") !== "true");
  }
  syncNavigation();
  mobile.addEventListener("change", syncNavigation);
  toggle.addEventListener("click", () => {
    const open = toggle.getAttribute("aria-expanded") === "false";
    setNavigation(open);
    if (open && mobile.matches) navItems.find((item) => item.dataset.tab === activeTab)?.focus();
  });
  scrim.addEventListener("click", () => { setNavigation(false); toggle.focus(); });

  function navigate(target, { updateHash = true, focus = false } = {}) {
    const current = navItems.find((item) => item.dataset.tab === target);
    if (!current) return;
    const changed = activeTab !== target;
    activeTab = target;
    for (const item of navItems) {
      item.classList.toggle("active", item === current);
      if (item === current) item.setAttribute("aria-current", "page");
      else item.removeAttribute("aria-current");
    }
    for (const pane of tabPanes) pane.classList.toggle("active", pane.id === "pane-" + target);
    byId("topbar-crumb-active").textContent = current.textContent.trim();
    if (updateHash && location.hash !== "#" + target) history.pushState(null, "", "#" + target);
    if (mobile.matches) setNavigation(false);
    if (changed) {
      main.scrollTop = 0;
      if (target === "hnsw-visualizer") fetchAndRenderHNSWGraph();
      else stopTracePlayback();
      if (target === "embedding-projector") fetchAndRenderProjector();
    }
    if (focus) {
      const heading = byId("pane-" + target).querySelector("h1");
      heading.tabIndex = -1;
      heading.focus({ preventScroll: true });
    }
  }

  function navigateHash() {
    const target = location.hash.slice(1);
    if (target === "main-content") return;
    navigate(navItems.some((item) => item.dataset.tab === target) ? target : "overview", { updateHash: false });
  }
  for (const item of navItems) item.addEventListener("click", () => navigate(item.dataset.tab, { focus: true }));
  document.querySelectorAll("[data-go]").forEach((button) => {
    button.addEventListener("click", () => navigate(button.dataset.go, { focus: true }));
  });
  addEventListener("hashchange", navigateHash);

  const theme = byId("btn-theme-toggle");
  function setTheme(light) {
    if (light) document.documentElement.dataset.theme = "light";
    else delete document.documentElement.dataset.theme;
    theme.setAttribute("aria-pressed", String(light));
  }
  setTheme(localStorage.getItem("vectorcore_theme") === "light");
  theme.addEventListener("click", () => {
    const light = document.documentElement.dataset.theme !== "light";
    localStorage.setItem("vectorcore_theme", light ? "light" : "dark");
    setTheme(light);
    if (activeTab === "hnsw-visualizer") renderHNSWCanvas(hnswGraphData);
    if (activeTab === "embedding-projector" && projData) renderProjectorCanvas();
  });

  const help = byId("help-modal");
  byId("btn-topbar-help").addEventListener("click", () => help.showModal());
  const shortcuts = /Mac|iPhone|iPad/.test(navigator.platform) ? "⌘" : "Ctrl";
  document.querySelectorAll("[data-shortcut]").forEach((kbd) => {
    kbd.textContent = shortcuts + " " + kbd.dataset.shortcut;
  });

  function openSettings() {
    if (settings.open) return;
    if (!indexSelect.disabled) {
      if (activeIndex) indexSelect.value = activeIndex;
      saveIndex.disabled = !activeIndex;
      settingsStatus.textContent = activeIndex ? "" : "Waiting for the engine connection.";
    }
    settings.showModal();
  }
  byId("btn-sidebar-settings").addEventListener("click", openSettings);
  byId("studio-index").addEventListener("click", openSettings);

  const commands = [
    ...navItems.map((item) => ({ name: item.textContent.trim(), run: () => navigate(item.dataset.tab, { focus: true }) })),
    { name: "Index settings", run: openSettings },
    { name: "API reference", run: () => { location.href = "/docs"; } },
    { name: "Company workspace", run: () => { location.href = "/workspace/"; } },
    { name: "Keyboard shortcuts", run: () => help.showModal() },
    { name: "Switch color theme", run: () => theme.click() },
  ];
  let visibleCommands = commands;
  function selectCommand(index) {
    commandCursor = index;
    [...commandItems.querySelectorAll("button")].forEach((button, i) => {
      button.classList.toggle("selected", i === index);
      button.setAttribute("aria-selected", String(i === index));
    });
    const selected = byId("command-option-" + index);
    if (selected) {
      commandInput.setAttribute("aria-activedescendant", selected.id);
      selected.scrollIntoView({ block: "nearest" });
    } else {
      commandInput.removeAttribute("aria-activedescendant");
    }
  }
  function runCommand(index) {
    const command = visibleCommands[index];
    if (!command) return;
    palette.close();
    command.run();
  }
  function renderCommands() {
    const term = commandInput.value.toLowerCase().trim();
    visibleCommands = commands.filter((command) => command.name.toLowerCase().includes(term));
    commandItems.replaceChildren(...visibleCommands.map((command, index) => {
      const button = document.createElement("button");
      button.id = "command-option-" + index;
      button.textContent = command.name;
      button.type = "button";
      button.setAttribute("role", "option");
      button.tabIndex = -1;
      button.addEventListener("click", () => runCommand(index));
      return button;
    }));
    if (!visibleCommands.length) {
      const message = document.createElement("p");
      message.textContent = "No matching views or actions.";
      commandItems.append(message);
    }
    selectCommand(0);
  }
  function openPalette() {
    if (palette.open) return;
    if (settings.open || help.open) return;
    commandInput.value = "";
    palette.showModal();
    renderCommands();
    commandInput.focus();
  }
  byId("command-trigger").addEventListener("click", openPalette);
  commandInput.addEventListener("input", renderCommands);
  palette.addEventListener("keydown", (event) => {
    if (event.key === "ArrowDown" || event.key === "ArrowUp") {
      if (!visibleCommands.length) return;
      event.preventDefault();
      selectCommand((commandCursor + (event.key === "ArrowDown" ? 1 : -1) + visibleCommands.length) % visibleCommands.length);
    } else if (event.key === "Enter" && event.target === commandInput) {
      event.preventDefault();
      runCommand(commandCursor);
    }
  });

  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && layout.classList.contains("nav-open")) {
      setNavigation(false);
      toggle.focus();
    }
    if (!event.metaKey && !event.ctrlKey) return;
    if (event.key.toLowerCase() === "k") {
      event.preventDefault();
      openPalette();
    } else if (event.key === "Enter" && !document.querySelector("dialog[open]")) {
      const formId = { "rag-playground": "rag-form", "search-studio": "studio-form" }[activeTab];
      if (formId) {
        event.preventDefault();
        byId(formId).requestSubmit();
      }
    }
  });

  function setStatus(state, label) {
    byId("connection-state").dataset.state = state;
    if (byId("connection-label").textContent !== label) byId("connection-label").textContent = label;
  }

  async function refreshSystemStatus() {
    const request = ++statusRequest;
    try {
      const response = await fetch("/api/status", { cache: "no-store", signal: AbortSignal.timeout(8000) });
      if (!response.ok) throw new Error("Status unavailable");
      const { status, collection, cache } = await response.json();
      if (status !== "online" || !collection) throw new Error("Invalid status response");
      if (request !== statusRequest) return;
      activeIndex = collection.index_type;
      byId("metric-count").textContent = collection.count.toLocaleString();
      byId("metric-dim").textContent = collection.dim.toLocaleString();
      byId("metric-index").textContent = activeIndex.toUpperCase();
      byId("metric-size").textContent = collection.raw_memory_kb.toLocaleString(undefined, { maximumFractionDigits: 1 }) + " KiB";
      byId("overview-collection").textContent = collection.name;
      byId("overview-metric").textContent = collection.metric;
      byId("overview-format").textContent = collection.is_quantized ? "Quantizer trained" : "Awaiting experiment";
      byId("overview-cache").textContent = String(cache.size);
      byId("overview-status").hidden = true;
      if (!settings.open || settingsStatus.textContent === "Waiting for the engine connection.") {
        indexSelect.value = activeIndex;
        saveIndex.disabled = false;
        settingsStatus.textContent = "";
      }
      setStatus("online", "Engine connected");
      document.dispatchEvent(new CustomEvent("vectorcore:index", { detail: activeIndex }));
    } catch {
      if (request !== statusRequest) return;
      activeIndex = undefined;
      for (const id of ["metric-count", "metric-dim", "metric-index", "metric-size", "overview-collection", "overview-metric", "overview-format", "overview-cache"]) {
        byId(id).textContent = "—";
      }
      const message = byId("overview-status");
      message.hidden = false;
      message.textContent = "Collection metrics are unavailable. Reconnecting to the engine…";
      saveIndex.disabled = true;
      if (!settingsStatus.textContent) settingsStatus.textContent = "Waiting for the engine connection.";
      setStatus("offline", "Engine disconnected");
      document.dispatchEvent(new CustomEvent("vectorcore:index", { detail: null }));
    }
  }

  document.addEventListener("vectorcore:activity", ({ detail }) => {
    const row = document.createElement("div");
    row.className = "activity-row";
    const label = document.createElement("strong");
    label.textContent = detail.label;
    const value = document.createElement("span");
    value.textContent = detail.value;
    row.append(label, value);
    recent.unshift(row);
    if (recent.length > 4) recent.pop();
    byId("overview-activity").replaceChildren(...recent);
  });

  saveIndex.addEventListener("click", async () => {
    if (indexSelect.disabled || !activeIndex) return;
    if (indexSelect.value === activeIndex) {
      if (settings.open) settings.close();
      return;
    }
    saveIndex.disabled = true;
    indexSelect.disabled = true;
    settingsStatus.textContent = "Rebuilding the index…";
    try {
      const response = await fetch("/api/collection/switch-index", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ index_type: indexSelect.value }),
      });
      if (!response.ok) throw new Error("The engine could not rebuild the index.");
      await refreshSystemStatus();
      if (settings.open) settings.close();
      showToast("Active index updated.");
      if (activeTab === "hnsw-visualizer") fetchAndRenderHNSWGraph();
    } catch (error) {
      settingsStatus.textContent = error.message || "Could not connect to the engine.";
    } finally {
      saveIndex.disabled = !activeIndex;
      indexSelect.disabled = false;
    }
  });

  byId("btn-reseed").addEventListener("click", async () => {
    if (!confirm("Replace the current research collection with the built-in corpus? Research uploads will be removed.")) return;
    const button = byId("btn-reseed");
    const previous = button.innerHTML;
    button.disabled = true;
    button.textContent = "Seeding…";
    try {
      const response = await fetch("/api/collection/seed", { method: "POST" });
      if (!response.ok) throw new Error("The engine could not seed the collection.");
      const data = await response.json();
      showToast("Research corpus ready. " + Number(data.chunks_indexed ?? data.count).toLocaleString() + " vectors indexed.");
      refreshSystemStatus();
      if (activeTab === "hnsw-visualizer") fetchAndRenderHNSWGraph();
    } catch (error) {
      showToast(error.message || "The engine could not seed the collection.");
    } finally {
      button.disabled = false;
      button.innerHTML = previous;
    }
  });

  // =========================================================================
  // Research Q&A and citations
  // =========================================================================
  const ragForm = document.getElementById("rag-form");
  const ragSubmitBtn = document.getElementById("btn-submit-rag");
  const ragAnswerText = document.getElementById("rag-answer-text");
  const answerHeaderBar = document.getElementById("answer-header-bar");
  const ragLatencyBreakdown = document.getElementById("rag-latency-breakdown");
  const ragEngineBadge = document.getElementById("rag-engine-badge");
  const ragCacheBadge = document.getElementById("rag-cache-badge");
  const latencySummaryBadge = document.getElementById("latency-summary-badge");
  const citationsListBody = document.getElementById("citations-list-body");
  const citationsCount = document.getElementById("citations-count");
  let ragPending = false;

  function resetRAGResponse(evidenceMessage) {
    answerHeaderBar.style.display = "none";
    ragLatencyBreakdown.style.display = "none";
    citationsCount.textContent = "0";
    const message = document.createElement("p");
    message.className = "grounded-placeholder";
    message.textContent = evidenceMessage;
    citationsListBody.replaceChildren(message);
  }

  async function readRAGResponse(response) {
    const body = await response.text();
    let data;
    try {
      data = JSON.parse(body);
    } catch {
      // A proxy can return an empty body or an HTML error page.
    }
    if (!response.ok) {
      if ([502, 503, 504].includes(response.status)) {
        throw new Error("The server is temporarily unavailable or still starting. Please try again shortly.");
      }
      if (response.status >= 500) {
        throw new Error("The server could not generate an answer. Please try again.");
      }
      throw new Error(typeof data?.detail === "string"
        ? data.detail
        : `The request was rejected (HTTP ${response.status}). Check your question and try again.`);
    }
    if (typeof data?.answer !== "string" || !data.answer.trim() ||
        !Array.isArray(data.citations) || !data.citations.every((citation) =>
          citation && Number.isInteger(citation.citation_number) &&
          Number.isFinite(citation.relevance_score))) {
      throw new Error("The server returned an incomplete answer. Please try again.");
    }
    return data;
  }

  ragForm?.addEventListener("submit", async (e) => {
    e.preventDefault();
    if (ragPending) return;
    const query = document.getElementById("rag-query-input").value.trim();
    if (!query) return;

    const useHybrid = document.getElementById("rag-toggle-hybrid")?.checked ?? true;
    const useRerank = document.getElementById("rag-toggle-rerank")?.checked ?? true;
    const topK = parseInt(document.getElementById("rag-topk-select")?.value || "5", 10);

    ragPending = true;
    ragForm.setAttribute("aria-busy", "true");
    const presetButtons = ragForm.parentElement.querySelectorAll(".preset-chip");
    presetButtons.forEach((button) => { button.disabled = true; });
    resetRAGResponse("Retrieving sources…");
    ragSubmitBtn.disabled = true;
    const submitContent = ragSubmitBtn.innerHTML;
    ragSubmitBtn.textContent = "Finding evidence…";
    ragAnswerText.innerHTML = '<p class="search-state is-loading">Preparing a cited answer…</p>';

    try {
      const res = await fetch("/api/rag/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: AbortSignal.timeout(60000),
        body: JSON.stringify({
          query: query,
          top_k: topK,
          use_hybrid: useHybrid,
          use_reranker: useRerank,
        }),
      });

      const data = await readRAGResponse(res);
      renderRAGResponse(data);
      refreshSystemStatus();
    } catch (err) {
      resetRAGResponse("Sources will appear after a successful request.");
      let message = err.message;
      if (err.name === "TimeoutError") {
        message = "The request took too long. Please try again.";
      } else if (err instanceof TypeError) {
        message = "Could not reach the server. Check your connection and try again.";
      }
      ragAnswerText.innerHTML = `<div class="grounded-placeholder" role="alert"><h4 class="placeholder-title">Couldn’t generate an answer</h4><p class="placeholder-desc">${escapeHtml(message)}</p></div>`;
    } finally {
      ragPending = false;
      ragForm.removeAttribute("aria-busy");
      presetButtons.forEach((button) => { button.disabled = false; });
      ragSubmitBtn.disabled = false;
      ragSubmitBtn.innerHTML = submitContent;
    }
  });

  function renderRAGResponse(data) {
    if (answerHeaderBar) answerHeaderBar.style.display = "flex";
    if (ragEngineBadge) ragEngineBadge.textContent = data.engine || "Answer";
    if (ragCacheBadge) ragCacheBadge.style.display = data.cache_hit ? "inline-block" : "none";

    let formattedHtml = escapeHtml(data.answer || "")
      .replace(/\n\n/g, "</p><p>")
      .replace(/^- (.*)$/gm, "<li>$1</li>")
      .replace(/\*\*(.*?)\*\*/g, "<strong>$1</strong>")
      .replace(/\*(.*?)\*/g, "<em>$1</em>");

    if (formattedHtml.includes("<li>")) {
      formattedHtml = formattedHtml.replace(/(<li>.*<\/li>)/s, "<ul>$1</ul>");
    }
    formattedHtml = `<p>${formattedHtml}</p>`;

    formattedHtml = formattedHtml.replace(/\[(\d+(?:,\s*\d+)*)\]/g, (match, nums) => {
      const numList = nums.split(",").map((n) => n.trim());
      return numList
        .map((n) => `<button type="button" class="citation-badge" data-cite-num="${n}" aria-label="See source ${n}">[${n}]</button>`)
        .join("");
    });

    ragAnswerText.innerHTML = formattedHtml;

    const numCitations = data.citations ? data.citations.length : 0;
    if (citationsCount) citationsCount.textContent = `${numCitations}`;
    if (citationsListBody) citationsListBody.innerHTML = "";

    if (numCitations === 0) {
      if (citationsListBody) {
        citationsListBody.innerHTML = `<div class="grounded-placeholder"><p style="color:var(--text-muted);">No sources met the relevance threshold.</p></div>`;
      }
    } else {
      data.citations.forEach((c) => {
        const item = document.createElement("div");
        item.className = `evidence-item ${c.is_cited ? "highlighted" : ""}`;
        item.id = `cite-item-${c.citation_number}`;
        const formattedIndex = String(c.citation_number).padStart(2, "0");
        const formattedScore = (c.relevance_score || 0).toFixed(2);
        item.innerHTML = `
          <div class="evidence-item-top">
            <span class="evidence-index">${formattedIndex}</span>
            <span class="evidence-score">${formattedScore}</span>
          </div>
          <h4 class="evidence-title">${escapeHtml(c.source || "Research Document")}</h4>
          <div class="evidence-meta">
            <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
              <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"></path>
              <polyline points="14 2 14 8 20 8"></polyline>
            </svg>
            <span>${Number.isInteger(c.page) ? `Page ${c.page}` : "Retrieved passage"}</span>
          </div>
          <p class="evidence-snippet">${escapeHtml(c.snippet || "")}</p>
        `;
        citationsListBody.appendChild(item);
      });
    }

    // Citation badge hover & click handlers
    document.querySelectorAll(".citation-badge").forEach((badge) => {
      const num = badge.getAttribute("data-cite-num");
      const targetCard = document.getElementById(`cite-item-${num}`);

      badge.addEventListener("mouseenter", () => {
        if (targetCard) targetCard.classList.add("highlighted");
      });
      badge.addEventListener("mouseleave", () => {
        if (targetCard) targetCard.classList.remove("highlighted");
      });
      badge.addEventListener("click", () => {
        if (targetCard) {
          targetCard.tabIndex = -1;
          targetCard.focus({ preventScroll: true });
          targetCard.scrollIntoView({ behavior: reducedMotion.matches ? "instant" : "smooth", block: "center" });
          targetCard.classList.add("highlighted");
          setTimeout(() => targetCard.classList.remove("highlighted"), 2500);
        }
      });
    });

    if (data.latency_breakdown) {
      if (ragLatencyBreakdown) ragLatencyBreakdown.style.display = "block";
      const { retrieval_ms, rerank_ms, generation_ms, total_ms } = data.latency_breakdown;
      if (latencySummaryBadge) latencySummaryBadge.textContent = `${total_ms} ms`;
      document.getElementById("time-retrieval").textContent = `${retrieval_ms}ms`;
      document.getElementById("time-rerank").textContent = `${rerank_ms}ms`;
      document.getElementById("time-gen").textContent = `${generation_ms}ms`;
      document.getElementById("time-total").textContent = `${total_ms}ms`;

      const maxTime = Math.max(total_ms, 1);
      document.getElementById("fill-retrieval").style.width = `${(retrieval_ms / maxTime) * 100}%`;
      document.getElementById("fill-rerank").style.width = `${(rerank_ms / maxTime) * 100}%`;
      document.getElementById("fill-gen").style.width = `${(generation_ms / maxTime) * 100}%`;
    }
  }

  // =========================================================================
  const graphCanvas = byId("hnsw-canvas");
  const graphSelect = byId("graph-node-select");
  const graphDetail = byId("graph-node-detail");
  const graphState = byId("index-visual-state");
  const hnswPanel = byId("hnsw-panel");
  const ivfPanel = byId("ivf-panel");
  const traceControls = byId("hnsw-playback-controls");
  const traceHud = byId("hnsw-telemetry-hud");
  const tracePlay = byId("btn-trace-playpause");
  let hnswGraphData;
  let traceSteps = [];
  let traceStep = 0;
  let traceTimer;
  let graphRequest = 0;
  let graphScale = 1;
  let graphPan = { x: 0, y: 0 };
  let graphPositions = [];
  let drag;
  let ivfData;

  async function fetchAndRenderHNSWGraph() {
    const request = ++graphRequest;
    stopTracePlayback();
    traceControls.style.display = "none";
    traceHud.style.display = "none";
    traceSteps = [];
    hnswGraphData = undefined;
    hnswPanel.hidden = true;
    ivfPanel.hidden = true;
    graphState.hidden = false;
    graphState.textContent = "Loading index structure…";
    try {
      const response = await fetch("/api/hnsw/graph", { cache: "no-store", signal: AbortSignal.timeout(20000) });
      if (!response.ok) throw new Error("Index explorer could not load. Try refreshing.");
      const data = await response.json();
      if (request !== graphRequest) return;
      if (data.active_index === "flat") {
        graphState.textContent = "Flat is active. Exact search compares the query against every vector.";
        return;
      }
      if (data.active_index === "ivf") {
        const clusters = await fetch("/api/ivf/clusters", { cache: "no-store", signal: AbortSignal.timeout(20000) });
        if (!clusters.ok) throw new Error("IVF clusters could not load. Try refreshing.");
        const projected = await clusters.json();
        if (request !== graphRequest) return;
        if (projected.status !== "ready") {
          graphState.textContent = "IVF clusters appear after vectors have been indexed.";
          return;
        }
        ivfData = projected;
        populateIVF();
        graphState.hidden = true;
        ivfPanel.hidden = false;
        return;
      }
      if (!data.nodes?.length) {
        graphState.textContent = "This HNSW graph is empty. Ingest documents to add vectors.";
        return;
      }
      const selection = graphSelect.value;
      hnswGraphData = data;
      graphSelect.replaceChildren(new Option("Select a node", ""), ...data.nodes.map((node) =>
        new Option(graphNodeLabel(node), node.id)));
      if (data.nodes.some((node) => node.id === selection)) graphSelect.value = selection;
      byId("hnsw-stats-row").textContent =
        data.nodes.length + " sampled nodes · " + data.edges.length + " shown edges · " + data.num_layers + " layers";
      hnswPanel.hidden = false;
      graphState.hidden = true;
      inspectGraphNode();
    } catch (error) {
      if (request !== graphRequest) return;
      graphState.textContent = error instanceof TypeError ? "Could not connect to the index explorer. Try refreshing." : error.message;
    }
  }

  function populateIVF() {
    const select = byId("ivf-cluster-select");
    const previous = select.value;
    select.replaceChildren(new Option("All clusters", ""), ...ivfData.clusters.map((cluster) =>
      new Option("Cluster " + cluster.id + " · " + cluster.size + " vectors", String(cluster.id))));
    if (ivfData.clusters.some((cluster) => String(cluster.id) === previous)) select.value = previous;
    byId("ivf-count").textContent = ivfData.points.length + " / " + ivfData.vector_count + " vectors shown";
    renderIVF();
  }

  function renderIVF() {
    const plot = byId("ivf-plot");
    const selected = byId("ivf-cluster-select").value;
    const rows = [...ivfData.points, ...ivfData.clusters];
    const xs = rows.map((row) => row.x);
    const ys = rows.map((row) => row.y);
    const xMid = (Math.min(...xs) + Math.max(...xs)) / 2;
    const yMid = (Math.min(...ys) + Math.max(...ys)) / 2;
    const scale = Math.min(560 / Math.max(1e-6, Math.max(...xs) - Math.min(...xs)),
      284 / Math.max(1e-6, Math.max(...ys) - Math.min(...ys)));
    const position = (row) => [320 + (row.x - xMid) * scale, 180 - (row.y - yMid) * scale];
    const svg = (tag, attributes) => {
      const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
      for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
      return node;
    };
    plot.replaceChildren(
      svg("path", { d: "M32 20V328H610", class: "plot-axis" }),
      ...ivfData.points.map((point) => {
        const [cx, cy] = position(point);
        return svg("circle", { cx, cy, r: 3, fill: "hsl(" + (point.cluster * 67 + 148) % 360 + " 48% 55%)",
          opacity: !selected || Number(selected) === point.cluster ? 0.82 : 0.12 });
      }),
      ...ivfData.clusters.map((cluster) => {
        const [x, y] = position(cluster);
        const marker = svg("path", { d: "M" + x + " " + (y - 6) + "l6 6-6 6-6-6z",
          fill: "hsl(" + (cluster.id * 67 + 148) % 360 + " 55% 60%)",
          class: "ivf-centroid", opacity: !selected || Number(selected) === cluster.id ? 1 : 0.24 });
        const title = svg("title", {});
        title.textContent = "Cluster " + cluster.id + " · " + cluster.size + " vectors";
        marker.append(title);
        marker.addEventListener("click", () => {
          byId("ivf-cluster-select").value = String(cluster.id);
          renderIVF();
        });
        return marker;
      }),
    );
    const cluster = selected === "" ? undefined : ivfData.clusters.find((row) => row.id === Number(selected));
    byId("ivf-detail").textContent = cluster
      ? cluster.size + " indexed vectors. Centroid PC1 " + cluster.x.toFixed(3) + " · PC2 " + cluster.y.toFixed(3) + "."
      : ivfData.clusters.length + " centroids · default nprobe " + ivfData.nprobe + ".";
  }
  byId("ivf-cluster-select").addEventListener("change", renderIVF);
  byId("btn-refresh-hnsw").addEventListener("click", fetchAndRenderHNSWGraph);

  function stopTracePlayback() {
    clearInterval(traceTimer);
    traceTimer = undefined;
    tracePlay.textContent = "Play";
  }
  function startTracePlayback() {
    stopTracePlayback();
    if (!traceSteps.length) return;
    if (traceStep >= traceSteps.length - 1) traceStep = 0;
    renderHNSWCanvas(hnswGraphData);
    tracePlay.textContent = "Pause";
    traceTimer = setInterval(() => {
      traceStep += 1;
      renderHNSWCanvas(hnswGraphData);
      if (traceStep >= traceSteps.length - 1) stopTracePlayback();
    }, Number(byId("hnsw-trace-speed").value));
  }
  tracePlay.addEventListener("click", () => traceTimer ? stopTracePlayback() : startTracePlayback());
  byId("hnsw-trace-speed").addEventListener("change", () => { if (traceTimer) startTracePlayback(); });
  for (const [id, offset] of [["btn-trace-prev", -1], ["btn-trace-next", 1]]) {
    byId(id).addEventListener("click", () => {
      stopTracePlayback();
      traceStep = Math.max(0, Math.min(traceStep + offset, traceSteps.length - 1));
      renderHNSWCanvas(hnswGraphData);
    });
  }
  byId("btn-trace-clear").addEventListener("click", () => {
    stopTracePlayback();
    traceSteps = [];
    traceControls.style.display = "none";
    traceHud.style.display = "none";
    renderHNSWCanvas(hnswGraphData);
  });

  async function executeHNSWTrace() {
    const query = byId("hnsw-query-input").value.trim();
    const button = byId("btn-trace-hnsw");
    if (!query || button.disabled) return;
    const generation = graphRequest;
    stopTracePlayback();
    button.disabled = true;
    button.textContent = "Tracing…";
    try {
      const response = await fetch("/api/hnsw/trace", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query, k: 5 }), signal: AbortSignal.timeout(30000),
      });
      if (!response.ok) throw new Error("The engine could not trace this query.");
      const data = await response.json();
      if (generation !== graphRequest || activeTab !== "hnsw-visualizer") return;
      if (!data.steps?.length) throw new Error("The engine returned no traversal steps.");
      traceSteps = data.steps;
      traceStep = 0;
      traceControls.style.display = "flex";
      traceHud.style.display = "flex";
      renderHNSWCanvas(hnswGraphData);
      if (!reducedMotion.matches && traceSteps.length > 1) startTracePlayback();
    } catch (error) {
      if (generation === graphRequest) showToast(error.message);
    } finally {
      button.disabled = false;
      button.textContent = "Trace route";
    }
  }
  byId("btn-trace-hnsw").addEventListener("click", executeHNSWTrace);
  byId("hnsw-query-input").addEventListener("keydown", (event) => {
    if (event.key === "Enter") executeHNSWTrace();
  });

  function graphNodeLabel(node) {
    const title = node.meta?.title || node.meta?.metadata?.title;
    const chunk = node.id.match(/_sent_(\d+)$/);
    return title ? title + (chunk ? " · Chunk " + (Number(chunk[1]) + 1) : "") : node.id;
  }

  function inspectGraphNode() {
    const id = graphSelect.value;
    const node = hnswGraphData?.nodes.find((candidate) => candidate.id === id);
    if (!node) {
      graphDetail.textContent = "Select a node to inspect its neighbors in the sampled graph.";
    } else {
      const neighbors = new Set(hnswGraphData.edges.filter((edge) => edge.source === id || edge.target === id)
        .map((edge) => edge.source === id ? edge.target : edge.source));
      graphDetail.textContent = graphNodeLabel(node) + " · highest layer " + node.max_level + " · " +
        neighbors.size + " visible neighbors. Connected nodes are highlighted in the graph.";
    }
    renderHNSWCanvas(hnswGraphData);
  }
  graphSelect.addEventListener("change", inspectGraphNode);

  function renderHNSWCanvas(data) {
    if (!data?.nodes?.length) return;
    const ctx = graphCanvas.getContext("2d");
    const { width, height } = graphCanvas;
    const light = document.documentElement.dataset.theme === "light";
    const selected = graphSelect.value;
    const adjacent = new Set(data.edges.filter((edge) => edge.source === selected || edge.target === selected)
      .map((edge) => edge.source === selected ? edge.target : edge.source));
    const layerCount = Math.max(1, data.num_layers);
    const layerHeight = (height - 104) / layerCount;
    const positions = [];
    graphPositions = [];
    ctx.clearRect(0, 0, width, height);
    ctx.save();
    ctx.translate(width / 2 + graphPan.x, height / 2 + graphPan.y);
    ctx.scale(graphScale, graphScale);
    ctx.translate(-width / 2, -height / 2);
    for (let level = 0; level < layerCount; level++) {
      const y = height - 52 - (level + 0.5) * layerHeight;
      const nodes = data.nodes.filter((node) => node.max_level >= level);
      const layer = new Map();
      positions.push(layer);
      ctx.fillStyle = light ? "#e8e8ea" : "#161618";
      ctx.fillRect(36, y - 21, width - 72, 42);
      ctx.fillStyle = light ? "#4b4b54" : "#a1a1aa";
      ctx.font = "12px monospace";
      ctx.fillText("L" + level, 44, y + 4);
      nodes.forEach((node, i) => {
        const x = 86 + (i + 0.5) * (width - 140) / nodes.length;
        const point = { x, y: y + (nodes.length > 8 ? (i % 2 - 0.5) * 14 : 0), id: node.id, title: graphNodeLabel(node) };
        layer.set(node.id, point);
        graphPositions.push(point);
      });
    }
    function line(a, b, color, thickness, curve = false) {
      if (!a || !b) return;
      ctx.beginPath();
      ctx.moveTo(a.x, a.y);
      if (curve) ctx.quadraticCurveTo((a.x + b.x) / 2, Math.min(a.y, b.y) - 20, b.x, b.y);
      else ctx.lineTo(b.x, b.y);
      ctx.strokeStyle = color;
      ctx.lineWidth = thickness;
      ctx.stroke();
    }
    for (const edge of data.edges) {
      const layer = positions[edge.level];
      const highlight = selected && (edge.source === selected || edge.target === selected);
      line(layer?.get(edge.source), layer?.get(edge.target), highlight ? "#34d399" : (light ? "#a0a0a8" : "#44454b"), highlight ? 2 : 0.8, true);
    }

    const step = traceSteps[traceStep];
    if (step) {
      for (const hop of traceSteps.slice(0, traceStep + 1)) {
        const layer = positions[hop.layer];
        line(layer?.get(hop.from_node), layer?.get(hop.to_node), "#34d399", hop === step ? 3 : 1.6);
      }
      const visible = positions[step.layer]?.has(step.to_node);
      byId("hud-layer").textContent = "Layer " + step.layer;
      byId("hud-node").textContent = step.to_node || "—";
      byId("hud-dist").textContent = Number.isFinite(step.distance) ? "Distance " + step.distance.toFixed(3) : "";
      byId("hud-desc").textContent = step.description + (visible ? "" : " · Outside the displayed sample");
      byId("hnsw-step-label").textContent = "Step " + (traceStep + 1) + " / " + traceSteps.length;
    }
    positions.forEach((layer, level) => {
      for (const point of layer.values()) {
        const active = (step?.layer === level && step.to_node === point.id) || point.id === selected;
        const entry = point.id === data.enter_node && level === data.max_level;
        ctx.fillStyle = active ? (light ? "#087a56" : "#34d399") :
          entry ? "#d7a854" : adjacent.has(point.id) ? (light ? "#24755c" : "#76bca7") : (light ? "#696974" : "#a1a1aa");
        ctx.beginPath();
        ctx.arc(point.x, point.y, active ? 6 : entry ? 5 : 3.5, 0, Math.PI * 2);
        ctx.fill();
      }
    });
    ctx.restore();
  }

  function zoomGraph(multiplier) {
    graphScale = Math.max(0.75, Math.min(5, graphScale * multiplier));
    renderHNSWCanvas(hnswGraphData);
  }
  byId("graph-zoom-in").addEventListener("click", () => zoomGraph(1.35));
  byId("graph-zoom-out").addEventListener("click", () => zoomGraph(1 / 1.35));
  byId("graph-reset").addEventListener("click", () => {
    graphScale = 1;
    graphPan = { x: 0, y: 0 };
    renderHNSWCanvas(hnswGraphData);
  });
  function canvasPoint(event) {
    const bounds = graphCanvas.getBoundingClientRect();
    return {
      x: (event.clientX - bounds.left) * graphCanvas.width / bounds.width,
      y: (event.clientY - bounds.top) * graphCanvas.height / bounds.height,
    };
  }
  function nodeAt(pointer) {
    const mx = graphCanvas.width / 2;
    const my = graphCanvas.height / 2;
    return graphPositions.find((point) => Math.hypot(pointer.x - ((point.x - mx) * graphScale + mx + graphPan.x),
      pointer.y - ((point.y - my) * graphScale + my + graphPan.y)) < 11);
  }
  graphCanvas.addEventListener("pointerdown", (event) => {
    if (event.button !== 0) return;
    const point = canvasPoint(event);
    drag = { start: point, previous: point, moved: false };
    graphCanvas.setPointerCapture(event.pointerId);
  });
  graphCanvas.addEventListener("pointermove", (event) => {
    const point = canvasPoint(event);
    if (drag) {
      drag.moved ||= Math.hypot(point.x - drag.start.x, point.y - drag.start.y) > 8;
      if (drag.moved) {
        graphPan.x += point.x - drag.previous.x;
        graphPan.y += point.y - drag.previous.y;
        renderHNSWCanvas(hnswGraphData);
      }
      drag.previous = point;
    } else {
      graphCanvas.title = nodeAt(point)?.title || "";
    }
  });
  graphCanvas.addEventListener("pointerup", (event) => {
    if (drag && !drag.moved) {
      const point = nodeAt(canvasPoint(event));
      if (point) {
        graphSelect.value = point.id;
        inspectGraphNode();
      }
    }
    drag = undefined;
  });
  graphCanvas.addEventListener("pointercancel", () => { drag = undefined; });
  graphCanvas.addEventListener("keydown", (event) => {
    const movement = { ArrowLeft: [36, 0], ArrowRight: [-36, 0], ArrowUp: [0, 36], ArrowDown: [0, -36] }[event.key];
    if (!movement) return;
    event.preventDefault();
    graphPan.x += movement[0];
    graphPan.y += movement[1];
    renderHNSWCanvas(hnswGraphData);
  });

  // =========================================================================
  // Tab 4: 2D Semantic Embedding Space Projector Logic
  // =========================================================================
  let projData = null;
  let projQueryData = null;
  let projPan = { x: 0, y: 0 };
  let projZoom = 1.0;
  let isDraggingProj = false;
  let dragStartProj = { x: 0, y: 0 };
  let hoveredPointProj = null;
  let activeClusterFilterProj = null;

  async function fetchAndRenderProjector() {
    const notice = byId("proj-load-state");
    notice.hidden = false;
    notice.textContent = "Computing the embedding projection…";
    byId("btn-project-query").disabled = true;
    try {
      const res = await fetch(`/api/visualization/embedding-space?t=${Date.now()}`);
      if (!res.ok) throw new Error("The embedding projection could not load.");
      const data = await res.json();
      projData = data;
      projQueryData = null;
      byId("proj-load-state").hidden = true;
      byId("btn-clear-proj-query").hidden = true;
      byId("btn-project-query").disabled = !data.total_points;

      // Update Telemetry Pills
      const projection = {
        pca: () => "2D PCA · PC1 " + data.explained_variance[0] + "% · PC2 " + data.explained_variance[1] + "%",
        random_orthogonal: () => "2D random orthogonal projection",
        centered_single_vector: () => "Single centered vector",
        unavailable: () => "No vectors to project",
      };
      byId("proj-badge-variance").textContent = projection[data.projection]?.() || "Projection unavailable";
      document.getElementById("proj-badge-count").textContent = `Vectors: ${data.total_points || 0}`;

      // Populate Legend Bar
      const legendContainer = document.getElementById("proj-legend-list");
      legendContainer.innerHTML = "";

      const allPill = document.createElement("button");
      allPill.type = "button";
      allPill.className = `legend-pill ${activeClusterFilterProj === null ? "active" : ""}`;
      allPill.innerHTML = `<span>All Clusters</span> <span class="legend-pill-count">${data.total_points || 0}</span>`;
      allPill.addEventListener("click", () => {
        activeClusterFilterProj = null;
        document.querySelectorAll(".legend-pill").forEach((p) => p.classList.remove("active"));
        allPill.classList.add("active");
        renderProjectorCanvas();
      });
      legendContainer.appendChild(allPill);

      (data.clusters || []).forEach((c) => {
        const pill = document.createElement("button");
        pill.type = "button";
        pill.className = `legend-pill ${activeClusterFilterProj === c.name ? "active" : ""}`;
        pill.innerHTML = `
          <span class="legend-dot-proj" style="background:${c.color}; color:${c.color};"></span>
          <span>${escapeHtml(c.name)}</span>
          <span class="legend-pill-count">${c.count}</span>
        `;
        pill.addEventListener("click", () => {
          if (activeClusterFilterProj === c.name) {
            activeClusterFilterProj = null;
            document.querySelectorAll(".legend-pill").forEach((p) => p.classList.remove("active"));
            allPill.classList.add("active");
          } else {
            activeClusterFilterProj = c.name;
            document.querySelectorAll(".legend-pill").forEach((p) => p.classList.remove("active"));
            pill.classList.add("active");
          }
          renderProjectorCanvas();
        });
        legendContainer.appendChild(pill);
      });

      renderProjectorCanvas();
    } catch (e) {
      notice.textContent = "Could not load the embedding projection. Recalculate to try again.";
    }
  }

  function renderProjectorCanvas() {
    const canvas = document.getElementById("projector-canvas");
    if (!canvas || !projData) return;
    const ctx = canvas.getContext("2d");
    const width = canvas.width;
    const height = canvas.height;

    ctx.clearRect(0, 0, width, height);

    ctx.save();
    // Center point with pan and zoom transforms
    ctx.translate(width / 2 + projPan.x, height / 2 + projPan.y);
    ctx.scale(projZoom, projZoom);

    // 1. Draw Subtle Coordinate Grid
    ctx.strokeStyle = "rgba(255, 255, 255, 0.04)";
    ctx.lineWidth = 1 / projZoom;
    const gridSize = 60;
    const ext = 800;
    for (let x = -ext; x <= ext; x += gridSize) {
      ctx.beginPath();
      ctx.moveTo(x, -ext);
      ctx.lineTo(x, ext);
      ctx.stroke();
    }
    for (let y = -ext; y <= ext; y += gridSize) {
      ctx.beginPath();
      ctx.moveTo(-ext, y);
      ctx.lineTo(ext, y);
      ctx.stroke();
    }

    // 2. Draw Axes
    ctx.strokeStyle = "rgba(255, 255, 255, 0.08)";
    ctx.lineWidth = 1.2 / projZoom;
    ctx.beginPath();
    ctx.moveTo(-ext, 0);
    ctx.lineTo(ext, 0);
    ctx.moveTo(0, -ext);
    ctx.lineTo(0, ext);
    ctx.stroke();

    // 3. Draw Laser Rays from Query Point to Top-K Nearest Neighbors
    if (projQueryData && projQueryData.top_k) {
      const qx = projQueryData.query_2d.x;
      const qy = projQueryData.query_2d.y;

      const idToPoint = {};
      projData.points.forEach((p) => { idToPoint[p.id] = p; });

      projQueryData.top_k.forEach((res, rank) => {
        const targetPt = idToPoint[res.id];
        if (targetPt) {
          ctx.beginPath();
          ctx.moveTo(qx, qy);
          ctx.lineTo(targetPt.x, targetPt.y);

          ctx.strokeStyle = "rgba(0, 245, 155, 0.6)";
          ctx.shadowColor = "#00f59b";
          ctx.shadowBlur = 8;
          ctx.lineWidth = Math.max(1.2, (2.4 - rank * 0.3)) / projZoom;
          ctx.setLineDash([4 / projZoom, 4 / projZoom]);
          ctx.stroke();
          ctx.setLineDash([]);
          ctx.shadowBlur = 0;

          // Rank label at midpoint
          const midX = (qx + targetPt.x) / 2;
          const midY = (qy + targetPt.y) / 2;
          ctx.fillStyle = "rgba(10, 14, 20, 0.85)";
          ctx.fillRect(midX - 14 / projZoom, midY - 8 / projZoom, 28 / projZoom, 16 / projZoom);
          ctx.fillStyle = "#00f59b";
          ctx.font = `bold ${10 / projZoom}px 'JetBrains Mono'`;
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText(`#${rank + 1}`, midX, midY);
        }
      });
    }

    // 4. Draw Vector Points
    projData.points.forEach((pt) => {
      const isFilteredOut = activeClusterFilterProj !== null && pt.cluster !== activeClusterFilterProj;
      const isHovered = hoveredPointProj && hoveredPointProj.id === pt.id;
      const isTopKMatch = projQueryData && projQueryData.top_k?.some((k) => k.id === pt.id);

      const baseRadius = isHovered ? 8 : (isTopKMatch ? 7 : 5);
      const radius = baseRadius / projZoom;

      ctx.beginPath();
      ctx.arc(pt.x, pt.y, radius, 0, Math.PI * 2);

      if (isFilteredOut) {
        ctx.fillStyle = "rgba(75, 85, 99, 0.25)";
        ctx.fill();
        return;
      }

      ctx.fillStyle = pt.color;
      if (isHovered || isTopKMatch) {
        ctx.shadowColor = pt.color;
        ctx.shadowBlur = 14;
      } else {
        ctx.shadowColor = pt.color;
        ctx.shadowBlur = 5;
      }
      ctx.fill();
      ctx.shadowBlur = 0;

      ctx.strokeStyle = isTopKMatch ? "#ffffff" : "rgba(255, 255, 255, 0.6)";
      ctx.lineWidth = (isTopKMatch ? 2 : 1) / projZoom;
      ctx.stroke();

      // Top-K Match Halo
      if (isTopKMatch) {
        ctx.beginPath();
        ctx.arc(pt.x, pt.y, (radius + 4 / projZoom), 0, Math.PI * 2);
        ctx.strokeStyle = "rgba(0, 245, 155, 0.8)";
        ctx.lineWidth = 1.5 / projZoom;
        ctx.stroke();
      }
    });

    // Draw the projected query.
    if (projQueryData) {
      const qx = projQueryData.query_2d.x;
      const qy = projQueryData.query_2d.y;

      const markerSize = 13 / projZoom;
      ctx.beginPath();
      ctx.arc(qx, qy, markerSize, 0, Math.PI * 2);
      ctx.strokeStyle = "#34d399";
      ctx.lineWidth = 2 / projZoom;
      ctx.stroke();

      // Inner pulsating core
      ctx.beginPath();
      ctx.arc(qx, qy, 8 / projZoom, 0, Math.PI * 2);
      ctx.fillStyle = "#ffffff";
      ctx.fill();
      ctx.shadowBlur = 0;

      // Query Beacon Tag
      ctx.fillStyle = "#00f59b";
      ctx.font = `bold ${11 / projZoom}px Inter`;
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      ctx.fillText(`Query: "${projQueryData.query.substring(0, 22)}..."`, qx, qy + (markerSize + 4 / projZoom));
    }

    ctx.restore();
  }

  // Project Query Handler
  document.getElementById("btn-project-query").addEventListener("click", executeProjectQuery);
  document.getElementById("proj-query-input").addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      executeProjectQuery();
    }
  });

  async function executeProjectQuery() {
    const q = document.getElementById("proj-query-input").value.trim();
    const btn = document.getElementById("btn-project-query");
    if (!q || btn.disabled) return;
    btn.disabled = true;
    btn.textContent = "Projecting…";

    try {
      const res = await fetch("/api/visualization/project-query", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query: q, k: 5 }),
      });
      if (!res.ok) throw new Error("The engine could not project this query. Try again.");
      const data = await res.json();
      projQueryData = data;
      byId("btn-clear-proj-query").hidden = false;

      // Smoothly pan towards query coordinates
      projPan.x = -data.query_2d.x * projZoom;
      projPan.y = -data.query_2d.y * projZoom;
      renderProjectorCanvas();
    } catch (err) {
      showToast(err.message);
    } finally {
      btn.disabled = false;
      btn.textContent = "Project query";
    }
  }

  // Clear query button
  document.getElementById("btn-clear-proj-query")?.addEventListener("click", () => {
    projQueryData = null;
    byId("btn-clear-proj-query").hidden = true;
    document.getElementById("proj-query-input").value = "";
    renderProjectorCanvas();
  });

  // Preset sample chips
  document.querySelectorAll(".sample-chip-sm").forEach((chip) => {
    chip.addEventListener("click", () => {
      document.getElementById("proj-query-input").value = chip.getAttribute("data-q");
      executeProjectQuery();
    });
  });

  // Reset zoom button
  document.getElementById("btn-reset-proj-zoom").addEventListener("click", () => {
    projPan = { x: 0, y: 0 };
    projZoom = 1.0;
    renderProjectorCanvas();
  });

  // Recalculate PCA button
  document.getElementById("btn-refresh-projector").addEventListener("click", fetchAndRenderProjector);

  // Close details panel button
  document.getElementById("btn-close-proj-detail").addEventListener("click", () => {
    document.getElementById("proj-details-panel").style.display = "none";
  });

  // Canvas Mouse Pan, Zoom, and Hover Listeners
  const projCanvas = document.getElementById("projector-canvas");
  const projTooltip = document.getElementById("proj-hover-tooltip");

  if (projCanvas) {
    // Wheel to Zoom
    projCanvas.addEventListener("wheel", (e) => {
      e.preventDefault();
      const zoomFactor = e.deltaY < 0 ? 1.15 : 0.87;
      const newZoom = Math.min(Math.max(projZoom * zoomFactor, 0.4), 6.0);

      const rect = projCanvas.getBoundingClientRect();
      const mouseX = e.clientX - rect.left - projCanvas.width / 2;
      const mouseY = e.clientY - rect.top - projCanvas.height / 2;

      projPan.x -= mouseX * (newZoom / projZoom - 1);
      projPan.y -= mouseY * (newZoom / projZoom - 1);
      projZoom = newZoom;

      renderProjectorCanvas();
    }, { passive: false });

    // Drag to Pan
    projCanvas.addEventListener("mousedown", (e) => {
      if (e.button === 0) {
        isDraggingProj = true;
        dragStartProj = { x: e.clientX - projPan.x, y: e.clientY - projPan.y };
      }
    });

    window.addEventListener("mouseup", () => {
      isDraggingProj = false;
    });

    projCanvas.addEventListener("mousemove", (e) => {
      const rect = projCanvas.getBoundingClientRect();
      if (isDraggingProj) {
        projPan.x = e.clientX - dragStartProj.x;
        projPan.y = e.clientY - dragStartProj.y;
        renderProjectorCanvas();
        projTooltip.style.display = "none";
        return;
      }

      if (!projData || !projData.points) return;

      // Transform mouse to canvas coordinates
      const scaleX = projCanvas.width / rect.width;
      const scaleY = projCanvas.height / rect.height;
      const canvasMouseX = (e.clientX - rect.left) * scaleX;
      const canvasMouseY = (e.clientY - rect.top) * scaleY;

      // Transform into data eigenspace
      const dataX = (canvasMouseX - projCanvas.width / 2 - projPan.x) / projZoom;
      const dataY = (canvasMouseY - projCanvas.height / 2 - projPan.y) / projZoom;

      let closest = null;
      let minDistance = 14 / projZoom;

      projData.points.forEach((pt) => {
        if (activeClusterFilterProj !== null && pt.cluster !== activeClusterFilterProj) return;
        const dx = pt.x - dataX;
        const dy = pt.y - dataY;
        const d = Math.sqrt(dx * dx + dy * dy);
        if (d < minDistance) {
          minDistance = d;
          closest = pt;
        }
      });

      if (closest) {
        hoveredPointProj = closest;
        projCanvas.style.cursor = "pointer";

        // Position floating tooltip
        projTooltip.style.display = "block";
        projTooltip.style.left = `${e.clientX - rect.left}px`;
        projTooltip.style.top = `${e.clientY - rect.top}px`;

        document.getElementById("tooltip-cluster").textContent = closest.cluster;
        document.getElementById("tooltip-cluster").style.color = closest.color;
        document.getElementById("tooltip-id").textContent = closest.id;
        document.getElementById("tooltip-title").textContent = closest.title;
        document.getElementById("tooltip-snippet").textContent = closest.snippet;

        renderProjectorCanvas();
      } else {
        if (hoveredPointProj) {
          hoveredPointProj = null;
          projCanvas.style.cursor = "grab";
          projTooltip.style.display = "none";
          renderProjectorCanvas();
        }
      }
    });

    // Click to Open Details Panel
    projCanvas.addEventListener("click", () => {
      if (hoveredPointProj) {
        const pt = hoveredPointProj;
        const panel = document.getElementById("proj-details-panel");
        panel.style.display = "block";

        document.getElementById("proj-detail-title").textContent = pt.title;
        document.getElementById("proj-detail-badge").textContent = pt.cluster;
        document.getElementById("proj-detail-badge").style.borderColor = pt.color;
        document.getElementById("proj-detail-badge").style.color = pt.color;

        const rawText = pt.meta?.text || pt.snippet || "No text available.";
        document.getElementById("proj-detail-text").textContent = rawText;

        const metaEl = document.getElementById("proj-detail-meta");
        metaEl.innerHTML = `
          <span><strong>ID:</strong> ${escapeHtml(pt.id)}</span>
          <span><strong>Source:</strong> ${escapeHtml(pt.meta?.source || pt.cluster)}</span>
          <span><strong>2D Coords:</strong> (${escapeHtml(pt.x)}, ${escapeHtml(pt.y)})</span>
          ${pt.meta?.year ? `<span><strong>Year:</strong> ${escapeHtml(pt.meta.year)}</span>` : ""}
          ${pt.meta?.section ? `<span><strong>Section:</strong> ${escapeHtml(pt.meta.section)}</span>` : ""}
        `;

        panel.scrollIntoView({ behavior: "smooth", block: "nearest" });
      }
    });
  }


  // =========================================================================
  // Tab 4: Chunking Comparator
  // =========================================================================
  const sampleChunkingText = `Hierarchical Navigable Small World (HNSW) graphs are multi-layer proximity structures for approximate nearest neighbor search. Upper layers contain long-range connections for fast greedy routing, while lower layers provide dense connections for local accuracy.
Product Quantization (PQ) is an orthogonal vector compression technique. It divides high-dimensional vectors into M sub-vectors and clusters each sub-space with K-Means. At query time, Asymmetric Distance Computation (ADC) uses precomputed distance lookup tables.
BM25 is a probabilistic ranking function based on term frequencies and document lengths. It incorporates parameter k1 for frequency saturation and parameter b for length normalization. Combining dense vectors with BM25 via Reciprocal Rank Fusion ensures high recall for both keywords and semantics.`;

  document.getElementById("btn-load-sample-text").addEventListener("click", () => {
    document.getElementById("chunking-text-input").value = sampleChunkingText;
  });

  document.getElementById("btn-run-chunking-compare").addEventListener("click", async () => {
    const text = document.getElementById("chunking-text-input").value.trim();
    if (!text) return;

    const btn = document.getElementById("btn-run-chunking-compare");
    btn.disabled = true;

    try {
      const res = await fetch("/api/chunking/compare", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text }),
      });
      const data = await res.json();

      document.getElementById("chunk-comparison-container").style.display = "grid";

      ["fixed", "sentence", "semantic"].forEach((strat) => {
        const stats = data[strat];
        document.getElementById(`stats-${strat}`).innerHTML = `
          <span>Count: <strong>${stats.count}</strong></span> &bull; 
          <span>Avg: <strong>${stats.avg_length.toFixed(0)} chars</strong></span>
        `;

        const listEl = document.getElementById(`list-${strat}-chunks`);
        listEl.innerHTML = stats.chunks
          .map(
            (c, i) => `
          <div class="chunk-block">
            <div class="chunk-block-header">
              <span>Chunk #${i + 1}</span>
              <span>${c.text.length} chars</span>
            </div>
          <div class="chunk-block-text">${escapeHtml(c.text)}</div>
          </div>
        `
          )
          .join("");
      });
    } catch (err) {
      showToast("Chunking comparison failed. " + err.message);
    } finally {
      btn.disabled = false;
    }
  });

  // =========================================================================
  // Tab 5: Quantization Lab
  // =========================================================================
  const quantInspector = byId("quant-inspector");
  const quantSelect = byId("quant-subvector");
  const quantStrip = byId("quant-partitions");
  let quantPreview;

  function renderSubvector() {
    const m = Number(quantSelect.value);
    const { subvector_dimensions: dim, codes, original, selected_centroids: centroids, reconstructed } = quantPreview;
    const format = (array) => array.map((value) => value.toFixed(4)).join(", ");
    for (const [key, value] of Object.entries({
      "quant-code": String(codes[m]),
      "quant-range": (m * dim + 1) + "–" + ((m + 1) * dim),
      "quant-original": format(original[m]),
      "quant-centroid": format(centroids[m]),
      "quant-reconstruction": format(reconstructed[m]),
    })) byId(key).textContent = value;
    [...quantStrip.children].forEach((button, index) => button.setAttribute("aria-pressed", String(index === m)));
  }
  quantSelect.addEventListener("change", renderSubvector);

  function renderQuantPreview(preview) {
    if (!preview) return;
    quantPreview = preview;
    quantSelect.replaceChildren(...preview.codes.map((_, i) => new Option("Subvector " + (i + 1), String(i))));
    quantStrip.replaceChildren(...preview.codes.map((_, i) => {
      const button = document.createElement("button");
      button.type = "button";
      button.title = "Subvector " + (i + 1);
      button.setAttribute("aria-label", button.title);
      button.addEventListener("click", () => {
        quantSelect.value = String(i);
        renderSubvector();
      });
      return button;
    }));
    byId("quant-summary").textContent = preview.codes.length + " subvectors · " + preview.subvector_dimensions +
      " dimensions each · " + preview.centroids_per_subvector + " centroids per codebook";
    quantInspector.hidden = false;
    renderSubvector();
  }

  async function runQuantization(product) {
    const button = byId(product ? "btn-run-pq" : "btn-run-int8");
    const metrics = byId(product ? "pq-metrics-box" : "int8-metrics-box");
    button.disabled = true;
    metrics.textContent = product ? "Training codebooks…" : "Quantizing vectors…";
    if (product) quantInspector.hidden = true;
    try {
      const body = product ? { type: "product_quantization", num_subvectors: Number(byId("pq-m-select").value), include_preview: true } :
        { type: "int8_scalar" };
      const response = await fetch("/api/quantization/run", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body), signal: AbortSignal.timeout(120000),
      });
      if (!response.ok) throw new Error("Quantization failed. Check the index and retry.");
      const data = await response.json();
      if (data.status === "empty") {
        metrics.textContent = "Add vectors to run the experiment.";
        return;
      }
      metrics.replaceChildren();
      const values = [
        ["Compression ratio", data.compression_ratio.toFixed(1) + "×"],
        ["Storage per vector", data.original_bytes_per_vec + " B → " + data.quantized_bytes_per_vec + " B"],
        ["Reconstruction MSE", data.reconstruction_mse.toExponential(3)],
      ];
      for (const [label, value] of values) {
        const row = document.createElement("div");
        row.className = "metric-row";
        row.append(document.createTextNode(label));
        const metric = document.createElement("strong");
        metric.textContent = value;
        row.append(metric);
        metrics.append(row);
      }
      renderQuantPreview(data.preview);
      refreshSystemStatus();
    } catch (error) {
      metrics.textContent = error.name === "TimeoutError" ? "The experiment timed out. Try again." : error.message;
    } finally {
      button.disabled = false;
    }
  }

  byId("btn-run-int8").addEventListener("click", () => runQuantization(false));
  byId("btn-run-pq").addEventListener("click", () => runQuantization(true));

  // =========================================================================
  // Tab 6: Benchmarks & IR Evaluation
  // =========================================================================
  function renderBenchmarkChart(config, results) {
    const axis = "recall@" + config.k;
    const xMax = Math.max(0.001, ...results.map((row) => row.latency_ms)) * 1.12;
    const ticks = [];
    for (let i = 0; i <= 4; i++) {
      const y = 170 - i * 37;
      const x = 85 + i * 135;
      ticks.push(
        '<path class="plot-axis" d="M85 ' + y + 'H625"/>',
        '<text x="73" y="' + (y + 4) + '" text-anchor="end">' + (i * 25) + '%</text>',
        '<text x="' + x + '" y="191" text-anchor="middle">' + (i * xMax / 4).toFixed(xMax < 1 ? 3 : 2) + '</text>',
      );
    }
    const points = results.map((row) => {
      const x = 85 + row.latency_ms / xMax * 540;
      const y = 170 - row[axis] * 148;
      const label = row.name + " · " + row.latency_ms + " ms · " + (row[axis] * 100).toFixed(1) + "%";
      const family = row.name.includes("HNSW") ? "hnsw" : row.name.includes("IVF") ? "ivf" : "flat";
      return '<circle class="bench-' + family + '" cx="' + x + '" cy="' + y + '" r="6.5" tabindex="0" aria-label="' + escapeHtml(label) +
        '"><title>' + escapeHtml(label) + '</title></circle>';
    });
    return '<figure class="bench-plot-frame"><svg id="benchmark-plot" viewBox="0 0 660 225" role="group" aria-label="Measured recall versus mean query latency">' +
      ticks.join("") + '<path class="plot-axis" d="M85 22V170H625"/><text x="355" y="211" text-anchor="middle">Mean query latency (ms)</text>' +
      '<text x="22" y="96" text-anchor="middle" transform="rotate(-90 22 96)">Recall@' + config.k + '</text>' +
      points.join("") + '</svg><div class="bench-legend" aria-label="Chart legend"><span class="bench-flat">Flat</span>' +
      '<span class="bench-ivf">IVF</span><span class="bench-hnsw">HNSW</span></div>' +
      '<figcaption class="bench-chart-note" id="bench-point-label" aria-live="polite">Focus or hover on a point to inspect a run.</figcaption></figure>';
  }

  function benchmarkTable(results, k, group, individual = false) {
    const timing = individual ? ["p50_ms", "p95_ms", "p99_ms", "build_ms"] : [];
    const extraCells = (row) => timing.map((key) => "<td>" + (row[key] ?? "—") + "</td>").join("");
    const extraHeaders = individual ? ["P50", "P95", "P99", "Build"].map((name) => '<th scope="col">' + name + ' (ms)</th>').join("") : "";
    const rows = results.map((row) => '<tr><td>' + escapeHtml(row.name) + '</td><td>' + row.latency_ms +
      '</td>' + extraCells(row) + '<td>' + row.qps + '</td><td>' + (row["recall@1"] * 100).toFixed(1) +
      '%</td><td>' + (row["recall@" + k] * 100).toFixed(1) + '%</td></tr>');
    return '<div class="benchmark-table-region" role="region" tabindex="0" aria-label="' + group + '">' +
      '<table class="benchmark-table"><thead><tr><th scope="col">Index</th><th scope="col">Mean (ms)</th>' + extraHeaders + '<th scope="col">QPS</th>' +
      '<th scope="col">Recall@1</th><th scope="col">Recall@' + k + '</th></tr></thead><tbody>' + rows.join("") + '</tbody></table></div>';
  }

  byId("btn-run-benchmark").addEventListener("click", async () => {
    const button = byId("btn-run-benchmark");
    const container = byId("benchmark-results-container");
    button.disabled = true;
    container.innerHTML = '<p class="search-state is-loading">Building test indexes and measuring queries…</p>';
    try {
      const response = await fetch("/api/benchmark/run", { method: "POST", signal: AbortSignal.timeout(120000) });
      if (!response.ok) throw new Error("The index benchmark could not finish. Try again.");
      const { dataset_info: config, results } = await response.json();
      const single = Object.entries(results).filter(([key]) => !key.startsWith("faiss_")).map(([, row]) => row);
      const batch = Object.entries(results).filter(([key]) => key.startsWith("faiss_")).map(([, row]) => row);
      container.innerHTML = '<p class="bench-info">' + config.num_vectors.toLocaleString() + ' synthetic vectors · ' +
        config.num_queries.toLocaleString() + ' queries · ' + config.dimension + ' dimensions · Top ' + config.k + '</p>' +
        renderBenchmarkChart(config, single) + benchmarkTable(single, config.k, "Individual-query benchmark", true) +
        '<p class="bench-chart-note">Each index is built once. Search settings for the same index share its build time.</p>' +
        (batch.length ? '<h4 class="bench-subheading">FAISS batch reference</h4>' +
          '<p class="bench-chart-note">FAISS runs one batch. Mean latency is the batch time divided by the number of queries.</p>' +
          benchmarkTable(batch, config.k, "FAISS batch reference") : '<p class="bench-chart-note">Optional FAISS reference is unavailable in this run.</p>');
      for (const point of container.querySelectorAll("#benchmark-plot circle")) {
        const showDetail = () => { byId("bench-point-label").textContent = point.getAttribute("aria-label"); };
        point.addEventListener("focus", showDetail);
        point.addEventListener("pointerenter", showDetail);
      }
      const approximate = single.filter((row) => row.type === "approximate");
      if (approximate.length) {
        const best = Math.max(...approximate.map((row) => row["recall@" + config.k]));
        document.dispatchEvent(new CustomEvent("vectorcore:activity", { detail: {
          label: "Best approximate Recall@" + config.k,
          value: (best * 100).toFixed(1) + "%",
        } }));
      }
    } catch (error) {
      container.innerHTML = '<p class="search-state is-error">' + escapeHtml(error.message) + '</p>';
    } finally {
      button.disabled = false;
    }
  });

  document.getElementById("btn-run-eval").addEventListener("click", async () => {
    const btn = document.getElementById("btn-run-eval");
    const container = document.getElementById("eval-metrics-container");
    btn.disabled = true;
    container.innerHTML = `<p class="empty-hint">Evaluating QA ground-truth pairs...</p>`;

    try {
      const res = await fetch("/api/evaluate/run", { method: "POST" });
      if (!res.ok) throw new Error("The retrieval evaluation could not finish.");
      const data = await res.json();
      byId("eval-context").textContent = data.num_test_queries + " labeled questions";
      const m = data.summary_metrics;

      container.innerHTML = `
        <div class="eval-metric-card">
          <div class="eval-metric-title">Recall@1</div>
          <div class="eval-metric-num">${(m["recall@1"] * 100).toFixed(1)}%</div>
        </div>
        <div class="eval-metric-card">
          <div class="eval-metric-title">Recall@5</div>
          <div class="eval-metric-num">${(m["recall@5"] * 100).toFixed(1)}%</div>
        </div>
        <div class="eval-metric-card">
          <div class="eval-metric-title">MRR</div>
          <div class="eval-metric-num">${m.mrr.toFixed(3)}</div>
        </div>
        <div class="eval-metric-card">
          <div class="eval-metric-title">MAP</div>
          <div class="eval-metric-num">${m.map.toFixed(3)}</div>
        </div>
        <div class="eval-metric-card">
          <div class="eval-metric-title">NDCG@5</div>
          <div class="eval-metric-num">${(m["ndcg@5"] * 100).toFixed(1)}%</div>
        </div>
      `;
    } catch (err) {
      container.innerHTML = `<p style="color: var(--brand-rose);">Evaluation error: ${escapeHtml(err.message)}</p>`;
    } finally {
      btn.disabled = false;
    }
  });

  // =========================================================================
  // Tab 7: Document Ingestion / File Upload
  // =========================================================================
  const dropZone = document.getElementById("file-drop-zone");
  const fileInput = document.getElementById("file-input");
  const uploadStatus = byId("upload-status-box");
  let selectedFile = null;

  function selectUpload(file) {
    uploadStatus.textContent = "";
    if (!file) return;
    if (!/\.(pdf|md|markdown|txt|py|html|htm)$/i.test(file.name) || file.size > 10 * 1024 * 1024) {
      selectedFile = null;
      dropZone.querySelector(".drop-prompt").textContent = "Choose a file or drag it here";
      uploadStatus.textContent = "Choose a supported file of 10 MB or less.";
      return;
    }
    selectedFile = file;
    dropZone.querySelector(".drop-prompt").textContent = file.name + " · " +
      (file.size / 1024).toFixed(1) + " KiB";
  }

  dropZone.addEventListener("click", () => fileInput.click());
  fileInput.addEventListener("change", () => selectUpload(fileInput.files[0]));
  dropZone.addEventListener("dragover", (event) => {
    event.preventDefault();
    dropZone.classList.add("drag-over");
  });
  dropZone.addEventListener("dragleave", () => dropZone.classList.remove("drag-over"));
  dropZone.addEventListener("drop", (event) => {
    event.preventDefault();
    dropZone.classList.remove("drag-over");
    selectUpload(event.dataTransfer.files[0]);
  });

  document.getElementById("upload-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!selectedFile) {
      uploadStatus.textContent = "Choose a file to upload.";
      dropZone.focus();
      return;
    }

    const strat = document.getElementById("upload-strategy").value;
    const formData = new FormData();
    formData.append("file", selectedFile);
    formData.append("chunking_strategy", strat);

    const btn = document.getElementById("btn-submit-upload");
    const statusBox = document.getElementById("upload-status-box");
    btn.disabled = true;
    statusBox.innerHTML = `<p>Extracting, chunking (${strat}), and embedding...</p>`;

    try {
      const res = await fetch("/api/documents/upload", {
        method: "POST",
        body: formData,
      });
      const data = await res.json();
      if (!res.ok) throw new Error(typeof data.detail === "string" ? data.detail : "The engine could not index this file.");
      statusBox.innerHTML = `
        <div class="badge badge-cache" style="padding: 8px 12px;">
          Successfully indexed "${escapeHtml(data.filename)}": Created ${escapeHtml(data.chunks_created)} vector chunks!
        </div>
      `;
      refreshSystemStatus();
    } catch (err) {
      statusBox.innerHTML = `<p style="color: var(--brand-rose);">Upload failed: ${escapeHtml(err.message)}</p>`;
    } finally {
      btn.disabled = false;
    }
  });
  navigateHash();
  refreshSystemStatus();
  setInterval(() => { if (!document.hidden) refreshSystemStatus(); }, 20000);
  addEventListener("online", refreshSystemStatus);
});
