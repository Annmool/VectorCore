const byId = (id) => document.getElementById(id);
const library = byId("library");
const publish = byId("publish");
const evidence = byId("evidence");
const answerFeedback = byId("answer-feedback");
const groupNames = { everyone: "Everyone", it: "IT", hr: "HR" };
let workspaceSlug = new URLSearchParams(location.search).get("workspace");
let invitation = new URLSearchParams(location.hash.slice(1)).get("invite");
let signupEnabled = false;
let pendingKey = "";
let key = "";
let user;
let session = 0;
let poll;
let replacement;
let libraryVersion = "";
let libraryRequest = 0;

function element(tag, text) {
  const node = document.createElement(tag);
  node.textContent = text;
  return node;
}

function button(label, action) {
  const node = element("button", label);
  node.type = "button";
  node.addEventListener("click", async () => {
    node.disabled = true;
    try {
      await action();
    } finally {
      node.disabled = false;
    }
  });
  return node;
}

async function api(path, options = {}, credential = key, download = false) {
  const currentSession = session;
  const headers = new Headers(options.headers);
  if (credential) headers.set("Authorization", `Bearer ${credential}`);
  if (workspaceSlug) headers.set("X-VectorCore-Workspace", workspaceSlug);
  const response = await fetch(`/api/workspace${path}`, {
    ...options, headers, signal: AbortSignal.timeout(45000),
  });
  let data;
  if (download && response.ok) {
    data = await response.blob();
  } else if (response.status !== 204) {
    data = await response.json().catch(() => null);
  }
  if (session !== currentSession) throw new DOMException("Session changed", "AbortError");
  if (response.status === 401 && key && key === credential) {
    signOut("Your access key is no longer active. Sign in again.");
    throw new DOMException("Session ended", "AbortError");
  }
  if (!response.ok || (response.status !== 204 && data === null)) {
    throw new Error(typeof data?.detail === "string" ? data.detail : "Request failed. Please try again.");
  }
  return data;
}

function showError(id, error) {
  if (error.name !== "AbortError") {
    byId(id).textContent = error.name === "TimeoutError" ? "The request timed out. Try again." : error.message;
  }
}

function signOut(message = "") {
  session += 1;
  clearTimeout(poll);
  key = "";
  user = null;
  libraryVersion = "";
  library.replaceChildren();
  evidence.replaceChildren();
  answerFeedback.replaceChildren();
  byId("feedback-list").replaceChildren();
  byId("members-list").replaceChildren();
  byId("invite-member").reset();
  byId("invitation-url").value = "";
  byId("invitation-url").hidden = true;
  byId("invitation-label").hidden = true;
  byId("invite-status").textContent = "";
  byId("feedback-status").textContent = "";
  byId("ask").reset();
  byId("answer-status").textContent = "Answers include excerpts you can verify in the source.";
  setReplacement(null);
  byId("publish-status").textContent = "";
  byId("library-status").textContent = "";
  byId("workspace-content").hidden = true;
  byId("sign-out").hidden = true;
  byId("sign-in").hidden = false;
  byId("create-panel").hidden = !signupEnabled || Boolean(workspaceSlug);
  byId("workspace-name").textContent = "Company knowledge";
  byId("session-label").textContent = "Sign in to search company documents and check the source of each answer.";
  byId("sign-in-status").textContent = message;
  byId("access-key").focus();
}

async function signIn(credential) {
  user = await api("/me", {}, credential);
  key = credential;
  pendingKey = "";
  byId("access-key").value = "";
  byId("new-access-key").value = "";
  byId("new-key-panel").hidden = true;
  byId("create-panel").hidden = true;
  byId("join-panel").hidden = true;
  byId("sign-in").hidden = true;
  byId("sign-out").hidden = false;
  byId("workspace-content").hidden = false;
  publish.hidden = !user.admin;
  byId("feedback-panel").hidden = !user.admin;
  byId("members-panel").hidden = !user.admin || !workspaceSlug;
  byId("workspace-name").textContent = user.workspace_name;
  byId("session-label").textContent = `Signed in as ${user.username} · ${user.admin ? "Administrator" : groupNames[user.group]}`;
  byId("question").focus();
  await refreshLibrary();
  if (user?.admin) {
    await refreshFeedback();
    if (workspaceSlug) await refreshMembers();
  }
}

byId("sign-out").addEventListener("click", () => signOut());
byId("sign-in").addEventListener("submit", async (event) => {
  event.preventDefault();
  const submit = event.submitter;
  const credential = byId("access-key").value.trim();
  submit.disabled = true;
  try {
    await signIn(credential);
  } catch (error) {
    showError("sign-in-status", error);
  } finally {
    submit.disabled = false;
  }
});

function workspaceUrl() {
  const url = new URL("/workspace/", location.origin);
  if (workspaceSlug) url.searchParams.set("workspace", workspaceSlug);
  return url;
}

function showIssuedKey(accessKey) {
  pendingKey = accessKey;
  const url = workspaceUrl();
  history.replaceState(null, "", url);
  invitation = null;
  byId("sign-in").hidden = true;
  byId("join-panel").hidden = true;
  byId("create-panel").hidden = true;
  byId("new-access-key").value = pendingKey;
  byId("workspace-url").value = url.href;
  byId("new-key-panel").hidden = false;
  byId("new-access-key").focus();
  byId("new-access-key").select();
}

byId("create-workspace").addEventListener("submit", async (event) => {
  event.preventDefault();
  const submit = event.submitter;
  submit.disabled = true;
  try {
    const result = await api("/provision", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        name: byId("company-name").value.trim(), slug: byId("company-slug").value.trim().toLowerCase(),
        owner: byId("owner-name").value.trim(),
      }),
    }, "");
    workspaceSlug = result.slug;
    showIssuedKey(result.access_key);
  } catch (error) {
    showError("create-status", error);
  } finally {
    submit.disabled = false;
  }
});

byId("accept-invitation").addEventListener("click", async (event) => {
  const submit = event.currentTarget;
  submit.disabled = true;
  try {
    const result = await api("/join", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ invitation }),
    }, "");
    showIssuedKey(result.access_key);
  } catch (error) {
    showError("join-status", error);
  } finally {
    submit.disabled = false;
  }
});

byId("continue-to-workspace").addEventListener("click", async (event) => {
  const submit = event.currentTarget;
  submit.disabled = true;
  try {
    await signIn(pendingKey);
  } catch (error) {
    byId("sign-in").hidden = false;
    showError("sign-in-status", error);
  } finally {
    submit.disabled = false;
  }
});

if (workspaceSlug && invitation) byId("join-panel").hidden = false;
api("/onboarding", {}, "").then((options) => {
  signupEnabled = options.signup_enabled;
  byId("research-link").hidden = options.workspaces_only;
  byId("create-panel").hidden = !signupEnabled || Boolean(workspaceSlug) || Boolean(user);
}).catch((error) => showError("sign-in-status", error));

async function refreshLibrary() {
  clearTimeout(poll);
  const request = ++libraryRequest;
  try {
    const docs = await api("/documents");
    if (request !== libraryRequest) return;
    const version = JSON.stringify(docs);
    if (libraryVersion !== version) {
      if (libraryVersion && evidence.childElementCount) clearAnswer();
      libraryVersion = version;
      library.replaceChildren(...docs.map(renderDocument));
    }
    byId("library-status").textContent = docs.length
      ? `${docs.length} ${docs.length === 1 ? "document" : "documents"}`
      : "No documents are available to you yet.";
    if (docs.some((doc) => ["queued", "indexing"].includes(doc.status))) {
      poll = setTimeout(refreshLibrary, 1000);
    }
  } catch (error) {
    if (request === libraryRequest) showError("library-status", error);
  }
}
byId("refresh-library").addEventListener("click", refreshLibrary);

function renderDocument(doc) {
  const row = element("li", "");
  row.append(element("strong", doc.title));
  const parts = [groupNames[doc.visibility]];
  if (doc.current_version) parts.push(`Current version ${doc.current_version}`);
  if (!user.admin && doc.effective_date) parts.push(`Effective ${doc.effective_date}`);
  if (user.admin) parts.push(doc.retired ? "Retired" : `Version ${doc.latest_version} · ${doc.status}`);
  row.append(element("p", parts.join(" · ")));
  if (doc.error && !doc.retired) row.append(element("p", doc.error));
  const controls = element("div", "");
  controls.className = "workspace-controls";
  if (doc.current_version && !doc.retired) {
    controls.append(button("Download", () => download(doc.id, doc.current_version, doc.title, "library-status")));
  }
  if (user.admin && !doc.retired && !["queued", "indexing"].includes(doc.status)) {
    controls.append(button("Replace", () => setReplacement(doc)));
    const visibility = element("select", "");
    visibility.setAttribute("aria-label", `Visibility for ${doc.title}`);
    Object.entries(groupNames).forEach(([value, label]) => {
      const option = element("option", label);
      option.value = value;
      visibility.append(option);
    });
    visibility.value = doc.visibility;
    controls.append(visibility, button("Save visibility", async () => {
      try {
        await api(`/documents/${doc.id}/visibility`, {
          method: "PATCH", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ group: visibility.value }),
        });
        clearAnswer();
        await refreshLibrary();
      } catch (error) {
        showError("library-status", error);
      }
    }));
    controls.append(button("Retire", async () => {
      if (!confirm(`Retire “${doc.title}” from search?`)) return;
      try {
        await api(`/documents/${doc.id}`, { method: "DELETE" });
        clearAnswer();
        await refreshLibrary();
      } catch (error) {
        showError("library-status", error);
      }
    }));
  }
  row.append(controls);
  return row;
}

function setReplacement(doc) {
  replacement = doc;
  publish.reset();
  const now = new Date();
  now.setMinutes(now.getMinutes() - now.getTimezoneOffset());
  byId("effective-date").value = now.toISOString().slice(0, 10);
  byId("publish-title").textContent = doc ? `Replace ${doc.title}` : "Publish a document";
  byId("cancel-replace").hidden = !doc;
  byId("document-file").multiple = !doc;
  publish.querySelectorAll(".new-document").forEach((node) => { node.hidden = Boolean(doc); });
  if (doc) byId("document-file").focus();
}
setReplacement(null);
byId("cancel-replace").addEventListener("click", () => setReplacement(null));

publish.addEventListener("submit", async (event) => {
  event.preventDefault();
  const submit = event.submitter;
  const target = replacement;
  submit.disabled = true;
  byId("publish-status").textContent = "Uploading…";
  try {
    const data = new FormData(publish);
    const files = data.getAll("file");
    if (target || files.length > 1) data.delete("title");
    if (target) data.delete("visibility");
    const path = target ? `/documents/${target.id}/versions` : "/documents";
    const failures = [];
    for (const file of files) {
      data.set("file", file);
      try {
        await api(path, { method: "POST", body: data });
      } catch (error) {
        if (error.name === "AbortError") throw error;
        failures.push(`${file.name} — ${error.message}`);
      }
    }
    setReplacement(null);
    const queued = files.length - failures.length;
    byId("publish-status").textContent = [
      queued ? `${queued} ${queued === 1 ? "file" : "files"} queued for indexing.` : "",
      ...failures,
    ].filter(Boolean).join(" ");
    await refreshLibrary();
  } catch (error) {
    showError("publish-status", error);
  } finally {
    submit.disabled = false;
  }
});

async function download(id, version, filename, status) {
  try {
    const blob = await api(`/documents/${id}/versions/${version}/file`, {}, key, true);
    const url = URL.createObjectURL(blob);
    const link = element("a", "");
    link.href = url;
    link.download = filename;
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  } catch (error) {
    showError(status, error);
  }
}

function clearAnswer() {
  evidence.replaceChildren();
  answerFeedback.replaceChildren();
  byId("answer-status").textContent = "Ask again to search the current library.";
}

byId("ask").addEventListener("submit", async (event) => {
  event.preventDefault();
  const query = byId("question").value.trim();
  if (!query) return;
  const submit = event.submitter;
  submit.disabled = true;
  evidence.replaceChildren();
  answerFeedback.replaceChildren();
  byId("answer-status").textContent = "Searching your documents…";
  try {
    const answer = await api("/ask", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ query }),
    });
    byId("answer-status").textContent = answer.abstained ? answer.message : "Matching excerpts from your documents";
    for (const citation of answer.citations) {
      const card = element("article", "");
      card.className = "workspace-evidence";
      const label = [`Version ${citation.version}`, `Effective ${citation.effective_date}`];
      if (citation.page) label.push(`Page ${citation.page}`);
      const ranks = [];
      if (citation.dense_rank) ranks.push(`Dense rank ${citation.dense_rank}`);
      if (citation.bm25_rank) ranks.push(`BM25 rank ${citation.bm25_rank}`);
      const details = element("details", "");
      details.append(element("summary", "Why this passage?"), element("p", ranks.join(" · ")));
      card.append(
        element("strong", citation.title), element("p", label.join(" · ")),
        element("blockquote", citation.excerpt), details,
        button("Download source", () => download(
          citation.document_id, citation.version, citation.filename, "answer-status"
        )),
      );
      evidence.append(card);
    }
    const reason = answer.abstained ? "missing" : "outdated";
    const feedbackStatus = element("p", "");
    feedbackStatus.setAttribute("role", "status");
    answerFeedback.append(button(
      answer.abstained ? "Share unanswered question with admins" : "Report an outdated answer to admins",
      async () => {
        if (!confirm("Share this question with workspace administrators?")) return;
        try {
          await api("/feedback", {
            method: "POST", headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ query, reason }),
          });
          answerFeedback.replaceChildren(element("p", "Question shared with administrators."));
        } catch (error) {
          if (error.name !== "AbortError") feedbackStatus.textContent = error.message;
        }
      },
    ), feedbackStatus);
  } catch (error) {
    showError("answer-status", error);
  } finally {
    submit.disabled = false;
  }
});

async function refreshFeedback() {
  try {
    const reports = await api("/feedback");
    byId("feedback-list").replaceChildren(...reports.map((report) => {
      const row = element("li", "");
      row.append(element("strong", report.question),
        element("p", report.reason === "missing" ? "Missing evidence" : "Outdated answer"),
        button("Mark resolved", async () => {
          try {
            await api(`/feedback/${report.id}/resolve`, { method: "POST" });
            await refreshFeedback();
          } catch (error) {
            showError("feedback-status", error);
          }
        }));
      return row;
    }));
    byId("feedback-status").textContent = reports.length ? "" : "No open reports.";
  } catch (error) {
    showError("feedback-status", error);
  }
}
byId("refresh-feedback").addEventListener("click", refreshFeedback);

byId("invite-member").addEventListener("submit", async (event) => {
  event.preventDefault();
  const submit = event.submitter;
  submit.disabled = true;
  try {
    const result = await api("/invitations", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ username: byId("member-name").value.trim(), group: byId("member-group").value }),
    });
    const url = workspaceUrl();
    url.hash = new URLSearchParams({ invite: result.invitation });
    byId("invitation-url").value = url.href;
    byId("invitation-url").hidden = false;
    byId("invitation-label").hidden = false;
    byId("invitation-url").focus();
    byId("invitation-url").select();
    byId("invite-status").textContent = "Copy the link for your teammate.";
  } catch (error) {
    showError("invite-status", error);
  } finally {
    submit.disabled = false;
  }
});

async function refreshMembers() {
  try {
    const members = await api("/members");
    byId("members-list").replaceChildren(...members.map((member) => {
      const row = element("li", "");
      row.append(element("strong", member.username), element("p",
        member.admin ? "Administrator" : groupNames[member.group_name]));
      if (!member.admin) row.append(button("Revoke access", async () => {
        if (!confirm(`Revoke workspace access for ${member.username}?`)) return;
        try {
          await api(`/members/${encodeURIComponent(member.username)}`, { method: "DELETE" });
          await refreshMembers();
        } catch (error) {
          showError("invite-status", error);
        }
      }));
      return row;
    }));
  } catch (error) {
    showError("invite-status", error);
  }
}
