function renderSummary(s) {
  const list = a => (a || []).map(x => `<li>${esc(x)}</li>`).join("");
  const topics = (s.main_topics || []).length
    ? `<div class="card summary-block"><h2>🏷️ ${esc(t("topics"))}</h2><ul class="chips">${list(s.main_topics)}</ul></div>`
    : "";
  const points = (s.important_points || []).length
    ? `<div class="card summary-block"><h2>💡 ${esc(t("points"))}</h2><ul class="points-list">${list(s.important_points)}</ul></div>`
    : "";
  const defs = (s.key_definitions || []).length
    ? `<div class="card summary-block"><h2>📖 ${esc(t("defs"))}</h2><dl class="defs-grid">${s.key_definitions.map(d =>
        `<div class="def-card"><dt>${esc(d.term)}</dt><dd>${esc(d.definition)}</dd></div>`
      ).join("")}</dl></div>`
    : "";
  const secs = (s.sections || []).length
    ? `<div class="card summary-block"><h2>📑 ${esc(t("sections"))}</h2>${s.sections.map(x => {
        const pg = Array.isArray(x.pages) && x.pages.length >= 2
          ? `<span class="badge">${esc(t("page"))} ${esc(x.pages[0])}–${esc(x.pages[1])}</span>`
          : "";
        return `<div class="sec-card"><div class="sec-head"><h3>${esc(x.title)}</h3>${pg}</div><p>${esc(x.content || x.summary || "")}</p></div>`;
      }).join("")}</div>`
    : "";
  return `<div class="summary-grid">${topics}${points}${defs}${secs}</div>`;
}

function summaryToPlainText(s) {
  const lines = [];
  if ((s.main_topics || []).length) {
    lines.push(t("topics").toUpperCase());
    s.main_topics.forEach(x => lines.push("- " + x));
    lines.push("");
  }
  if ((s.important_points || []).length) {
    lines.push(t("points").toUpperCase());
    s.important_points.forEach(x => lines.push("- " + x));
    lines.push("");
  }
  if ((s.key_definitions || []).length) {
    lines.push(t("defs").toUpperCase());
    s.key_definitions.forEach(d => lines.push(`- ${d.term}: ${d.definition}`));
    lines.push("");
  }
  if ((s.sections || []).length) {
    lines.push(t("sections").toUpperCase());
    s.sections.forEach(x => {
      lines.push(`\n${x.title}`);
      lines.push(x.content || x.summary || "");
    });
  }
  return lines.join("\n").trim();
}

function initSummary(id) {
  const out = $("#sumOut");
  const btn = $("#sumBtn");
  const copyBtn = $("#copySumBtn");
  const badge = $("#sumBadge");
  let has = false;
  let lastSummary = null;

  function showEmpty() {
    has = false;
    lastSummary = null;
    btn.textContent = t("gen");
    copyBtn.hidden = true;
    badge.hidden = true;
    out.innerHTML = `<div class="empty-state"><h3>📝 ${esc(t("sumEmptyTitle"))}</h3><p>${esc(t("sumEmptyDesc"))}</p></div>`;
  }

  function applyResult(r) {
    const s = r.summary || r.content || r;
    lastSummary = s;
    has = true;
    btn.textContent = t("regen");
    copyBtn.hidden = false;
    badge.hidden = false;
    badge.className = "badge " + (r.cached ? "accent" : "ok");
    badge.textContent = r.cached ? t("savedBadge") : t("freshBadge");
    out.innerHTML = renderSummary(s);
  }

  async function loadCached() {
    out.innerHTML = `<p class="loading">${esc(t("working"))}</p>`;
    try {
      const r = await api.getSummary(id, LANG);
      applyResult(r);
    } catch (e) {
      if (e.status === 404) showEmpty();
      else showEmpty();
    }
  }

  async function run(refresh) {
    btn.disabled = true;
    out.innerHTML = `<p class="loading">${esc(t("working"))}</p>`;
    try {
      const r = await api.summary(id, LANG, refresh);
      applyResult(r);
    } catch (e) {
      showErr(out, e);
    }
    btn.disabled = false;
  }

  copyBtn.onclick = async () => {
    if (!lastSummary) return;
    try {
      await navigator.clipboard.writeText(summaryToPlainText(lastSummary));
      const old = copyBtn.textContent;
      copyBtn.textContent = t("copied");
      setTimeout(() => { copyBtn.textContent = t("copySum"); }, 1500);
    } catch {}
  };

  btn.onclick = () => run(has);
  document.addEventListener("langchange", () => { loadCached(); });
  loadCached();
}
