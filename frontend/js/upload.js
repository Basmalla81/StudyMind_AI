const input = $("#file-input");
const btn = $("#upload-btn");
const nameEl = $("#file-name");
const statusEl = $("#status");
const zone = $("#dropzone");
const progressBox = $("#upload-progress");
let chosen = null;

function formatBytes(bytes) {
  if (!bytes) return "";
  if (bytes < 1024 * 1024) return `${Math.round(bytes / 1024)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function pick(f) {
  if (!f) return;
  if (!/\.pdf$/i.test(f.name) && f.type !== "application/pdf") {
    statusEl.textContent = t("choosePdfErr");
    statusEl.className = "status error";
    return;
  }
  chosen = f;
  nameEl.textContent = `${f.name} (${formatBytes(f.size)})`;
  btn.disabled = false;
  statusEl.textContent = "";
  statusEl.className = "status";
}

input.onchange = () => pick(input.files[0]);
["dragover", "dragenter"].forEach(e =>
  zone.addEventListener(e, ev => { ev.preventDefault(); zone.classList.add("over"); })
);
["dragleave", "drop"].forEach(e =>
  zone.addEventListener(e, ev => { ev.preventDefault(); zone.classList.remove("over"); })
);
zone.addEventListener("drop", ev => pick(ev.dataTransfer.files[0]));

btn.onclick = async () => {
  if (!chosen) return;
  btn.disabled = true;
  statusEl.className = "status";
  statusEl.textContent = "";
  progressBox.hidden = false;
  try {
    const r = await api.upload(chosen);
    const pref = $("#language").value;
    const isAr = r.language === "Arabic" || r.language === "ar" || r.detected_language === "Arabic";
    const lang = pref === "Arabic" ? "ar" : pref === "English" ? "en" : (isAr ? "ar" : "en");
    SS("sm_lang", lang);
    setLang(lang);

    $("#r-file").textContent = r.filename || r.title || "-";
    $("#r-pages").textContent = r.page_count ?? "-";
    $("#r-language").textContent = r.detected_language || r.language || "-";
    $("#r-chunks").textContent = r.rag_index && r.rag_index.chunks != null ? r.rag_index.chunks : "-";

    const w = $("#r-warning");
    const notes = [];
    if (r.empty_pages && r.empty_pages.length) {
      notes.push((LANG === "ar" ? "صفحات بدون نص قابل للاستخراج: " : "No text found on pages: ") + r.empty_pages.join(", ") + ".");
    }
    if (r.rag_index && r.rag_index.indexed === false) {
      notes.push(LANG === "ar"
        ? "تعذرت فهرسة المحاضرة للمحادثة، لكن الملخص والاختبار يعملان."
        : "The chatbot index failed. Summary and quiz still work; try uploading again for chat.");
    }
    w.hidden = !notes.length;
    w.textContent = notes.join(" ");

    $("#open-link").href = "lecture.html?id=" + encodeURIComponent(r.lecture_id);
    $("#result").hidden = false;
    $("#upload").hidden = true;
    $("#result").scrollIntoView({ behavior: "smooth", block: "center" });
    loadRecent();
  } catch (e) {
    statusEl.textContent = e.message;
    statusEl.className = "status error";
    btn.disabled = false;
  } finally {
    progressBox.hidden = true;
  }
};

const anotherBtn = $("#upload-another");
if (anotherBtn) {
  anotherBtn.onclick = () => {
    chosen = null;
    input.value = "";
    nameEl.textContent = t("dropHint");
    btn.disabled = true;
    statusEl.textContent = "";
    $("#result").hidden = true;
    $("#upload").hidden = false;
  };
}

function langLabel(code) {
  if (code === "ar" || code === "Arabic") return "العربية";
  if (code === "en" || code === "English") return "English";
  return code || "-";
}

async function loadRecent() {
  const box = $("#recent");
  const list = $("#lecture-list");
  const count = $("#lectures-count");
  if (!box || !list) return;
  try {
    const res = await api.lectures();
    const items = Array.isArray(res) ? res : ((res && res.lectures) || []);
    if (!items.length) { box.hidden = true; return; }
    box.hidden = false;
    if (count) count.textContent = items.length;
    list.innerHTML = items.map(l => {
      const lid = l.lecture_id || l.id;
      const statusCls = l.status === "ready" ? "ok" : l.status === "failed" ? "bad" : "warn";
      return `
      <li class="item-row">
        <div>
          <div class="item-title">${esc(l.title || lid)}</div>
          <div class="item-meta">
            <span class="badge accent">${esc(langLabel(l.language))}</span>
            ${l.page_count ? `<span class="badge">${esc(l.page_count)} ${esc(t("pagesWord"))}</span>` : ""}
            ${l.status ? `<span class="badge ${statusCls}">${esc(l.status)}</span>` : ""}
          </div>
        </div>
        <div class="row">
          <a class="btn btn-sm primary" href="lecture.html?id=${encodeURIComponent(lid)}">${esc(t("open"))}</a>
          <button type="button" class="btn btn-sm btn-danger" data-del="${esc(lid)}">${esc(t("del"))}</button>
        </div>
      </li>`;
    }).join("");
    list.querySelectorAll("[data-del]").forEach(b => {
      b.onclick = async () => {
        if (!confirm(t("confirmDel"))) return;
        b.disabled = true;
        try {
          await api.remove(b.dataset.del);
          loadRecent();
          loadHistory();
        } catch (e) {
          statusEl.textContent = e.message;
          statusEl.className = "status error";
          b.disabled = false;
        }
      };
    });
  } catch {
    // Non-fatal on home load
  }
}

async function loadHistory() {
  const box = $("#history-sec");
  const list = $("#history-list");
  const count = $("#history-count");
  if (!box || !list) return;
  try {
    const res = await api.history();
    const items = (res && res.history) || [];
    if (!items.length) { box.hidden = true; return; }
    box.hidden = false;
    if (count) count.textContent = items.length;
    list.innerHTML = items.slice(0, 10).map(h => {
      const pct = Math.round(h.percentage ?? 0);
      const cls = pct >= 90 ? "ok" : pct >= 70 ? "accent" : "bad";
      const dateStr = h.date ? new Date(h.date).toLocaleDateString(LANG === "ar" ? "ar-EG" : "en-US", { month: "short", day: "numeric" }) : "";
      return `
      <li class="item-row">
        <div>
          <div class="item-title">${esc(h.quiz_title || h.lecture || `Quiz #${h.quiz_id}`)}</div>
          <div class="item-meta">
            <span class="badge ${cls}">${esc(pct)}% (${esc(h.score)}/${esc(h.total)})</span>
            ${h.lecture ? `<span class="meta">${esc(h.lecture)}</span>` : ""}
            ${dateStr ? `<span class="meta">· ${esc(dateStr)}</span>` : ""}
          </div>
        </div>
        <div class="row">
          <a class="btn btn-sm" href="results.html?quiz=${encodeURIComponent(h.quiz_id)}&result=${encodeURIComponent(h.result_id)}">${esc(t("viewAnalysis"))}</a>
        </div>
      </li>`;
    }).join("");
  } catch {
    // Non-fatal
  }
}

applyLang();
langPicker();
loadRecent();
loadHistory();
document.addEventListener("langchange", () => { loadRecent(); loadHistory(); });
