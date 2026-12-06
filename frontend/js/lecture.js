const params = new URLSearchParams(location.search);
const LID = params.get("id");
const TABS = ["summary", "chat", "quiz"];

function show(n) {
  if (!TABS.includes(n)) n = "summary";
  TABS.forEach(x => {
    $("#p-" + x).hidden = x !== n;
    $("#tab-" + x).setAttribute("aria-selected", x === n);
  });
}

TABS.forEach(n => $("#tab-" + n).onclick = () => show(n));
applyLang();
langPicker();

if (!LID) {
  location.href = "index.html";
} else {
  const initialTab = params.get("tab") || (location.hash ? location.hash.slice(1) : "summary");
  show(initialTab);

  api.lecture(LID).then(l => {
    const title = l.title || l.filename || `Lecture #${LID}`;
    $("#ltitle").textContent = title;
    document.title = `${title} - StudyMind AI`;
    const langText = l.language === "ar" ? "العربية" : l.language === "en" ? "English" : l.language;
    const statusCls = l.status === "ready" ? "ok" : l.status === "failed" ? "bad" : "warn";
    $("#lmeta").innerHTML = [
      langText ? `<span class="badge accent">${esc(langText)}</span>` : "",
      l.page_count ? `<span class="badge">${esc(l.page_count)} ${esc(t("pagesWord"))}</span>` : "",
      l.status ? `<span class="badge ${statusCls}">${esc(l.status)}</span>` : ""
    ].filter(Boolean).join("");
  }).catch(e => showErr($("#sumOut"), e));

  const delBtn = $("#delLectureBtn");
  if (delBtn) {
    delBtn.onclick = async () => {
      if (!confirm(t("confirmDel"))) return;
      delBtn.disabled = true;
      try {
        await api.remove(LID);
        location.href = "index.html";
      } catch (e) {
        showErr($("#sumOut"), e);
        delBtn.disabled = false;
      }
    };
  }

  initSummary(LID);
  initChat(LID);
  initQuiz(LID);
}
