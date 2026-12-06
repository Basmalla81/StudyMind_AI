const out = $("#out");
const qparams = new URLSearchParams(location.search);

async function draw() {
  let saved = null;
  try { saved = JSON.parse(sessionStorage.getItem("sm_result")); } catch {}

  const paramQuiz = qparams.get("quiz");
  const paramResult = qparams.get("result");
  const quizId = paramQuiz || (saved && saved.quiz);
  const resultId = paramResult || (saved && saved.result && saved.result.result_id);

  if (!quizId) {
    location.href = "index.html";
    return;
  }

  let a = null;
  try {
    a = await api.analysis(quizId, resultId);
  } catch (e) {
    if (!saved) {
      showErr(out, e);
      return;
    }
  }

  const r = (saved && String(saved.quiz) === String(quizId) && (!paramResult || String(saved.result.result_id) === String(paramResult)))
    ? saved.result
    : null;

  const lectureId = (a && a.lecture_id) || (saved && saved.lecture) || "";
  const pct = a && a.percentage != null ? a.percentage : (r ? (r.percentage != null ? r.percentage : r.score) : 0);
  const rightN = a && a.score != null ? a.score : (r ? (r.correct_count != null ? r.correct_count : r.correct) : 0);
  const totalN = a && a.total != null ? a.total : (r ? (r.total_questions != null ? r.total_questions : r.total) : 0);
  const wrongN = r && r.wrong_count != null ? r.wrong_count : Math.max(0, totalN - rightN);

  const topics = (a && a.topics) || (r && r.topics) || [];
  const strongTopics = (a && (a.strong_topics || a.strengths)) || (r && r.strong_topics) || [];
  const reviseTopics = (a && (a.revise_topics || a.needs_revision)) || (r && r.revise_topics) || [];
  const corrections = (r && (r.corrections || r.wrong_questions)) || (a && a.wrong_questions) || [];

  const roundedPct = Math.round(pct);
  const tier = roundedPct >= 90 ? "tier-ok" : roundedPct >= 70 ? "tier-good" : "tier-bad";
  const circ = 2 * Math.PI * 52;
  const offset = circ - (Math.min(100, Math.max(0, roundedPct)) / 100) * circ;

  const perf = p => `<span class="perf-${esc(p.replace(" ", "-"))}"><strong>${esc(t(p))}</strong></span>`;
  const barCls = p => p === "Excellent" ? "bar-ok" : p === "Good" ? "bar-good" : "bar-bad";

  out.innerHTML = `
    <div class="toolbar" style="margin-top:20px">
      <div>
        <h1 class="page-title">${esc(t("score"))}</h1>
        ${a && a.quiz_title ? `<p class="meta">${esc(a.quiz_title)}</p>` : ""}
      </div>
      <div class="row">
        ${lectureId ? `<a class="btn primary" href="lecture.html?id=${encodeURIComponent(lectureId)}&tab=quiz">${esc(t("again"))}</a>` : ""}
        ${lectureId ? `<a class="btn" href="lecture.html?id=${encodeURIComponent(lectureId)}">${esc(t("back"))}</a>` : ""}
        <a class="btn" href="index.html#recent">${esc(t("navLectures"))}</a>
      </div>
    </div>

    <div class="card score-hero">
      <div class="score-ring ${tier}">
        <svg viewBox="0 0 120 120" aria-hidden="true">
          <circle class="track" cx="60" cy="60" r="52"></circle>
          <circle class="fill" cx="60" cy="60" r="52" stroke-dasharray="${circ.toFixed(1)}" stroke-dashoffset="${offset.toFixed(1)}"></circle>
        </svg>
        <div class="score-ring-text">${esc(roundedPct)}%</div>
      </div>
      <div style="flex:1;min-width:220px">
        <div class="stat-grid" style="margin:0">
          <div class="stat-box"><div class="label">${esc(t("correct"))}</div><div class="val" style="color:var(--ok)">${esc(rightN)}</div></div>
          <div class="stat-box"><div class="label">${esc(t("wrongN"))}</div><div class="val" style="color:var(--bad)">${esc(wrongN)}</div></div>
          <div class="stat-box"><div class="label">${esc(t("totalLabel"))}</div><div class="val">${esc(totalN)}</div></div>
        </div>
      </div>
    </div>

    ${(strongTopics.length || reviseTopics.length) ? `
      <div class="summary-split">
        <div class="card">
          <h2 style="margin:0 0 10px;font-size:1.05rem">💪 ${esc(t("strong"))}</h2>
          ${strongTopics.length
            ? `<ul class="chips">${strongTopics.map(x => `<li style="background:var(--ok-soft);color:var(--ok);border-color:color-mix(in srgb,var(--ok) 25%,transparent)">${esc(x)}</li>`).join("")}</ul>`
            : `<p class="meta">${esc(t("noneYet"))}</p>`}
        </div>
        <div class="card">
          <h2 style="margin:0 0 10px;font-size:1.05rem">🎯 ${esc(t("revise"))}</h2>
          ${reviseTopics.length
            ? `<ul class="chips">${reviseTopics.map(x => `<li style="background:var(--bad-soft);color:var(--bad);border-color:color-mix(in srgb,var(--bad) 25%,transparent)">${esc(x)}</li>`).join("")}</ul>`
            : `<p class="meta">${esc(t("noneYet"))}</p>`}
        </div>
      </div>` : ""}

    ${topics.length ? `
      <h2 style="margin-top:26px">${esc(t("analysis"))}</h2>
      <div class="card">
        ${topics.map(x => {
          const lvl = x.performance || x.level || "Needs Revision";
          const pages = x.pages_to_review || x.review_pages || [];
          const p = Math.round(x.percentage ?? 0);
          return `
            <div class="topic-row">
              <div class="row" style="justify-content:space-between">
                <strong style="flex:1">${esc(x.topic)}</strong>
                <span class="meta">${esc(x.correct)}/${esc(x.total)} (${esc(p)}%)</span>
                ${perf(lvl)}
              </div>
              <div class="bar ${barCls(lvl)}"><i style="width:${p}%"></i></div>
              ${lvl === "Needs Revision" && pages.length
                ? `<div class="row" style="margin-top:6px;gap:6px"><span class="meta">${esc(t("review"))}:</span>${pages.map(pg => `<span class="cite">📄 ${esc(t("page"))} ${esc(pg)}</span>`).join("")}</div>`
                : ""}
            </div>`;
        }).join("")}
      </div>` : ""}

    ${corrections.length ? `
      <h2 style="margin-top:26px">${esc(t("wrongQs"))}</h2>
      ${corrections.map(c => `
        <div class="card wrong" style="margin-bottom:12px">
          <div class="row" style="justify-content:space-between;margin-bottom:8px">
            <strong>${esc(c.text)}</strong>
            <div class="row" style="gap:6px">
              ${c.topic ? `<span class="badge accent">${esc(c.topic)}</span>` : ""}
              ${c.source_page ? `<span class="badge">${esc(t("page"))} ${esc(c.source_page)}</span>` : ""}
            </div>
          </div>
          <div class="row" style="gap:14px;margin-top:6px">
            <div><span class="meta">${esc(t("yours"))}: </span><span class="ans-pill ans-wrong">${esc(c.your_answer || t("skipped"))}</span></div>
            <div><span class="meta">${esc(t("right"))}: </span><span class="ans-pill ans-right">${esc(c.correct_answer_text || c.correct_answer)}</span></div>
          </div>
          ${c.explanation ? `<p class="cite-text" style="margin-top:10px">${esc(c.explanation)}</p>` : ""}
        </div>`).join("")}`
      : `<div class="card" style="margin-top:22px;border-inline-start:4px solid var(--ok)"><strong>🎉 ${esc(t("allDoneMsg"))}</strong></div>`}
  `;
}

applyLang();
langPicker();
draw();
document.addEventListener("langchange", draw);
