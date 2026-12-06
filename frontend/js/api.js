// Every backend call & i18n dictionary live here.
const BASE = window.STUDYMIND_API || (
  location.protocol === "file:" || (location.port && location.port !== "8000" && !location.pathname.startsWith("/app"))
    ? "http://127.0.0.1:8000"
    : ""
);

const T = {
  en: {
    navUpload: "Upload",
    navLectures: "Lectures",
    navFeatures: "Features",
    navAbout: "About",
    heroPill: "Arabic & English lectures",
    heroTitle: "Study smarter from your own lectures",
    heroLead: "Upload a lecture PDF and get a structured summary, answers with page citations, and a quiz that finds what you need to review.",
    heroBtn: "Upload a lecture",
    heroExplore: "Explore features",
    drop: "Drag a PDF here or choose a file",
    dropHint: "PDF with selectable text, up to 50 MB",
    choosePdfErr: "Please choose a valid PDF file.",
    lecLang: "Lecture language",
    langAuto: "Detect automatically",
    uploadBtn: "Upload lecture",
    uploading: "Extracting text, cleaning & indexing your lecture…",
    lecReady: "Lecture ready",
    indexedBadge: "Indexed & Ready",
    statFile: "File",
    statPages: "Pages",
    statLang: "Language",
    statChunks: "Chunks",
    openWorkspace: "Open lecture workspace",
    uploadAnother: "Upload another PDF",
    recent: "Your lectures",
    quizHistory: "Recent quiz results",
    viewAnalysis: "View analysis",
    open: "Open",
    del: "Delete",
    confirmDel: "Delete this lecture and its quizzes?",
    allLectures: "← All lectures",
    pagesWord: "pages",
    featuresTitle: "Everything you need in one place",
    feat1Title: "Smart summary",
    feat1Desc: "Main topics, key points, definitions, and page-grounded sections in Arabic or English.",
    feat2Title: "Chat with citations",
    feat2Desc: "Ask questions. Every answer comes from your lecture with exact page numbers.",
    feat3Title: "Instant quizzes",
    feat3Desc: "Multiple choice and true/false questions generated and verified from the lecture.",
    feat4Title: "Performance analysis",
    feat4Desc: "See your strong topics, weak areas, and exact lecture pages to revise.",
    howTitle: "How it works",
    step1Title: "Upload PDF",
    step1Desc: "Choose your lecture PDF in Arabic or English.",
    step2Title: "AI reads & indexes",
    step2Desc: "Text, tables, and diagrams are cleaned and indexed by page.",
    step3Title: "Start studying",
    step3Desc: "Summarize, chat with citations, quiz yourself, and track mastery.",
    footer: "StudyMind AI · Bilingual Lecture Study Assistant",
    summary: "Summary",
    chat: "Chat",
    quiz: "Quiz",
    gen: "Generate summary",
    regen: "Regenerate summary",
    copySum: "Copy summary",
    copied: "Copied!",
    savedBadge: "Saved in database",
    freshBadge: "Freshly generated",
    sumEmptyTitle: "No summary generated yet",
    sumEmptyDesc: "Click Generate summary to extract main topics, key points, definitions, and organized sections.",
    topics: "Main topics",
    points: "Important points",
    defs: "Key definitions",
    sections: "Sections",
    chatHint: "Answers are strictly grounded in this lecture with page citations.",
    clearChat: "Clear chat",
    chatWelcomeTitle: "Ask anything about this lecture",
    chatWelcomeDesc: "Every answer cites the exact lecture page. If something isn't covered, StudyMind will tell you.",
    starter1: "What are the main concepts in this lecture?",
    starter2: "Explain the key definitions mentioned.",
    starter3: "Give me an example from the lecture.",
    ask: "Ask about this lecture…",
    send: "Send",
    page: "Page",
    sources: "Sources",
    noinfo: "The lecture doesn't have enough information to answer this.",
    quizConfig: "Create a practice quiz",
    num: "Number of questions",
    types: "Question types",
    mcq: "Multiple choice",
    tf: "True / False",
    quizTitleOpt: "Quiz title (optional)",
    quizTitlePh: "e.g. Midterm practice",
    start: "Create quiz",
    pastQuizzes: "Previous quizzes for this lecture",
    retake: "Retake",
    questionsWord: "questions",
    answeredProgress: "Answered",
    cancelQuiz: "Back to setup",
    submit: "Submit answers",
    tt: "True",
    ff: "False",
    score: "Performance Analysis",
    correct: "correct",
    wrongN: "wrong",
    totalLabel: "total",
    yours: "Your answer",
    right: "Correct answer",
    skipped: "Skipped",
    wrongQs: "Questions to review",
    analysis: "Topic-by-topic performance",
    revise: "Needs revision",
    strong: "Strengths",
    noneYet: "None in this category",
    review: "Review pages",
    back: "Back to lecture",
    again: "Take new quiz",
    allDoneMsg: "Great job! You answered every question correctly.",
    Excellent: "Excellent",
    Good: "Good",
    "Needs Revision": "Needs revision",
    fail: "Something went wrong. Try again.",
    working: "Working…",
    pickType: "Choose at least one question type.",
    llmMissingWarn: "LLM_API_KEY is not configured in .env — upload and database work, while AI summary, chat, and quiz generation require an API key.",
    aboutTitle: "About StudyMind AI",
    aboutP1: "StudyMind AI is a bilingual study assistant built as a graduation project. Upload a lecture PDF and it gives you a structured summary, answers to your questions with page citations, and quizzes with topic-based performance analysis.",
    aboutP2: "Every answer, summary point, and quiz question comes strictly from the lecture itself. When the lecture does not contain the answer, StudyMind says so instead of guessing.",
    aboutTechTitle: "Built with",
    aboutTechDesc: "FastAPI, PyMuPDF, multilingual sentence embeddings, ChromaDB, SQLAlchemy (PostgreSQL / SQLite), and an OpenAI-compatible LLM, with a responsive HTML, CSS, and JavaScript frontend."
  },
  ar: {
    navUpload: "رفع محاضرة",
    navLectures: "المحاضرات",
    navFeatures: "المميزات",
    navAbout: "عن المشروع",
    heroPill: "محاضرات بالعربية والإنجليزية",
    heroTitle: "ذاكر بذكاء من محاضراتك",
    heroLead: "ارفع محاضرة PDF واحصل على ملخص منظم، وإجابات موثقة بأرقام الصفحات، واختبار يحدد الموضوعات التي تحتاج مراجعة.",
    heroBtn: "ارفع محاضرة",
    heroExplore: "استكشف المميزات",
    drop: "اسحب ملف PDF هنا أو اختر ملفًا",
    dropHint: "ملف PDF يحتوي على نص قابل للتحديد (حتى 50 ميجابايت)",
    choosePdfErr: "من فضلك اختر ملف PDF صالحًا.",
    lecLang: "لغة المحاضرة",
    langAuto: "تحديد تلقائي",
    uploadBtn: "رفع المحاضرة",
    uploading: "جارٍ استخراج النص وتنظيفه وفهرسة المحاضرة…",
    lecReady: "المحاضرة جاهزة",
    indexedBadge: "تمت الفهرسة بنجاح",
    statFile: "الملف",
    statPages: "الصفحات",
    statLang: "اللغة",
    statChunks: "الأجزاء المفهرسة",
    openWorkspace: "فتح مساحة دراسة المحاضرة",
    uploadAnother: "رفع محاضرة أخرى",
    recent: "محاضراتك",
    quizHistory: "نتائج الاختبارات الأخيرة",
    viewAnalysis: "عرض التحليل",
    open: "فتح",
    del: "حذف",
    confirmDel: "هل تريد حذف هذه المحاضرة واختباراتها؟",
    allLectures: "كل المحاضرات →",
    pagesWord: "صفحة",
    featuresTitle: "كل ما تحتاجه في مكان واحد",
    feat1Title: "ملخص ذكي",
    feat1Desc: "الموضوعات الرئيسية، النقاط المهمة، التعريفات الأساسية، وأقسام منظمة بالعربية أو الإنجليزية.",
    feat2Title: "محادثة موثقة بالمصادر",
    feat2Desc: "اسأل أي سؤال وستحصل على الإجابة من المحاضرة مع أرقام الصفحات الدقيقة.",
    feat3Title: "اختبارات فورية",
    feat3Desc: "أسئلة اختيار من متعدد وصح/خطأ مولدة ومحققة من نص المحاضرة نفسه.",
    feat4Title: "تحليل الأداء",
    feat4Desc: "اعرف نقاط قوتك والموضوعات التي تحتاج مراجعة مع أرقام الصفحات.",
    howTitle: "كيف يعمل",
    step1Title: "ارفع ملف PDF",
    step1Desc: "اختر ملف المحاضرة باللغة العربية أو الإنجليزية.",
    step2Title: "قراءة وفهرسة بالذكاء الاصطناعي",
    step2Desc: "تنظيف النصوص والجداول والأشكال وفهرستها حسب الصفحة.",
    step3Title: "ابدأ المذاكرة",
    step3Desc: "ملخص، محادثة بالمصادر، اختبار، وتحليل مستوى الفهم.",
    footer: "StudyMind AI · مساعد المذاكرة الذكي ثنائي اللغة",
    summary: "الملخص",
    chat: "المحادثة",
    quiz: "الاختبار",
    gen: "إنشاء الملخص",
    regen: "إعادة إنشاء الملخص",
    copySum: "نسخ الملخص",
    copied: "تم النسخ!",
    savedBadge: "محفوظ في قاعدة البيانات",
    freshBadge: "تم إنشاؤه الآن",
    sumEmptyTitle: "لم يتم إنشاء ملخص بعد",
    sumEmptyDesc: "اضغط على «إنشاء الملخص» لاستخراج الموضوعات الرئيسية والنقاط المهمة والتعريفات والأقسام.",
    topics: "الموضوعات الرئيسية",
    points: "النقاط المهمة",
    defs: "التعريفات الأساسية",
    sections: "الأقسام",
    chatHint: "الإجابات مستندة إلى نص المحاضرة فقط ومرفقة بأرقام الصفحات.",
    clearChat: "مسح المحادثة",
    chatWelcomeTitle: "اسأل أي سؤال عن هذه المحاضرة",
    chatWelcomeDesc: "كل إجابة تذكر رقم الصفحة المصدر، وإذا لم توجد المعلومة في المحاضرة يخبرك المساعد بوضوح.",
    starter1: "ما هي الأفكار الرئيسية في هذه المحاضرة؟",
    starter2: "اشرح أهم التعريفات المذكورة في المحاضرة.",
    starter3: "اذكر مثالًا ورد في المحاضرة.",
    ask: "اسأل عن هذه المحاضرة…",
    send: "إرسال",
    page: "صفحة",
    sources: "المصادر",
    noinfo: "لا تحتوي المحاضرة على معلومات كافية للإجابة عن هذا السؤال.",
    quizConfig: "إنشاء اختبار تدريبي",
    num: "عدد الأسئلة",
    types: "نوع الأسئلة",
    mcq: "اختيار من متعدد",
    tf: "صح / خطأ",
    quizTitleOpt: "عنوان الاختبار (اختياري)",
    quizTitlePh: "مثال: مراجعة منتصف الفصل",
    start: "إنشاء الاختبار",
    pastQuizzes: "الاختبارات السابقة لهذه المحاضرة",
    retake: "إعادة الاختبار",
    questionsWord: "سؤال",
    answeredProgress: "تمت الإجابة",
    cancelQuiz: "العودة للإعدادات",
    submit: "إرسال الإجابات",
    tt: "صح",
    ff: "خطأ",
    score: "تحليل الأداء",
    correct: "صحيحة",
    wrongN: "خاطئة",
    totalLabel: "إجمالي",
    yours: "إجابتك",
    right: "الإجابة الصحيحة",
    skipped: "لم تُجب",
    wrongQs: "أسئلة للمراجعة",
    analysis: "الأداء حسب الموضوع",
    revise: "موضوعات تحتاج مراجعة",
    strong: "نقاط القوة",
    noneYet: "لا يوجد في هذه الفئة",
    review: "راجع الصفحات",
    back: "العودة للمحاضرة",
    again: "اختبار جديد",
    allDoneMsg: "ممتاز! أجبت عن جميع الأسئلة بشكل صحيح.",
    Excellent: "ممتاز",
    Good: "جيد",
    "Needs Revision": "يحتاج مراجعة",
    fail: "حدث خطأ. حاول مرة أخرى.",
    working: "جارٍ العمل…",
    pickType: "اختر نوع أسئلة واحدًا على الأقل.",
    llmMissingWarn: "مفتاح LLM_API_KEY غير مضبوط في ملف .env — الرفع وقاعدة البيانات يعملان، لكن الملخص والمحادثة والاختبارات تحتاج مفتاح API.",
    aboutTitle: "عن StudyMind AI",
    aboutP1: "StudyMind AI هو مساعد مذاكرة ثنائي اللغة تم تطويره كمشروع تخرج. ارفع محاضرة PDF واحصل على ملخص منظم وإجابات موثقة بأرقام الصفحات واختبارات مع تحليل للأداء حسب الموضوع.",
    aboutP2: "كل إجابة أو نقطة ملخص أو سؤال يعتمد فقط على محتوى المحاضرة نفسها، وإذا لم توجد المعلومة يوضح النظام ذلك بدلًا من التخمين.",
    aboutTechTitle: "التقنيات المستخدمة",
    aboutTechDesc: "FastAPI و PyMuPDF ونماذج تضمين متعددة اللغات و ChromaDB و SQLAlchemy (PostgreSQL / SQLite) ونماذج لغوية متوافقة مع OpenAI مع واجهة HTML و CSS و JavaScript."
  }
};

const LS = k => { try { return localStorage.getItem(k); } catch { return null; } };
const SS = (k, v) => { try { localStorage.setItem(k, v); } catch {} };
let LANG = LS("sm_lang") || "en";
const t = k => (T[LANG] && T[LANG][k]) || T.en[k] || k;
const $ = (s, r = document) => r.querySelector(s);
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

function applyLang() {
  document.documentElement.lang = LANG;
  document.documentElement.dir = LANG === "ar" ? "rtl" : "ltr";
  document.querySelectorAll("[data-t]").forEach(n => { n.textContent = t(n.dataset.t); });
  document.querySelectorAll("[data-tp]").forEach(n => { n.placeholder = t(n.dataset.tp); });
}

function setLang(l) {
  LANG = l;
  SS("sm_lang", l);
  applyLang();
  document.dispatchEvent(new Event("langchange"));
}

function langPicker() {
  const s = $("#lang");
  if (s) {
    s.value = LANG;
    s.onchange = () => setLang(s.value);
  }
}

async function req(path, opts = {}) {
  let r;
  try {
    r = await fetch(BASE + path, opts);
  } catch {
    const target = BASE || location.origin;
    throw new Error(
      LANG === "ar"
        ? `تعذر الاتصال بالخادم (${target}). تأكد من تشغيل: uvicorn upload_server:app --reload`
        : `Cannot reach the backend (${target}). Make sure "uvicorn upload_server:app --reload" is running.`
    );
  }
  if (r.status === 204) return null;
  let d = null;
  try { d = await r.json(); } catch {}
  if (!r.ok) {
    const detail = d && (typeof d.detail === "string"
      ? d.detail
      : (Array.isArray(d.detail) ? d.detail.map(x => x.msg).filter(Boolean).join(", ") : ""));
    const err = new Error(detail || `${t("fail")} (HTTP ${r.status})`);
    err.status = r.status;
    throw err;
  }
  return d;
}

const J = (method, body) => ({ method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });

const api = {
  health: () => req("/api/health"),
  lectures: () => req("/api/lectures?limit=30"),
  lecture: id => req(`/api/lectures/${id}`),
  upload: file => { const f = new FormData(); f.append("file", file); return req("/api/lectures", { method: "POST", body: f }); },
  remove: id => req(`/api/lectures/${id}`, { method: "DELETE" }),
  getSummary: (id, language) => req(`/api/lectures/${id}/summary?language=${encodeURIComponent(language)}`),
  summary: (id, language, refresh = false) => req(`/api/lectures/${id}/summary`, J("POST", { language, refresh })),
  chat: (id, question, language, history) => req(`/api/lectures/${id}/chat`, J("POST", { question, language, history })),
  lectureQuizzes: id => req(`/api/lectures/${id}/quizzes`),
  getQuiz: quizId => req(`/api/quizzes/${quizId}?include_answers=false`),
  makeQuiz: (id, num_questions, types, language, title = null) =>
    req(`/api/lectures/${id}/quiz`, J("POST", { num_questions, types, language, title: title || null, include_answers: false })),
  submit: (quizId, answers) => req(`/api/quizzes/${quizId}/submit`, J("POST", { answers })),
  analysis: (quizId, resultId) => req(`/api/quizzes/${quizId}/analysis${resultId ? `?result_id=${encodeURIComponent(resultId)}` : ""}`),
  history: () => req("/api/history")
};

function showErr(box, e) {
  box.innerHTML = `<div class="err" role="alert">${esc(e.message)}</div>`;
}

async function checkHealthBanner() {
  const banner = $("#health-banner");
  if (!banner) return;
  try {
    const h = await api.health();
    if (h && h.llm_configured === false) {
      banner.hidden = false;
      banner.innerHTML = `<span>⚠️ ${esc(t("llmMissingWarn"))}</span>`;
    } else {
      banner.hidden = true;
    }
  } catch {
    // Ignore silently on initial health probe; main actions report connection errors clearly.
  }
}
document.addEventListener("langchange", checkHealthBanner);
checkHealthBanner();
