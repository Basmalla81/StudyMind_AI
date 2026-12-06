// Optional fake backend for working on the UI alone. Enable with ?mock=1 (turn off with ?mock=0).
(function () {
  const q = new URLSearchParams(location.search).get("mock");
  try {
    if (q === "1") localStorage.setItem("sm_mock", "1");
    if (q === "0") localStorage.removeItem("sm_mock");
    if (localStorage.getItem("sm_mock") !== "1") return;
  } catch {
    return;
  }

  const ok = (d, status = 200) => new Response(JSON.stringify(d), { status, headers: { "Content-Type": "application/json" } });
  const quiz = {
    id: 1,
    quiz_id: 1,
    lecture_id: "1",
    title: "Neural Networks Quiz",
    requested: 3,
    generated: 3,
    rejected: 0,
    questions: [
      { id: 1, type: "MCQ", text: "Which activation function outputs values between 0 and 1?", options: ["ReLU", "Sigmoid", "Tanh", "Softplus"], topic: "Activation Functions", source_page: 4 },
      { id: 2, type: "TF", text: "Backpropagation computes gradients layer by layer using the chain rule.", options: ["True", "False"], topic: "Backpropagation", source_page: 7 },
      { id: 3, type: "MCQ", text: "What does an epoch represent during training?", options: ["One weight update", "One full pass over the training dataset", "One hidden layer", "One mini-batch"], topic: "Training Loop", source_page: 9 }
    ]
  };
  const sum = {
    language: "en",
    page_range: [1, 12],
    main_topics: ["Neural Networks", "Activation Functions", "Backpropagation", "Training Loop"],
    important_points: [
      "A neuron computes a weighted sum plus bias before applying a non-linear activation.",
      "Sigmoid maps real inputs to (0, 1) while ReLU zeroes out negative values.",
      "Backpropagation propagates error gradients backward from output to earlier layers."
    ],
    key_definitions: [
      { term: "Activation function", definition: "A non-linear function applied to a neuron's pre-activation output." },
      { term: "Epoch", definition: "One complete pass through the entire training dataset." }
    ],
    sections: [
      { title: "Perceptrons and Layers", pages: [1, 4], summary: "Feedforward networks stack layers of neurons to transform raw features into higher-level representations." },
      { title: "Backpropagation & Optimization", pages: [5, 12], summary: "Gradient descent updates weights iteratively using gradients computed by backpropagation." }
    ]
  };

  const real = window.fetch.bind(window);
  window.fetch = async (url, o = {}) => {
    const u = String(url);
    const m = (o.method || "GET").toUpperCase();
    await new Promise(r => setTimeout(r, 250));
    if (u.endsWith("/api/health")) return ok({ status: "ok", storage: "ok", storage_type: "mock", llm_configured: true });
    if (u.endsWith("/api/lectures") && m === "POST") return ok({ id: 1, lecture_id: "1", title: "Neural Networks", filename: "neural_networks.pdf", page_count: 12, language: "en", detected_language: "English", status: "ready", empty_pages: [], rag_index: { indexed: true, chunks: 38 } });
    if (u.includes("/api/lectures?")) return ok({ lectures: [{ id: 1, lecture_id: "1", title: "Neural Networks (Demo)", language: "en", page_count: 12, status: "ready" }] });
    if (/\/api\/lectures\/[^/]+\/quizzes$/.test(u)) return ok({ lecture_id: "1", quizzes: [{ id: 1, quiz_id: 1, title: "Neural Networks Quiz", question_count: 3, latest_result: { result_id: 1, score: 2, total: 3, percentage: 66.7 } }] });
    if (/\/api\/lectures\/[^/]+$/.test(u) && m === "GET") return ok({ id: 1, lecture_id: "1", title: "Neural Networks (Demo)", language: "en", page_count: 12, status: "ready" });
    if (/\/api\/lectures\/[^/]+$/.test(u) && m === "DELETE") return ok({ id: 1, lecture_id: "1", deleted: true });
    if (u.includes("/summary")) return ok({ lecture_id: "1", language: "en", cached: m === "GET", summary: sum, content: sum });
    if (u.endsWith("/chat")) return ok({ answer: "Supervised learning uses labeled examples, whereas backpropagation computes gradients layer by layer to update weights.", language: "en", lecture_id: "1", sources: [{ page_number: 4, chunk_id: "c1", content: "Supervised learning trains on labeled input-output pairs…", score: 0.91, content_type: "text" }, { page_number: 7, chunk_id: "c2", content: "Backpropagation applies the chain rule across layers…", score: 0.86, content_type: "text" }], insufficient_context: false, grounded: true });
    if (u.endsWith("/quiz") && m === "POST") return ok(quiz);
    if (/\/api\/quizzes\/\d+(\?|$)/.test(u)) return ok(quiz);
    if (u.endsWith("/submit")) return ok({
      result_id: 1, quiz_id: 1, score: 2, correct_count: 2, wrong_count: 1, total_questions: 3, percentage: 66.7,
      corrections: [{ question_id: 1, text: quiz.questions[0].text, your_answer: "ReLU", correct_answer: "B", correct_answer_text: "B — Sigmoid", topic: "Activation Functions", source_page: 4, explanation: "Sigmoid squashes values into (0, 1)." }],
      topics: [
        { topic: "Activation Functions", correct: 0, total: 1, percentage: 0, level: "Needs Revision", review_pages: [4] },
        { topic: "Backpropagation", correct: 1, total: 1, percentage: 100, level: "Excellent", review_pages: [] },
        { topic: "Training Loop", correct: 1, total: 1, percentage: 100, level: "Excellent", review_pages: [] }
      ]
    });
    if (u.includes("/analysis")) return ok({
      result_id: 1, quiz_id: 1, lecture_id: "1", quiz_title: "Neural Networks Quiz", score: 2, total: 3, percentage: 66.7,
      topics: [
        { topic: "Activation Functions", correct: 0, total: 1, percentage: 0, level: "Needs Revision", review_pages: [4] },
        { topic: "Backpropagation", correct: 1, total: 1, percentage: 100, level: "Excellent", review_pages: [] },
        { topic: "Training Loop", correct: 1, total: 1, percentage: 100, level: "Excellent", review_pages: [] }
      ],
      revise_topics: ["Activation Functions"],
      strong_topics: ["Backpropagation", "Training Loop"],
      wrong_questions: [{ question_id: 1, text: quiz.questions[0].text, your_answer: "ReLU", correct_answer: "B", correct_answer_text: "B — Sigmoid", topic: "Activation Functions", source_page: 4, explanation: "Sigmoid squashes values into (0, 1)." }]
    });
    if (u.endsWith("/api/history")) return ok({ user_id: 1, history: [{ result_id: 1, quiz_id: 1, quiz_title: "Neural Networks Quiz", lecture_id: "1", lecture: "Neural Networks (Demo)", score: 2, total: 3, percentage: 66.7, date: new Date().toISOString() }] });
    return real(url, o);
  };
})();
