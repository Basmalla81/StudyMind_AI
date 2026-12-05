# Human Evaluation Rubric (StudyMind AI)

Two reviewers score independently (1 = very poor ... 5 = excellent), then average. Report Cohen's kappa / % agreement on Y/N fields. Review at least 10 summaries and 40 quiz questions, split evenly between Arabic and English.

## Summary (summary_human_review.csv)
| Criterion | 5 = | 1 = |
|---|---|---|
| Coverage | All main topics and key definitions present | Major topics missing |
| Accuracy | Nothing contradicts the lecture | Several wrong/invented statements |
| Organization | Clear sections matching lecture flow | Unstructured |
| Language quality | Natural, correct Arabic/English in the selected language | Mixed/ungrammatical |

## Quiz questions (quiz_human_review.csv)
- clarity_1_5: unambiguous, one reading only
- answer_correct Y/N: the marked answer is right according to the lecture
- supported_by_lecture Y/N: the lecture page contains the evidence
- difficulty E/M/H: aim for a mix (about 30/50/20)
- MCQ distractors should be plausible but clearly wrong.

## Chatbot answers (sample 30)
- Correct / Partially / Wrong; Grounded Y/N; Citation page correct Y/N; Language matches selection Y/N.

## Quality gate (suggested)
Ship v1 if: answer-correct >= 90% on quiz, citation-correct >= 80%, mean summary score >= 4.0 in both languages.
