# ADR-0010 — Thesis authors, format and Turkish abstract

- **Date:** 2026-12-04
- **Context:** The official Design II documents were read (see [thesis-plan.md](../thesis-plan.md)). The semester-1 thesis (`docs/final report.docx` / `final report1.pdf`) lists two students. The guideline requires a Word-style layout and a Turkish extended abstract.
- **Decisions (Kareem, via questions 2026-12-04):**
  1. **Authors:** both, as in semester 1 — Mudar Shawakh and İbrahim Gökdemir (2221251373, 2221251372), supervisor Cumali Türkmenoğlu. The GitHub repo stays presented as a solo project (separate rule, unchanged).
  2. **Format:** Word, built on the semester-1 `docs/final report.docx`, reformatted to the Writing Guideline.
  3. **Turkish ÖZET:** Claude drafts it from the English abstract; a Turkish speaker (Kareem or İbrahim) checks it before submission.
  4. **Dates:** not known yet; plan without dates until Kareem provides them.
- **Consequences:** `docs/` is git-ignored, so the thesis .docx stays local (not pushed). Drafts and sources are tracked through `project-log/thesis-map.md` and `thesis-plan.md`. The Turkish text must be marked "needs native check" until reviewed.
