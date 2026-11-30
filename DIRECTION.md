# Direction (read this before any further edit)

The 42-model expansion stays, but the method changes. Adding each model as hand-written
layout + callback + content code is slow, costly and inconsistent. Build one template first,
then add models as data.

## Who it is for

- First reader: someone with almost zero knowledge (no Python, no calculus assumed).
- Second reader: an experienced modeller who wants depth fast.
- End use: CogViz (a Streamlit research planner) will link to a model's page from its
  computational modelling step, so a person can learn the model before choosing it.

## 1. One model registry, one page template (do this first)

- `models/registry.py`: every model is one record: `id`, `name`, `family`, `level`
  (intro / intermediate / advanced), `one_line`, `question_it_answers`, `everyday_example`,
  `params` (name, symbol, min, max, default, plain-language meaning, "what you see when it goes up"),
  `simulate(params) -> dict of arrays`, `figures` (which arrays to plot, axis labels with units),
  `equation_steps` (the equation built up one term at a time, every symbol defined in words),
  `assumptions`, `when_not_to_use`, `expert` (derivation, fitting and parameter recovery,
  identifiability, common variants), `check_yourself` (3 questions with answers),
  `references`, `prerequisites` (ids of models to read first), `cogviz_id` (or None).
- One generic layout and one set of pattern-matching callbacks render every model from its
  record. No per-model layout or callback code. Keep the existing simulation functions; wrap them.
- Route: `/model/<id>`. It must load directly from a pasted URL (deep link from CogViz).
- Migrate the 15 existing models into the registry and delete the per-module layout/callback files.

## 2. Page order (same on every model page)

1. Name, one-line summary, level badge, "read first" links.
2. The question it answers, in plain words, with an everyday example. No symbols yet.
3. The interactive figure with sliders. Each slider shows its plain meaning; changing it
   updates a one-sentence "what just changed" caption. A "Reset" button and 2-3 named presets.
4. The equation, revealed step by step. Every symbol defined in words with its unit.
5. Assumptions and when not to use it.
6. Check yourself (3 questions, answers hidden until asked).
7. "Go deeper" (collapsed by default): derivation, fitting, parameter recovery, variants,
   optional code editor.
8. References.

A global Beginner / Advanced switch: Beginner hides 7 and the code editor; Advanced opens them.
Jargon gets a hover/tap definition from one shared `glossary.py`. Home page: a short
"start here" path for beginners, a searchable list of all models with family and level filters.

## 3. Order of models

1. The 17 CogViz models first, as a "Behavioural and cognitive models" family. Use the exact
   ids, parameter names, ranges, defaults and formulas in `reference/cogviz_models_extract.py`
   (set `cogviz_id` to the same id). The curve on the page must equal CogViz's evaluator.
2. The 15 existing models (migrated in step 1).
3. The remaining new models, in batches of 4, each batch finished (all fields filled, tests
   passing) before the next starts. No stubs, no empty sections.

## 4. Rules

- Facts: state only what you are sure of. References must be real, with authors, year, title
  and journal. Do not invent DOIs or links; if unsure of one, leave it out and list the model
  in `TO_VERIFY.md`.
- Code editor: it runs arbitrary Python with `exec`. Keep it off unless the environment
  variable `COMPNEURO_ENABLE_EDITOR=1` is set, and never show it in Beginner mode.
- Tests (`tests/`, pytest): every registry record has all fields filled; every `simulate`
  runs at defaults, min and max without NaN; every `/model/<id>` layout builds; each of the
  17 CogViz models matches the extract's evaluator at default parameters.
- Accessibility: text contrast at least 4.5:1, every figure has axis labels with units and a
  one-sentence text description, sliders work by keyboard, layout works at 375 px wide.
- Remove emoji from navigation labels. Fix `config.py` so it lists only models that exist.

## 5. Working efficiently

- Do not re-read files you have already read in this chat. Read `reference/` once.
- Write whole files in one edit rather than many small inserts.
- Commit to git after each finished step (`git add -A && git commit -m "..."`).
- Keep `STATUS.md` current: done, in progress, next, open questions. At 12 coins, update
  `STATUS.md`, commit, and stop so a new chat can continue from it.
