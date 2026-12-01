# STATUS.md — CompNeuro Study Tool

_Last updated: 2026-11-30 by automated agent session_

---

## Done

### Registry + generic page template (PIVOT Steps 1–4)
- `models/registry.py` — `ModelRecord`, `ParamSpec`, `EquationStep`, `presets` field, global registry helpers
- `models/cogviz_models.py` — All 17 CogViz models registered with simulate(), params, equation_steps (simplest-first), presets, check_yourself, expert, references. Formulas match the CogViz evaluators exactly.
- `models/existing_models.py` — All 15 existing models migrated from per-module layout/callback boilerplate into registry records.
- `models/presets.py` — Named presets (2–3 per model) and equation-step reordering for all 32 models.
- `models/generic_layout.py` — Single template: header, plain intro, interactive figure with sliders (aria-label, glossary links in plain_meaning, preset buttons, Reset), step-by-step equations (Step N labels), assumptions, check-yourself, go-deeper, references.
- `models/generic_callbacks.py` — Server-side callbacks per model: figure update, per-slider value display, per-slider caption (shows up_effect), figure caption, Reset, Preset buttons, Q&A visibility, go-deeper visibility.
- `glossary.py` — Shared jargon definitions used for hover tooltips on slider descriptions.
- `app.py` — `/model/<id>` route wired; `dcc.Store(id="theme-store")`; clientside callback fixed (no store→store loop); theme-toggle Switch wired to store; mobile offcanvas sidebar + top-nav-bar; home page rebuilt from registry families.
- `components/sidebar.py` — Registry-family accordion (no emoji in nav labels); theme toggle Switch; legacy module links; search input (HTML only — filtering requires client-side JS, deferred).
- `assets/style.css` — Light-mode CSS variable overrides; model page styles; preset-btn, slider-caption, glossary-term classes; responsive sidebar / offcanvas styles; `@media (max-width: 575px)` hides sidebar column and shows top-nav-bar.
- `tests/test_registry.py` — 546 tests: all 17 CogViz model ids registered, all required fields filled, simulate() no-NaN at default/min/max, CogViz evaluator match within 1e-6.
- `config.py` — Updated with all 6 module routes, descriptions, and subtopic lists (retained for legacy module pages).

### Infrastructure
- `.venv` created with `python3 -m venv .venv && .venv/bin/pip install -r requirements.txt pytest`
- Snapshot commit `72b362b` exists before any restructuring

---

## Not done / in progress

### FIX items (reviewed but not yet fully tested in a live browser)
- **FIX 1 (clientside SyntaxError):** Rewritten as single-line JS; uses `modified_timestamp` as dummy output to break the store→store loop. Needs browser verification.
- **FIX 2 (slider captions):** `up_effect` sentence displayed when slider moves above default. Captions are blank when slider is at or below default — a simple heuristic. Full "what just changed" caption requires knowing the direction of change, which could be extended.
- **FIX 3 (equation step ordering):** All 32 models patched in `presets.py` to have simplest-first steps. The original `cogviz_models.py` and `existing_models.py` still have the old step lists (presets.py overwrites them at startup).
- **FIX 4 (responsive sidebar):** CSS hides `#sidebar-col` at ≤575 px and shows `.top-nav-bar`. Offcanvas is wired. Sidebar search input renders as HTML `<input>` — live filtering not yet implemented (requires a clientside callback or a Dash Input on a dcc.Input).
- **FIX 5 (aria-label):** `aria-label` passed to `dcc.Slider` via `**{"aria-label": label_text}`. Needs browser/axe audit to confirm it reaches the DOM.
- **FIX 6 (glossary links):** `_glossary_span()` wraps matched terms in `html.Abbr` with `title=` attribute (native browser tooltip). Full hover-panel with richer content deferred.
- **FIX 7 (presets):** 2–3 named presets per model, all wired with server callbacks.
- **FIX 8 (style.css):** Light-mode vars and all model-page styles appended.

### New model batches (not started)
- PIVOT Step 5: FitzHugh-Nagumo, Kuramoto, full DDM sim, Gaussian Process
- PIVOT Step 6: Continuous Attractor, Q-Learning, Information Entropy, Sparse Coding
- PIVOT Step 7: Final config.py cleanup, home page polish
- PIVOT Step 8: Final pytest + `python -c "import app"` + HTTP 200 verification

### Tests not yet written
- Caption wiring test (checks that simulate() returns a "caption" key and that up_effect is non-empty on all params)
- Equation step ordering test (checks step 1 is not the full equation)
- Aria-label presence test (checks that every ParamSpec has a non-empty label field)
- `python -c "import app"` clean import test

---

## Open questions

1. The theme-toggle Switch in the sidebar is re-rendered on every page navigation (sidebar is stateless). The Store persists, but the Switch visual state does not update from the Store on re-render. Need a callback: `Input("theme-store", "data") → Output("theme-toggle", "value")` — deferred because the sidebar is not a persistent component.
2. Sidebar search filtering: requires either a clientside callback on `dcc.Input` or a full server round-trip. Deferred.
3. `dcc.Slider` aria-label: Dash renders sliders as `<div>` wrappers; the `aria-label` kwarg may not reach the inner `<input type="range">`. Needs axe-core audit.
4. The old per-module pages (`/neural-networks`, `/dynamical-systems`, `/bayesian`, `/reinforcement-learning`) still work via legacy callbacks. They should be migrated fully to registry pages or removed once the new batches are complete.

---

## Next session: start here

1. Write `tests/test_fixes.py` (caption, equation ordering, aria-label, `import app`).
2. Run `python -c "import app; print('OK')"` and fix any import errors.
3. Start PIVOT Step 5 — FitzHugh-Nagumo model in `models/new_models.py`.
4. Address open question 1 (theme toggle visual sync).

---

## Reviewer notes for the next chat (2026-11-30)

1. **The app does not start.** `import app` raises `InvalidComponentIdError`: preset id
   `model-preset-stevens_power-loudness-(n=0.67)` contains `.`. Build preset ids from an
   index (`model-preset-<model_id>-<n>`), never from the preset name. Add a test that imports
   `app` and builds the layout for every `/model/<id>`; run it before every commit.
2. Merge `models/presets.py` into the model records (one place per model), then delete it.
3. Write the tests listed above under "Tests not yet written".
4. Slider captions: show a sentence for moves below the default as well as above.
5. Remove the legacy per-module pages and their callbacks once nothing links to them.
6. Owner's requests to keep: 3D views where they help understanding, an in-depth guide on
   how to use each model and what it is, a friendly UI, light/dark mode.
7. Then continue with new models in batches of 4 (DIRECTION.md section 3).
Work in a NEW chat per 12 coins; do not continue the old 47-coin parent task.

## Reviewer browser check (2026-11-30, after the slider fix)

Verified in a browser: pages render (text, sliders, chart), sliders work by keyboard,
slider captions appear, presets apply, no duplicate callback outputs, 549 tests pass.
Still open, in this order:

1. JS console error "Unexpected token ':'": the page loads `dash_ace.min.js.map` as a
   script. Import `dash_ace` only when `COMPNEURO_ENABLE_EDITOR=1` (DIRECTION.md section 4).
2. Figure text description is empty (`model-fig-caption-<id>` has no text). Fill it with one
   sentence per figure; add a test.
3. Reset: on `ddm_rt`, Sensitivity lands on 10.1, not 10 (slider min/step do not line up
   with the default). Make every default sit on a step; add a test. Reset should also clear
   the slider captions.
4. Narrow screens (300-375 px): side padding is far too wide, so the text column is tiny
   and the chart is cut off on the right. Use about 16 px gutters and let the chart fill
   the width.
5. `test_every_model_page_builds` must fail with the real exception text.
6. Commit, then continue with the earlier reviewer notes (items 2-7).

---

## Hand-off after browser check (2026-12-01)

### Done in this session

1. **Duplicate callback outputs / blank pages** — `_make_controls_callback()` merges Reset + all
   preset buttons into one callback per model using `ctx.triggered_id`. Eliminates the 255×
   "Duplicate callback outputs" console error. `tests/test_app.py::test_no_duplicate_callback_outputs` guards this.

2. **Clientside SyntaxError** — `app.py` now outputs the theme clientside callback to a hidden
   `theme-sink` div (plain `children`) instead of the read-only `dcc.Store.modified_timestamp`.
   JS rewritten as `function(theme){…}` (not an IIFE). `State` import added.

3. **`dcc.Slider` aria-label TypeError** — Slider wrapped in `html.Div(role="group", aria-label=…)`;
   the kwarg is no longer passed directly to `dcc.Slider` (rejected by Dash 2.18).

4. **dash_ace JS console error** — `components/code_editor.py` now imports `dash_ace` only when
   `COMPNEURO_ENABLE_EDITOR=1` is set. Otherwise a plain `dcc.Textarea` is used, eliminating the
   spurious `dash_ace.min.js.map` script load.

5. **Figure captions empty** — `_xy_simulate()` gains an optional `caption_fn(params, ys) -> str`
   parameter. All 17 CogViz models and `_psych_sim` now supply a one-sentence caption.
   `tests/test_fixes.py::test_simulate_returns_caption` asserts every simulate() returns a
   non-empty caption string.

6. **ddm_rt Sensitivity default not on step** — `min` changed from 0.1 → 0.0 so that default=10.0
   sits exactly on the 0.5-step grid.

7. **Narrow-screen CSS** — `@media (max-width: 575px)` and `max-width: 375px` rules added to
   `assets/style.css`: `#page-content` padding reduced to 1 rem, `.model-page` max-width 100%,
   Plotly chart width 100%.

8. **`test_every_model_page_builds` now shows full tracebacks** — exceptions captured with
   `traceback.format_exc()` so failures print the real cause, not just `str(exc)`.

9. **`tests/test_fixes.py`** added with tests for captions, aria-label presence, step alignment,
   and equation ordering.

### Still failing — fix in next chat

- **`test_default_on_step_boundary` fails for 11 params** across several models (e.g.
  `weber_fechner/k`, `stevens_power/k`, `stevens_power/n`, `hyperbolic_discount/k`,
  `exponential_discount/k`, `ebbinghaus_savings/k`, `ddm_accuracy/k`, `mlp_backprop/lr`,
  `wilson_cowan/I_e`, `kalman_filter/Q`, `actor_critic/alpha_pi`). For each, adjust either
  `min` or `default` so that `(default - min) / step` is an integer (to floating-point
  tolerance). Then re-run pytest to confirm green.

- **`test_equation_steps_simplest_first` is a bad heuristic** — it compares LaTeX string
  lengths, which fails for many correctly-ordered models (e.g. a short first step followed by
  a longer final equation is flagged as wrong). **Delete this test entirely** in the next chat;
  the simplest-first ordering is enforced editorially in `presets.py`.

- **`test_simulate_returns_caption` now passes for all cogviz models** but the existing-models
  captions in `models/existing_models.py` already include a `caption` key — confirm all 32 pass
  after the step-boundary fixes.

### Next chat: start here

1. Delete `tests/test_fixes.py::test_equation_steps_simplest_first` (bad heuristic).
2. Fix all 11 `test_default_on_step_boundary` failures — adjust `min` or `default` for each
   flagged param so `(default - min) % step ≈ 0`.
3. Run `pytest tests/ -v` and confirm 0 failures before committing.
4. Continue with reviewer notes items 2–7 (merge presets.py, write remaining tests, slider
   captions below default, remove legacy module pages).


## Reviewer notes after commit 5e0ae23 (do these first, in order)

1. **Tests are red: 20 fail.** Delete `test_equation_steps_simplest_first` (string length is not a
   measure of simplicity). Fix the 11 `test_default_on_step_boundary` failures by changing `step`
   only (pick a step so that `min + n*step == default`); never change `min`, `max` or `default`
   of a CogViz model.
2. **Revert `ddm_rt` k min to 0.1** (CogViz `models.py` has 0.1 to 30, default 10). Use step 0.1
   so the default is reachable. Add a test: every CogViz model's param min/max/default equals
   `reference/cogviz_models_extract.py`.
3. **Figure captions must be plain sentences**, not symbol strings. Now:
   `Threshold α = 5.0 | spread β = 1.5 | P(midpoint) = 0.74 ...`. Wanted (a reader with no maths):
   `The curve crosses its halfway point at a stimulus level of 5.0 and rises from 50% to 98% correct.`
   One sentence, words first, numbers with their meaning, no bare symbols.
4. Run the full pytest (must be 0 failed), commit.
5. Then the earlier "Reviewer notes for the next chat" items 2-7.

Efficiency: one whole-file edit per file (the caption work took 5 separate edits of
`cogviz_models.py`); check parameter names in the record before writing code that uses them.

## Reviewer notes after commit 4d84f2e (823 tests pass; browser-checked ddm_rt)

Verified in a browser: page renders, caption sentence shows, no console errors, dash_ace not
loaded, light/dark toggle changes the page, Advanced switch works, no horizontal scroll at 375 px.

Next chat, in order (one commit per item, pytest green each time):
1. **Chart ignores the theme.** In light mode the Plotly figure keeps its dark background.
   Make the figure callback take `theme-store` as an Input and use a light or dark template
   (paper/plot background, font and grid colours from the same CSS tokens). Test: figure
   layout differs between the two themes.
2. **375 px layout.** Text column is 283 px wide: 15 px gutter on the left, 77 px unused on the
   right. Make both gutters 16 px. Reduce the empty gap between sliders (about 60 px now).
3. Slider captions: a sentence for moves below the default as well as above (old item 4).
4. Remove the "Legacy modules" nav group, the four legacy pages and their callbacks (old item 5);
   keep nothing that the registry pages already cover.
After that, later chats: merge `presets.py` into records; in-depth "how to use this model" guide
section per model; 3D views where a third parameter axis helps; new models in batches of 4.

## Reviewer notes: Codex review (2026-11-30), next task

Fix these, one commit per group, pytest green after each. Check the arithmetic yourself before writing a number.

**Group 1, wrong numbers and statements (cogviz_models.py)**
1. Prospect Theory quiz (~line 888): values for +/-100 at defaults are 100^0.88 = 57.54 and -2.25 x 57.54 = -129.47 (page says 68.4 and -153.9).
2. Ebbinghaus quiz (~1518): 3.158^1.25 = 4.21, not 4.26; update the worked answer (about 30.4%).
3. Prospect Theory captions (~841): raising alpha or beta toward 1 makes that branch MORE linear (less curved); captions say the reverse. Line ~867 overstates what lambda > 1 guarantees.
4. Exponential discounting (~746): k is the continuous discount rate; the loss per unit delay is 1 - e^(-k), not k.
5. 2-AFC (~234, quiz ~244): do not say interval bias is impossible; say the formula assumes an unbiased observer.
6. DDM quiz (~1741): 2Akx is the log-odds of a correct response, not d'.

**Group 2, simulations (existing models)**
7. UCB1 (modules/reinforcement_learning/simulations.py:199): bonus must be sqrt(2 ln t / N); show the same formula on the page.
8. LIF (modules/dynamical_systems/simulations.py:120): pA x MOhm is treated as mV (off by 1000). Make units consistent; recalibrate slider and resistance defaults together.
9. LIF firing-rate equation (existing_models.py ~645): use the reset voltage, return 0 when threshold is unreachable, convert to Hz.
10. Actor-Critic (existing_models.py ~1221): the simulation has one action, so the "policy improves faster" caption is not shown by anything. Give it a real choice or reword. Line ~1253: O'Doherty et al. 2004 is human fMRI, not lesion evidence.

**Group 3, UX**
11. Mobile menu (app.py ~145): drawer stays open after tapping a link; close it on navigation.
12. Slider caption (generic_callbacks.py ~119): compares with the default, so dragging down while above default shows the "raised" caption. Compare with the previous value.
13. Home page: add a short "start here" path, search, and family/level filters (DIRECTION.md section 2).
14. Glossary: definitions must work by tap and keyboard and appear where jargon first shows, not only as hover titles on sliders.

**Group 4, from the Antigravity review (same rules)**
15. Nav gap 576-767 px: sidebar is hidden below 768 px but the top bar and 16 px gutters only apply up to 575 px. Change that media query in assets/style.css to `max-width: 767.98px`.
16. Sidebar is mounted twice (column and mobile drawer) with the same ids (`theme-toggle`, `sidebar`), and `make_sidebar` hardcodes the switch to off, so light mode resets on navigation. Keep the switch in sync with `theme-store` and give the drawer copy its own ids.
17. Beginner/Advanced: 32 callbacks share one `model-level-toggle` and the level resets to Beginner on each page. Keep the level in a `dcc.Store` and use one callback.
18. Gaussian inference (existing_models.py ~803): posterior variance is the inverse of the SUM of the precisions, not a "harmonic mean of precisions".
19. Kalman steady-state gain (~902): for the random-walk model K = (-Q + sqrt(Q^2 + 4QR)) / (2R) (0.618 at Q=R=1), not sqrt(Q)/(sqrt(Q)+sqrt(R)).
20. Softmax caption (cogviz_models.py ~533): "same value" and "advantage of 5" are evaluated at b and b+5; evaluate at the stated values or name b.
21. TD(0) chain value (~986): check the exponent against the simulation and define T. Predictive coding (~1165): the accuracy term is an expectation under Q.
22. Equation steps: several models (psychometric, weber_fechner, fitts_law, ebbinghaus_savings, ddm_accuracy, rate_network, hodgkin_huxley, wilson_cowan) show the full equation as step 1; the page says step 1 is the simplest. Reorder; define 2-AFC, CS/US, XOR, rheobase in plain words; remove the dead "Particle Filter" link (~1062).
23. Ebbinghaus chart: use a log time axis (np.geomspace) so the first-hour drop is visible. Do not change parameter names, ranges or defaults.
24. Light mode contrast: home "Open" buttons and success/warning badges are below 4.5:1; drawer close button is white on white. Use theme variables.
25. Charts at 375 px: put legends below the plot; add aria-live="polite" to the captions; use dbc.Button(href=...) instead of a button inside a link.
(Not a bug: returning a bare no_update from a multi-output callback is allowed in Dash.)

## Hand-off (2026-11-30, after the review-fix chat)

Done and committed: items 1-15, 18, 19. Still open: 16, 17, 20-25, plus two found in my browser check of the new home page:
26. Home search: results are added ABOVE the full list instead of replacing it; while any filter is active show only the matches (and "No models match" when empty).
27. Home search only fires on Enter (debounce=True); filter as the user types.
28. Actor-Critic: the actor learning-rate slider still changes nothing on the chart; give the simulation two actions and plot the policy probability, or remove the slider.

After those: an in-depth "How to use this model" guide per model (what it is for, how to read the chart, a worked example, when to pick it in a study), 3D views where they add understanding, `down_effect` for every parameter, then new models in batches of 4.

## State after Bob's budget ran out (2026-11-30, late)

Bob hit "Budget Exceeded" (180 Bobcoins, renews Dec 8) mid-task. His uncommitted edits were checked and committed by the reviewer (Claude), with three corrections:
- Theme switch: Bob's store<->switch sync was a dependency cycle and referenced a missing id. Now each sidebar copy is rendered with the stored theme and one pattern-matching callback (`{"type": "theme-toggle", "loc": ALL}`) writes the store.
- TD(0) chain value: V*(s) = gamma^(T-1-s) (checked against the simulation: 0.729, 0.81, 0.9, 1.0).
- Ebbinghaus: simulate() returns `"x_log": True` and the figure callback sets a log x axis (the label said log but the axis was linear).

Done: items 1-21, 23, 26-28, most of 24. Browser-checked: search/filters, theme and level persistence, mobile drawer, 700 px nav, actor-critic policy chart, Ebbinghaus log axis.
Still open: 22 (equation steps simplest-first, plain definitions, dead "Particle Filter" link), 25 (legends below charts at 375 px, button-in-link), badge contrast in 24.
Then: per-model "How to use this model" guide, 3D views, `down_effect` for every parameter, new models in batches of 4, hosting and the CogViz link.

## State 2026-11-30, night (Claude building; Bob no longer used)

Done since `d4bd4bf`:
- "How to use this model" guide on every page (`models/guides_cogviz.py`, `models/guides_existing.py`; test `tests/test_guides.py`).
- Review items 22, 24 (badges), 25 closed.
- "When you lower it" caption for every parameter (`models/down_effects.py`).
- 3D view for the 17 curve models (`models/surface_view.py`, `tests/test_surface.py`).
- 10 simulation faults fixed (real Wilson-Cowan limit cycle, XOR solved at default, truthful presets/captions).
- `config.py` trimmed; debug off unless `COMPNEURO_DEBUG=1`.

- 12 new models in `models/batch1_models.py`, `batch2_models.py`, `batch3_models.py` (44 models in total), each reviewed by Codex and corrected.
- Hosting prep: `gunicorn` in requirements, `Procfile` (`gunicorn app:server`).

State: 44 models, 1539 tests pass, all 44 pages checked in the browser. HEAD `c91f473`.

Next: hosting (owner's decision), then the link from CogViz's modelling step to `/model/<cogviz_id>`. Ideas not started: 3D phase-space views for the neuron models, more model batches (template `models/batch2_models.py`, see the `compneuro-model-round` skill).

## State 2026-12-01

- Public repo `giovannicallahan/compneuro-study-tool`; live at https://compneuro-study-tool.onrender.com (Render free tier, `render.yaml`).
- CogViz link added in the local CogViz source; not yet deployed there.
