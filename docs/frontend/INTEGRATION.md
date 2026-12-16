# Integration baseline

Branch: `frontend-integration`, starting from `203bd1f` (`portfolio-hardening`).
The approved third visual revision is the visual baseline. The procedural canvas
and local Manrope font are reused; staged answers are replaced with real CatBoost
inference. React/TypeScript communicates with a same-origin FastAPI application.

First release: all four cohorts, canonical schema-driven inputs, synthetic
examples, immutable analyses, scenario previews and comparisons, durable drafts
and history, bounded CSV/JSON/XLSX import previews, PDF/CSV/JSON exports and sessions.
SQLite and uploads live in ignored `.web-runtime/`. Existing user credentials are
verified read-only; existing JSON histories are never migrated automatically.
The local synthetic workspace requires no password and has a distinct owner.

The server launcher binds to loopback. Public deployment, retraining, treatment
recommendations and clinical validation are outside this integration. Missing
units and unconfirmed class semantics remain visible in the interface.

Baseline verification: existing Python suite, 24 passed on Python 3.11.9.
Implementation and acceptance results are recorded in this directory.

Completed: the first web release is integrated. See `WEB_GUIDE.md` for launch and
storage behavior, `ACCEPTANCE.md` for checks, and `api.openapi.json` for the
implemented API. The earlier implementation plan and API behavior document are
the preparation baseline; the web guide records final operational details.
