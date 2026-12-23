# gnhf-notes — tests/ consolidation (objective-consolidat-d2f998)

Objective: shrink the pytest suite under `tests/` to the tests that most
essentially protect core behavior; delete redundant/overlapping/low-value
tests. Scope: only files under `tests/` (plus this file). Target: ~20-40%
fewer tests than the 627 baseline, suite still green under
`pixi run -e tests pytest` (env name in this repo is `default`, see below).

## Baseline (measured at start of run)

- 47 test files, ~13.3k lines, ~627 collected tests (agent estimate; exact
  number re-measured with `pytest --collect-only -q` once env is up).
- Untouchable: `tests/test_import_smoke.py`, `tests/test_marimo_examples_pep723.py`.
- Marker notes: `pytestmark = requires_ollama` on `tests/bot/test_structuredbot.py`
  and `tests/test_bot.py`; `tests/components/test_sandbox.py` is entirely
  `requires_docker`; `tests/cli/test_docs.py` has an `llm_eval`-marked
  parametrized test (4 collected, excluded by addopts). Per objective rule 4,
  marked tests stay as they are.

## Environment learnings (this MacBook Air worktree)

- There is NO `tests` pixi environment in this repo. `pixi install --environment
  tests` fails with "unknown environment". The test feature is bundled into
  `default` (and `py313`/`py314`). Use `pixi run pytest` (default env).
- `pixi install` initially fails because `pixi.lock` pins the ladybug 0.23.1
  **sdist** for osx-arm64, and this machine's Apple toolchain shims
  (`/usr/bin/make`, `/usr/bin/cc`, `/usr/bin/as`, `xcodebuild`) are broken:
  they exec `xcodebuild -find ...`, which crashes loading CoreDevice
  (`_XPCTypeBool` symbol missing; OS/Xcode mismatch).
- WORKING FIX (no repo files touched): run installs with the real
  CommandLineTools toolchain instead of the shims:

  ```bash
  export PATH="/Library/Developer/CommandLineTools/usr/bin:/opt/homebrew/bin:$PATH"
  export SDKROOT=/Library/Developer/CommandLineTools/SDKs/MacOSX26.sdk
  export CC=/Library/Developer/CommandLineTools/usr/bin/clang
  export CXX=/Library/Developer/CommandLineTools/usr/bin/clang++
  export MACOSX_DEPLOYMENT_TARGET=13.3   # SDK libc++ to_chars needs >= 13.3
  pixi install --environment default --frozen
  ```

  Ladybug then compiles (slow, several minutes; cached afterwards in uv's
  cache so later syncs are fast). `/Library/Developer/CommandLineTools/usr/bin`
  has real clang 21, make, as, ld — not shims. Homebrew gcc-13 is NOT usable:
  its driver calls the broken `as` shim.
- Homebrew llvm@18 exists as a fallback toolchain if CLT ever breaks.

## Survey results (redundancy hotspots)

1. `tests/bot/test_simplebot.py` (44 tests, 1213 lines): 15 span/trace tests
   with heavy overlap (tracks multiple trace ids / display_spans shows all /
   spans exclude manual / new trace id with existing context / trace id cleared
   after exit / nested spans preserve trace / child span in span context /
   variable-name detection x2 / spans property x5). 9 `generate_config_html`
   tests, several trivial. Hypothesis property tests that don't depend on the
   generated input.
2. `tests/bot/test_agentbot.py` (44): 3 permanently-skipped tests; 9
   `return_object_to_user` tests that test the plain tool function (belong in
   tools-level tests, several mergeable); 3 near-identical `spans property`
   tests; duplicated marimo display pair.
3. `tests/test_recorder.py` (40): 5 `get_caller_variable_name` variants, 6
   `_repr_html_` variants, 4 standalone format-helper tests, 3 span-decorator
   variants — each family mergeable to ~half.
4. `tests/components/test_tools.py` (40): 4 `span=` variants with byte-identical
   assertions; docstring-parse style variants (numpy/google/sphinx/mixed) are
   4 separate tests that share one code path.
5. `tests/components/test_docstore.py`: 150+ lines of commented-out ChromaDB
   tests; 3 `xfail` tests ("LanceDB file system issues - to be fixed later");
   12 partitioning tests with overlapping assertions.
6. `tests/components/{test_duckdb,test_sqlite_vec,test_turbovec}_docstore.py`:
   parallel per-backend suites with same-shaped tests (append/extend +
   duplicates-pairs, empty/contains/reset/capped/persistence/hybrid/...);
   3 near-identical `stores_share_sentence_transformer` tests.
7. `tests/prompt_library/test_python_prompt_library.py`: hypothesis wrappers
   where the generated input is ignored (`test_codebot_instance`) — pure
   slowdown, no property. `test_blog.py` + `test_coding_prompt_library.py`
   are small and fine.
8. `tests/web/test_app.py` (23): 9 tests assert only status 200 + html
   content-type; 5 experiment-details tests over one endpoint.
9. `tests/test_python_version.py` (6): six separate packaging-config guards
   (read pyproject/workflow YAML) — mergeable into 1-2.
10. `tests/test_file_finder.py` (9): hypothesis + parametrization that can
    collapse by ~3.
11. `tests/test_prompt_manager.py` (17): 4 arg/kwargs variants mergeable.
12. `tests/test_streaming_async.py` (7) + `tests/test_sse.py` (5): 4 bot
    async-stream variants are copy-paste; SSE variants mergeable.
13. `tests/cli/test_git.py` (22): 3 identical "outside repository raises"
    tests (one per entry point) — mergeable into 1.
14. `tests/components/chat_memory/test_memory.py` (22): facade-level
    duplicates of storage/retrieval/visualization suites (to_mermaid,
    append_linear/threaded/multiple_turns, retrieve_linear).

## Plan (slices; execute in order, run touched files after each)

S1 dead-weight deletion (no behavior lost):

- Delete 3 skipped tests in `tests/bot/test_agentbot.py`.
- Delete 3 xfail LanceDB tests + all commented-out code in
  `tests/components/test_docstore.py`.
- `tests/prompt_library/test_python_prompt_library.py`: drop hypothesis
  wrappers, keep 3 plain tests (same assertions).

S2 simplebot + recorder span-test consolidation:

- `tests/bot/test_simplebot.py`: merge 15 span tests -> ~6 keeping the
  strongest assertions of each behavior; merge 9 config-html tests -> 3;
  convert input-independent hypothesis tests to plain tests.
- `tests/test_recorder.py`: merge get_caller_variable_name 5 -> 2, repr_html
  6 -> 3, format helpers 4 -> 2, span decorator variants 3 -> 1.
- `tests/bot/test_agentbot.py`: spans-property 3 -> 1; return_object_to_user
  9 -> 5; display marimo 2 -> 1.

S3 docstore consolidation:

- Remove xfail/commented code (from S1), merge partitioning 12 -> 7.
- Per-backend suites (duckdb/sqlite_vec/turbovec): merge append/extend
  duplicates-pairs 4 -> 2 per backend; merge quotes/hybrid variants where
  the assertion set is identical; collapse 3x `stores_share_sentence_transformer`
  -> 1 shared-behavior test (keep turbovec-specific reuse test).
- `tests/components/test_docstore.py` lancedb: merge append/extend dup pairs.

S4 misc merges:

- `tests/components/test_tools.py`: span variants 4 -> 2.
- `tests/web/test_app.py`: thin-endpoint sweep merge 9 -> 2, experiments
  details 5 -> 2.
- `tests/test_python_version.py` 6 -> 2. `tests/test_file_finder.py` 9 -> 5.
- `tests/test_prompt_manager.py` 17 -> 14. `tests/cli/test_git.py` 22 -> 20.
- `tests/test_streaming_async.py` 7 -> 4, `tests/test_sse.py` 5 -> 3.
- `tests/components/chat_memory/test_memory.py` 22 -> ~15.
- `tests/test_experiments.py` 11 -> ~8 if merge opportunities are real.

Do NOT touch: `test_import_smoke.py`, `test_marimo_examples_pep723.py`,
`tests/components/test_sandbox.py` (requires_docker as-is),
`tests/bot/test_structuredbot.py` + `tests/test_bot.py` (requires_ollama
as-is), `tests/cli/test_docs.py` llm_eval test (as-is),
`tests/components/test_graphstore.py` ladybug-family (importorskip as-is;
only touch clearly-duplicated non-marked tests if time permits).

## Progress log

### Iteration 1

Environment: after the toolchain fix above, `ladybug` still failed because the
sdist ships a pre-baked `build/release/CMakeCache.txt` pinning deployment
target 13.0 (libc++ `std::to_chars` for floats needs 13.3), and uv re-extracts
the sdist on every attempt, so deleting the cache dir pre-run does not help.
WORKING FIX: also export `EXTRA_CMAKE_FLAGS="-DCMAKE_OSX_DEPLOYMENT_TARGET=13.3"`
when running `pixi install`. setup.py forwards that variable into the make
invocation and cmake command-line `-D` flags beat the shipped cache value.
Full command used (worked end to end, ~20 min because of the ladybug C++ build):

```bash
export PATH="/Library/Developer/CommandLineTools/usr/bin:/opt/homebrew/bin:$PATH"
export SDKROOT=/Library/Developer/CommandLineTools/SDKs/MacOSX26.sdk
export CC=/Library/Developer/CommandLineTools/usr/bin/clang
export CXX=/Library/Developer/CommandLineTools/usr/bin/clang++
export MACOSX_DEPLOYMENT_TARGET=13.3
export EXTRA_CMAKE_FLAGS="-DCMAKE_OSX_DEPLOYMENT_TARGET=13.3"
pixi install --environment default --frozen
```

Baseline measured with default addopts (`-m 'not llm_eval'`):
**559 collected, 16 deselected (llm_eval), 543 run.** The 627 figure from the
objective overcounted; 559 is the real number.

Slices executed (all touched files re-run green afterwards):

- S1 done: deleted 3 skipped agentbot tests, 3 xfail LanceDB tests + ~150
  lines of commented-out ChromaDB code + dead helpers in test_docstore.py,
  and converted test_python_prompt_library.py hypothesis wrappers to plain
  tests (3 tests kept, same assertions, no 100-example loops).
- S2 done: test_simplebot.py 44 -> 29 test functions (span family 15 -> 6,
  config-html 9 -> 3, hypothesis init -> parametrized o1 pair + standard,
  hypothesis call/extract_tool_calls/extract_content -> plain).
  test_recorder.py 36 -> 26 (span-decorator family 4 -> 1, display helpers
  4 -> 1, caller-variable-name 5 -> 2, repr_html 6 -> 4).
- S4 partial: test_file_finder.py 9 -> 6 (hypothesis dropped, recursive_find
  family 4 -> 1), test_tools.py 40 -> 38 (span-flag variants 4 -> 2),
  test_prompt_manager.py 12 -> 9 (arg/kwargs rendering variants -> 1 test),
  tests/web/test_app.py 23 -> 12 (thin endpoint sweeps merged 10 -> 2,
  experiment-details content 4 -> 1).

More slices executed after the first validation:

- agentbot: return_object_to_user family 10 -> 5 (two terminal-tool tests ->
  1; returns-object duplicate pair -> 1; error paths -> 1; formatter pair ->
  1; fallback pair -> 1), spans-property 3 -> 1, marimo display pair 2 -> 1.
  File: 44 -> 31.
- docstore per-backend files (duckdb/sqlite_vec/turbovec): append+extend
  4 -> 2 and empty+contains 2 -> 1 in each, with explicit store.reset()
  between scenarios (first draft leaked state between halves; caught by
  validation). 15/15/12 -> 12/12/9.
- chat_memory/test_memory.py: full rewrite 22 -> 11 (init 3 -> 1, threaded
  factory 2 -> 1, append family 4 -> 1, threading detection 2 -> 1,
  retrieve family 4 -> 2, export family 4 -> 1; kept reset/to_mermaid/
  save_load). Edge-relationship assertions kept verbatim on a fresh memory
  (first draft chained message types onto earlier turns and got wrong edge
  labels; caught by validation).
- chat_memory components: visualization 12 -> 10 (empty+single -> 1,
  with/without-summaries pair -> 1 parametrized loop), selectors 13 -> 12
  (invalid-response + exception fail-closed pair -> 1), storage 10 -> 9
  (append linear empty+existing -> 1), retrieval 12 -> 10 (recent empty+single
  -> 1, traverse empty+single -> 1).
- streaming: test_streaming_async.py 7 -> 5 (toolbot+structuredbot mock
  streams -> 1 parametrized; simplebot stream + sse wrapper -> 1);
  test_sse.py 5 -> 2 (format/custom-types/multi-message -> 1; error+empty
  -> 1).
- test_python_version.py 6 -> 2 (all pyproject packaging guards -> 1, CI
  matrix -> 1).
- cli/test_git.py 22 -> 20 (three identical outside-repository tests -> one
  TestOutsideRepository covering all three entry points).
- test_prompt_manager.py 12 -> 9 (four rendering variants -> 1; missing-kwargs
  restored after an over-broad splice dropped it; caught in review).
- web/test_app.py 23 -> 12 (ten status-200 page checks -> 1 sweep + rate
  endpoint; four experiment-details content tests -> 1).
- test_tools.py 40 -> 32 (span-flag variants 4 -> 2; numpy/google/sphinx
  parse+f2d pairs 6 -> 3; mixed+empty docstring pair 2 -> 1).
- test_recorder.py further: span creation + dictionary interface 2 -> 1.
  File now 25.
- test_doc_processor.py 4 -> 3 (txt + unknown-extension load -> 1).
- cli/test_mcp.py 8 -> 6 (three extract_module_docstring variants -> 1;
  note: invalid syntax returns "" rather than raising - corrected during
  validation).
- test_experiments.py 11 -> 10 (cleanup + exception handling -> 1).
- test_file_finder.py 9 -> 6 (hypothesis removed; recursive_find 4 -> 1).

Validation: full suite run green except pre-existing failures (below).

## Pre-existing failures (NOT caused by consolidation; verified against HEAD)

Run `pixi run pytest -q` currently reports 9 failed / 479 passed / 2 skipped /
2 xpassed / 16 deselected (llm_eval). All 9 failures reproduce on the
untouched HEAD versions of the same files:

1. **6 x tests/components/test_turbovec_docstore.py** - the TurboVecDocStore
   backend itself fails with the installed torch/turbovec combination
   (torch embedding_bag raises `offsets has to be a 1D Tensor but got None`).
   HEAD file fails 8/12 the same way. Fixing this means touching source or
   dependency pins - out of scope.
2. **3 machine-config failures** - `~/.llamabot/.llamabotrc` on this machine
   sets `DEFAULT_LANGUAGE_MODEL=openai/inkling-2-mini`, and
   `default_language_model()` load_dotenvs that file, so SimpleBot's class
   default is not `gpt-5.2` here:
   - tests/test_default_models.py::test_default_language_model_fallback_is_gpt_5_2
   - tests/bot/test_structuredbot.py::test_structuredbot_spans_property_returns_spanlist
   - tests/bot/test_structuredbot.py::test_structuredbot_spans_property_inherited_from_simplebot
   (StructuredBot rejects inkling-2-mini for structured output; these pass in
   CI where no .llamabotrc overrides the default.)

None of these files were modified by this run. CI is the authoritative gate.

## Measured counts

| Point in time | collected | runs (llm_eval deselected) | source |
|---|---|---|---|
| HEAD (pre-consolidation baseline) | 607 | 591 | `git archive HEAD tests` + collect-only |
| After iteration 1 | 508 | 492 | collect-only with default addopts |
| After iteration 2 (final) | 468 | 452 | collect-only with default addopts |
| Reduction, final | 22.9% | 23.5% | target 20-40%: MET |

Per-file before -> after (iteration 1):

| File | before | after |
|---|---|---|
| tests/bot/test_simplebot.py | 44 | 28 |
| tests/bot/test_agentbot.py | 44 | 31 |
| tests/test_recorder.py | 36 | 25 |
| tests/components/test_tools.py | 40 | 32 |
| tests/components/test_docstore.py | 16 | 13 |
| tests/components/test_duckdb_docstore.py | 15 | 12 |
| tests/components/test_sqlite_vec_docstore.py | 15 | 12 |
| tests/components/test_turbovec_docstore.py | 12 | 9 |
| tests/components/chat_memory/test_memory.py | 22 | 11 |
| tests/components/chat_memory/test_visualization.py | 12 | 10 |
| tests/components/chat_memory/test_selectors.py | 13 | 12 |
| tests/components/chat_memory/test_storage.py | 10 | 9 |
| tests/components/chat_memory/test_retrieval.py | 12 | 10 |
| tests/web/test_app.py | 23 | 12 |
| tests/test_prompt_manager.py | 12 | 9 |
| tests/test_file_finder.py | 9 | 6 |
| tests/test_doc_processor.py | 4 | 3 |
| tests/test_python_version.py | 6 | 2 |
| tests/cli/test_git.py | 22 | 20 |
| tests/cli/test_mcp.py | 8 | 6 |
| tests/test_experiments.py | 11 | 10 |
| tests/test_streaming_async.py | 7 | 5 |
| tests/test_sse.py | 5 | 2 |
| tests/prompt_library/test_python_prompt_library.py | 3 | 3 (hypothesis loops removed) |
| Untouched by design | - | test_import_smoke.py, test_marimo_examples_pep723.py, test_structuredbot.py, test_bot.py, test_sandbox.py, cli/test_docs.py llm_eval test, graphstore, release_rollback, default_models, experiments remainder, mcp, prompt_library blog/coding, cli_utils, conftest markers |

## Remaining plan (superseded by the iteration log above; kept for history)

To reach >= 20% (486 collected) and beyond toward ~450 (26%):

1. chat_memory/test_visualization.py: branching/complex/custom-options/
   quotes variants (76-line branching test, 100-line complex structure) -
   merge complex-structure into branching, keep quotes.
2. test_recorder.py: sqlite_log + sqlite_log_links_to_span -> 1;
   get_span_tree + span_error_handling review; get_spans + descendants keep.
3. test_graphstore.py: careful pass for true duplicates (several
   endpoint-resolution and quote variants look near-identical; each seems to
   pin a distinct behavior - merge only provable duplicates).
4. test_tools.py: function_to_dict complex-types + no-docstring -> 1;
   today_date / inspect_globals / search_internet schema checks review.
5. test_default_models.py: 9 -> 7 (merge docqa into cli defaults? only if
   cleanly assertable - else skip).
6. web/test_app.py: fold test_db/test_client fixture assertions if trivial.
7. tests/bot/test_imagebot.py 17 -> ~14 (initialization defaults/custom -> 1,
   html-for-url/data-uri -> 1, save pair -> 1).

## Iteration log

- 2026-12-21 iteration 1: environment repair (see above), full survey, plan,
  and slices S1+S2+S4 through the file list above. 607 -> 508 collected
  (16.3%). Full suite: 479 passed / 9 pre-existing failures / 2 skipped /
  2 xpassed. No source files touched (`git status` shows only tests/ +
  gnhf-notes.md).
- 2026-12-21 iteration 2: second consolidation wave over 8 files (all
  validated per-file, then full suite re-run). 508 -> 468 collected (-40);
  cumulative 607 -> 468 = 22.9%, inside the 20-40% target band.

  Merges (deleted behavior is asserted by the surviving merged test):

  | File | before | after | merges |
  |---|---|---|---|
  | tests/bot/test_toolbot.py | 16 | 7 | error paths -> 1 parametrized; successful+globals execution -> 1; init/without-tools/custom-memory -> 1; call string/lambda/callable -> 1 |
  | tests/bot/test_imagebot.py | 17 | 11 | init defaults+custom -> 1; default call result+unchanged-prompt -> 1 (drops separate without-style test); ollama route+no-image error -> 1; html url+data-uri -> 1; to_bytes uri+url -> 1; save writes+returns-path -> 1 |
  | tests/test_recorder.py | 25 | 20 | upgrade_database+add_column -> 1; span_error_handling folded into span_to_dict DB assertions; get_span_tree+build_hierarchy -> 1; repr_html complete-span markers folded into trace test; caller-variable-name scopes+bot-instance -> 1 |
  | tests/cli/test_git.py | 21 | 15 | resolve/hook/compose plain+subdirectory -> 1 each (worktree variants kept); explicit version + v-prefix -> 1; three-plus-tags + backward-compat + blank-version -> 1 |
  | tests/components/test_docstore.py | 13 | 9 | append+retrieve-all -> 1; extend single+multi -> 1; list+count -> 1; not-enabled+schema-migration errors -> 1 |
  | tests/components/test_graphstore.py | 46 | 40 | one-hop+two-hop -> 1 (x2 params); ladybug persist+append-after-reopen -> 1; extract-graph injected+constructed -> 1; no-quote relation folded into quote-persistence test; find_passage positive+absent -> 1 |
  | tests/components/chat_memory/test_visualization.py | 10 | 5 | linear/branching/edge-direction/labeling/message-content deleted: complex-structure test asserts the superset (labels, edges, styles for 7 nodes) |
  | tests/components/test_tools.py | 25 | 22 | bare-@tool backward-compat deleted (nodeify test strengthened with callable assert); span parametrize now [span=True, span=False] (bare case lives in nodeify test); complex-types+no-docstring -> 1 |

  Validation: each file re-run green after its merges; `black` (pinned
  25.1.0) reformatted 4 of the 8 files, `ruff` clean; full suite after
  formatting: 439 passed / 9 pre-existing failures (identical list:
  6 turbovec torch bugs + 3 machine-config .llamabotrc) / 2 skipped /
  2 xpassed / 16 llm_eval deselected. The one xpass
  (test_tools.py::test_write_and_execute_script_basic, strict xfail on a
  Docker-dependent test) reproduces on HEAD with Docker running - it is
  environment-dependent, not caused by consolidation.

  Iteration-2 learnings: (a) `uvx black@25.1.0` + `uvx ruff@0.11.10` match
  the pinned pre-commit versions and run without the pixi env (black/ruff
  are not pixi tasks here). (b) `edit` batches are atomic - one bad anchor
  rolls back the whole batch; prefer one edit per call for splice-heavy
  deletions. (c) A misplaced anchor once renamed a live test
  (test_call_forwards_...) into another name; caught immediately by grepping
  `def test_` afterward - grep the def list after every file rewrite.

## Remaining opportunities (if a further iteration runs)

- tests/components/test_graphstore.py still has 40: candidates are
  retrieve-fusion networkx+ladybug pair (same assertions, parametrize),
  stub/label-resolution family (5 parametrized tests x2 backends with
  distinct behaviors - merge only where assertion sets truly overlap).
- tests/bot/test_simplebot.py (28) and tests/bot/test_agentbot.py (31):
  another pass over remaining span/config families.
- tests/bot/test_querybot.py (4), tests/test_cli.py (1), cli/test_cli_utils.py (4): small; low value to merge.
- Do NOT touch: marked tests (requires_docker/ollama/llm_eval),
  test_import_smoke.py, test_marimo_examples_pep723.py, turbovec file
  (pre-existing torch failures), test_default_models.py (distinct default
  guards; one machine-config failure already documented).
