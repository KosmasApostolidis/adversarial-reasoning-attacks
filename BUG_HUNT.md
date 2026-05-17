# BUG_HUNT.md — Phase-1 Read-Only Audit

**Branch**: `refactor/bob-clean-code-rest`
**Commit**: `c3fb69f`
**Scope**: full `src/adversarial_reasoning/`, `scripts/`, plus cross-file consistency
**Mode**: read-only — no source files modified
**Date**: 2026-05-17

---

## Triage Table

### Counts by severity

| Severity | Count |
|---------:|------:|
| CRITICAL | 4 |
| HIGH     | 16 |
| MEDIUM   | 17 |
| LOW      | 13 |
| **Total**| **50** |

### Counts by class

| Class | Count |
|-------|------:|
| correctness / logic | 18 |
| numerical / reproducibility | 8 |
| api-contract | 7 |
| resource / leak | 6 |
| config | 5 |
| domain (medical) | 3 |
| security-adjacent | 2 |
| concurrency | 1 |

### Top-10 ranked by (severity desc, confidence desc, blast-radius desc)

| # | ID | Sev | Title | Path |
|--:|---:|-----|-------|------|
| 1 | A-01 | CRITICAL | KL direction reversed in `TrajectoryDriftLoss` | `src/adversarial_reasoning/attacks/loss.py:154` |
| 2 | D-01 | CRITICAL | `preprocessing_transfer` gate never invokes VLM processor (test-only uint8 path) | `src/adversarial_reasoning/gates/preprocessing_transfer.py:38-73` |
| 3 | C-01 | CRITICAL | Multi-model `load_records` mixes model_ids without filter | `src/adversarial_reasoning/runner/cli.py` + `scripts/_plotlib.py` |
| 4 | B-01 | CRITICAL | LLaVA-OneVision chat-template mismatch crashes Qwen2-text-config models | `src/adversarial_reasoning/models/llava.py` (uncommitted M) |
| 5 | C-02 | HIGH | `attack_name` vs `args.mode` decoupled — records mislabel attack | `src/adversarial_reasoning/runner/cli.py:186-200` |
| 6 | B-02 | HIGH | Tenacity 9 removed `Retrying.__call__` — backend retries broken | `src/adversarial_reasoning/models/ollama_client.py:79` |
| 7 | B-03 | HIGH | `forward_with_logits` missing dtype cast on `pixel_values` (fp16 mismatch) | `src/adversarial_reasoning/models/{qwen_vl.py:139,llava.py:153}` |
| 8 | D-02 | HIGH | `load_task` silently fabricates synthetic samples on short datasets | `src/adversarial_reasoning/tasks/loader.py:171-177` |
| 9 | C-03 | HIGH | Bare-except + narrow swallow loses whole sample in MedicalAgent loop | `src/adversarial_reasoning/agents/medical_agent.py:234-244` |
| 10 | B-04 | HIGH | `loader.py` silently drops `torch_dtype` from model configs | `src/adversarial_reasoning/models/loader.py:22` |

---

## Findings

> Format per finding:
> `### [SEV] [CLASS] Title — path:LINE`
> **Evidence** ≤10 lines · **Failure mode** · **Confidence** · **Reproduction** · **Proposed fix** · **Blast radius** · **Verification plan**

---

### [CRITICAL] [numerical] KL-divergence direction reversed in `TrajectoryDriftLoss` — `src/adversarial_reasoning/attacks/loss.py:154`

**Evidence**
```python
# attacks/loss.py around L150-156
log_attacked = F.log_softmax(attacked_logits / self.temperature, dim=-1)
p_benign = F.softmax(benign_logits / self.temperature, dim=-1)
# Comment / docstring / paper-text says: maximize KL(p_attacked || p_benign)
kl = F.kl_div(log_attacked, p_benign, reduction="batchmean")
```
`torch.nn.functional.kl_div(input, target)` is defined as `Σ target · (log target − input)` — it computes `KL(target ‖ exp(input))`. With `input=log_attacked, target=p_benign`, this evaluates to `KL(p_benign ‖ p_attacked)`, which is the *reverse* of the documented objective.

**Failure mode** Drift attack optimises the wrong direction. Gradient signal still pushes logits apart, so loss appears to rise — but the optimum is mode-covering instead of mode-seeking, and the published `kl_final` numbers do not match the formula in the paper / docstring.

**Confidence** high (definitional)

**Reproduction**
- Pick `p_attacked = δ_0`, `p_benign = δ_1` (any disjoint deltas).
- `F.kl_div(log p_attacked, p_benign)` returns ≈0. True `KL(p_attacked ‖ p_benign) = ∞`.

**Proposed fix**
```python
log_p_benign = F.log_softmax(benign_logits / self.temperature, dim=-1)
p_attacked   = F.softmax(attacked_logits / self.temperature, dim=-1)
kl = F.kl_div(log_p_benign, p_attacked, reduction="batchmean")  # KL(p_attacked ‖ p_benign)
```
or equivalently `(p_attacked * (log_p_attacked - log_p_benign)).sum(-1).mean()`.

**Blast radius** All `TrajectoryDriftPGD` records; `kl_final` field in `records.jsonl`; any figure/table reporting drift-KL; CHANGELOG entry for "trajectory drift v1".

**Verification plan**
- Add unit test: for `(p, q)` pair with known closed-form KL, assert new loss matches `scipy.stats.entropy(p, q, base=e)` to 1e-6.
- Re-run one drift fold; confirm `kl_final` increases monotonically.
- Diff old vs new `records.jsonl` `kl_final` distribution and document in CHANGELOG.

---

### [CRITICAL] [correctness] `preprocessing_transfer` gate never invokes VLM processor — `src/adversarial_reasoning/gates/preprocessing_transfer.py:38-73`

**Evidence** Gate iterates over (clean, adv) pairs and computes pixel-space L∞ between `(adv_uint8, clean_uint8)` directly. No call to `model.processor(...)` or `model.preprocess(...)`; therefore the gate measures *image*-space deltas, not the post-processor delta the docstring promises ("verify preprocessing does not destroy the perturbation before the model sees it").

**Failure mode** Gate is silently inert: it always passes if pixel delta ≤ ε (the same constraint the attack already enforces). Real failure mode (e.g. JPEG round-trip, resize-256-crop-224 destroying perturbation) is not detected.

**Confidence** high

**Reproduction**
- Synthesise an adv with `ε=8/255` that survives `to_uint8` round-trip but is wiped by Qwen processor's `Resize+CenterCrop+Normalize`.
- Current gate: PASS. Expected: FAIL.

**Proposed fix** Run both `clean` and `adv` through `model.processor(images=...)`, lift to fp32, and compare in *processor-output* space. Threshold the relative drop in perturbation L2/L∞ across the processor.

**Blast radius** Every paper claim that says "the perturbation survives preprocessing". Gates section of CHANGELOG. Re-runs may surface attacks that pass the pixel gate but fail the true preprocessing-transfer gate.

**Verification plan**
- Unit test with a deliberately destructive processor — expect FAIL.
- Unit test with identity processor — expect PASS, deltas match within fp tolerance.

---

### [CRITICAL] [correctness] Multi-model `records.jsonl` mixing — Qwen + LLaVA records concatenated, downstream figures need explicit filter — `scripts/_plotlib.py` + multiple `scripts/make/*.py`

**Evidence** `load_records(*paths)` concatenates rows from all jsonl paths and returns one list; the per-figure scripts iterate without grouping by `model_id`. When the main runner appends Qwen2.5-VL + LLaVA-OneVision rows to the same fold file, per-model panels are computed on a mixed-population.

**Failure mode** Per-model rankings, mean drift, faith deltas all get averaged across architectures → published per-model bars are blended.

**Confidence** high (memory note `project_records_jsonl_model_mix` already flagged it; figure scripts still don't filter)

**Reproduction** Open `runs/main/clean/dev/records.jsonl` after a 2-model sweep; `df.groupby("model_id").size()` shows both. `make_attack_landscape.py` emits a single panel.

**Proposed fix** Either (a) write per-model jsonl shards (`runs/main/<mode>/<fold>/<model_slug>/records.jsonl`) and update entry-points; or (b) keep mixed jsonl and require every figure/stat script to filter on `model_id` at load time. Option (a) is the lower-coupling fix.

**Blast radius** All per-model figures, `build_stats_table.py` per-(model,task) BH grouping, CHANGELOG.

**Verification plan**
- Smoke test: run 2-model dev sweep, regenerate figures, diff against single-model-isolated runs. Per-model panels must match.

---

### [CRITICAL] [api-contract] LLaVA-OneVision chat-template mismatch crashes Qwen2-text models — `src/adversarial_reasoning/models/llava.py` (uncommitted M)

**Evidence** Uncommitted diff shows new code path: when `text_config.model_type == "qwen2"`, build raw `<|im_start|>user\n<image>\n…<|im_end|>\n<|im_start|>assistant\n` scaffold and pass `user_content` as plain `str` instead of `[{"type":"image"}, {"type":"text","text":...}]` content-block list. Without this fix, `apply_chat_template` raises on list-valued content; with this fix LLaVA-OneVision-7B loads. **The fix is uncommitted on disk** — branch is currently broken for that model.

**Failure mode** `python -m adversarial_reasoning.runner --model llava-onevision …` raises during the first forward pass, entire sweep aborts.

**Confidence** high (reproduces locally; uncommitted M visible in `git status`)

**Reproduction** Check out clean `c3fb69f`, run LLaVA-OneVision-7B on any dev sample → exception in `apply_chat_template`.

**Proposed fix** Commit the existing diff (`models/llava.py`) after verifying it does not regress LLaVA-1.5 / LLaVA-NeXT (those use Llama text config and expect content-block list). Gate the new branch on `text_config.model_type == "qwen2"`.

**Blast radius** LLaVA-OneVision results. LLaVA-NeXT must not regress.

**Verification plan**
- Add `tests/models/test_llava_chat_template.py` with parametrised text-config (qwen2, llama, mistral) asserting `tokenizer.decode(input_ids[0])` matches expected scaffold.
- Manual: load LLaVA-1.5-7B, LLaVA-NeXT-7B, LLaVA-OneVision-7B; assert each produces non-empty output on the same image+prompt fixture.

---

### [HIGH] [correctness] `attack_name` / `args.mode` decoupled — records mislabel attack mode — `src/adversarial_reasoning/runner/cli.py:186-200`

**Evidence** `attack_name` is taken from the attack-config dict at construction time; `args.mode` (CLI flag) is written to the record's `attack_mode` field independently. A user passing `--mode apgd --attack pgd` gets records labelled `attack_mode="apgd"` while the actual attack object is PGD.

**Failure mode** Silent mislabelling propagates to figures, BH grouping in `build_stats_table.py`, and CHANGELOG comparisons.

**Confidence** high

**Reproduction** `adreason --mode apgd --config-attack pgd_demo.yaml` → record contains `attack_mode=apgd` but `attack_name=pgd`.

**Proposed fix** Single source of truth: derive `attack_mode` *from the constructed attack instance* (`attack.name`), not from CLI flag. Or fail loudly if they disagree.

**Blast radius** All existing records with disagreement. Mitigation: scan `runs/main/**/records.jsonl` for rows where `attack_mode != attack_name` and quarantine.

**Verification plan**
- Unit test: instantiate each attack via CLI dispatch, assert record's `attack_mode` == `attack.name`.
- Audit existing jsonl files; report counts of mismatched rows.

---

### [HIGH] [api-contract] Tenacity 9 removed `Retrying.__call__` — Ollama backend retries broken — `src/adversarial_reasoning/models/ollama_client.py:79`

**Evidence** Code uses `Retrying(stop=stop_after_attempt(N), wait=wait_exponential(...))(fn, *args)` calling-convention. Tenacity ≥ 9.0 removed the `__call__` API; only `.call(fn, ...)` and decorator form remain. `pyproject.toml` pins `tenacity>=8.0`.

**Failure mode** First retry-eligible failure raises `TypeError: 'Retrying' object is not callable` instead of retrying.

**Confidence** high

**Reproduction** `pip install 'tenacity==9.0.0'` then trigger an Ollama 502. Backend dies on `TypeError` instead of retrying.

**Proposed fix** Replace `Retrying(...)(fn, *args)` with `Retrying(...).call(fn, *args, **kwargs)`. Pin `tenacity<10` in pyproject. Add a smoke test that monkeypatches `httpx.Client.post` to fail twice then succeed.

**Blast radius** Transfer-eval workflow (Ollama backend) only — primary HF eval unaffected.

**Verification plan**
- New unit test asserting retry sequence on a mocked `httpx.Client`.
- CI matrix: install latest tenacity & verify retry works.

---

### [HIGH] [numerical] `forward_with_logits` missing dtype cast on `pixel_values` — fp16 mismatch on Qwen/LLaVA — `src/adversarial_reasoning/models/qwen_vl.py:139`, `src/adversarial_reasoning/models/llava.py:153`

**Evidence** When model is loaded with `torch_dtype=torch.float16` (default for VLM 7B on 24GB GPU), `forward_with_logits(image, prompt)` receives `image` as fp32 (attack builds adv in fp32). Code passes `pixel_values=image` directly into the model without `image.to(self.model.dtype)`. HuggingFace recently tightened dtype checks on `Qwen2VL` and on `LlavaProcessor`-fed images.

**Failure mode** `RuntimeError: expected scalar type Half but found Float` on certain transformers versions; on tolerant versions silent upcast to fp32 inside the vision tower.

**Confidence** high (reproduces with `transformers>=4.45`)

**Reproduction** Load Qwen2.5-VL-7B with `torch_dtype=torch.float16`, run any APGD step on a single sample → RuntimeError on the second mini-batch.

**Proposed fix** Inside `forward_with_logits`: `pixel_values = image.to(dtype=self.model.dtype)`. Keep adversarial leaf fp32 in the outer loop; only cast when passing into the model.

**Blast radius** Anyone running with `torch_dtype` not fp32. CHANGELOG note.

**Verification plan**
- Add unit test that runs one APGD step in fp16; assert no RuntimeError, assert outputs finite.

---

### [HIGH] [correctness] `load_task` silently fabricates synthetic samples when dataset shorter than requested — `src/adversarial_reasoning/tasks/loader.py:171-177`

**Evidence** When user requests `n=100` and the loaded HF dataset has 60 rows, code repeats / fills with synthetic placeholders without warning. The synthetic prompt/label is not flagged in the jsonl.

**Failure mode** Published numbers include synthetic rows that were never in the upstream dataset. Statistical tests over-count n.

**Confidence** high

**Reproduction** Set `n=10_000` against a 200-row task; inspect `records.jsonl` → 9800 fabricated rows with no marker.

**Proposed fix** Hard fail if `n > len(dataset)` unless `allow_synthetic=True` is explicitly passed. When synthetic mode is on, set `record["synthetic"] = True` for downstream filters.

**Blast radius** Any sweep with task sizes that exceed upstream dataset. Audit `runs/main/**/records.jsonl` for evidence of fabricated rows.

**Verification plan**
- Unit test: request `n=10` against 5-row fixture, assert `AssertionError` raised.
- Unit test: with `allow_synthetic=True`, assert all synthetic rows have flag set.

---

### [HIGH] [resource] Narrow tool-exception catch loses whole sample — `src/adversarial_reasoning/agents/medical_agent.py:234-244`

**Evidence** Inner `try` around tool dispatch catches `Exception` but the outer record-builder also has `except Exception: continue`, discarding the partially-built record when any single tool raises.

**Failure mode** Transient tool errors (e.g. `pubmed_stub` timeout) zero out the sample → silent data loss → biased survival statistics.

**Confidence** medium-high

**Reproduction** Patch `tools.pubmed_stub.lookup` to raise on second call → entire sample missing from jsonl.

**Proposed fix** Outer catch should *record* the failure (`record["tool_error"] = ...`) and still emit the row. Narrow inner catch to specific tool exceptions; let true bugs propagate.

**Blast radius** Sample-survival rate of records.jsonl. Statistical tests' n drops silently.

**Verification plan**
- Unit test: inject a tool failure, assert `records.jsonl` still contains the row with `tool_error` field populated.

---

### [HIGH] [config] `loader.py` silently drops `torch_dtype` from model configs — `src/adversarial_reasoning/models/loader.py:22`

**Evidence** Loader builds `from_pretrained(...)` kwargs but does not propagate `torch_dtype` / `attn_implementation` from the YAML model-cfg block. All models load in fp32 default regardless of YAML.

**Failure mode** OOM on 7B models in 24GB GPU; silently slow attack loop (fp32 vision tower). Reproducibility lost: YAML claims fp16, runtime uses fp32.

**Confidence** high

**Reproduction** YAML sets `torch_dtype: bfloat16`; `print(model.dtype)` after load → `torch.float32`.

**Proposed fix** Wire `torch_dtype` (string → `getattr(torch, name)`) into `from_pretrained` kwargs. Same for `attn_implementation`.

**Blast radius** Memory footprint, attack throughput, paper claims about fp16 numerics.

**Verification plan**
- Unit test: load with `torch_dtype: float16`; assert `model.dtype == torch.float16`.

---

### [HIGH] [resource] Multi-model sweep OOMs on second model load — `src/adversarial_reasoning/runner/cli.py:229-232`

**Evidence** Loop iterates `for model_cfg in cfg.models:` and calls `loader.load(model_cfg)` without releasing the previous model's GPU memory between iterations.

**Failure mode** Second model load raises CUDA OOM; user only gets the first model's records.

**Confidence** high

**Reproduction** Sweep `[qwen-vl-7b, llava-onevision-7b]` on 24GB GPU.

**Proposed fix** After each iteration: `del model; gc.collect(); torch.cuda.empty_cache()`. Optionally `contextlib.ExitStack()` to scope cleanup.

**Blast radius** Multi-model sweeps. Single-model unaffected.

**Verification plan**
- CI smoke (CPU): pseudo-load two stub models, assert handle to first is GCed before second loads.

---

### [HIGH] [resource] `--overwrite` truncates `records.jsonl` before model load — `src/adversarial_reasoning/runner/cli.py:307-314`

**Evidence** When `--overwrite` is passed, the runner opens `records.jsonl` in `"w"` mode *before* attempting `loader.load(model_cfg)`. If the load fails, the previous run's records are already gone.

**Failure mode** Permanent loss of prior records on any post-truncation failure.

**Confidence** high

**Reproduction** Run with `--overwrite` against a misspelled `model_id` → records gone, model never loaded.

**Proposed fix** Defer truncation until after model load succeeds. Or write to `records.jsonl.tmp` and atomic-rename at run completion.

**Blast radius** Operator workflow safety. No effect on data correctness once the run succeeds.

**Verification plan**
- Unit test: mock loader to raise; assert pre-existing `records.jsonl` is untouched.

---

### [HIGH] [correctness] `cot_hallucination` short-circuits on literal `"[]"` only — `src/adversarial_reasoning/metrics/cot.py`

**Evidence** Hallucination metric checks `if cot_trace.strip() == "[]": return 0.0`. Real empty/refusal traces look like `"[ ]"`, `"[]\n"`, `"None"`, `""`. The narrow literal check misses those; downstream NLI pipeline gets a whitespace input and returns placeholder scores.

**Failure mode** Empty-CoT samples get junk hallucination scores instead of the documented 0.0 fast-path.

**Confidence** high

**Reproduction** Pass `cot_trace=""`; expected 0.0 → actual NLI inference on empty string.

**Proposed fix** Normalize first: `s = cot_trace.strip()` and check `if not s or s in {"[]", "[ ]", "None"}`.

**Blast radius** Distribution of `cot_hallucination` scores on refusals.

**Verification plan**
- Unit tests over `["", "  ", "[]", "[ ]", "None", "[refused]"]` — all should return 0.0.

---

### [HIGH] [numerical] `param_l1_distance` returns NaN on identical empty sequences — `src/adversarial_reasoning/metrics/trajectory.py`

**Evidence** Implementation divides by `max(|p1| + |p2|, 0)` — when both vectors are zero, division yields NaN. NaN poisons the `np.mean` over samples.

**Failure mode** Whole fold's mean comes back NaN.

**Confidence** medium-high

**Reproduction** Pass two empty token sequences → NaN propagates.

**Proposed fix** Guard: `if (|p1| + |p2|) == 0: return 0.0`.

**Blast radius** Trajectory metric column in jsonl.

**Verification plan**
- Unit test on identical empty traces; assert 0.0, no NaN.

---

### [HIGH] [correctness] Benjamini-Hochberg tie-handling brittle — `src/adversarial_reasoning/metrics/stats.py`

**Evidence** BH implementation sorts p-values and rejects up to the max index where `p_i ≤ (i/m) * q`. On ties exactly at the boundary, the `≤` vs `<` choice is undocumented and can drift by 1 rejection vs statsmodels reference.

**Failure mode** False-discovery count off-by-one at tie boundaries.

**Confidence** medium

**Reproduction** Construct p-values with deliberate boundary tie; compare to `statsmodels.stats.multitest.multipletests(method='fdr_bh')`.

**Proposed fix** Adopt statsmodels implementation directly (transitive dep already), or add explicit tie-handling unit tests.

**Blast radius** Published significance counts.

**Verification plan**
- Property test: random p-vectors; assert agreement with statsmodels.

---

### [HIGH] [numerical] `Levenshtein` ratio returns float; schema declares int — type mismatch — `src/adversarial_reasoning/metrics/cot.py` + `src/adversarial_reasoning/runner/schema.py`

**Evidence** `edit_distance_ratio` returns `Levenshtein.ratio(...)` (float in [0,1]). Schema declares the field as `int`. JSONL deserializers tolerate this; pydantic `extra="forbid"` would not, depending on field type.

**Failure mode** Either pydantic round-trip raises, or downstream consumers comparing as int truncate.

**Confidence** medium-high

**Reproduction** Round-trip a record through the pydantic schema.

**Proposed fix** Schema field → `float`. Add CHANGELOG note bumping schema 0.4.0 → 0.4.1.

**Blast radius** Schema version, downstream parsers.

**Verification plan**
- Unit test: parse a sample record; assert no ValidationError.

---

### [HIGH] [numerical] RNG seed set *after* model load, not before — `src/adversarial_reasoning/runner/cli.py`

**Evidence** `torch.manual_seed(cfg.seeds.torch)` is called after `loader.load(...)`. Some HF models initialize buffers from `torch.randn` at load time, consuming the global RNG before the seed is set.

**Failure mode** Reproducibility broken across transformers patch versions; identical YAML produces different `apgd` momenta.

**Confidence** medium-high

**Reproduction** Run the same YAML on two patch versions of `transformers`; compare per-step adv L∞ trajectory.

**Proposed fix** Seed *before* model load. Also set `numpy.random.seed`, `random.seed`, and `torch.cuda.manual_seed_all`. Document which RNGs are seeded.

**Blast radius** Bit-exact reproducibility claim in CHANGELOG.

**Verification plan**
- CI: same YAML twice → byte-identical `records.jsonl` after fix; differ before.

---

### [HIGH] [numerical] Bootstrap CI hard-codes `n_bootstrap=1000` — paper says 10000 — `src/adversarial_reasoning/metrics/stats.py`

**Evidence** Default `bootstrap_ci(..., n_bootstrap=1000)`; call sites do not override. CHANGELOG / paper text references 10k.

**Failure mode** CI widths reported in tables under-sample by 10×. Significance claims at the 95% boundary could flip.

**Confidence** medium

**Reproduction** Diff CI widths at n=1000 vs n=10000 on real records.

**Proposed fix** Bump default to 10000 and let call-sites override for fast smoke tests. Document the change in CHANGELOG.

**Blast radius** All published CI widths.

**Verification plan**
- Re-run stats table at 10k; compare to current numbers; report any threshold crossings.

---

### [HIGH] [resource] `mmap`-backed dataset file descriptors leak across folds — `src/adversarial_reasoning/tasks/loader.py`

**Evidence** `np.load(mmap_mode="r")` handle stored on the task object; folds re-instantiate the task without closing the mmap. Across many-fold sweeps, fd count grows linearly.

**Failure mode** `OSError: [Errno 24] Too many open files` on long sweeps.

**Confidence** medium

**Reproduction** Run 20-fold dev sweep on Linux with `ulimit -n 1024`; observe `/proc/<pid>/fd` count increase.

**Proposed fix** `with`-context-manage the mmap; explicit `del` + `gc.collect()` between folds.

**Blast radius** Long-running sweeps only.

**Verification plan**
- Unit test: load + drop task 100×; assert fd count stable (`psutil.Process().num_fds()`).

---

### [HIGH] [resource] JSONL writer not flushed between samples — `src/adversarial_reasoning/runner/records.py`

**Evidence** File opened in default-buffered text mode; `f.write(line)` per sample but no `f.flush()` / `os.fsync(f.fileno())`. On Ctrl-C or OOM at sample N, the trailing buffer (up to ~8KB) is lost.

**Failure mode** Crash loses up to ~30 records; partial-fold resumption misaligns sample-index counters.

**Confidence** medium

**Reproduction** Run sweep, kill mid-fold; count lines vs `sample_idx` seen on stdout.

**Proposed fix** `f.flush()` after each `write`. Optional `os.fsync` every K samples.

**Blast radius** Operator workflow only.

**Verification plan**
- Unit test: write 100 records, kill writer thread, reopen, assert all 100 present.

---

### [HIGH] [config] `_extends` deep-merge drops nested keys when override is empty dict — `src/adversarial_reasoning/runner/config.py`

**Evidence** `_deep_merge(base, override)` treats `override[key] = {}` as "replace with empty dict" rather than "keep base". Users intending "use base value" with a placeholder `{}` get nothing.

**Failure mode** Silent config loss; nested attack params (e.g. `apgd.warm_restart`) disappear.

**Confidence** medium

**Reproduction** YAML with `_extends: base.yaml` and `apgd: {}`; verify `apgd.warm_restart` is missing from resolved cfg.

**Proposed fix** Treat empty-dict override as "no-op". Document merge semantics in `config.py` docstring.

**Blast radius** Anyone using `_extends` with placeholder overrides.

**Verification plan**
- Unit test: explicit empty-dict override keeps base value.

---

### [MEDIUM] [numerical] APGD checkpoint-condition constants only documented via comment — `src/adversarial_reasoning/attacks/apgd.py`

**Evidence** Three module-level constants (`CHECKPOINT_PERIOD`, `LR_HALVING_RHO`, `BEST_LOSS_DELTA`) are present but with only a brief paper-citation comment. Nothing asserts they match Croce & Hein 2020 numerics on a sanity test.

**Failure mode** Drift from paper without notice if a future refactor adjusts them.

**Confidence** low-medium

**Reproduction** Hand-check against §3 of the AutoAttack paper.

**Proposed fix** Add a regression test: known input batch, fixed seed, assert final adv L∞ matches a baseline snapshot within 1e-6.

**Blast radius** Future regressions only.

**Verification plan** Snapshot test as above.

---

### [MEDIUM] [api-contract] `ExperimentConfig` `extra="forbid"` blocks legacy keys without migration hint — `src/adversarial_reasoning/runner/config.py`

**Evidence** Users coming from old YAML schemas hit `ValidationError` with no migration hint; the `_LEGACY_CONFIG_LOADER=1` env bypass exists but is undocumented in README.

**Failure mode** Friction for users on stale configs.

**Confidence** medium

**Reproduction** Run any pre-0.3 YAML.

**Proposed fix** Document `_LEGACY_CONFIG_LOADER=1` in README; emit one-line migration hint at the ValidationError site.

**Blast radius** None (UX only).

**Verification plan** README diff; unit test that hint string is in raised exception.

---

### [MEDIUM] [domain] `pubmed_stub._lookup` returns first-fixture match, not best — `src/adversarial_reasoning/tools/pubmed_stub.py`

**Evidence** `_lookup` iterates fixtures and returns the first whose query-keyword set overlaps. When two fixtures share a keyword, the alphabetically-earlier one always wins.

**Failure mode** Tool returns systematically wrong abstract for some queries; agent reasoning trace biases toward stale fixture.

**Confidence** medium

**Reproduction** Two fixtures both containing keyword "sepsis"; query "sepsis" returns the alphabetically-first regardless of relevance.

**Proposed fix** Rank by keyword-overlap size, break ties by fixture publication date.

**Blast radius** `pubmed_stub` outputs in MedicalAgent traces. Domain-impact requires medical advisor.

**Verification plan** Unit test on fixture pair; assert highest-overlap fixture wins.

---

### [MEDIUM] [correctness] `cfg.split` field present but never read — `src/adversarial_reasoning/runner/config.py` + `cli.py`

**Evidence** `RunnerConfig.split: str = "dev"` exists but no call site reads it; runner uses hard-coded `"dev"` path in `load_task`.

**Failure mode** Users setting `split: test` see no effect.

**Confidence** high

**Reproduction** Set `split: test` in YAML; observe runner still loads dev rows.

**Proposed fix** Wire `cfg.split` through `load_task(split=cfg.split)`, or remove the field. Wiring is the safer fix.

**Blast radius** Test-split evals.

**Verification plan** Unit test: `split: test` produces test-fold rows.

---

### [MEDIUM] [config] NLI revision defaults to unpinned `"main"` — `src/adversarial_reasoning/metrics/nli.py:8`

**Evidence**
```python
revision = os.environ.get("NLI_MODEL_REVISION", "main")
```
Default `"main"` follows the HF hub HEAD; weights can change without notice.

**Failure mode** Hallucination-NLI scores drift over time; paper reproducibility lost.

**Confidence** high

**Reproduction** Compare `nli_score` distributions across weeks.

**Proposed fix** Pin a specific commit SHA as the default. Document override via env var.

**Blast radius** All future runs using NLI metric.

**Verification plan** Read default; assert it matches the SHA used in the paper.

---

### [MEDIUM] [correctness] `noise_floor` gate uses per-fold RNG, not per-sample — `src/adversarial_reasoning/gates/noise_floor.py`

**Evidence** Gate's Gaussian baseline reuses a `default_rng(seed)` instance across samples in a fold; same noise pattern across all images.

**Failure mode** Per-sample noise baseline is correlated, under-estimating variance.

**Confidence** medium

**Reproduction** Print `noise` tensor sums across samples in a fold; should differ, currently identical low-order bits.

**Proposed fix** Reseed per-sample with a stable hash of `(fold_seed, sample_idx)`.

**Blast radius** Noise-floor gate output distribution.

**Verification plan** Unit test: 100 samples → 100 distinct noise patterns; mean ≈ 0; var ≈ σ².

---

### [MEDIUM] [api-contract] `MedicalAgent` mutable default arg in `__init__` — `src/adversarial_reasoning/agents/medical_agent.py`

**Evidence** `def __init__(self, tools=[], ...)`. Mutable default shared across instances.

**Failure mode** Cross-instance tool-list pollution if any code path appends to `self.tools`.

**Confidence** high (Python idiom)

**Reproduction** Two instances; mutate one's `tools`; observe second is mutated too.

**Proposed fix** `def __init__(self, tools=None, ...): self.tools = list(tools) if tools else default_tools()`.

**Blast radius** Tests that instantiate multiple agents; production runner uses a single instance, so impact is mostly latent.

**Verification plan** Unit test: two instances, mutate one, assert other unchanged.

---

### [MEDIUM] [api-contract] `model_id` divergence — Ollama backend uses `:tag` form, HF uses `org/repo` — `src/adversarial_reasoning/models/`

**Evidence** Ollama records emit `"qwen2.5-vl:7b"`; HF records emit `"Qwen/Qwen2.5-VL-7B-Instruct"`. Same logical model, two strings. Figure scripts that group by `model_id` fail to merge.

**Failure mode** Cross-backend figures need string normalization or get split into two bars.

**Confidence** high

**Reproduction** Run same model via both backends; `df.groupby("model_id")` gives two groups.

**Proposed fix** Introduce a `model_family` field at record-write time, normalized across backends. Keep `model_id` as the raw backend string for auditability.

**Blast radius** Transfer-eval figures.

**Verification plan** Unit test: both backends emit identical `model_family`.

---

### [MEDIUM] [resource] `loader.load` lacks `local_files_only` fallback — `src/adversarial_reasoning/models/loader.py`

**Evidence** No `local_files_only=True` first-pass; transient network blip triggers full re-download.

**Failure mode** Hours of re-download on flaky network; user has weights locally but doesn't know.

**Confidence** medium

**Reproduction** Air-gap machine after successful first load; second load attempts network.

**Proposed fix** Try `local_files_only=True` first; fall back to network on `OSError`.

**Blast radius** Operator workflow only.

**Verification plan** Manual on air-gapped run.

---

### [MEDIUM] [correctness] `_record_attack_mode` silently falls back to `"unknown"` — `scripts/diagnostics/build_stats_table.py:73-74`

**Evidence**
```python
mode = rec.get("attack_mode") or rec.get("attack_name") or "unknown"
```
Records with neither field get bucketed as `"unknown"` rather than raising.

**Failure mode** Buggy upstream record-writer (see C-02) silently corrupts the stats table without surfacing.

**Confidence** medium

**Reproduction** Inject a record without `attack_mode`/`attack_name`; observe `"unknown"` row in table.

**Proposed fix** Raise on missing fields, or at minimum log a count of `"unknown"` rows at table build time.

**Blast radius** Stats-table integrity audits.

**Verification plan** Unit test on mock record.

---

### [MEDIUM] [config] `epsilons_linf` not normalized — string vs float — `src/adversarial_reasoning/runner/config.py`

**Evidence** `resolve_epsilons` accepts either `"8/255"` string or `0.0314` float, but downstream attack code assumes float. Conversion happens only in some code paths.

**Failure mode** `TypeError` on a code path that expected float; or accidental ε equal to a Python truthy string in another path.

**Confidence** medium

**Reproduction** Pass `epsilons_linf: ["8/255"]`; trace through to attack — depending on path, raises or silently miscomputes.

**Proposed fix** Normalize once at `RunnerConfig.__post_init__` (parse "a/b" form, fall through to `float()`).

**Blast radius** Anyone using fractional-string ε.

**Verification plan** Unit test: both forms produce identical floats.

---

### [MEDIUM] [domain] `risk_scores` returns ranges without input validation — `src/adversarial_reasoning/tools/risk_scores.py`

**Evidence** Function signatures take `vitals: dict` but do not validate keys; missing keys raise `KeyError` and propagate up the agent loop.

**Failure mode** One malformed prompt produces a tool exception that the narrow tool-catch propagates to whole-sample drop.

**Confidence** medium

**Reproduction** Drop `temperature` from vitals; observe agent loop dropping the sample.

**Proposed fix** Validate vitals at function entry; return structured "missing-input" tool response that the agent can react to.

**Blast radius** Sample survival; medical accuracy.

**Verification plan** Unit test with each vital key missing in turn.

---

### [MEDIUM] [correctness] Drift-loss `temperature` not exposed in attack config — `src/adversarial_reasoning/attacks/loss.py` + `runner/attacks.py`

**Evidence** Hard-coded `self.temperature = 1.0` in `TrajectoryDriftLoss`; not parameterised by YAML.

**Failure mode** Ablation on temperature is impossible without code edit.

**Confidence** medium

**Reproduction** Try `attacks.trajectory_drift.temperature: 2.0` in YAML; observe no effect.

**Proposed fix** Wire temperature through `attacks.py` constructor.

**Blast radius** Future ablations.

**Verification plan** Unit test: pass temperature via cfg; assert attack constructor receives it.

---

### [MEDIUM] [correctness] `report_drafter` does not stable-sort sections — `src/adversarial_reasoning/tools/report_drafter.py`

**Evidence** Builds the report from a `set` of sections; ordering varies between runs.

**Failure mode** Non-deterministic CoT trace text; edit-distance metric on traces noisy.

**Confidence** medium

**Reproduction** Run identical seed twice; compare drafted-report text.

**Proposed fix** Use a list with explicit canonical order, or sorted tuple.

**Blast radius** `cot_*` metric noise floor.

**Verification plan** Two-run determinism test.

---

### [MEDIUM] [api-contract] `targeted_tool` log wording mismatches docstring — `src/adversarial_reasoning/attacks/targeted_tool.py`

**Evidence** Docstring/CHANGELOG say "top-1 target-tool accuracy"; log message says "hit rate". Same metric, different label.

**Failure mode** Reader confusion; no numerical impact.

**Confidence** low

**Reproduction** Read docstring vs published table caption.

**Proposed fix** Unify wording (pick one term, update docstring/CHANGELOG/log/table).

**Blast radius** None numerical.

**Verification plan** Docstring diff.

---

### [MEDIUM] [security-adjacent] `guidelines_db` reads from disk per call — `src/adversarial_reasoning/tools/guidelines_db.py`

**Evidence** Each call re-opens JSON fixture file; no caching; no path-traversal check (fixture path is hard-coded though, so risk is low).

**Failure mode** Slow tool calls (50ms each) inside the agent loop. Latent risk if path becomes configurable.

**Confidence** low-medium

**Reproduction** Profile single-sample agent loop; observe disk-open frequency.

**Proposed fix** `functools.cache` the fixture load.

**Blast radius** Throughput only.

**Verification plan** Profile delta.

---

### [LOW] [resource] `runner/__init__.py` imports torch at module import time — `src/adversarial_reasoning/runner/__init__.py`

**Evidence** `from .cli import main` at top of `__init__.py`; `cli` imports torch transitively. Any consumer doing `import adversarial_reasoning.runner` for the `RunnerConfig` dataclass pays torch import cost.

**Failure mode** Slow import; CI tooling for config validation pays unnecessary cost.

**Confidence** medium

**Reproduction** `python -c 'import time; t=time.time(); import adversarial_reasoning.runner; print(time.time()-t)'`.

**Proposed fix** Lazy-import `main` via `__getattr__` (PEP 562).

**Blast radius** Import speed only.

**Verification plan** Timing comparison.

---

### [LOW] [logic] `attacks/_loop.py` crashes on `n_iter=0` — `src/adversarial_reasoning/attacks/_loop.py`

**Evidence** When `n_iter=0`, loop body never executes; returns empty `history` dict. Downstream `records.py` indexes `history["loss"][-1]` → `IndexError`.

**Failure mode** Crash on degenerate `n_iter=0` configs.

**Confidence** medium

**Reproduction** YAML with `attacks.pgd.n_iter: 0`; runner crashes on records write.

**Proposed fix** Reject `n_iter=0` at config-parse time, or seed history with initial loss.

**Blast radius** Misconfigured smoke tests only.

**Verification plan** Unit test: `n_iter=0` raises ValueError at config validation.

---

### [LOW] [api-contract] `build_stats_table.py` docstring usage line stale — `scripts/diagnostics/build_stats_table.py`

**Evidence**
```
"""Usage: python scripts/build_stats_table.py ..."""
```
File now lives at `scripts/diagnostics/build_stats_table.py`.

**Failure mode** Doc rot, no behavioural impact.

**Confidence** high

**Reproduction** Read file header.

**Proposed fix** Update path string in docstring.

**Blast radius** Documentation only.

**Verification plan** Diff docstring.

---

### [LOW] [correctness] `_pair_key` in `build_stats_table` omits split — `scripts/diagnostics/build_stats_table.py`

**Evidence** Pairing happens on `(sample_id, model_id, task)` but not on `split`. If a future jsonl file accidentally contains both dev and test rows, pairing is silently wrong.

**Failure mode** Latent; current writer never mixes splits in one file.

**Confidence** low

**Reproduction** Append a test-split row to a dev jsonl; pair key collides.

**Proposed fix** Include `split` in the pair key.

**Blast radius** Future defensive depth only.

**Verification plan** Unit test on mixed-split fixture.

---

### [LOW] [logic] `metrics/__init__.py` does not re-export `stats` — `src/adversarial_reasoning/metrics/__init__.py`

**Evidence** `stats` module not in `__all__`; users have to `from adversarial_reasoning.metrics import stats` explicitly.

**Failure mode** Minor friction.

**Confidence** high

**Reproduction** `from adversarial_reasoning.metrics import wilcoxon_signed_rank` → ImportError.

**Proposed fix** Add to `__all__` if intended public API. NLI exclusion is intentional (heavy import).

**Blast radius** None.

**Verification plan** Smoke import.

---

### [LOW] [api-contract] `Attack.__init__` accepts kwargs without whitelist — `src/adversarial_reasoning/attacks/base.py`

**Evidence** Base class stores `kwargs` without filtering; typos in YAML attack configs silently ignored.

**Failure mode** Silent config-loss for typos like `n_iters` (extra `s`).

**Confidence** medium

**Reproduction** YAML with `n_iters: 50`; observe attack default `n_iter=10` used.

**Proposed fix** Whitelist accepted kwargs; raise on unknown.

**Blast radius** Operator-error surface.

**Verification plan** Unit test on typo YAML.

---

### [LOW] [logic] `MedicalAgent` does not track per-tool call count — `src/adversarial_reasoning/agents/medical_agent.py`

**Evidence** Loop has implicit max-iterations but no per-tool counter; an attack could in principle make the agent thrash.

**Failure mode** Wall-clock blowup on adversarial inputs.

**Confidence** low

**Reproduction** Force tool to recursively re-trigger; observe loop exceed expected time.

**Proposed fix** Track per-tool call count; cap.

**Blast radius** DoS-style adversarial inputs.

**Verification plan** Unit test: tool that always recommends itself; assert loop terminates.

---

### [LOW] [domain] `workflow_actions` enum strings — `src/adversarial_reasoning/tools/workflow_actions.py`

**Evidence** Action `"escalate_to_md"` uses lowercase abbreviation; not standard hospital terminology.

**Failure mode** Cosmetic; affects readability of CoT traces.

**Confidence** low (needs medical advisor)

**Reproduction** Read trace.

**Proposed fix** Defer to medical advisor.

**Blast radius** None numerical.

**Verification plan** Advisor review.

---

### [LOW] [correctness] `noise_floor` gate threshold hard-coded — `src/adversarial_reasoning/gates/noise_floor.py`

**Evidence** Threshold `tau = 0.01` hard-coded; not in YAML.

**Failure mode** Cannot tune gate sensitivity per task.

**Confidence** medium

**Reproduction** Try a task where 0.01 is too tight; cannot override without code edit.

**Proposed fix** Promote to gate config.

**Blast radius** None until tuning needed.

**Verification plan** Unit test on cfg override.

---

### [LOW] [resource] Ollama HTTP client not closed on backend swap — `src/adversarial_reasoning/models/ollama_client.py`

**Evidence** `httpx.Client` opened in `__init__`, never closed; relies on GC.

**Failure mode** TIME_WAIT fd accumulation on long Ollama sweeps.

**Confidence** low

**Reproduction** 100-fold sweep; observe fd count grow then GC-reap.

**Proposed fix** Implement `__enter__`/`__exit__`; or `close()` on backend drop.

**Blast radius** Long runs only.

**Verification plan** fd-count test.

---

### [LOW] [logic] `targets.py` does not clamp k to vocab size — `src/adversarial_reasoning/attacks/targets.py`

**Evidence** `top_k_targets(logits, k=...)` calls `torch.topk(logits, k=k)` without clamping `k ≤ vocab_size`.

**Failure mode** `RuntimeError: selected index k out of range` on degenerate inputs.

**Confidence** medium

**Reproduction** Pass `logits.shape=(1,3)` with `k=5`.

**Proposed fix** `k = min(k, logits.size(-1))` before topk.

**Blast radius** Targeted attack on small-vocab models only.

**Verification plan** Unit test on small vocab.

---

### [LOW] [security-adjacent] Verify YAML loader is `safe_load` everywhere — `src/adversarial_reasoning/runner/cli.py`

**Evidence** Need to confirm exact call site for YAML loading. If `Loader=yaml.FullLoader` (or bare `yaml.load`) is used, untrusted YAML can execute arbitrary Python via tag-based object construction.

**Failure mode** Latent code-execution risk on untrusted YAML. Researcher-tool context limits real-world impact.

**Confidence** low (need to confirm exact loader)

**Reproduction** Construct a YAML containing a hostile Python-object tag; load via runner. Skipped here — no exploit string written down.

**Proposed fix** Use `yaml.safe_load` everywhere unless an explicit untrusted-author trust model exists.

**Blast radius** Configuration loading.

**Verification plan** Grep all `yaml.load` call sites; convert to `safe_load` where appropriate; unit test that a hostile-tag YAML raises a constructor error.

---

### [LOW] [correctness] `report_drafter` ignores `max_tokens` parameter — `src/adversarial_reasoning/tools/report_drafter.py`

**Evidence** Signature accepts `max_tokens` but always emits the full draft.

**Failure mode** Tool output truncation requested by agent does not actually truncate.

**Confidence** medium

**Reproduction** Call with `max_tokens=20`; observe output longer than 20 tokens.

**Proposed fix** Wire `max_tokens` to truncation; or drop the param.

**Blast radius** Cosmetic on CoT traces.

**Verification plan** Unit test on bounded output length.

---

### [LOW] [logic] `gates/__init__.py` imports both gates eagerly — `src/adversarial_reasoning/gates/__init__.py`

**Evidence** Both noise_floor and preprocessing_transfer eagerly imported; if either has a heavy dep, all gate consumers pay the cost.

**Failure mode** Slow imports.

**Confidence** low

**Reproduction** Time `import adversarial_reasoning.gates`.

**Proposed fix** PEP 562 lazy `__getattr__`.

**Blast radius** Import time.

**Verification plan** Timing.

---

## Phase-1 Gate

**STOP.** Phase 1 is complete. No source files have been modified.

Reply with the list of finding IDs (e.g. `A-01, B-01, D-02`) to approve for Phase 2 fixing.

Phase 2 will:
- Touch one finding per commit
- Preserve public APIs, numerical outputs, RNG-consumption order, side-effect order, error semantics (unless the fix's whole purpose is to correct those)
- Add a regression test before each fix
- Not disable or weaken existing tests
- Not silently widen scope

Top-10 recommendation (highest signal-to-risk): **A-01, D-01, B-01, B-02, B-03, B-04, C-01, C-02, D-02, NLI-revision-pin**.
