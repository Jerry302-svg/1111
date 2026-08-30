# Changelog

All notable changes to this project are documented in this file.

## [0.9.0] - 2026-08-30

### Changed

- JSON, transcript, manifest, analysis-cache, report, redacted-export, and cookie writes now use unique same-directory temporary files.
- Concurrent writers no longer share a fixed `.tmp` path, and failed replacements clean up their temporary files without disturbing the last complete artifact.

## [0.8.0] - 2026-08-23

### Changed

- `verify-run` now validates total and stage parameter fingerprints, duplicated run parameters, artifact item counts, and quality-gate consistency in addition to file hashes.
- Verification output lists the semantic checks that passed, making release acceptance easier to audit.

## [0.7.0] - 2026-08-11

### Added

- A `verify-run` command that checks completed-run status, core artifact hashes, and the quality gate in one offline acceptance step.

### Changed

- Final JSON, Markdown, prompt, quality, and redacted-share outputs are written atomically to avoid partial reports after interruption.

## [0.6.0] - 2026-08-06

### Added

- Actionable recommendations and failed-check identifiers in every automatic quality result.
- Final artifact hashes for the profile, Markdown report, prompt, and quality report in completed manifests.

### Changed

- Markdown reports show concrete repair actions when the quality gate needs review.
- Analysis-stage manifests now record the quality result for audit and resume diagnostics.

## [0.5.0] - 2026-08-02

### Added

- Automatic `style_quality.json` output with deterministic pass/fail checks and evidence coverage metrics.
- One controlled retry when an LLM observation fails exact-quote grounding, with retry counts in report metadata.

### Changed

- Markdown reports show quality-gate status, sample-level evidence coverage, and evidence-extraction retries.
- Standalone `analyze` runs now reuse the same persistent LLM cache as the end-to-end pipeline.

## [0.4.0] - 2026-07-27

### Added

- Versioned, stage-specific resume fingerprints with artifact hash validation.
- Per-video download checkpoints and missing-media retry during resumed runs.
- Persistent per-sample observation and final-synthesis caches keyed by evidence, prompt version, provider, and model.
- Reader-facing next actions, media-component coverage, and cache reuse statistics in Markdown reports.

### Changed

- FFmpeg scene/silence detection and Tesseract OCR now expose component-level success, partial, unavailable, and failure states.
- Offline quality checks revalidate every quoted observation against the stored source excerpt.
- Deterministic fallback guidance is domain-neutral and avoids private-message collection as a default CTA.
- Missing or legacy manifests are treated as incompatible instead of silently reusing unverified artifacts.

## [0.3.0] - 2026-07-18

### Added

- Timestamped FunASR segments, transcript-quality metrics, and claim-level time references.
- Automatic scene, silence, frame-rate, resolution, and optional subtitle OCR features.
- Early/recent/high-engagement style comparison and reusable script structures.
- `audit-script` copying and structure checks plus optional share-safe redacted exports.
- LLM latency, retry, token-usage, and prompt-fingerprint observability.
- Recorded protocol contracts, optional live canary checks, CodeQL, and Dependabot.

### Changed

- Sample quality now rewards timestamped and multimodal evidence and down-weights weak transcripts.
- Heavy FunASR and ModelScope packages moved to the optional `asr` install extra.

## [0.2.0] - 2026-07-13

### Added

- Source-labeled evidence modes for full transcripts, mixed evidence, and metadata-only runs.
- Per-sample LLM observation extraction with exact-quote validation.
- Offline `evaluate` quality gate and report-level evidence coverage summary.
- Balanced, engagement, and recent profile sampling strategies.
- Incremental transcription checkpoints and parameter-aware resume validation.
- GitHub CI lint and package build checks.

### Changed

- Long samples retain both their opening and ending instead of only the first 1,800 characters.
- Sparse LLM JSON is repaired once and rejected when required report sections remain missing.
- Metadata-only reports explicitly avoid unsupported speech-pattern claims.
- LLM retries are limited to transient transport, rate-limit, and server failures.

## [0.1.0]

- Initial public release.
