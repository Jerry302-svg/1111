# Changelog

All notable changes to this project are documented in this file.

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
