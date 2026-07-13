# Quality Evaluation

Use sanitized inputs only. Never commit cookies, API keys, downloaded media, or raw private account data.

For a model regression run, generate the same profile three times with identical parameters and separate output directories. Then run:

```bash
python -m douyin_style_profiler evaluate --input <output>/style_profile.json
```

Release acceptance criteria:

- all required report fields are present;
- every stored observation contains an exact source quote;
- metadata-only runs contain no unsupported speech-pattern claims;
- all three runs pass the offline quality gate;
- a stopped transcription run resumes without repeating successful items.

`examples/transcripts.json` is the public, sanitized transcript fixture used for repeatable model checks.
