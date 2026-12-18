# Benchmarking

Use:

```bash
uv run python scripts/benchmark_pipeline.py --input tests/fixtures/benchmark --warmup-runs 3 --runs 20
```

Benchmarks should report latency honestly and must not claim production accuracy from
synthetic fixtures.
