# sunforge

Generate a personal **sun repo**: a static proof-of-search museum for one person/corpus.

The repo has one job:

1. Load dated public-safe documents.
2. Embed them with TF-IDF.
3. Project the document terrain with UMAP.
4. Cluster the terrain into visitable planets.
5. Emit quote-backed artifacts as proof-of-search receipts.
6. Optionally register the created sun repo as an issue in a root galaxy repo.

Not a reputation oracle. A receipt machine. The distinction is where the bodies are usually buried.

## Quick start

```bash
pip install -e .[test]
python -m pytest -q

sunforge build examples/plus3happiness.jsonl --user @Plus3Happiness --out /tmp/sun-plus3happiness
```

Serve the generated repo:

```bash
cd /tmp/sun-plus3happiness
python3 -m http.server 8899
```

## Input JSONL

Each line:

```json
{"id":"post-1","text":"...", "timestamp":"2026-06-22T12:00:00Z", "url":"https://..."}
```

Only public-safe material belongs in generated sun repos. Private archives stay private unless explicitly exported.

## Galaxy registration

After a sun repo exists on GitHub, register it in the root galaxy repo:

```bash
sunforge register \
  --root-repo leo-guinan/solar-galaxy-registry \
  --sun-repo https://github.com/leo-guinan/sun-plus3happiness \
  --user @Plus3Happiness \
  --manifest /tmp/sun-plus3happiness/sun.json
```

This creates a GitHub issue. The issue is the broadcast: "this sun exists; here is its receipt manifest." Small, public, losable.
