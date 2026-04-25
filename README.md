# Twitter Virality Prediction Pipeline

Predict tweet viral potential using Ridge Regression trained on 7,138 tweets across a balanced engagement distribution (0 to 77M views).

## Quick Start

```bash
# Score a tweet
python3 predict_virality.py "Your tweet text here" -f 5000 --verified

# Compact output
python3 predict_virality.py --score "GPT-5 changes everything" -f 10000

# Batch score from JSON file
python3 predict_virality.py --from-json tweets.json
```

## Installation

```bash
pip install -r requirements.txt
```

## Models

- **v2.0 (balanced):** `models/virality_model_balanced.json` — trained on 7,138 tweets, valid for ALL account sizes, CV R²=0.516
- **v1.0 (viral-only):** `models/virality_model_v3.json` — trained on 400 viral tweets, legacy reference, CV R²=0.297

## Python API

```python
import sys; sys.path.insert(0, '/path/to/pipeline')
from predict_virality import ViralityPredictor

p = ViralityPredictor()
result = p.score(
    text="Just shipped an n8n workflow for AI agent orchestration",
    author_followers=5000,
    author_blue_verified=True,
    created_at="Thu Apr 24 18:00:00 +0000 2026",
    is_reply=False,
    is_quote=False,
)
print(result['predicted_views_fmt'], result['tier'], result['score'])
# => 146 MINIMAL 32.8/100
```

## Prediction Accuracy

| Views Range | Within 5x | Median Error | Notes |
|---|---|---|---|
| < 100 | 13% | 1.54x | Well calibrated |
| 100 – 1K | 46% | 1.26x | Slight under-prediction |
| 1K – 10K | 47% | 1.15x | Directionally correct |
| 10K – 100K | 55% | 0.65x | Gets fuzzy here |
| 100K+ | ~63% | ~0.50x | Use signal directionally |

**Overall:** 62% of predictions within 5x actual views. CV R² = 0.516 ± 0.024.

## Top Virality Signals (v2.0 balanced model)

| Coef | Feature | Effect |
|---|---|---|
| +2.59 | `is_quote` | Quote tweets boost reach significantly |
| +1.53 | `is_original` | Non-reply tweets perform best |
| +0.85 | `has_thread` | Thread-formatted tweets get more engagement |
| +0.85 | `has_llm` | LLM/AI keywords attract clicks |
| +0.84 | `has_mention` | @mentions boost engagement |
| +0.73 | `is_weekend` | Sat/Sun ~2x more engagement |
| +0.34 | `verified` | X Premium ~1.4x boost |
| -0.54 | `has_hashtag` | Overusing hashtags hurts |
| -1.01 | `has_workflow` | Niche penalty — automation content |

## Dataset

- `data/balanced_tweets_normalized.json` — 6,853 normalized tweets with full metadata
- Google Sheets (all public):
  - [Balanced Dataset (794 rows)](https://docs.google.com/spreadsheets/d/1ZQyQ5nQ_uL5YfiFKhSzz3wCBde-90MFozC0fTkNfMIc)
  - [Pipeline A — Niche (200 tweets)](https://docs.google.com/spreadsheets/d/1D4gIdX6lpF3u0w8imlGMMH7k_KPZK2UFwywAGSgZXx0)
  - [Pipeline B — Aspirational (200 tweets)](https://docs.google.com/spreadsheets/d/1VSetbIwdHxsgtHZHgwjymLUq9JiHvGPIHugEZcftqzo)

## Best Posting Strategy

- **Day:** Saturday/Sunday (weekend ~2x weekday engagement)
- **Times:** 20:00-22:00 UTC (US evening) or 14:00-15:00 UTC (US morning)
- **Format:** Original tweet (not reply), with @mentions, thread-format preferred
- **Keywords:** Weave in LLM/AI terms even in automation posts
- **Mentions:** ≤2 | **Hashtags:** ≤1

## Niche

Trained specifically for the AI automation niche (n8n, Zapier, Make, LangGraph, AI agents, workflow orchestration). Audience: indie hackers, SaaS founders, agencies, ops/revops teams.

## License

MIT
