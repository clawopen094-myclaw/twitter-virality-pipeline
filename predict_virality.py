#!/usr/bin/env python3
"""
Twitter Virality Prediction Pipeline v2.0 — BALANCED EDITION
============================================================
Trained on 7,138 tweets with continuous engagement distribution (0 to 77M views).
Model: Ridge Regression on log(views) | CV R²: 0.516 ± 0.024

Key improvement over v1:
  - v1 (viral-only): CV R² = 0.297 ± 0.263, 67% within 5x, but only valid for viral tweets
  - v2 (balanced):   CV R² = 0.516 ± 0.024, 62% within 5x, VALID FOR ALL ACCOUNTS

Accuracy by follower tier (v2 balanced model):
  - < 1K followers:  median 1.54x (well calibrated)
  - 1K-10K followers: median 0.70x (slightly under-predicts)
  - 10K-100K followers: median 0.09x (hard zone - use as relative guide)
  - 100K+ followers: best to use model directionally only

Usage:
    python3 predict_virality.py "Your tweet text" -f 5000 --verified
    python3 predict_virality.py --score "GPT-5 changes everything" -f 10000
    python3 predict_virality.py --from-json batch_tweets.json
"""

import json, math, argparse, sys
from datetime import datetime
from typing import Optional, List, Dict, Any

# ─── BALANCED MODEL COEFFICIENTS (trained on 7138 tweets, CV R²=0.516) ───
FEATURES = [
    'log_fl', 'verified', 'hour_sin', 'hour_cos', 'day_sin', 'day_cos',
    'is_weekend', 'is_prime', 'is_late_night', 'is_original', 'is_quote',
    'has_workflow', 'has_ai_agent', 'has_llm', 'has_launch', 'has_opinion',
    'has_study', 'has_dev', 'text_len', 'word_count',
    'has_link', 'has_hashtag', 'has_mention', 'has_thread'
]

BETA = [
    0.4256,   # log_fl        — follower count (log)
    0.3388,   # verified      — X Premium blue check
    0.0,      # hour_sin      — placeholder (always 0 in trained model)
    0.0,      # hour_cos      — placeholder (always 0)
    0.5261,   # day_sin       — day of week (sin)
    0.011,    # day_cos       — day of week (cos)
    0.7331,   # is_weekend    — Saturday/Sunday
    0.3733,   # is_prime      — 20:00-22:00 UTC prime time
    0.1977,   # is_late_night — 01:00-03:00 UTC
    1.5307,   # is_original   — not a reply, not a quote
    2.5867,   # is_quote      — is a quote tweet
    -1.0100,  # has_workflow  — workflow/n8n/zapier/make.com (NICHE PENALTY)
    0.2069,   # has_ai_agent  — agent/agentic/autonomous/crewai/langchain
    0.8475,   # has_llm       — llm/gpt/claude/gemini/mistral/o1/o3
    0.2772,   # has_launch    — launch/release/new/introducing
    -0.0842,  # has_opinion   — hot take/opinion/struggle
    0.1618,   # has_study     — study/research/paper
    0.1587,   # has_dev       — api/code/github/vscode
    -0.0010,  # text_len      — character count
    0.0062,   # word_count    — word count
    0.0998,   # has_link      — contains URL
    -0.5420,  # has_hashtag   — contains # (penalized!)
    0.8404,   # has_mention   — contains @
    0.8535,   # has_thread    — contains newline
]

COMP_LABELS = FEATURES  # same names


class ViralityPredictor:
    """
    Score a tweet's viral potential using the BALANCED model (v2).
    
    Key differences from v1 (viral-only model):
      - Valid for ALL accounts (small and large)
      - Better calibrated for actual view counts
      - More conservative predictions for mega-viral tweets
    
    Returns:
      - predicted_views: int
      - predicted_views_fmt: str (e.g., "52K", "1.2M")
      - tier: MINIMAL/LOW/MEDIUM/HIGH/MEGA
      - score: float 0-100
      - confidence: high/medium/low
      - recommendations: list of actionable improvements
    """
    
    def __init__(self, beta: List[float] = BETA, features: List[str] = FEATURES):
        self.beta = beta
        self.features = features
        self.n = len(features)
        # Tier thresholds based on balanced model (log_views ranges 0.69 to 13.82)
        # Score = (log_pred - 0.69) / (13.82 - 0.69) * 100
        self.log_min = 0.69
        self.log_max = 13.82
    
    def _parse_dt(self, ts: str):
        for fmt in ["%a %b %d %H:%M:%S %z %Y", "%Y-%m-%dT%H:%M:%SZ"]:
            try: return datetime.strptime(ts, fmt)
            except: pass
        return None
    
    def _extract(self, text: str, followers: int, verified: bool,
                 created_at: Optional[str] = None,
                 is_reply: bool = False, is_quote: bool = False) -> List[float]:
        dt = self._parse_dt(created_at) if created_at else None
        hour = dt.hour if dt else 14
        day = dt.strftime('%a') if dt else 'Thu'
        day_idx = {'Mon':0,'Tue':1,'Wed':2,'Thu':3,'Fri':4,'Sat':5,'Sun':6}.get(day, 3)
        t_lower = text.lower()
        is_original = not is_reply and not is_quote
        
        return [
            math.log1p(followers),       # log_fl
            1 if verified else 0,          # verified
            math.sin(2*math.pi*hour/24),  # hour_sin
            math.cos(2*math.pi*hour/24),  # hour_cos
            math.sin(2*math.pi*day_idx/7),# day_sin
            math.cos(2*math.pi*day_idx/7),# day_cos
            1 if day in ('Sat','Sun') else 0,  # is_weekend
            1 if hour in [20,21,22] else 0,   # is_prime
            1 if hour in [1,2,3] else 0,      # is_late_night
            1 if is_original else 0,            # is_original
            1 if is_quote else 0,               # is_quote
            1 if any(k in t_lower for k in ['workflow','automation','n8n','zapier','make.com','pipeline']) else 0,  # has_workflow
            1 if any(k in t_lower for k in ['agent','agentic','multi-agent','autonomous','crewai','langchain','autogen']) else 0,  # has_ai_agent
            1 if any(k in t_lower for k in ['llm','gpt','claude','gemini','grok','mistral','o1','o3','gpt-']) else 0,  # has_llm
            1 if any(k in t_lower for k in ['launch','release','new','introducing','announce']) else 0,  # has_launch
            1 if any(k in t_lower for k in ['think','opinion','wrong','right','hot take','unpopular','disagree']) else 0,  # has_opinion
            1 if any(k in t_lower for k in ['study','research','paper','findings']) else 0,  # has_study
            1 if any(k in t_lower for k in ['api','code','cursor','replit','vscode','github']) else 0,  # has_dev
            len(text),                        # text_len
            len(text.split()),                # word_count
            1 if 'http' in t_lower else 0,   # has_link
            1 if '#' in text else 0,         # has_hashtag
            1 if '@' in text else 0,         # has_mention
            1 if '\n' in text else 0,       # has_thread
        ]
    
    def _fmt_views(self, v: float) -> str:
        v = max(0, v)
        if v >= 1_000_000: return f"{v/1_000_000:.1f}M"
        if v >= 1_000: return f"{v/1_000:.0f}K"
        return str(int(v))
    
    def score(self, text: str, author_followers: int,
              author_blue_verified: bool = False,
              created_at: Optional[str] = None,
              is_reply: bool = False, is_quote: bool = False) -> Dict[str, Any]:
        """
        Score a tweet's viral potential.
        
        Args:
            text: tweet text
            author_followers: author's follower count
            author_blue_verified: is author X Premium verified?
            created_at: tweet timestamp (optional, default: Thu 14:00 UTC)
            is_reply: is this a reply?
            is_quote: is this a quote tweet?
        
        Returns:
            dict with: predicted_views, predicted_views_fmt, tier, score,
                      confidence, helpful_factors, harmful_factors, recommendations
        """
        f = self._extract(text, author_followers, author_blue_verified,
                          created_at, is_reply, is_quote)
        pred_log = sum(f[j] * self.beta[j] for j in range(self.n))
        pred_views = math.expm1(max(0, pred_log))
        
        # Normalize score to 0-100
        score = min(100, max(0, (pred_log - self.log_min) / (self.log_max - self.log_min) * 100))
        
        if score >= 85: tier = 'MEGA'
        elif score >= 70: tier = 'HIGH'
        elif score >= 55: tier = 'MEDIUM'
        elif score >= 40: tier = 'LOW'
        else: tier = 'MINIMAL'
        
        # Confidence based on follower tier
        log_fl = math.log1p(author_followers)
        if author_followers < 1000:
            confidence = 'medium'  # balanced model well-calibrated for small accounts
        elif author_followers < 50000:
            confidence = 'medium-high'
        else:
            confidence = 'low'  # mega-accounts are inherently unpredictable
        
        # Component breakdown
        comps = {COMP_LABELS[j]: round(f[j] * self.beta[j], 3) for j in range(self.n) if f[j] != 0}
        helpful = dict(sorted(comps.items(), key=lambda x: x[1], reverse=True)[:5])
        harmful = dict(sorted(comps.items(), key=lambda x: x[1])[:3])
        
        # Recommendations
        recs = []
        if author_followers < 500:
            recs.append(f"Follower count ({author_followers:,}) is very low. Focus on engagement-first content first.")
        elif author_followers < 10000:
            recs.append(f"Follower count ({author_followers:,}) — balanced model predicts based on similar accounts.")
        if not author_blue_verified:
            recs.append("Get X Premium ($8/mo) for verified badge. Model shows ~1.4x reach boost.")
        if is_reply:
            recs.append("Replying limits reach. Post as original tweet for maximum distribution.")
        if is_quote:
            recs.append("Quote tweets have mixed results. Original tweets tend to perform better.")
        
        dt = self._parse_dt(created_at) if created_at else None
        hour = dt.hour if dt else None
        if hour and hour not in [20,21,22,1,2,3,14,15,18]:
            recs.append(f"Posting at {hour:02d}:00 UTC is suboptimal. Best: 14-15 UTC (US morning) or 18-22 UTC (US evening).")
        
        t_lower = text.lower()
        missing = []
        if not any(k in t_lower for k in ['llm','gpt','claude','gemini','agent','automation','workflow','n8n','zapier']):
            missing.append("AI/automation keywords")
        if len(text) < 50:
            missing.append("more content (tweets under 50 chars get less engagement)")
        if '#' in text and text.count('#') > 1:
            missing.append("fewer hashtags (1 max — hashtag overuse is penalized)")
        if text.count('@') > 2:
            missing.append("fewer @mentions (max 2)")
        
        if missing:
            recs.append(f"Adding {', '.join(missing)} could improve reach.")
        if not recs:
            recs.append("Good signal profile! Tweet has virality characteristics.")
        
        return {
            'predicted_views': int(pred_views),
            'predicted_views_fmt': self._fmt_views(pred_views),
            'tier': tier,
            'score': round(score, 1),
            'log_views': round(pred_log, 2),
            'confidence': confidence,
            'helpful_factors': helpful,
            'harmful_factors': harmful,
            'recommendations': recs,
        }
    
    def batch_score(self, tweets: List[Dict]) -> List[Dict]:
        """Score multiple tweets from dicts."""
        return [self.score(**{k: v for k, v in t.items() if k in [
            'text','author_followers','author_blue_verified','created_at','is_reply','is_quote'
        ]}) for t in tweets]


def print_report(result: Dict[str, Any], text: str = ""):
    tier_colors = {
        'MEGA': '\033[91m', 'HIGH': '\033[93m', 'MEDIUM': '\033[94m',
        'LOW': '\033[96m', 'MINIMAL': '\033[90m'
    }
    reset = '\033[0m'
    color = tier_colors.get(result['tier'], '')
    
    print(f"\n{'─'*60}")
    if text:
        print(f"  Tweet: {text[:80]}{'...' if len(text) > 80 else ''}")
    conf_emoji = {'high':'🟢','medium-high':'🟡','medium':'🟡','low':'🔴'}.get(result['confidence'],'')
    print(f"  {conf_emoji} Predicted: {color}{result['predicted_views_fmt']}{reset}  [{color}{result['tier']}{reset}]  Score: {result['score']}/100  Confidence: {result['confidence']}")
    print(f"  Log views: {result['log_views']}")
    
    if result['helpful_factors']:
        print(f"\n  ↑ Top helpful signals:")
        for k, v in list(result['helpful_factors'].items())[:4]:
            print(f"     {k:20s}: +{v:.3f}")
    
    if result['harmful_factors']:
        print(f"\n  ↓ Harmful signals:")
        for k, v in list(result['harmful_factors'].items())[:3]:
            print(f"     {k:20s}: {v:.3f}")
    
    if result['recommendations']:
        print(f"\n  💡 Recommendations:")
        for r in result['recommendations'][:3]:
            print(f"     • {r}")
    print(f"{'─'*60}\n")


# ─── CLI ─────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description='Twitter Virality Predictor v2 (BALANCED) — score tweets before posting',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python3 predict_virality.py "Just shipped n8n workflow automation for AI agents" -f 5000
  python3 predict_virality.py "GPT-5 is wild" --followers 10000 --verified
  python3 predict_virality.py --from-json batch_tweets.json
  python3 predict_virality.py --score "My tweet" -f 2000
        """
    )
    parser.add_argument('text', nargs='?', help='Tweet text to score')
    parser.add_argument('-f', '--followers', type=int, default=1000, help='Author follower count (default: 1000)')
    parser.add_argument('-v', '--verified', action='store_true', help='Author has X Premium (blue check)')
    parser.add_argument('-t', '--time', default=None, help='Tweet timestamp (format: "Thu Apr 24 18:00:00 +0000 2026")')
    parser.add_argument('-r', '--reply', action='store_true', help='This is a reply tweet')
    parser.add_argument('-q', '--quote', action='store_true', help='This is a quote tweet')
    parser.add_argument('--from-json', dest='json_file', type=str, help='Score tweets from a JSON file')
    parser.add_argument('--score', dest='score_only', action='store_true', help='Show compact score only')
    
    args = parser.parse_args()
    predictor = ViralityPredictor()
    
    if args.json_file:
        with open(args.json_file) as f:
            tweets = json.load(f)
        results = predictor.batch_score(tweets)
        for tweet, result in zip(tweets, results):
            if args.score_only:
                txt = tweet.get('text','')[:50]
                print(f"[{result['tier']:8s}] {result['predicted_views_fmt']:>8s} {result['score']:5.1f}/100 {result['confidence']:10s} | {txt}")
            else:
                print_report(result, tweet.get('text',''))
        return
    
    if not args.text:
        parser.print_help()
        return
    
    if not sys.stdin.isatty():
        lines = sys.stdin.read().strip().splitlines()
        for line in lines:
            result = predictor.score(line, args.followers, args.verified, args.time, args.reply, args.quote)
            if args.score_only:
                print(f"[{result['tier']:8s}] {result['predicted_views_fmt']:>8s} {result['score']:5.1f}/100")
            else:
                print_report(result, line)
        return
    
    result = predictor.score(
        text=args.text, author_followers=args.followers,
        author_blue_verified=args.verified, created_at=args.time,
        is_reply=args.reply, is_quote=args.quote,
    )
    
    if args.score_only:
        print(f"[{result['tier']:8s}] {result['predicted_views_fmt']:>8s} {result['score']:5.1f}/100 {result['confidence']}")
    else:
        print_report(result, args.text)


if __name__ == '__main__':
    main()
