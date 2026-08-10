"""Design tokens and the single CSS injection point.

Everything visual is defined here as a CSS custom property, and components refer
to the property rather than to a literal. That is what makes a colour change one
edit instead of a grep.

Two rules this file exists to enforce:

  1. **Lane colour is semantic, not decorative.** Each lane keeps the same accent
     everywhere it appears — card border, header, latency chip, research table.
     A reader learns "violet = the generative model" once and it holds.
  2. **Both themes, always.** Streamlit ships light and dark and the user can flip
     at any time, so every token is defined for both. Nothing is hard-coded to a
     background that might not be there.
"""

from __future__ import annotations

from recsys.contracts import LaneId

# ---------------------------------------------------------------------------
# Lane identity — the one mapping the whole UI reads from
# ---------------------------------------------------------------------------

#: lane -> (css variable stem, emoji). The stem resolves to --rs-lane-<stem>.
LANE_STYLE: dict[LaneId, tuple[str, str]] = {
    LaneId.SID_LLM: ("primary", "✦"),
    LaneId.SASREC: ("baseline", "◆"),
    LaneId.POPULARITY: ("floor", "▲"),
    LaneId.RETRIEVAL: ("fast", "⌁"),
}


def lane_var(lane: LaneId) -> str:
    """The CSS variable holding this lane's accent colour."""
    return f"var(--rs-lane-{LANE_STYLE[lane][0]})"


def lane_glyph(lane: LaneId) -> str:
    return LANE_STYLE[lane][1]


# ---------------------------------------------------------------------------
# The stylesheet
# ---------------------------------------------------------------------------

CSS = """
<style>
/* ============================ tokens ================================== */
:root {
  /* surfaces */
  --rs-card:        rgba(255,255,255,0.035);
  --rs-card-hover:  rgba(255,255,255,0.06);
  --rs-border:      rgba(255,255,255,0.11);
  --rs-border-soft: rgba(255,255,255,0.06);
  --rs-text:        rgba(255,255,255,0.92);
  --rs-muted:       rgba(255,255,255,0.55);
  --rs-faint:       rgba(255,255,255,0.34);

  /* lane identity — semantic, never decorative */
  --rs-lane-primary:  #8b7cff;   /* SID-LLM   */
  --rs-lane-baseline: #22d3ee;   /* SASRec    */
  --rs-lane-floor:    #fbbf24;   /* popularity*/
  --rs-lane-fast:     #94a3b8;   /* retrieval */

  /* status */
  --rs-good:  #34d399;
  --rs-warn:  #fbbf24;
  --rs-bad:   #f87171;

  /* scale */
  --rs-r-sm: 8px;
  --rs-r-md: 12px;
  --rs-r-lg: 16px;
  --rs-mono: ui-monospace, SFMono-Regular, "SF Mono", Menlo, Consolas, monospace;
}

@media (prefers-color-scheme: light) {
  :root {
    --rs-card:        rgba(0,0,0,0.022);
    --rs-card-hover:  rgba(0,0,0,0.045);
    --rs-border:      rgba(0,0,0,0.12);
    --rs-border-soft: rgba(0,0,0,0.06);
    --rs-text:        rgba(0,0,0,0.88);
    --rs-muted:       rgba(0,0,0,0.55);
    --rs-faint:       rgba(0,0,0,0.36);
    --rs-lane-primary:  #6d5ae0;
    --rs-lane-baseline: #0891b2;
    --rs-lane-floor:    #b45309;
    --rs-lane-fast:     #64748b;
  }
}

/* Streamlit's own toggle wins over the OS preference in both directions. */
:root[data-theme="dark"]  { color-scheme: dark;  }
:root[data-theme="light"] { color-scheme: light; }

/* ============================ layout ================================== */
.block-container { padding-top: 2rem; padding-bottom: 4rem; max-width: 1500px; }
hr { margin: 1rem 0; opacity: .12; }

/* ============================ brand =================================== */
.rs-brand {
  font-size: 1.85rem; font-weight: 800; letter-spacing: -0.025em; line-height: 1.15;
  background: linear-gradient(92deg, var(--rs-lane-primary), var(--rs-lane-baseline));
  -webkit-background-clip: text; background-clip: text;
  -webkit-text-fill-color: transparent;
}
.rs-brand-sub { color: var(--rs-muted); font-size: .87rem; margin-top: .15rem; }

.rs-eyebrow {
  font-size: .7rem; letter-spacing: .1em; text-transform: uppercase;
  font-weight: 700; color: var(--rs-faint); margin-bottom: .2rem;
}

/* ============================ cards =================================== */
.rs-card {
  position: relative;
  border: 1px solid var(--rs-border);
  border-left: 3px solid var(--rs-lane-accent, var(--rs-border));
  border-radius: var(--rs-r-md);
  background: var(--rs-card);
  padding: .7rem .85rem .6rem;
  margin-bottom: .5rem;
  transition: background .15s ease, border-color .15s ease;
}
.rs-card:hover { background: var(--rs-card-hover); }

.rs-card-head { display: flex; align-items: flex-start; gap: .5rem; }

.rs-rank {
  flex: 0 0 auto;
  min-width: 1.5rem; height: 1.5rem; line-height: 1.5rem;
  text-align: center; border-radius: var(--rs-r-sm);
  font-size: .72rem; font-weight: 700; font-family: var(--rs-mono);
  color: #fff; background: var(--rs-lane-accent, var(--rs-faint));
}

.rs-title {
  font-weight: 600; font-size: .92rem; line-height: 1.3; color: var(--rs-text);
  overflow-wrap: anywhere;
}
.rs-score {
  margin-left: auto; flex: 0 0 auto;
  font-family: var(--rs-mono); font-size: .7rem; color: var(--rs-faint);
  padding-top: .12rem;
}

.rs-why {
  font-size: .765rem; line-height: 1.45; color: var(--rs-muted);
  margin-top: .45rem; padding-top: .45rem;
  border-top: 1px dashed var(--rs-border-soft);
}
.rs-why-generic { color: var(--rs-faint); font-style: italic; }

/* day-zero: injected after training, zero interactions */
.rs-dayzero {
  display: inline-block; margin-left: .35rem; vertical-align: middle;
  font-size: .6rem; font-weight: 700; letter-spacing: .06em;
  padding: .08rem .35rem; border-radius: 999px;
  color: #052e1a; background: var(--rs-good);
}

/* ============================ chips =================================== */
.rs-chips { margin-top: .4rem; display: flex; flex-wrap: wrap; gap: .25rem; }
.rs-chip {
  display: inline-flex; align-items: center; gap: .22rem;
  padding: .11rem .45rem; border-radius: 999px;
  font-size: .67rem; line-height: 1.5;
  border: 1px solid var(--rs-border-soft); color: var(--rs-muted);
  white-space: nowrap; max-width: 100%; overflow: hidden; text-overflow: ellipsis;
}
.rs-chip-genre    { background: rgba(139,124,255,.13); border-color: rgba(139,124,255,.34); }
.rs-chip-platform { background: rgba(34,211,238,.11);  border-color: rgba(34,211,238,.30); }
.rs-chip-sid      { font-family: var(--rs-mono); color: var(--rs-faint); }
.rs-chip-prefix   { background: rgba(139,124,255,.20); border-color: rgba(139,124,255,.45);
                    font-family: var(--rs-mono); color: var(--rs-text); font-weight: 600; }
.rs-chip-library  { background: rgba(52,211,153,.12);  border-color: rgba(52,211,153,.32); }
.rs-chip-rag      { background: rgba(251,191,36,.12);  border-color: rgba(251,191,36,.32); }

/* ============================ lanes =================================== */
.rs-lane {
  border: 1px solid var(--rs-border); border-top: 3px solid var(--rs-lane-accent);
  border-radius: var(--rs-r-md); background: var(--rs-card);
  padding: .6rem .75rem; margin-bottom: .7rem;
}
.rs-lane-name {
  font-weight: 700; font-size: .9rem; color: var(--rs-text);
  display: flex; align-items: center; gap: .4rem;
}
.rs-lane-glyph { color: var(--rs-lane-accent); font-size: .95rem; }
.rs-lane-sub   { font-size: .71rem; color: var(--rs-faint); margin-top: .15rem; line-height: 1.4; }
.rs-lane-stat  {
  font-family: var(--rs-mono); font-size: .68rem; color: var(--rs-muted); margin-top: .35rem;
}

.rs-lane-empty {
  border: 1px dashed var(--rs-border); border-radius: var(--rs-r-md);
  padding: 1.1rem .9rem; text-align: center;
  color: var(--rs-faint); font-size: .78rem; line-height: 1.5;
}

/* ============================ banners ================================= */
.rs-banner {
  border-radius: var(--rs-r-md); padding: .65rem .85rem; margin-bottom: .9rem;
  font-size: .79rem; line-height: 1.5;
  border: 1px solid var(--rs-banner-br); background: var(--rs-banner-bg);
  color: var(--rs-text);
}
.rs-banner-warn { --rs-banner-br: rgba(251,191,36,.45); --rs-banner-bg: rgba(251,191,36,.10); }
.rs-banner-info { --rs-banner-br: var(--rs-border);     --rs-banner-bg: var(--rs-card);      }
.rs-banner-bad  { --rs-banner-br: rgba(248,113,113,.45);--rs-banner-bg: rgba(248,113,113,.10);}
.rs-banner b { font-weight: 700; }

/* ============================ stat strip ============================== */
.rs-stats { display: flex; flex-wrap: wrap; gap: .45rem; margin: .2rem 0 .8rem; }
.rs-stat {
  border: 1px solid var(--rs-border-soft); border-radius: var(--rs-r-sm);
  background: var(--rs-card); padding: .35rem .6rem; min-width: 92px;
}
.rs-stat-k { font-size: .63rem; letter-spacing: .05em; text-transform: uppercase;
             color: var(--rs-faint); }
.rs-stat-v { font-size: .95rem; font-weight: 700; font-family: var(--rs-mono);
             color: var(--rs-text); line-height: 1.35; }
.rs-stat-v small { font-size: .68rem; font-weight: 500; color: var(--rs-muted); }

/* ============================ widgets ================================= */
.stButton > button { border-radius: var(--rs-r-sm); font-size: .8rem; }
div[data-testid="stMetricValue"] { font-size: 1.3rem; }
</style>
"""


def inject() -> None:
    """Call once per page render, before anything else draws."""
    import streamlit as st

    st.markdown(CSS, unsafe_allow_html=True)
