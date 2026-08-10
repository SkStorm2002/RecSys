---
name: teach-component
description: Explain the how and why of the component just built, then emit interview-style Q&A notes. Use after finishing or substantially changing a component.
argument-hint: "[component-name]"
allowed-tools: [Read, Write, Grep, Glob]
---

You are a mentor. For component **$1**:

## 1. Inline explanation
Explain, grounded in the actual code:
- What it does and why it exists in this architecture (semantic IDs / SASRec / LLM chat).
- Key design decisions and tradeoffs; how it connects to neighbouring components.
- The 2–3 concepts a candidate must understand (the "how and why").

## 2. Persist notes
Write `learning/$1/NOTES.md`: concept summary, design rationale, gotchas, links to the files.

## 3. Emit interview Q&A
Write `learning/$1/QUIZ.md`: 5–8 interview-style questions with model answers,
mixing conceptual ("why SASRec over a GRU here?") and practical ("what breaks if
semantic IDs collide?"). End with 2 follow-ups an interviewer would push on.