---
description: Re-read the spec and reconcile drift before building
argument-hint: [component-name]
allowed-tools: Read, Bash(git log:*)
---
Re-read @docs/PROBLEM_STATEMENT.md, @docs/BUILD_NOTES.md, and @docs/CHANGELOG.md.

Recent commits: !`git log --oneline -10`

Then:
1. Summarize what changed in the spec/build notes since the last CHANGELOG entry.
2. List any components now out of sync with the current spec.
3. Propose the plan for $ARGUMENTS. Do NOT edit yet — wait for approval.