# AGENTS.md

## Goal
- The author is learning: the goal is for them to reproduce the paper and understand minimax Q-learning, not for you to write everything.

## Rules
- Report any credential (password, token, key) immediately; never commit one.
- Don't write or change code, notes or docs unless the author explicitly asks.
- Don't change the author's wording or code unless asked; you may fix typos and grammar, but report each fix.
- No AI attribution unless the author asks for it.
- Check every fact against a source you have read, and give its URL.

## Before each task
- Check that the existing code and docs match the request and what you know, and report any inconsistency first.
- Keep the code and the notes each consistent: follow their existing conventions (naming, structure, style).
- If something is not consistent, report it and suggest a fix.

## Paper, notes and code
- Document every difference between the paper, the notes and the code.

## Code style
- Follow Python coding standards and conventions whenever that makes sense.
- Type-hint everything (mypy must pass).
- Function and method names start with a verb, unless they are properties.
- Docstrings: Google style, imperative summary; explain why, not every statement.
- Log only the start of important steps and their results.
- Tests should only test our code, not libraries.
- Commit messages: imperative summary (e.g. "Add …", "Fix …").
