# LLM PyTorch Fundamentals Session

Standalone repo for a 1-hour PyTorch fundamentals review tailored toward LLMs.

Main file:
- `00_pytorch_fundamentals_1hr.py`

What is included:
- `# %%`-celled walkthrough for VS Code / Jupyter-style execution
- `uv` project with a local `.venv`
- optional `pyreplab` support for agent-driven stepping with Copilot CLI or similar tools

## Setup

```bash
uv sync --all-groups
source .venv/bin/activate
python 00_pytorch_fundamentals_1hr.py
```

For VS Code, use `.venv/bin/python`.

On this machine, that resolves to:

```text
/Users/zhiminzou/RedwoodLearning/llm-pytorch-fundamentals-session/.venv/bin/python
```

## Agent Mode

This repo is set up to work with `pyreplab` so Copilot CLI or another coding
agent can step through the `# %%` cells in a persistent Python session.

Install the optional agent tooling:

```bash
uv sync --group agent
```

Start a session from the repo root:

```bash
uv run pyreplab start --workdir .
```

If you are resuming work or an agent may have already run commands, recover
context first:

```bash
cat "$(uv run pyreplab dir)/history.md"
```

List cells and let `pyreplab` stamp indices into the file:

```bash
uv run pyreplab cells 00_pytorch_fundamentals_1hr.py
```

Run one cell at a time:

```bash
uv run pyreplab run 00_pytorch_fundamentals_1hr.py:0
uv run pyreplab run 00_pytorch_fundamentals_1hr.py:7
```

You can also run the whole file, but for interactive teaching that is usually
the wrong default:

```bash
uv run pyreplab run 00_pytorch_fundamentals_1hr.py
```

## Agent Workflow

Use `pyreplab` as an interactive notebook runner, not as a batch executor.

Recommended loop:
1. Start the session once.
2. List the cells.
3. Run one cell.
4. Read the output.
5. Decide what to run or edit next.

The point is that state persists. You do not need to reload tensors, modules,
or intermediate variables after every command.

For simple one-liners:

```bash
uv run pyreplab run 'print(token_ids.shape)'
uv run pyreplab run 'print(logits.argmax(dim=-1))'
```

For anything longer, add or edit a `# %%` cell and run that cell by index.
Inline shell quoting becomes fragile quickly, especially with f-strings,
brackets, quotes, or multiline code.

## Agent Rules

1. Run one cell at a time.
2. Print what you need to inspect.
3. Treat `shape`, `dtype`, and `device` as the first debugging checklist.
4. If a cell errors, fix it and re-run it; the session survives errors.
5. If context is unclear, read `history.md` before running more code.
6. Prefer editing the walkthrough or adding scratch cells over complicated inline commands.

## `pyreplab` Commands

```text
pyreplab start --workdir DIR
pyreplab start --workdir DIR --cwd DIR
pyreplab run file.py:N
pyreplab run file.py
pyreplab run 'code'
pyreplab cells file.py
pyreplab wait
pyreplab dir
pyreplab status
pyreplab ps
pyreplab stop
pyreplab stop-all
```

If a command is still running, use:

```bash
uv run pyreplab wait
```

If your agent supports an appended system prompt file, you can use
[AGENT_PROMPT.md](AGENT_PROMPT.md) from this repo directly.

## Session Intent

This repo is intended for:
- live walkthroughs in VS Code using `# %%`
- agent-assisted stepping through selected cells
- discussion-heavy review after the team has already read the original notebook

## Notes

The walkthrough was derived from the `00_pytorch_fundamentals.ipynb` notebook in the upstream `pytorch-deep-learning` course, but trimmed and retuned for:
- a team already familiar with NumPy
- an LLM-focused learning path rather than a vision-focused one
- live walkthrough and discussion rather than first-pass reading

## Credit

Original source material:
- Daniel Bourke, `00_pytorch_fundamentals.ipynb` in [`mrdbourke/pytorch-deep-learning`](https://github.com/mrdbourke/pytorch-deep-learning/blob/main/00_pytorch_fundamentals.ipynb)

This repo does not reproduce that notebook verbatim. It adapts the ideas into a
smaller standalone session with:
- LLM-oriented examples instead of image-first examples
- discussion prompts for a live team walkthrough
- optional `pyreplab` support for agent-assisted stepping through `# %%` cells
