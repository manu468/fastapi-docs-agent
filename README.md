# FastAPI Docs Agent

An agent that answers questions about FastAPI by deciding for itself when and what to search in the official docs. It is Project 2 of my AI engineering practice, built on the retrieval pipeline from [fastapi-docs-rag](https://github.com/manu468/fastapi-docs-rag) (Project 1).

The main question: **does letting the model run its own searches beat a fixed "retrieve once, then answer" pipeline?** I measured it with the same 20 questions and the same grader for both. I then moved the search tool into an MCP server and re-ran the evaluation to check that nothing broke. After that I measured cost and speed, and added retries, clear error messages and logging.

## How it works

- `search_docs` is a tool backed by Project 1's `retrieve()` (ChromaDB, all-MiniLM-L6-v2 embeddings, 1,410 chunks, 5 results per search).
- `agent.py` runs the tool-use loop: Claude requests a search, my code runs it and returns the excerpts, and this repeats until Claude writes its answer.
- Excerpt numbers are global across all searches in a run, so a citation like `[7]` is unambiguous.
- Limits are enforced in code, not in the prompt: at most 4 searches (further calls get a "limit reached" result) and at most 6 model turns. Unknown tool names get an error result. Answers cut off at `max_tokens` are flagged.
- Answers must use only the excerpts and cite them.
- `mcp_server.py` exposes `search_docs` as an MCP server; `agent_mcp.py` is an MCP client that asks the server for its tools, translates them for Claude, and calls them. The search cap and citation numbering stay on the client, and retrieval stays on the server.

## Evaluation

20 questions, each with the docs page that should answer it. The grader is an LLM judge that splits each answer into claims and checks each against the excerpts the model was given.

| | Project 1 (fixed pipeline) | Agent | Agent + stricter prompt | Agent via MCP |
|---|---|---|---|---|
| Grounded claims | 146/150 (97%) | 241/255 (94.5%) | 236/248 (95%) | 249/256 (97%) |
| Unsupported claims | 4 | 14 | 12 | 7 |
| Correct citations | 135/138 (98%) | 222/234 (95%) | 218/228 (96%) | 232/240 (97%) |
| Expected page retrieved | 19/20 | 20/20 | 20/20 | 20/20 |
| Answers with a code block | 8/20 | 20/20 | 20/20 | 20/20 |
| Avg answer length (chars) | ~1,000 | 2,458 | 2,468 | 2,444 |
| Searches per question | 1 | 2.65 | 2.6 | 2.6 |

"Agent + stricter prompt" adds one rule: do not add advice, comparisons or background that the excerpts don't state.

Project 1 passed the top 10 chunks from one search to the model. The agent gets 5 per search and ends up with about 10 distinct excerpts per question, so both see a similar amount of text.

> `agent_results.json` holds the direct agent's last run (agent + stricter prompt); `agent_mcp_results.json` holds the MCP run. The first agent run's raw file was overwritten, so its numbers appear only in the table. The MCP run uses the same retriever, prompt and model; only the tool's location differs. `agent_mcp_cost_run.json` and `agent_mcp_dedupe_run.json` are two later MCP runs that also record tokens and seconds per question (next section).

## Cost, speed and reliability

Measured on the same 20 questions. Cost covers the answers only, not the grader's calls, at $3 / $15 per million input / output tokens.

| | Baseline | Repeats skipped |
|---|---|---|
| Avg input tokens per question | 7,205 | 6,669 |
| Avg output tokens per question | 860 | 887 |
| Avg cost per question | $0.0345 | $0.0333 |
| Grounded claims | 255/262 (97%) | 248/256 (97%) |
| Median seconds per question | 17.4 | 17.0 |

- **About $35 per 1,000 questions.** Input is about 63% of the cost, because every model call resends the whole conversation, including all earlier search results, so later calls cost the most.
- **Time follows answer length.** Across the 20 baseline questions, seconds and output tokens have a correlation of 0.92: roughly 6 seconds plus 14 seconds per 1,000 output tokens.
- **One cost change tried:** an excerpt that Claude already has is sent again only as `[n] (already shown above)`. On the 17 questions where both runs made the same number of searches, input was about 4% lower. I had predicted about 8%; the gap is because a repeated excerpt is only resent on the calls after it arrives.
- **Retries and clear errors.** The client retries rate-limit, overloaded, server and connection errors up to 5 times with growing waits (the SDK default is 2). A bad key or an empty balance can't fix itself, so it stops at once with one plain sentence. This was tested with simulated errors, not a real outage.
- **Logging.** `agent_mcp.py` appends one JSON line per question to a local `agent_log.jsonl` (git-ignored, since it holds questions): question, answer, search queries, source names, tokens, cost, seconds and any error. Anything that looks like an API key is redacted, and excerpt text is not stored.

## What I learned

- **Finding, sticking to the source, and helping are three separate things.** Groundedness only measures whether claims match the given excerpts. It does not measure whether the right information was found. A system that refuses everything would score 100%.
- **The agent found more and was more useful.** It retrieved the expected page for all 20 questions and included code in every answer. Its unsupported claims were mostly helpful-sounding additions such as "X is generally preferred" or "A vs B is best for...", not invented facts.
- **A prompt rule is a request, not a guarantee.** "Use at most 4 searches" was ignored (one run made 8), so the cap moved into code. A second rule, "don't add outside claims", changed groundedness by under one point (0.7), which is within noise.
- **The agent is non-deterministic.** The same question produced different queries and sometimes different facts across runs. Three runs of essentially the same agent scored 94.5%, 95% and 97% grounded, so small metric differences (including between the agent and Project 1) mean little without repeated runs.
- **Who owns what in an MCP setup.** The server owns the tool and its definition (name, description and schema are generated from the function). The client owns the agent policy: the loop, the search cap and the citation numbering.
- **Compare like with like.** Claude chooses how many searches to run, which changes cost by itself. The overall input drop (7.4%) overstated the effect of skipping repeats; comparing only questions with the same number of searches gave about 4%.
- **Retry only what can recover.** Rate limits and overloads usually clear in seconds, so they are retried with backoff. A bad key or empty credits can't, so they fail immediately with a clear message.
- **Re-run the evaluation after a refactor.** A placeholder left in the system prompt produced uncited, unrestricted answers that looked fine at a glance. The 20-question run is what verifies that behavior is unchanged.

## Limitations

- 20 questions and one run per configuration. The three agent runs scored 94.5%, 95% and 97% grounded, so run-to-run variation is at least a few points, and Project 1's 97% falls inside that range. I did not repeat runs, so I cannot say whether the fixed pipeline or the agent is more grounded.
- The judge is the same model family as the generator and makes mistakes. It also marks some reasonable inferences as unsupported.
- I did not measure whether answers are *correct*. Page retrieval, code blocks and answer length are proxies for usefulness, not accuracy checks.
- The docs contain version-history notes that a model can misread as current behavior.
- Project 1's "admits missing info" count (10/20) and the agent's (0/20) used different phrase lists, so I do not compare them.
- Each evaluation question starts a fresh MCP server process, which is slow but keeps runs independent. One earlier full run hit a temporary error partway through; I re-ran it and report only the clean run.
- Cost figures exclude the grader. The cost and timing runs are single runs, so small differences between them are within noise.

## Run it

```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=...
# build the index first with build_index.py from fastapi-docs-rag
python agent.py "How do I add middleware in FastAPI?"       # tools called directly
python agent_mcp.py "How do I add middleware in FastAPI?"   # same agent, tools via MCP
python eval_agent.py        # full evaluation through MCP, writes agent_mcp_dedupe_run.json
```

`retrieve.py`, `ask.py`, `grade.py` and `eval_set.json` are copied from Project 1.

`agent_mcp.py` also appends one line per question to `agent_log.jsonl` in the project folder. That file contains your questions, so it is git-ignored.

## Future work

- Repeat runs per setting and report ranges.
- A key-facts check to measure answer correctness, not just groundedness.
- A verifier pass that removes claims the excerpts don't support.
- Serve the agent behind an API with per-user rate limits and a queue, and measure it under concurrent load.
- Try prompt caching for the part of the conversation that is resent on every call.