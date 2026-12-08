# WorldTerminal console

A React operator console for a WorldTerminal service. It speaks the operator channel of protocol 1
(`src/worldterminal_sdk/protocol.py` is the reference) over one websocket with MessagePack frames.

- **Connection**: the service address and, if it needs one, a token. The token is held in memory only: it is not stored
  and not shown again. It travels as the `token` query field the service's admission reads, so use `wss://`. Model API keys stay on
  the service; the console shows the model chain by member name and which member answered last.
- **Cameras**: the latest picture of each camera, with the running statement and its receipt written over it.
- **Plan**: the statements that ran, the running one highlighted, the ones still planned below it. Each finished statement shows its
  exit word (the receipt's reason) as a chip, with its flags, evidence, steps used and whether the arm holds something. Timings
  per step: `time_model`, `time_exec`, `time_perception` (only when the block measured it).
- **Model calls**: for each call the chain member that answered, seconds, tokens (input, output, cache read, cache write), the parsed
  statements and the raw text (collapsed).
- **Timing** (second tab): per-statement timing and episode summaries, from the live episode or from an `episodes.jsonl` opened with
  the file picker or dropped on the page (rows `step_timing`, `episode_timing`, `model_call`, `driver_end`, `verdict`, grouped by
  `evaluation_id` and `episode`). It shows
  - one stacked bar per statement (model, perception with the depth call, plan, exec seconds, and `other`), the statement text on hover;
  - running scalars: statement latency, model and exec latency, model-time ratio (model seconds over the statement's seconds), statements per minute;
  - cumulative think (model) and exec seconds over the episode;
  - a summary row per episode: total time, model calls, tokens in and out (cache tokens on hover), cost in USD (`+` when a call was unpriced), verdict, exit word and the code the record carries (a row without one shows the word alone);
  - an episode picker and a two-episode compare on one shared scale.

  The live path uses the operator push `timing` (one `step_timing` or `episode_timing` row) and the optional `cost_usd` on a `model` push; the
  `attach` ack may carry the rows so far as `timing`. Layout ideas (per-step timing, running scalars, cumulative think/exec lines)
  are borrowed from the RUABoard dashboard (Apache-2.0); no code is copied and the console does not depend on it.
- **Controls**: STOP (the run halts at its next motion boundary and the arms hold), a typed WT statement, a task in plain language,
  and an answer box for the model's questions.

```sh
npm install
npm run dev     # http://localhost:5173
npm test
npm run build
```
