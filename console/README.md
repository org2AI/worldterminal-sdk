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
- **Controls**: STOP (the run halts at its next motion boundary and the arms hold), a typed WT statement, a task in plain language,
  and an answer box for the model's questions.

```sh
npm install
npm run dev     # http://localhost:5173
npm test
npm run build
```
