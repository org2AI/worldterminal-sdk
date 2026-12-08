import { useState } from "react";
import { Ask, Say } from "../protocol";

interface Props {
  attached: boolean;
  stopped: string | null;
  asks: Ask[];
  says: Say[];
  onStop: () => void;
  onSubmit: (kind: "statement" | "task", text: string) => void;
  onAnswer: (askId: string, text: string) => void;
}

function Typed({ label, disabled, onSend }: { label: string; disabled: boolean; onSend: (text: string) => void }) {
  const [text, setText] = useState("");
  const send = () => {
    if (!text.trim()) return;
    onSend(text.trim());
    setText("");
  };
  return (
    <div className="row">
      <label className="grow">
        {label}
        <input value={text} disabled={disabled} onChange={(e) => setText(e.target.value)} onKeyDown={(e) => e.key === "Enter" && send()} />
      </label>
      <button disabled={disabled || !text.trim()} onClick={send}>
        Send
      </button>
    </div>
  );
}

function Answer({ ask, onAnswer }: { ask: Ask; onAnswer: (text: string) => void }) {
  const [text, setText] = useState("");
  return (
    <div className="ask" role="group" aria-label="Question from the model">
      <p>{ask.question}</p>
      <div className="row">
        <input aria-label="Answer" value={text} onChange={(e) => setText(e.target.value)} />
        <button disabled={!text.trim()} onClick={() => onAnswer(text.trim())}>
          Answer
        </button>
      </div>
    </div>
  );
}

export function Controls({ attached, stopped, asks, says, onStop, onSubmit, onAnswer }: Props) {
  return (
    <section className="panel" aria-label="Controls">
      <h2>Controls</h2>
      <button className="stop" disabled={!attached || stopped !== null} onClick={onStop}>
        STOP
      </button>
      {stopped && <p className="error" role="status">Stopped: {stopped}. The arms hold their last target.</p>}
      <Typed label="WT statement" disabled={!attached} onSend={(text) => onSubmit("statement", text)} />
      <Typed label="Task in plain language" disabled={!attached} onSend={(text) => onSubmit("task", text)} />
      {asks.map((ask) => (
        <Answer key={ask.ask_id} ask={ask} onAnswer={(text) => onAnswer(ask.ask_id, text)} />
      ))}
      {says.length > 0 && (
        <ul className="says" aria-label="From the model">
          {says.map((say, i) => (
            <li key={i}>{say.text}</li>
          ))}
        </ul>
      )}
    </section>
  );
}
