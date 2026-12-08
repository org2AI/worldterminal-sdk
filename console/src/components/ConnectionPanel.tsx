import { useState } from "react";
import { Chain, SessionInfo } from "../protocol";

interface Props {
  link: "closed" | "connecting" | "open";
  error: string | null;
  setup: string | null;
  sessions: SessionInfo[];
  attached: string | null;
  chain: Chain | null;
  onConnect: (address: string, token: string) => void;
  onDisconnect: () => void;
  onAttach: (id: string) => void;
  onRefresh: () => void;
}

export function ConnectionPanel(props: Props) {
  const [address, setAddress] = useState("ws://127.0.0.1:19000");
  const [token, setToken] = useState(""); // held in memory only: never written to storage, never shown again
  const [choice, setChoice] = useState("");
  const open = props.link === "open";
  return (
    <section className="panel" aria-label="Connection">
      <h2>Connection</h2>
      <label>
        Server address
        <input value={address} onChange={(e) => setAddress(e.target.value)} disabled={props.link !== "closed"} />
      </label>
      <label>
        Server token (optional)
        <input
          type="password"
          autoComplete="off"
          value={token}
          onChange={(e) => setToken(e.target.value)}
          disabled={props.link !== "closed"}
        />
      </label>
      {open ? (
        <button onClick={props.onDisconnect}>Disconnect</button>
      ) : (
        <button disabled={props.link === "connecting"} onClick={() => props.onConnect(address, token)}>
          {props.link === "connecting" ? "Connecting..." : "Connect"}
        </button>
      )}
      {props.error && <p className="error" role="alert">{props.error}</p>}
      {open && (
        <>
          <p className="muted">Setup: {props.setup}</p>
          <label>
            Session
            <select value={choice} onChange={(e) => setChoice(e.target.value)}>
              <option value="">choose a session</option>
              {props.sessions.map((s) => (
                <option key={s.evaluation_id} value={s.evaluation_id}>
                  {s.evaluation_id.slice(0, 8)} (episodes {s.episodes})
                </option>
              ))}
            </select>
          </label>
          <div className="row">
            <button disabled={!choice} onClick={() => props.onAttach(choice)}>
              Attach
            </button>
            <button onClick={props.onRefresh}>Refresh</button>
          </div>
        </>
      )}
      {props.attached && props.chain && (
        <div>
          <h3>Model chain</h3>
          <p className="muted">Read-only. Model keys stay on the server.</p>
          {props.chain.members.length === 0 ? (
            <p className="muted">The server names no chain.</p>
          ) : (
            <ol className="chain">
              {props.chain.members.map((name) => (
                <li key={name} className={name === props.chain?.answered ? "answered" : ""}>
                  {name}
                  {name === props.chain?.answered ? " (answered last)" : ""}
                </li>
              ))}
            </ol>
          )}
        </div>
      )}
    </section>
  );
}
