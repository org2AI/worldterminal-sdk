import { Envelope, PushKind, PUSHES, makeFrame, pack, unpack, withToken } from "./protocol";

export type Push = (kind: PushKind, payload: Record<string, unknown>) => void;
export type Socket = Pick<WebSocket, "send" | "close" | "readyState"> & {
  binaryType: BinaryType;
  onopen: ((event: Event) => void) | null;
  onmessage: ((event: MessageEvent) => void) | null;
  onclose: ((event: CloseEvent) => void) | null;
  onerror: ((event: Event) => void) | null;
};

/** One operator connection: requests are answered by their ack (or an error); pushes go to `onPush`. */
export class OperatorConnection {
  private socket: Socket;
  private pending = new Map<string, { resolve: (payload: Record<string, unknown>) => void; reject: (error: Error) => void }>();
  evaluationId = "";

  constructor(
    address: string,
    token: string,
    private onPush: Push,
    private onClose: (reason: string) => void,
    open: (url: string) => Socket = (url) => new WebSocket(url),
  ) {
    this.socket = open(withToken(address, token));
    this.socket.binaryType = "arraybuffer";
    this.socket.onmessage = (event) => this.receive(unpack(event.data as ArrayBuffer));
    this.socket.onclose = () => {
      this.fail(new Error("the connection closed"));
      this.onClose("closed");
    };
  }

  opened(): Promise<void> {
    return new Promise((resolve, reject) => {
      this.socket.onopen = () => resolve();
      this.socket.onerror = () => reject(new Error("could not connect"));
    });
  }

  request(type: string, payload: Record<string, unknown> = {}): Promise<Record<string, unknown>> {
    const frame = makeFrame(type, this.evaluationId, payload);
    return new Promise((resolve, reject) => {
      this.pending.set(frame.message_id, { resolve, reject });
      this.socket.send(pack(frame) as BufferSource);
    });
  }

  private receive(frame: Envelope): void {
    const waiting = this.pending.get(frame.message_id);
    if (waiting) {
      this.pending.delete(frame.message_id);
      if (frame.message_type === "error") waiting.reject(new Error(String(frame.payload.message ?? "request failed")));
      else waiting.resolve(frame.payload);
      return;
    }
    if ((PUSHES as readonly string[]).includes(frame.message_type)) this.onPush(frame.message_type as PushKind, frame.payload);
  }

  private fail(error: Error): void {
    for (const waiting of this.pending.values()) waiting.reject(error);
    this.pending.clear();
  }

  close(): void {
    this.socket.close();
  }
}
