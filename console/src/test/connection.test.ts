import { describe, expect, it, vi } from "vitest";
import { OperatorConnection, Socket } from "../connection";
import { makeFrame, pack, unpack } from "../protocol";

function fakeSocket() {
  const sent: Uint8Array[] = [];
  const socket = { sent, readyState: 1, binaryType: "blob", onopen: null, onmessage: null, onclose: null, onerror: null,
    send: (data: Uint8Array) => sent.push(data), close: vi.fn() } as unknown as Socket & { sent: Uint8Array[] };
  const deliver = (frame: object) => (socket.onmessage as (e: { data: ArrayBuffer }) => void)({ data: pack(frame as never).slice().buffer });
  return { socket, deliver };
}

describe("OperatorConnection", () => {
  it("answers a request with its ack, rejects with the server's error and routes pushes", async () => {
    const { socket, deliver } = fakeSocket();
    const pushes: unknown[] = [];
    let url = "";
    const link = new OperatorConnection("ws://h:1", "tok", (k, p) => pushes.push([k, p]), () => undefined, (u) => ((url = u), socket));
    expect(url).toBe("ws://h:1/?token=tok");
    link.evaluationId = "sid";

    const stop = link.request("stop");
    const sentFrame = unpack(socket.sent[0]);
    expect(sentFrame).toMatchObject({ message_type: "stop", evaluation_id: "sid" });
    deliver({ ...sentFrame, message_type: "stop_ack", payload: { reason: "operator_stop" } });
    await expect(stop).resolves.toEqual({ reason: "operator_stop" });

    const bad = link.request("answer");
    deliver({ ...unpack(socket.sent[1]), message_type: "error", payload: { message: "no open question" } });
    await expect(bad).rejects.toThrow("no open question");

    deliver(makeFrame("step", "sid", { step: 1 }));
    expect(pushes).toEqual([["step", { step: 1 }]]);
  });

  it("fails the waiting requests when the connection closes", async () => {
    const { socket } = fakeSocket();
    const closed = vi.fn();
    const link = new OperatorConnection("ws://h:1", "", () => undefined, closed, () => socket);
    const waiting = link.request("stop");
    (socket.onclose as () => void)();
    await expect(waiting).rejects.toThrow("closed");
    expect(closed).toHaveBeenCalled();
  });
});
