import { encode } from "@msgpack/msgpack";
import { describe, expect, it } from "vitest";
import { PUSHES, makeFrame, pack, unpack, withToken } from "../protocol";

describe("protocol", () => {
  it("round-trips a frame with the control loop's envelope", () => {
    const frame = makeFrame("stop", "abc", { why: "now" });
    expect(unpack(pack(frame))).toEqual(frame);
    expect(Object.keys(frame).sort()).toEqual(["evaluation_id", "message_id", "message_type", "payload", "step", "trial_id"]);
  });

  it("reads picture bytes as bytes", () => {
    const data = unpack(encode({ ...makeFrame("frame", "x"), payload: { data: new Uint8Array([255, 216]) } }));
    expect(data.payload.data).toEqual(new Uint8Array([255, 216]));
  });

  it("refuses anything that is not a frame", () => {
    expect(() => unpack(encode([1, 2]))).toThrow("message_type");
  });

  it("puts the token in the one query field the server reads, and refuses other credentials", () => {
    expect(withToken("ws://host:1/", "t")).toBe("ws://host:1/?token=t");
    expect(withToken("ws://host:1/", "")).toBe("ws://host:1/");
    expect(() => withToken("http://host", "t")).toThrow("ws://");
    expect(() => withToken("ws://u:p@host", "t")).toThrow("credentials");
    expect(() => withToken("ws://host/?token=x", "t")).toThrow("credentials");
  });

  it("names the timing push beside the other pushes", () => {
    expect(PUSHES).toContain("timing");
    expect(new Set(PUSHES).size).toBe(PUSHES.length);
  });
});
