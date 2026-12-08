import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it } from "vitest";
import { buildEpisodes, parseJsonl } from "../episodes";
import { TimingView } from "../components/TimingView";
import { episodeLines } from "./fixtures";

afterEach(cleanup);
const file = (...lines: string[][]) => new File([lines.flat().join("\n")], "episodes.jsonl", { type: "text/plain" });

describe("TimingView", () => {
  it("says what to do when there is nothing", () => {
    render(<TimingView live={[]} />);
    expect(screen.getByText(/No timing yet/)).toBeTruthy();
  });

  it("shows a loaded file: summary row, one bar per statement titled with its text, and the scalars", async () => {
    render(<TimingView live={[]} />);
    await userEvent.upload(screen.getByLabelText(/Open an episodes.jsonl/), file(episodeLines("e1", 1), episodeLines("e1", 2, 2)));
    await waitFor(() => expect(screen.getByRole("status").textContent).toContain("2 episodes"));
    const summary = screen.getAllByTestId("summary");
    expect(summary).toHaveLength(2);
    expect(within(summary[0]).getByText("finished")).toBeTruthy();
    expect(within(summary[0]).getByText("$0.0070")).toBeTruthy();
    expect(within(summary[0]).getByText("success")).toBeTruthy();
    const bars = screen.getByRole("img", { name: "Seconds per statement" });
    expect(bars.querySelectorAll("g[data-step]")).toHaveLength(3);
    expect(bars.querySelector("g[data-step='2'] title")?.textContent).toContain("put red_block on tray");
    for (const name of ["Latency per statement", "Model-time ratio", "Statements per minute", "Cumulative think and exec"]) {
      expect(screen.getByRole("img", { name })).toBeTruthy();
    }
  });

  it("writes the hovered statement under the chart", async () => {
    render(<TimingView live={[]} />);
    await userEvent.upload(screen.getByLabelText(/Open an episodes.jsonl/), file(episodeLines("e1", 1)));
    const bar = await screen.findByRole("img", { name: "Seconds per statement" });
    fireEvent.mouseEnter(bar.querySelector("g[data-step='1']")!);
    expect(document.querySelector("p.hover")?.textContent).toBe("1. pick red_block (6.50 s)");
  });

  it("puts two episodes side by side on one scale", async () => {
    render(<TimingView live={[]} />);
    await userEvent.upload(screen.getByLabelText(/Open an episodes.jsonl/), file(episodeLines("e1", 1), episodeLines("e1", 2, 2)));
    await userEvent.selectOptions(await screen.findByLabelText("Compare with"), "episodes.jsonl:e1|2");
    expect(screen.getAllByRole("img", { name: "Seconds per statement" })).toHaveLength(2);
  });

  it("reports unreadable lines and a file with no timing", async () => {
    render(<TimingView live={[]} />);
    await userEvent.upload(screen.getByLabelText(/Open an episodes.jsonl/), file(["junk", '{"event":"refused"}']));
    await waitFor(() => expect(screen.getByRole("status").textContent).toMatch(/0 episodes, 1 line skipped.*no timing rows/));
  });

  it("lists the live episode beside the loaded ones", () => {
    const live = buildEpisodes(parseJsonl(episodeLines("", 0).join("\n")).rows);
    render(<TimingView live={live} />);
    expect(screen.getByRole("option", { name: "live / episode 0" })).toBeTruthy();
  });
});
