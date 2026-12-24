import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { subtitleCues, subtitleFile, subtitleName } from "../subtitles.ts";

const spoken = (text: string, each = 0.4, from = 0) =>
  text.split(" ").map((word, i) => ({ word, start: from + i * each, end: from + (i + 1) * each }));

describe("subtitles", () => {
  it("cuts words at pauses, sentence ends and before they get too long", () => {
    const words = [
      ...spoken("The morning train leaves at half past seven. Please bring your ticket,"),
      ...spoken("and a coat.", 0.4, 8),
    ];
    const cues = subtitleCues({ words });
    assert.deepEqual(
      cues.map((cue) => cue.text.replace("\n", " ")),
      ["The morning train leaves at half past seven.", "Please bring your ticket,", "and a coat."],
    );
    const long = subtitleCues({ words: spoken(Array(80).fill("word").join(" "), 0.2) });
    for (const cue of long) {
      assert.ok(cue.end - cue.start <= 6.01);
      assert.ok(cue.text.split("\n").every((line) => line.length <= 44));
    }
  });

  it("never lets two subtitles overlap", () => {
    const segments = [
      { start: 0, end: 0.2, text: "Hi." },
      { start: 0.5, end: 2, text: "Hello there." },
    ];
    const [first, second] = subtitleCues({ segments });
    assert.equal(first.end, 0.5);
    assert.equal(second.end, 2);
  });

  it("splits a long segment and shares out its time", () => {
    const cues = subtitleCues({
      segments: [{ start: 10, end: 30, text: Array(60).fill("hello").join(" ") }],
    });
    assert.ok(cues.length >= 4);
    assert.equal(cues[0].start, 10);
    assert.ok(Math.abs(cues[cues.length - 1].end - 30) < 0.01);
  });

  it("joins Chinese words without spaces", () => {
    const words = ["今天", "天气", "很好", "。"].map((word, i) => ({ word, start: i, end: i + 1 }));
    assert.equal(subtitleCues({ words })[0].text, "今天天气很好。");
  });

  it("writes both formats", () => {
    const cues = [{ start: 3661.5, end: 3662.25, text: "a < b" }];
    assert.equal(subtitleFile(cues, "srt"), "1\n01:01:01,500 --> 01:01:02,250\na < b\n");
    assert.equal(subtitleFile(cues, "vtt"), "WEBVTT\n\n01:01:01.500 --> 01:01:02.250\na &lt; b\n");
    assert.equal(subtitleName("C:\\clips\\my.talk.mp4", "srt"), "my.talk.srt");
  });

  it("offers nothing without timed text", () => {
    assert.deepEqual(subtitleCues({ segments: [{ start: 0, end: 2 }] }), []);
    assert.deepEqual(subtitleCues(null), []);
  });
});
