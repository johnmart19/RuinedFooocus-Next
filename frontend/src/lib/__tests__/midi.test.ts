import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { parseMidi } from "../midi.ts";

// A format-1 file, 480 ticks per beat: track 0 sets 120 BPM; track 1 plays C4 for
// one beat, then (running status) E4 for one beat after a 120 BPM -> 60 BPM change.
function smf(): Uint8Array {
  const header = [0x4d, 0x54, 0x68, 0x64, 0, 0, 0, 6, 0, 1, 0, 2, 0x01, 0xe0];
  const t0 = [
    0x00, 0xff, 0x51, 0x03, 0x07, 0xa1, 0x20, 0x83, 0x60, 0xff, 0x51, 0x03, 0x0f, 0x42, 0x40, 0x00,
    0xff, 0x2f, 0x00,
  ];
  const t1 = [
    0x00,
    0x90,
    60,
    100, // C4 on
    0x83,
    0x60,
    0x80,
    60,
    0, // one beat later: off
    0x00,
    0x90,
    64,
    90, // E4 on
    0x83,
    0x60,
    64,
    0, // running status, velocity 0 = off, one beat later
    0x00,
    0xff,
    0x2f,
    0x00,
  ];
  const track = (body: number[]) => [0x4d, 0x54, 0x72, 0x6b, 0, 0, 0, body.length, ...body];
  return new Uint8Array([...header, ...track(t0), ...track(t1)]);
}

describe("MIDI reader", () => {
  it("reads notes in seconds across tempo changes and running status", () => {
    const song = parseMidi(smf());
    assert.equal(song.notes.length, 2);
    const [c4, e4] = song.notes;
    assert.equal(c4.pitch, 60);
    assert.equal(c4.time, 0);
    assert.ok(Math.abs(c4.duration - 0.5) < 1e-6, "one beat at 120 BPM");
    assert.equal(e4.pitch, 64);
    assert.ok(Math.abs(e4.time - 0.5) < 1e-6);
    assert.ok(Math.abs(e4.duration - 1.0) < 1e-6, "one beat at 60 BPM");
    assert.ok(Math.abs(song.duration - 1.5) < 1e-6);
  });

  it("refuses other files", () => {
    assert.throws(() => parseMidi(new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8])));
  });
});
