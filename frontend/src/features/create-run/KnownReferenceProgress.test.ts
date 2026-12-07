import { describe, expect, it } from "vitest";
import { knownReferenceActivityIdentity } from "./KnownReferenceProgress";

describe("KnownReferenceProgress", () => {
  it("does not include completed-frame or batch positions in its timer identity", () => {
    expect(knownReferenceActivityIdentity({ build_id: "build-1", phase: "EMBEDDING", substage: "ENCODING_FRAMES" })).toBe(
      "build-1:EMBEDDING:ENCODING_FRAMES",
    );
  });
});
