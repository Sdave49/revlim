import { describe, expect, it } from "vitest";
import { buildSafeSvgPath, linearScale, safeViewBoxDim } from "./math";
import {
  buildWebSocketTelemetryUrl,
  scrubErrorText,
  validateLoopbackProxyUrl,
} from "./security";

describe("Loopback proxy URL validation & secret scrubbing", () => {
  it("accepts canonical loopback URLs and derives ws/wss cleanly", () => {
    const cases = [
      {
        input: "http://127.0.0.1:18789",
        httpUrl: "http://127.0.0.1:18789",
        wsUrl: "ws://127.0.0.1:18789",
      },
      {
        input: "http://localhost:18789/",
        httpUrl: "http://localhost:18789",
        wsUrl: "ws://localhost:18789",
      },
      {
        input: "http://[::1]:18789",
        httpUrl: "http://[::1]:18789",
        wsUrl: "ws://[::1]:18789",
      },
      {
        input: "https://127.0.0.1:18789",
        httpUrl: "https://127.0.0.1:18789",
        wsUrl: "wss://127.0.0.1:18789",
      },
    ];

    for (const c of cases) {
      const res = validateLoopbackProxyUrl(c.input);
      expect(res.ok).toBe(true);
      if (res.ok) {
        expect(res.httpUrl).toBe(c.httpUrl);
        expect(res.wsUrl).toBe(c.wsUrl);
      }
    }

    expect(buildWebSocketTelemetryUrl("ws://127.0.0.1:18789", "abc def")).toBe(
      "ws://127.0.0.1:18789/ws/telemetry?token=abc%20def",
    );
  });

  it("rejects remote hosts, obfuscated IPv4 literals, trailing dots, credentials, and bad ports", () => {
    const rejected = [
      "",
      "   ",
      "https://evil.com",
      "http://127.0.0.1.evil.com:18789",
      "http://127.1:18789",
      "http://0177.0.0.1:18789",
      "http://2130706433:18789",
      "http://0.0.0.0:18789",
      "http://[::]:18789",
      "http://localhost:18789@evil.com",
      "http://user:pass@127.0.0.1:18789",
      "http://localhost.:18789",
      "http://127.0.0.1:0",
      "http://127.0.0.1:65536",
      "http://127.0.0.1:18789/api",
      "http://127.0.0.1:18789?token=123",
      "http://127.0.0.1:18789#frag",
      "ftp://127.0.0.1:18789",
      "http://127.0.0.1:18789\\evil",
    ];

    for (const url of rejected) {
      const res = validateLoopbackProxyUrl(url);
      expect(res.ok, `Expected rejection for ${url}`).toBe(false);
    }
  });

  it("scrubs raw tokens, encoded tokens, Bearer tokens, and API keys from errors", () => {
    const secret = "tok+slash/123456";
    const errText = `WS failed at ws://127.0.0.1:18789/ws/telemetry?token=${encodeURIComponent(secret)} with raw=${secret} and key=sk-or-v1-secretkey999 and Authorization: Bearer jwt.token.sig`;
    const scrubbed = scrubErrorText(errText, secret);
    expect(scrubbed).not.toContain(secret);
    expect(scrubbed).not.toContain(encodeURIComponent(secret));
    expect(scrubbed).not.toContain("sk-or-v1-secretkey999");
    expect(scrubbed).not.toContain("jwt.token.sig");
  });

  it("guards finite SVG scaling and path generation against max===min and NaN/Infinity", () => {
    expect(linearScale(5, 5, 5, 10, 90)).toBe(50);
    expect(linearScale(Number.NaN, 0, 10, 10, 90)).toBe(50);
    expect(safeViewBoxDim(-10, 300)).toBe(300);

    const path = buildSafeSvgPath([
      [10, 20],
      [Number.NaN, 40],
      [30, 50],
      [40, Number.POSITIVE_INFINITY],
    ]);
    expect(path).toBe("M 10.00 20.00 M 30.00 50.00");
    expect(path).not.toContain("NaN");
    expect(path).not.toContain("Infinity");
  });
});
