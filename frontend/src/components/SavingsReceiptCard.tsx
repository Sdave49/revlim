import type { LiveSeatbeltStatus } from "../lib/liveClient";

interface SavingsReceiptCardProps {
  status: LiveSeatbeltStatus;
}

function formatUsd(value: number): string {
  if (value > 0 && value < 0.01) {
    return `$${value.toFixed(4)}`;
  }
  return `$${value.toFixed(2)}`;
}

function formatCount(value: number): string {
  if (value >= 1_000_000) {
    return `${(value / 1_000_000).toFixed(1)}M`;
  }
  if (value >= 1_000) {
    return `${(value / 1_000).toFixed(1)}K`;
  }
  return String(value);
}

export function SavingsReceiptCard({ status }: SavingsReceiptCardProps) {
  const { mode, spend, receipt_today: rec } = status;
  const isShadow = mode !== "active";
  const totalSaved = rec.saved_usd + rec.shadow_would_save_usd;
  const loopsTotal =
    rec.reasoning_loops_caught +
    rec.agent_doom_loops_caught +
    rec.output_loops_caught;
  const capPct =
    spend.daily_cap_usd && spend.daily_cap_usd > 0
      ? Math.min(100, Math.round((spend.daily_usd / spend.daily_cap_usd) * 100))
      : null;

  return (
    <section
      aria-label="RevLim Savings Receipt"
      style={{
        background: "var(--bg-elevated, #111318)",
        border: "1px solid var(--border-subtle, rgba(255,255,255,0.08))",
        borderRadius: "12px",
        padding: "14px 18px",
        marginBottom: "14px",
        color: "var(--text-primary, #f3f4f6)",
      }}
    >
      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          marginBottom: "10px",
          gap: "12px",
        }}
      >
        <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
          <strong style={{ fontSize: "13px", letterSpacing: "0.02em" }}>
            Seatbelt Savings Receipt (Today)
          </strong>
          <span
            style={{
              fontSize: "11px",
              fontWeight: 600,
              padding: "2px 8px",
              borderRadius: "999px",
              background: isShadow
                ? "rgba(249,115,22,0.16)"
                : "rgba(34,197,94,0.16)",
              color: isShadow ? "#fb923c" : "#4ade80",
              textTransform: "uppercase",
            }}
          >
            {isShadow ? "Shadow" : "Active"}
          </span>
        </div>
        <span style={{ fontSize: "12px", color: "var(--text-muted, #9ca3af)" }}>
          {rec.requests_total} calls | {status.active_sessions} sessions
        </span>
      </div>

      <div
        style={{
          display: "grid",
          gridTemplateColumns: "repeat(auto-fit, minmax(135px, 1fr))",
          gap: "10px",
        }}
      >
        <div>
          <div style={{ fontSize: "11px", color: "#9ca3af" }}>
            {isShadow ? "Est. Saved (Shadow)" : "Saved"}
          </div>
          <div style={{ fontSize: "18px", fontWeight: 700, color: "#4ade80" }}>
            {formatUsd(totalSaved)}
          </div>
        </div>
        <div>
          <div style={{ fontSize: "11px", color: "#9ca3af" }}>Actual Spend</div>
          <div style={{ fontSize: "18px", fontWeight: 700 }}>
            {formatUsd(rec.actual_spend_usd)}
          </div>
        </div>
        <div>
          <div style={{ fontSize: "11px", color: "#9ca3af" }}>Loops Caught</div>
          <div style={{ fontSize: "18px", fontWeight: 700 }}>
            {loopsTotal}
            <span style={{ fontSize: "11px", color: "#9ca3af", marginLeft: "6px" }}>
              ({rec.agent_doom_loops_caught} agent)
            </span>
          </div>
        </div>
        <div>
          <div style={{ fontSize: "11px", color: "#9ca3af" }}>Noise Trimmed</div>
          <div style={{ fontSize: "18px", fontWeight: 700 }}>
            {formatCount(rec.noise_chars_trimmed)} chars
          </div>
        </div>
        <div>
          <div style={{ fontSize: "11px", color: "#9ca3af" }}>Cache Health</div>
          <div style={{ fontSize: "18px", fontWeight: 700 }}>
            {rec.cache_hits} hits
            <span style={{ fontSize: "11px", color: "#9ca3af", marginLeft: "6px" }}>
              / {rec.cache_busts} busts
            </span>
          </div>
        </div>
        <div>
          <div style={{ fontSize: "11px", color: "#9ca3af" }}>Safety Actions</div>
          <div style={{ fontSize: "18px", fontWeight: 700 }}>
            {rec.failovers} fo / {rec.budget_blocks} cap
          </div>
        </div>
      </div>

      {capPct !== null ? (
        <div style={{ marginTop: "10px" }}>
          <div
            style={{
              display: "flex",
              justifyContent: "space-between",
              fontSize: "11px",
              color: "#9ca3af",
              marginBottom: "4px",
            }}
          >
            <span>Daily Spend Cap</span>
            <span>
              {formatUsd(spend.daily_usd)} / {formatUsd(spend.daily_cap_usd ?? 0)} ({capPct}%)
            </span>
          </div>
          <div
            style={{
              height: "5px",
              borderRadius: "999px",
              background: "rgba(255,255,255,0.08)",
              overflow: "hidden",
            }}
          >
            <div
              style={{
                width: `${capPct}%`,
                height: "100%",
                background: capPct >= 80 ? "#f97316" : "#4ade80",
              }}
            />
          </div>
        </div>
      ) : null}
    </section>
  );
}
