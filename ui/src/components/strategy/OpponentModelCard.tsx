"use client";

import React from "react";
import { useRaceStore } from "@/store/raceStore";
import { CompoundBadge } from "@/components/ui/CompoundBadge";
import { RiskIndicator } from "@/components/ui/RiskIndicator";
import { formatInterval } from "@/lib/formatters";

interface RivalData {
  driver: string;
  position: number;
  compound: string;
  tyre_life: number;
  interval: number | null;
  relationship: "ahead" | "behind";
  pitProb: number;
  threatLevel: "LOW" | "MEDIUM" | "HIGH" | "CRITICAL";
  implication: string;
}

export function OpponentModelCard() {
  const { lapData, config } = useRaceStore();
  const participants = lapData?.participants ? Object.values(lapData.participants) : [];
  const ego = lapData?.participants ? lapData.participants[config.driver] : null;

  if (!lapData || !ego) {
    return (
      <div className="sis-card">
        <span className="sis-card-title">Adjacent Rivals</span>
        <div style={{ fontSize: "0.8rem", color: "var(--text-muted)", marginTop: "8px" }}>
          Awaiting telemetry...
        </div>
      </div>
    );
  }

  const sorted = [...participants].sort((a, b) => a.position - b.position);
  const egoPos = ego.position;
  const rivalAhead = sorted.find((p) => p.position === egoPos - 1);
  const rivalBehind = sorted.find((p) => p.position === egoPos + 1);
  const rivals: RivalData[] = [];

  if (rivalAhead) {
    const age = rivalAhead.tyre_life;
    const modelProb = typeof rivalAhead.pit_probability === "number" ? rivalAhead.pit_probability : (age > 20 ? 0.65 : 0.25);
    const intervalAhead = ego.interval_ahead ?? 5.0;
    const threat: "LOW" | "MEDIUM" | "HIGH" | "CRITICAL" = rivalAhead.threat_level || (intervalAhead < 1.8 ? "HIGH" : "MEDIUM");
    const undercutPct = Math.round((lapData?.event_probabilities?.undercut_success ?? 0.5) * 100);

    rivals.push({
      driver: rivalAhead.driver,
      position: rivalAhead.position,
      compound: rivalAhead.compound,
      tyre_life: age,
      interval: ego.interval_ahead,
      relationship: "ahead",
      pitProb: modelProb,
      threatLevel: threat,
      implication: modelProb > 0.4 ? `${undercutPct}% undercut chance` : "Gap stable",
    });
  }

  if (rivalBehind) {
    const gap = rivalBehind.interval_ahead ?? 2.4;
    const age = rivalBehind.tyre_life;
    const modelProb = typeof rivalBehind.pit_probability === "number" ? rivalBehind.pit_probability : (age > 18 ? 0.55 : 0.20);
    const threat: "LOW" | "MEDIUM" | "HIGH" | "CRITICAL" = rivalBehind.threat_level || (gap < 2.0 ? "HIGH" : gap < 3.5 ? "MEDIUM" : "LOW");

    rivals.push({
      driver: rivalBehind.driver,
      position: rivalBehind.position,
      compound: rivalBehind.compound,
      tyre_life: age,
      interval: gap,
      relationship: "behind",
      pitProb: modelProb,
      threatLevel: threat,
      implication: threat === "HIGH" || threat === "CRITICAL" ? "Undercut threat" : `Protected (+${gap.toFixed(1)}s)`,
    });
  }

  return (
    <div className="sis-card" style={{ gap: "12px" }}>
      <div className="sis-card-header" style={{ marginBottom: 0 }}>
        <span className="sis-card-title">Adjacent Rivals</span>
      </div>

      {rivals.length === 0 ? (
        <div style={{ fontSize: "0.8rem", color: "var(--text-muted)" }}>No adjacent cars</div>
      ) : (
        <div style={{ display: "flex", flexDirection: "column", gap: "12px" }}>
          {rivals.map((r, idx) => (
            <div
              key={r.driver}
              style={{
                paddingTop: idx > 0 ? "12px" : 0,
                borderTop: idx > 0 ? "1px solid var(--border-subtle)" : "none",
                display: "flex",
                flexDirection: "column",
                gap: "6px",
              }}
            >
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "6px 10px" }}>
                <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
                  <span className="font-mono" style={{ fontSize: "0.84rem", fontWeight: 700, color: "var(--text-primary)" }}>
                    P{r.position} {r.driver}
                  </span>
                  <CompoundBadge compound={r.compound} size="sm" />
                  <span className="font-mono" style={{ fontSize: "0.72rem", color: "var(--text-muted)" }}>
                    {Math.round(r.tyre_life)}L
                  </span>
                </div>

                <div style={{ display: "flex", alignItems: "center", gap: "10px" }}>
                  <span className="font-mono" style={{ fontSize: "0.78rem", color: "var(--text-secondary)", fontWeight: 600 }}>
                    {r.relationship === "ahead" ? `-${formatInterval(r.interval)}` : `+${formatInterval(r.interval)}`}
                  </span>
                  <RiskIndicator level={r.threatLevel} size="sm" />
                </div>
              </div>

              <div style={{ display: "flex", alignItems: "center", flexWrap: "wrap", gap: "6px 10px", fontSize: "0.74rem", color: "var(--text-secondary)" }}>
                <span className="font-mono" style={{ color: "var(--text-muted)", whiteSpace: "nowrap" }}>
                  Pit 1L: {Math.round(r.pitProb * 100)}%
                </span>
                <div style={{ flex: "1 1 60px", minWidth: "60px", height: "3px", background: "var(--surface-tertiary)", borderRadius: "var(--radius-pill)", overflow: "hidden" }}>
                  <div
                    style={{
                      width: `${Math.round(r.pitProb * 100)}%`,
                      height: "100%",
                      background: r.pitProb > 0.6 ? "var(--color-danger)" : "var(--text-secondary)",
                    }}
                  />
                </div>
                <span style={{ whiteSpace: "nowrap" }}>{r.implication}</span>
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
