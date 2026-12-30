"use client";

import React from "react";
import type { StrategyItem } from "@/types/race";
import { TYRE_COMPOUNDS } from "@/lib/constants";

interface StrategyTimelineProps {
  strategy: StrategyItem;
  totalLaps: number;
  currentLap: number;
  compact?: boolean;
}

export function StrategyTimeline({
  strategy,
  totalLaps = 70,
  currentLap = 1,
  compact = false,
}: StrategyTimelineProps) {
  const compounds = strategy.compounds || ["MEDIUM", "HARD"];
  const pitLaps = strategy.pit_laps || [25];
  const maxLaps = totalLaps > 0 ? totalLaps : 70;

  const stints: { compound: string; startLap: number; endLap: number; length: number }[] = [];
  let prevLap = 1;

  compounds.forEach((cmp, idx) => {
    const endLap = idx < pitLaps.length ? pitLaps[idx] : maxLaps;
    stints.push({
      compound: cmp,
      startLap: prevLap,
      endLap,
      length: Math.max(1, endLap - prevLap),
    });
    prevLap = endLap;
  });

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "6px" }}>
      {!compact && (
        <div
          className="font-mono"
          style={{
            display: "flex",
            justifyContent: "space-between",
            fontSize: "0.68rem",
            color: "var(--text-muted)",
          }}
        >
          <span>L1</span>
          <span>L{Math.round(maxLaps * 0.5)}</span>
          <span>L{maxLaps}</span>
        </div>
      )}

      <div
        style={{
          position: "relative",
          height: compact ? "22px" : "28px",
          background: "var(--surface-secondary)",
          borderRadius: "var(--radius-sm)",
          border: "1px solid var(--border)",
          overflow: "hidden",
          display: "flex",
        }}
      >
        {stints.map((stint, idx) => {
          const widthPct = (stint.length / maxLaps) * 100;
          const info = TYRE_COMPOUNDS[stint.compound.toUpperCase()] || TYRE_COMPOUNDS.UNKNOWN;

          return (
            <div
              key={idx}
              style={{
                width: `${widthPct}%`,
                height: "100%",
                background: info.bg,
                borderRight: idx < stints.length - 1 ? "1px solid var(--surface)" : "none",
                display: "flex",
                alignItems: "center",
                justifyContent: "center",
                padding: "0 6px",
                overflow: "hidden",
                transition: "width 0.25s ease",
              }}
              title={`Stint ${idx + 1}: ${stint.compound} (L${stint.startLap}–L${stint.endLap})`}
            >
              <span
                className="font-mono"
                style={{
                  fontSize: compact ? "0.68rem" : "0.72rem",
                  fontWeight: 600,
                  color: info.color,
                  whiteSpace: "nowrap",
                }}
              >
                {compact || widthPct < 18 ? info.letter : `${info.letter} · ${stint.length}L`}
              </span>
            </div>
          );
        })}

        {currentLap > 0 && currentLap <= maxLaps && (
          <div
            style={{
              position: "absolute",
              left: `${(currentLap / maxLaps) * 100}%`,
              top: 0,
              bottom: 0,
              width: "2px",
              background: "var(--text-primary)",
            }}
          />
        )}
      </div>
    </div>
  );
}
