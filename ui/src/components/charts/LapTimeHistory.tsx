"use client";

import React from "react";
import { useRaceStore } from "@/store/raceStore";
import { formatLapTime } from "@/lib/formatters";

export function LapTimeHistory() {
  const { lapHistory, config } = useRaceStore();

  if (lapHistory.length < 2) {
    return (
      <div className="sis-card" style={{ gap: "8px" }}>
        <span className="sis-card-title">Lap Pace ({config.driver})</span>
        <div style={{ fontSize: "0.8rem", color: "var(--text-muted)" }}>
          Advance at least 2 laps to plot lap pace.
        </div>
      </div>
    );
  }

  const validLaps = lapHistory.filter((h) => h.actual_lap_time && h.actual_lap_time > 0);
  if (validLaps.length === 0) return null;

  const minTime = Math.min(...validLaps.map((l) => l.actual_lap_time!));
  const maxTime = Math.max(...validLaps.map((l) => l.actual_lap_time!));
  const range = maxTime - minTime || 1;

  return (
    <div className="sis-card" style={{ gap: "12px" }}>
      <div className="sis-card-header" style={{ marginBottom: 0 }}>
        <span className="sis-card-title">Lap Pace · {config.driver}</span>
        <span className="font-mono" style={{ fontSize: "0.72rem", color: "var(--text-secondary)" }}>
          Best {formatLapTime(minTime)}
        </span>
      </div>

      <div style={{ height: "110px", display: "flex", alignItems: "flex-end", gap: "4px", paddingTop: "8px" }}>
        {validLaps.map((item) => {
          const norm = (item.actual_lap_time! - minTime) / range;
          const barHeight = Math.max(15, (1 - norm) * 85 + 15);
          const isPit = item.recommendation_action.toUpperCase().includes("PIT");

          return (
            <div
              key={item.lap}
              style={{
                flex: 1,
                display: "flex",
                flexDirection: "column",
                alignItems: "center",
                height: "100%",
                justifyContent: "flex-end",
              }}
              title={`Lap ${item.lap}: ${formatLapTime(item.actual_lap_time)} (${item.actual_compound})`}
            >
              <div
                style={{
                  width: "100%",
                  height: `${barHeight}%`,
                  background: isPit ? "var(--f1-red)" : "var(--text-primary)",
                  opacity: isPit ? 0.9 : 0.78,
                  borderRadius: "2px",
                  transition: "height 0.2s ease",
                }}
              />
              <span className="font-mono" style={{ fontSize: "0.62rem", color: "var(--text-muted)", marginTop: "4px" }}>
                {item.lap}
              </span>
            </div>
          );
        })}
      </div>

      <div style={{ display: "flex", justifyContent: "space-between", fontSize: "0.72rem", color: "var(--text-muted)", borderTop: "1px solid var(--border-subtle)", paddingTop: "8px" }}>
        <span>Fastest <strong className="font-mono" style={{ color: "var(--text-primary)" }}>{formatLapTime(minTime)}</strong></span>
        <span>Slowest <strong className="font-mono" style={{ color: "var(--text-primary)" }}>{formatLapTime(maxTime)}</strong></span>
      </div>
    </div>
  );
}
