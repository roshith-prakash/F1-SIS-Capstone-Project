"use client";

import React from "react";
import { useRaceStore } from "@/store/raceStore";
import { CompoundBadge } from "@/components/ui/CompoundBadge";
import { formatLapTime } from "@/lib/formatters";

export function StrategicDivergenceLog() {
  const { lapHistory } = useRaceStore();

  return (
    <div className="sis-card" style={{ flex: 1, gap: "12px" }}>
      <div className="sis-card-header" style={{ marginBottom: 0 }}>
        <span className="sis-card-title">Decision Log</span>
        <span className="font-mono" style={{ fontSize: "0.72rem", color: "var(--text-muted)" }}>
          {lapHistory.length} laps
        </span>
      </div>

      <div className="table-scroll" style={{ maxHeight: "440px", overflowY: "auto" }}>
        <table style={{ width: "100%", borderCollapse: "collapse", fontSize: "0.8rem" }}>
          <thead>
            <tr style={{ borderBottom: "1px solid var(--border)", color: "var(--text-muted)", fontSize: "0.68rem", textTransform: "uppercase", letterSpacing: "0.05em", textAlign: "left" }}>
              <th style={{ padding: "6px 8px", fontWeight: 600 }}>Lap</th>
              <th style={{ padding: "6px 8px", fontWeight: 600 }}>Call</th>
              <th style={{ padding: "6px 8px", fontWeight: 600 }}>Pos</th>
              <th style={{ padding: "6px 8px", fontWeight: 600 }}>Tyre</th>
              <th style={{ padding: "6px 8px", fontWeight: 600 }}>Age</th>
              <th style={{ padding: "6px 8px", fontWeight: 600, textAlign: "right" }}>Pace</th>
            </tr>
          </thead>
          <tbody>
            {lapHistory.length === 0 ? (
              <tr>
                <td colSpan={6} style={{ padding: "28px", textAlign: "center", color: "var(--text-muted)" }}>
                  No lap history recorded yet.
                </td>
              </tr>
            ) : (
              lapHistory.map((h) => {
                const isPit = h.recommendation_action.toUpperCase().includes("PIT");
                return (
                  <tr
                    key={h.lap}
                    style={{
                      borderBottom: "1px solid var(--border-subtle)",
                      background: isPit ? "var(--f1-red-subtle)" : "transparent",
                    }}
                  >
                    <td className="font-mono" style={{ padding: "7px 8px", fontWeight: 600, color: "var(--text-primary)" }}>
                      L{h.lap}
                    </td>
                    <td className="font-mono" style={{ padding: "7px 8px", fontWeight: 600, color: isPit ? "var(--f1-red)" : "var(--text-primary)" }}>
                      {h.recommendation_action}
                    </td>
                    <td className="font-mono" style={{ padding: "7px 8px", color: "var(--text-secondary)" }}>
                      P{h.actual_position}
                    </td>
                    <td style={{ padding: "7px 8px" }}>
                      <CompoundBadge compound={h.actual_compound} size="sm" />
                    </td>
                    <td className="font-mono" style={{ padding: "7px 8px", color: "var(--text-secondary)" }}>
                      {Math.round(h.actual_tyre_life)}L
                    </td>
                    <td className="font-mono" style={{ padding: "7px 8px", textAlign: "right", color: "var(--text-primary)" }}>
                      {formatLapTime(h.actual_lap_time)}
                    </td>
                  </tr>
                );
              })
            )}
          </tbody>
        </table>
      </div>
    </div>
  );
}
