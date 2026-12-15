"use client";

import React from "react";
import { useRaceStore } from "@/store/raceStore";
import { CompoundBadge } from "@/components/ui/CompoundBadge";
import { TEAM_COLORS } from "@/lib/constants";
import { formatGap, formatLapTime } from "@/lib/formatters";

export function RaceTower() {
  const { lapData, config } = useRaceStore();
  const participants = lapData?.participants ? Object.values(lapData.participants) : [];
  const sorted = [...participants].sort((a, b) => a.position - b.position);

  return (
    <div className="sis-card" style={{ gap: "12px" }}>
      <div className="sis-card-header" style={{ marginBottom: 0 }}>
        <span className="sis-card-title">Classification</span>
        <span className="font-mono" style={{ fontSize: "0.72rem", color: "var(--text-muted)" }}>
          {sorted.length} cars
        </span>
      </div>

      <div style={{ overflowX: "auto" }}>
        <table style={{ width: "100%", borderCollapse: "collapse", fontSize: "0.8rem" }}>
          <thead>
            <tr style={{ borderBottom: "1px solid var(--border)", color: "var(--text-muted)", fontSize: "0.68rem", textTransform: "uppercase", letterSpacing: "0.05em", textAlign: "left" }}>
              <th style={{ padding: "6px 8px", fontWeight: 600 }}>Pos</th>
              <th style={{ padding: "6px 8px", fontWeight: 600 }}>Driver</th>
              <th style={{ padding: "6px 8px", fontWeight: 600 }}>Tyre</th>
              <th style={{ padding: "6px 8px", fontWeight: 600 }}>Gap</th>
              <th style={{ padding: "6px 8px", fontWeight: 600 }}>Last Lap</th>
              <th style={{ padding: "6px 8px", fontWeight: 600, textAlign: "right" }}>Stops</th>
            </tr>
          </thead>
          <tbody>
            {sorted.length === 0 ? (
              <tr>
                <td colSpan={6} style={{ padding: "28px", textAlign: "center", color: "var(--text-muted)" }}>
                  Awaiting telemetry...
                </td>
              </tr>
            ) : (
              sorted.map((p) => {
                const isEgo = p.driver === config.driver;
                const teamColor = TEAM_COLORS[p.team] || "var(--border-strong)";

                return (
                  <tr
                    key={p.driver}
                    style={{
                      borderBottom: "1px solid var(--border-subtle)",
                      background: isEgo ? "var(--f1-red-subtle)" : "transparent",
                    }}
                  >
                    <td className="font-mono" style={{ padding: "7px 8px", fontWeight: 700, color: isEgo ? "var(--f1-red)" : "var(--text-muted)" }}>
                      {p.position}
                    </td>

                    <td style={{ padding: "7px 8px" }}>
                      <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
                        <span
                          style={{
                            width: "2px",
                            height: "14px",
                            background: isEgo ? "var(--f1-red)" : teamColor,
                            borderRadius: "1px",
                          }}
                        />
                        <span className="font-mono" style={{ fontWeight: isEgo ? 700 : 600, color: isEgo ? "var(--f1-red)" : "var(--text-primary)" }}>
                          {p.driver}
                        </span>
                      </div>
                    </td>

                    <td style={{ padding: "7px 8px" }}>
                      <div style={{ display: "flex", alignItems: "center", gap: "6px" }}>
                        <CompoundBadge compound={p.compound} size="sm" />
                        <span className="font-mono" style={{ fontSize: "0.72rem", color: "var(--text-muted)" }}>
                          {Math.round(p.tyre_life)}L
                        </span>
                      </div>
                    </td>

                    <td className="font-mono" style={{ padding: "7px 8px", color: "var(--text-primary)", fontSize: "0.76rem" }}>
                      {formatGap(p.gap_to_leader)}
                    </td>

                    <td className="font-mono" style={{ padding: "7px 8px", color: "var(--text-secondary)", fontSize: "0.76rem" }}>
                      {formatLapTime(p.last_lap_time)}
                    </td>

                    <td className="font-mono" style={{ padding: "7px 8px", textAlign: "right", color: "var(--text-muted)", fontSize: "0.76rem" }}>
                      {p.pit_count}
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
