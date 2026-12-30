"use client";

import React from "react";
import { useRaceStore } from "@/store/raceStore";

export function PositionDistributionChart() {
  const { lapData } = useRaceStore();
  const strategies = lapData?.strategies || [];

  if (strategies.length === 0) return null;

  return (
    <div className="sis-card" style={{ gap: "14px" }}>
      <div className="sis-card-header" style={{ marginBottom: 0 }}>
        <span className="sis-card-title">Finishing Distribution</span>
      </div>

      <div style={{ display: "flex", flexDirection: "column", gap: "12px" }}>
        {strategies.slice(0, 4).map((strat, idx) => {
          const pWin = Math.round(strat.p_win * 100);
          const pPodium = Math.max(0, Math.round(strat.p_podium * 100) - pWin);
          const pTop5 = Math.max(0, Math.round(strat.p_top5 * 100) - pWin - pPodium);
          const pPoints = Math.max(0, Math.round(strat.p_points * 100) - pWin - pPodium - pTop5);
          const pOther = Math.max(0, 100 - pWin - pPodium - pTop5 - pPoints);

          return (
            <div key={strat.id} style={{ display: "flex", flexDirection: "column", gap: "4px" }}>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "baseline", gap: "8px", fontSize: "0.8rem" }}>
                <span style={{ color: "var(--text-primary)", fontWeight: 500, minWidth: 0, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                  {idx + 1}. {strat.name}
                </span>
                <span className="font-mono" style={{ color: "var(--text-secondary)", fontWeight: 600, flexShrink: 0 }}>
                  P{strat.expected_position.toFixed(1)}
                </span>
              </div>

              <div
                style={{
                  height: "10px",
                  background: "var(--surface-secondary)",
                  borderRadius: "var(--radius-xs)",
                  overflow: "hidden",
                  display: "flex",
                }}
              >
                {pWin > 0 && <div style={{ width: `${pWin}%`, background: "var(--f1-red)" }} title={`Win: ${pWin}%`} />}
                {pPodium > 0 && <div style={{ width: `${pPodium}%`, background: "var(--color-warning)" }} title={`Podium: ${pPodium}%`} />}
                {pTop5 > 0 && <div style={{ width: `${pTop5}%`, background: "var(--color-info)" }} title={`Top 5: ${pTop5}%`} />}
                {pPoints > 0 && <div style={{ width: `${pPoints}%`, background: "var(--color-success)" }} title={`Points: ${pPoints}%`} />}
                {pOther > 0 && <div style={{ width: `${pOther}%`, background: "var(--border-strong)" }} title={`Outside points: ${pOther}%`} />}
              </div>
            </div>
          );
        })}

        <div
          style={{
            display: "flex",
            flexWrap: "wrap",
            gap: "14px",
            fontSize: "0.72rem",
            color: "var(--text-muted)",
            paddingTop: "8px",
            borderTop: "1px solid var(--border-subtle)",
          }}
        >
          <span style={{ display: "flex", alignItems: "center", gap: "5px" }}>
            <span style={{ width: "8px", height: "8px", background: "var(--f1-red)", borderRadius: "2px" }} />
            <span>P1</span>
          </span>
          <span style={{ display: "flex", alignItems: "center", gap: "5px" }}>
            <span style={{ width: "8px", height: "8px", background: "var(--color-warning)", borderRadius: "2px" }} />
            <span>P2–3</span>
          </span>
          <span style={{ display: "flex", alignItems: "center", gap: "5px" }}>
            <span style={{ width: "8px", height: "8px", background: "var(--color-info)", borderRadius: "2px" }} />
            <span>P4–5</span>
          </span>
          <span style={{ display: "flex", alignItems: "center", gap: "5px" }}>
            <span style={{ width: "8px", height: "8px", background: "var(--color-success)", borderRadius: "2px" }} />
            <span>P6–10</span>
          </span>
          <span style={{ display: "flex", alignItems: "center", gap: "5px" }}>
            <span style={{ width: "8px", height: "8px", background: "var(--border-strong)", borderRadius: "2px" }} />
            <span>P11+</span>
          </span>
        </div>
      </div>
    </div>
  );
}
