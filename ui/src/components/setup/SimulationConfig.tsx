"use client";

import React from "react";

interface SimulationConfigProps {
  rollouts: number;
  horizonLaps: number;
  onChangeRollouts: (val: number) => void;
  onChangeHorizon: (val: number) => void;
}

export function SimulationConfig({
  rollouts,
  horizonLaps,
  onChangeRollouts,
  onChangeHorizon,
}: SimulationConfigProps) {
  return (
    <div
      style={{
        borderTop: "1px solid var(--border-subtle)",
        paddingTop: "18px",
        display: "grid",
        gridTemplateColumns: "1fr 1fr",
        gap: "20px",
      }}
    >
      <div>
        <div style={{ display: "flex", justifyContent: "space-between", marginBottom: "6px", fontSize: "0.76rem" }}>
          <span style={{ fontWeight: 600, color: "var(--text-secondary)" }}>Monte Carlo Rollouts</span>
          <span className="font-mono" style={{ fontWeight: 600, color: "var(--text-primary)" }}>
            {rollouts}
          </span>
        </div>
        <input
          type="range"
          min={5}
          max={100}
          step={5}
          value={rollouts}
          onChange={(e) => onChangeRollouts(parseInt(e.target.value, 10))}
          style={{ width: "100%", accentColor: "var(--text-primary)", cursor: "pointer" }}
        />
      </div>

      <div>
        <div style={{ display: "flex", justifyContent: "space-between", marginBottom: "6px", fontSize: "0.76rem" }}>
          <span style={{ fontWeight: 600, color: "var(--text-secondary)" }}>Lookahead Horizon</span>
          <span className="font-mono" style={{ fontWeight: 600, color: "var(--text-primary)" }}>
            {horizonLaps} laps
          </span>
        </div>
        <input
          type="range"
          min={5}
          max={40}
          step={1}
          value={horizonLaps}
          onChange={(e) => onChangeHorizon(parseInt(e.target.value, 10))}
          style={{ width: "100%", accentColor: "var(--text-primary)", cursor: "pointer" }}
        />
      </div>
    </div>
  );
}
