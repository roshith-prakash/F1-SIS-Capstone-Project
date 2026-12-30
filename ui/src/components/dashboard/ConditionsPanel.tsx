"use client";

import React from "react";
import { useRaceStore } from "@/store/raceStore";

export function ConditionsPanel() {
  const { lapData } = useRaceStore();
  const cond = lapData?.conditions;

  const trackTemp = cond?.track_temp ? `${Math.round(cond.track_temp)}°C` : "--";
  const airTemp = cond?.air_temp ? `${Math.round(cond.air_temp)}°C` : "--";
  const isRaining = cond?.rainfall ?? false;

  return (
    <div className="sis-card" style={{ gap: "12px" }}>
      <span className="sis-card-title">Track Conditions</span>

      <div style={{ display: "grid", gridTemplateColumns: "repeat(3, minmax(0, 1fr))", gap: "10px" }}>
        <div>
          <div style={{ fontSize: "0.7rem", color: "var(--text-muted)" }}>Track</div>
          <div className="font-mono" style={{ fontSize: "1.05rem", fontWeight: 600, color: "var(--text-primary)", marginTop: "2px" }}>
            {trackTemp}
          </div>
        </div>

        <div>
          <div style={{ fontSize: "0.7rem", color: "var(--text-muted)" }}>Air</div>
          <div className="font-mono" style={{ fontSize: "1.05rem", fontWeight: 600, color: "var(--text-primary)", marginTop: "2px" }}>
            {airTemp}
          </div>
        </div>

        <div>
          <div style={{ fontSize: "0.7rem", color: "var(--text-muted)" }}>Surface</div>
          <div
            className="font-mono"
            style={{
              fontSize: "1.05rem",
              fontWeight: 600,
              color: isRaining ? "var(--color-info)" : "var(--color-success)",
              marginTop: "2px",
            }}
          >
            {isRaining ? "Wet" : "Dry"}
          </div>
        </div>
      </div>
    </div>
  );
}
