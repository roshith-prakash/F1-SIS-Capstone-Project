"use client";

import React from "react";
import { useRaceStore } from "@/store/raceStore";

interface LapScrubberProps {
  selectedLap: number;
  onSelectLap: (lap: number) => void;
}

export function LapScrubber({ selectedLap, onSelectLap }: LapScrubberProps) {
  const { lapHistory, totalLaps } = useRaceStore();
  const maxLap = lapHistory.length > 0 ? Math.max(...lapHistory.map((h) => h.lap)) : 1;

  return (
    <div className="sis-card" style={{ marginBottom: "20px", gap: "10px" }}>
      <div className="sis-card-header" style={{ marginBottom: 0 }}>
        <span className="sis-card-title">Lap Scrubber</span>
        <span className="font-mono" style={{ fontSize: "0.95rem", fontWeight: 700, color: "var(--text-primary)" }}>
          Lap {selectedLap} / {totalLaps || maxLap}
        </span>
      </div>

      <input
        type="range"
        min={1}
        max={maxLap}
        value={selectedLap}
        onChange={(e) => onSelectLap(parseInt(e.target.value, 10))}
        style={{ width: "100%", accentColor: "var(--f1-red)", cursor: "pointer" }}
      />

      <div style={{ display: "flex", justifyContent: "space-between", fontSize: "0.72rem", color: "var(--text-muted)" }}>
        <span>Lap 1</span>
        <span>Lap {maxLap}</span>
      </div>
    </div>
  );
}
