"use client";

import React from "react";
import type { RaceAvailableItem } from "@/types/race";

interface RaceSelectorProps {
  races: RaceAvailableItem[];
  selectedRace: string;
  onSelectRace: (file: string) => void;
  isLoading?: boolean;
}

export function RaceSelector({
  races,
  selectedRace,
  onSelectRace,
  isLoading = false,
}: RaceSelectorProps) {
  const years = Array.from(new Set(races.map((r) => r.year))).sort((a, b) => b - a);

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "6px" }}>
      <label
        style={{
          fontSize: "0.74rem",
          fontWeight: 600,
          color: "var(--text-secondary)",
        }}
      >
        Grand Prix Session
      </label>

      <div style={{ position: "relative" }}>
        <select
          value={selectedRace}
          onChange={(e) => onSelectRace(e.target.value)}
          disabled={isLoading || races.length === 0}
          style={{
            width: "100%",
            background: "var(--surface)",
            border: "1px solid var(--border)",
            borderRadius: "var(--radius-md)",
            color: "var(--text-primary)",
            padding: "9px 32px 9px 12px",
            fontSize: "0.88rem",
            fontWeight: 500,
            outline: "none",
            cursor: "pointer",
            appearance: "none",
            WebkitAppearance: "none",
          }}
        >
          {isLoading && <option>Loading sessions...</option>}
          {!isLoading && races.length === 0 && <option>No races available</option>}

          {years.map((year) => (
            <optgroup key={year} label={`${year} Season`}>
              {races
                .filter((r) => r.year === year)
                .map((race) => (
                  <option key={race.file} value={race.file}>
                    {race.name}
                  </option>
                ))}
            </optgroup>
          ))}
        </select>
        <span
          style={{
            position: "absolute",
            right: "12px",
            top: "50%",
            transform: "translateY(-50%)",
            pointerEvents: "none",
            color: "var(--text-muted)",
            fontSize: "0.7rem",
          }}
        >
          ▾
        </span>
      </div>
    </div>
  );
}
