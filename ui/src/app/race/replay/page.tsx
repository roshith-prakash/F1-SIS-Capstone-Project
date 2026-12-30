"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import { useRaceStore } from "@/store/raceStore";
import { fetchRaceHistory } from "@/lib/api";
import { LapScrubber } from "@/components/replay/LapScrubber";
import { StrategicDivergenceLog } from "@/components/replay/StrategicDivergenceLog";
import { CompoundBadge } from "@/components/ui/CompoundBadge";
import { formatScore, formatLapTime } from "@/lib/formatters";

export function ReplayPage() {
  const { lapHistory, config, currentLap, applyLapComplete } = useRaceStore();
  const [selectedLap, setSelectedLap] = useState<number>(currentLap || 1);

  useEffect(() => {
    if (lapHistory.length === 0) {
      fetchRaceHistory()
        .then((items) => {
          items.forEach((item) => {
            if (item.full_data) {
              applyLapComplete(item.full_data);
            }
          });
          if (items.length > 0) {
            setSelectedLap(items[items.length - 1].lap);
          }
        })
        .catch(() => {
          // ignore if backend not initialized
        });
    }
  }, [lapHistory.length, applyLapComplete]);

  const activeRecord = lapHistory.find((h) => h.lap === selectedLap) || lapHistory[lapHistory.length - 1];

  return (
    <div style={{ minHeight: "100vh", background: "var(--bg-app)" }}>
      <div style={{ maxWidth: "1180px", margin: "0 auto", padding: "28px 24px 48px 24px" }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "24px", gap: "16px" }}>
          <div>
            <h1 style={{ fontSize: "1.25rem", fontWeight: 700, color: "var(--text-primary)", letterSpacing: "-0.02em" }}>
              Session Replay
            </h1>
            <p style={{ fontSize: "0.82rem", color: "var(--text-secondary)", marginTop: "2px" }}>
              {config.raceName || "Grand Prix"} · {config.driver} · <span style={{ textTransform: "capitalize" }}>{config.profile}</span>
            </p>
          </div>

          <Link href="/race" className="btn-secondary" style={{ textDecoration: "none" }}>
            Back to Pit Wall
          </Link>
        </div>

        <LapScrubber selectedLap={selectedLap} onSelectLap={setSelectedLap} />

        <div style={{ display: "grid", gridTemplateColumns: "320px 1fr", gap: "20px", alignItems: "start" }}>
          <div className="sis-card" style={{ gap: "16px" }}>
            <span className="sis-card-title">Snapshot · Lap {selectedLap}</span>

            {activeRecord ? (
              <div style={{ display: "flex", flexDirection: "column", gap: "14px" }}>
                <div
                  style={{
                    background: activeRecord.recommendation_action.toUpperCase().includes("PIT")
                      ? "var(--f1-red-subtle)"
                      : "var(--surface-secondary)",
                    padding: "14px",
                    borderRadius: "var(--radius-md)",
                    border: `1px solid ${
                      activeRecord.recommendation_action.toUpperCase().includes("PIT")
                        ? "var(--f1-red-border)"
                        : "var(--border-subtle)"
                    }`,
                  }}
                >
                  <div style={{ fontSize: "0.7rem", color: "var(--text-muted)", fontWeight: 600 }}>Call</div>
                  <div
                    className="font-mono"
                    style={{
                      fontSize: "1.3rem",
                      fontWeight: 700,
                      color: activeRecord.recommendation_action.toUpperCase().includes("PIT")
                        ? "var(--f1-red)"
                        : "var(--text-primary)",
                      marginTop: "2px",
                    }}
                  >
                    {activeRecord.recommendation_action}
                  </div>
                  <div style={{ fontSize: "0.78rem", color: "var(--text-secondary)", marginTop: "4px" }}>
                    Score <strong className="font-mono">{formatScore(activeRecord.recommendation_score)}</strong>
                  </div>
                </div>

                <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "10px" }}>
                  <div style={{ padding: "10px 12px", background: "var(--surface-secondary)", borderRadius: "var(--radius-sm)" }}>
                    <div style={{ fontSize: "0.68rem", color: "var(--text-muted)" }}>Position</div>
                    <div className="font-mono" style={{ fontSize: "1.15rem", fontWeight: 700, marginTop: "2px" }}>
                      P{activeRecord.actual_position}
                    </div>
                  </div>
                  <div style={{ padding: "10px 12px", background: "var(--surface-secondary)", borderRadius: "var(--radius-sm)" }}>
                    <div style={{ fontSize: "0.68rem", color: "var(--text-muted)" }}>Lap Time</div>
                    <div className="font-mono" style={{ fontSize: "1rem", fontWeight: 700, marginTop: "2px" }}>
                      {formatLapTime(activeRecord.actual_lap_time)}
                    </div>
                  </div>
                </div>

                <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", paddingTop: "8px", borderTop: "1px solid var(--border-subtle)" }}>
                  <CompoundBadge compound={activeRecord.actual_compound} size="sm" showLabel />
                  <span className="font-mono" style={{ fontSize: "0.78rem", color: "var(--text-secondary)" }}>
                    {Math.round(activeRecord.actual_tyre_life)} laps
                  </span>
                </div>
              </div>
            ) : (
              <div style={{ color: "var(--text-muted)", fontSize: "0.82rem" }}>
                No record for this lap.
              </div>
            )}
          </div>

          <StrategicDivergenceLog />
        </div>
      </div>
    </div>
  );
}

export default ReplayPage;
