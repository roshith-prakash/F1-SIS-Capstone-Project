"use client";

import React from "react";
import { useRaceStore } from "@/store/raceStore";
import { Metric, MetricGrid } from "@/components/ui/Metric";
import { CompoundBadge } from "@/components/ui/CompoundBadge";
import { DecisionCenterpiece } from "@/components/strategy/DecisionCenterpiece";
import { StrategyTimeline } from "@/components/strategy/StrategyTimeline";
import { OpponentModelCard } from "@/components/strategy/OpponentModelCard";
import { RiskIndicator } from "@/components/ui/RiskIndicator";
import { formatGap, formatInterval, formatLapTime } from "@/lib/formatters";

export function OverviewDashboard() {
  const { lapData, currentLap, totalLaps, config } = useRaceStore();
  const ego = lapData?.participants ? lapData.participants[config.driver] : null;
  const strategies = lapData?.strategies || [];
  const topStrat = strategies[0];

  const positionStr = ego?.position ? `P${ego.position}` : "--";
  const positionNum = ego?.position ?? 1;
  const gap = ego?.gap_to_leader;
  const compound = ego?.compound || null;
  const tyreLifeStr = ego?.tyre_life != null ? `${Math.round(ego.tyre_life)} laps` : "--";
  const lastLap = ego?.last_lap_time;

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "20px" }}>
      {/* Clean 4-Metric Telemetry Strip */}
      <MetricGrid columns={4}>
        <Metric
          label="Position"
          value={positionStr}
          highlight={true}
          size="xl"
          subValue={ego?.team || config.driver}
        />

        <Metric
          label="Gap to Leader"
          value={formatGap(gap)}
          size="xl"
          subValue={ego?.interval_ahead != null && ego.position > 1 ? `Interval ${formatInterval(ego.interval_ahead)}` : "Leading"}
        />

        <Metric
          label="Tyre"
          value={
            compound ? (
              <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
                <CompoundBadge compound={compound} size="md" showLabel />
              </div>
            ) : (
              <span>--</span>
            )
          }
          size="lg"
          subValue={`${tyreLifeStr} · Last ${formatLapTime(lastLap)}`}
        />

        <Metric
          label="Race Progress"
          value={`Lap ${currentLap}`}
          size="xl"
          subValue={`of ${totalLaps || "--"} (${totalLaps > 0 ? Math.round((currentLap / totalLaps) * 100) : 0}%)`}
        />
      </MetricGrid>

      {/* Main Two-Column Pit Wall */}
      <div className="sis-grid-overview">
        <DecisionCenterpiece />

        <div style={{ display: "flex", flexDirection: "column", gap: "16px" }}>
          {/* Plan & Risk Summary */}
          {topStrat && (
            <div className="sis-card" style={{ gap: "14px" }}>
              <div className="sis-card-header" style={{ marginBottom: 0 }}>
                <span className="sis-card-title">Race Projection</span>
                <span className="font-mono" style={{ fontSize: "0.74rem", color: "var(--text-secondary)", fontWeight: 600 }}>
                  {Math.round(topStrat.p_win * 100)}% win · {Math.round(topStrat.p_podium * 100)}% podium
                </span>
              </div>

              <StrategyTimeline strategy={topStrat} totalLaps={totalLaps} currentLap={currentLap} compact={true} />

              <div style={{ display: "flex", flexDirection: "column", gap: "8px", paddingTop: "8px", borderTop: "1px solid var(--border-subtle)" }}>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                  <span style={{ fontSize: "0.78rem", color: "var(--text-secondary)" }}>Tyre degradation</span>
                  <RiskIndicator
                    level={(topStrat.tyre_risk ?? 0.3) > 0.65 ? "HIGH" : (topStrat.tyre_risk ?? 0.3) > 0.35 ? "MEDIUM" : "LOW"}
                    size="sm"
                  />
                </div>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                  <span style={{ fontSize: "0.78rem", color: "var(--text-secondary)" }}>Undercut exposure</span>
                  <RiskIndicator
                    level={positionNum > 1 && (ego?.interval_ahead ?? 5.0) < 2.0 ? "HIGH" : "LOW"}
                    size="sm"
                  />
                </div>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                  <span style={{ fontSize: "0.78rem", color: "var(--text-secondary)" }}>Pit-exit traffic</span>
                  <RiskIndicator
                    level={(topStrat.traffic_risk ?? 0.2) > 0.5 ? "HIGH" : "LOW"}
                    size="sm"
                  />
                </div>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                  <span style={{ fontSize: "0.78rem", color: "var(--text-secondary)" }}>Safety Car window</span>
                  <RiskIndicator
                    level={(lapData?.sc_probabilities?.p_sc_h5 ?? 0.08) > 0.15 ? "MEDIUM" : "LOW"}
                    size="sm"
                  />
                </div>
              </div>
            </div>
          )}

          {/* Adjacent Rivals */}
          <OpponentModelCard />
        </div>
      </div>
    </div>
  );
}
