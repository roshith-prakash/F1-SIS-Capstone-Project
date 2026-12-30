"use client";

import React, { useEffect, useRef } from "react";
import { useRouter } from "next/navigation";
import { useRaceStore } from "@/store/raceStore";
import { useRaceSocket } from "@/hooks/useRaceSocket";
import { AppShell } from "@/components/layout/AppShell";
import { NavSection } from "@/components/layout/Sidebar";
import { OverviewDashboard } from "@/components/dashboard/OverviewDashboard";
import { RaceTower } from "@/components/dashboard/RaceTower";
import { ConditionsPanel } from "@/components/dashboard/ConditionsPanel";
import { StrategyTimeline } from "@/components/strategy/StrategyTimeline";
import { StrategyComparisonTable } from "@/components/strategy/StrategyComparisonTable";
import { PositionDistributionChart } from "@/components/charts/PositionDistributionChart";
import { StrategySandbox } from "@/components/strategy/StrategySandbox";
import { LapTimeHistory } from "@/components/charts/LapTimeHistory";

export default function LiveRaceDashboard() {
  const router = useRouter();
  const { isConfigured, currentLap, totalLaps, lapData, isCalculating, isRaceComplete, socketStatus, batchRemaining } = useRaceStore();
  const { advance } = useRaceSocket();
  const autoAdvancedRef = useRef(false);

  useEffect(() => {
    if (!isConfigured && !lapData) {
      router.push("/");
    }
  }, [isConfigured, lapData, router]);

  useEffect(() => {
    if (!isConfigured) {
      autoAdvancedRef.current = false;
      return;
    }
    if (
      !autoAdvancedRef.current &&
      !lapData &&
      !isCalculating &&
      (socketStatus === "connected" || socketStatus === "error")
    ) {
      autoAdvancedRef.current = true;
      advance();
    }
  }, [isConfigured, lapData, isCalculating, socketStatus, advance]);

  // Continue multi-lap batch simulation sequentially
  useEffect(() => {
    if (
      isConfigured &&
      batchRemaining > 0 &&
      !isCalculating &&
      !isRaceComplete &&
      socketStatus !== "connecting"
    ) {
      advance();
    }
  }, [isConfigured, batchRemaining, isCalculating, isRaceComplete, socketStatus, advance]);

  const topStrat = lapData?.strategies?.[0];

  return (
    <AppShell defaultSection="overview">
      {(activeSection: NavSection) => {
        switch (activeSection) {
          case "overview":
          case "decision":
          case "opponents":
          case "modelinsights":
            return <OverviewDashboard />;

          case "strategy":
            return (
              <div style={{ display: "flex", flexDirection: "column", gap: "20px" }}>
                {topStrat && (
                  <div className="sis-card" style={{ gap: "12px" }}>
                    <div className="sis-card-header" style={{ marginBottom: 0 }}>
                      <span className="sis-card-title">Primary Plan · {topStrat.name}</span>
                      <span className="font-mono" style={{ fontSize: "0.74rem", color: "var(--text-secondary)" }}>
                        Exp P{topStrat.expected_position.toFixed(1)}
                      </span>
                    </div>
                    <StrategyTimeline strategy={topStrat} totalLaps={totalLaps} currentLap={currentLap} />
                  </div>
                )}

                <div className="sis-card" style={{ gap: "14px" }}>
                  <div className="sis-card-header" style={{ marginBottom: 0 }}>
                    <span className="sis-card-title">Candidate Strategies</span>
                    <span className="font-mono" style={{ fontSize: "0.72rem", color: "var(--text-muted)" }}>
                      {(lapData?.strategies || []).length} evaluated
                    </span>
                  </div>
                  <StrategyComparisonTable
                    strategies={lapData?.strategies || []}
                    recommendedId={topStrat?.id}
                  />
                </div>
              </div>
            );

          case "liverace":
          case "analytics":
            return (
              <div className="sis-grid-2">
                <RaceTower />
                <div style={{ display: "flex", flexDirection: "column", gap: "16px" }}>
                  <ConditionsPanel />
                  <LapTimeHistory />
                </div>
              </div>
            );

          case "simulation":
            return (
              <div style={{ display: "flex", flexDirection: "column", gap: "20px" }}>
                <StrategySandbox />
                <PositionDistributionChart />
              </div>
            );

          default:
            return <OverviewDashboard />;
        }
      }}
    </AppShell>
  );
}
