"use client";

import React, { useEffect, useState } from "react";
import { useRouter } from "next/navigation";
import { fetchAvailableRaces, setupRaceSession } from "@/lib/api";
import { useRaceStore } from "@/store/raceStore";
import { RaceSelector } from "@/components/setup/RaceSelector";
import { DriverSelector } from "@/components/setup/DriverSelector";
import { RiskProfileSelector } from "@/components/setup/RiskProfileSelector";
import { SimulationConfig } from "@/components/setup/SimulationConfig";
import type { RaceAvailableItem } from "@/types/race";

export default function SetupPage() {
  const router = useRouter();
  const { setConfig, setIsConfigured, setSessionInfo, resetSession } = useRaceStore();

  const [races, setRaces] = useState<RaceAvailableItem[]>([]);
  const [loadingRaces, setLoadingRaces] = useState<boolean>(true);
  const [selectedRaceFile, setSelectedRaceFile] = useState<string>("");
  const [availableDrivers, setAvailableDrivers] = useState<string[]>([]);
  const [selectedDriver, setSelectedDriver] = useState<string>("VER");
  const [selectedProfile, setSelectedProfile] = useState<string>("balanced");
  const [rollouts, setRollouts] = useState<number>(20);
  const [horizonLaps, setHorizonLaps] = useState<number>(16);
  const [isLaunching, setIsLaunching] = useState<boolean>(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  useEffect(() => {
    resetSession();
    fetchAvailableRaces()
      .then((data) => {
        setRaces(data);
        if (data.length > 0) {
          const defaultRace =
            data.find((r) => r.name.toLowerCase().includes("italian") && r.year === 2023) ||
            data.find((r) => r.year === 2023) ||
            data[0];

          setSelectedRaceFile(defaultRace.file);
          setAvailableDrivers(defaultRace.drivers);
          if (defaultRace.drivers.includes("VER")) {
            setSelectedDriver("VER");
          } else if (defaultRace.drivers.length > 0) {
            setSelectedDriver(defaultRace.drivers[0]);
          }
        }
      })
      .catch(() => {
        setErrorMsg("Unable to reach backend on port 8000.");
      })
      .finally(() => {
        setLoadingRaces(false);
      });
  }, [resetSession]);

  const handleSelectRace = (file: string) => {
    setSelectedRaceFile(file);
    const found = races.find((r) => r.file === file);
    if (found) {
      setAvailableDrivers(found.drivers);
      if (!found.drivers.includes(selectedDriver) && found.drivers.length > 0) {
        setSelectedDriver(found.drivers[0]);
      }
    }
  };

  const handleLaunch = async () => {
    if (!selectedRaceFile) return;
    setIsLaunching(true);
    setErrorMsg(null);

    const raceItem = races.find((r) => r.file === selectedRaceFile);

    try {
      const resp = await setupRaceSession({
        race_file: selectedRaceFile,
        driver: selectedDriver,
        profile: selectedProfile,
        rollouts,
        horizon_laps: horizonLaps,
      });

      setConfig({
        race_file: selectedRaceFile,
        driver: selectedDriver,
        profile: selectedProfile,
        rollouts,
        horizon_laps: horizonLaps,
        raceName: resp.race_name || raceItem?.name || "Grand Prix",
      });

      setSessionInfo(1, resp.total_laps, resp.driver);
      setIsConfigured(true);
      router.push("/race");
    } catch (err: any) {
      setErrorMsg(err.message || "Failed to initialize race session");
      setIsLaunching(false);
    }
  };

  return (
    <main
      style={{
        minHeight: "100vh",
        background: "var(--bg-app)",
        display: "flex",
        alignItems: "center",
        justifyContent: "center",
        padding: "48px 20px",
      }}
    >
      <div
        className="sis-card fade-in"
        style={{
          width: "100%",
          maxWidth: "620px",
          padding: "32px",
          gap: "24px",
        }}
      >
        {/* Minimal Brand Header */}
        <div style={{ borderBottom: "1px solid var(--border-subtle)", paddingBottom: "18px" }}>
          <div style={{ display: "flex", alignItems: "center", gap: "8px", marginBottom: "6px" }}>
            <span
              style={{
                width: "8px",
                height: "8px",
                borderRadius: "50%",
                background: "var(--f1-red)",
              }}
            />
            <span
              className="font-mono"
              style={{
                fontSize: "0.78rem",
                fontWeight: 700,
                letterSpacing: "0.06em",
                color: "var(--text-secondary)",
              }}
            >
              F1-SIS
            </span>
          </div>
          <h1 style={{ fontSize: "1.35rem", fontWeight: 700, letterSpacing: "-0.02em", color: "var(--text-primary)" }}>
            Pit Wall Strategy Session
          </h1>
          <p style={{ fontSize: "0.84rem", color: "var(--text-secondary)", marginTop: "3px" }}>
            Select a Grand Prix telemetry session and focus driver to begin lap-by-lap strategy evaluation.
          </p>
        </div>

        {errorMsg && (
          <div
            style={{
              background: "var(--color-danger-bg)",
              border: "1px solid var(--f1-red-border)",
              borderRadius: "var(--radius-md)",
              padding: "10px 14px",
              color: "var(--color-danger)",
              fontSize: "0.82rem",
            }}
          >
            {errorMsg}
          </div>
        )}

        <div style={{ display: "flex", flexDirection: "column", gap: "22px" }}>
          <RaceSelector
            races={races}
            selectedRace={selectedRaceFile}
            onSelectRace={handleSelectRace}
            isLoading={loadingRaces}
          />

          <DriverSelector
            drivers={availableDrivers}
            selectedDriver={selectedDriver}
            onSelectDriver={setSelectedDriver}
          />

          <RiskProfileSelector
            selectedProfile={selectedProfile}
            onSelectProfile={setSelectedProfile}
          />

          <SimulationConfig
            rollouts={rollouts}
            horizonLaps={horizonLaps}
            onChangeRollouts={setRollouts}
            onChangeHorizon={setHorizonLaps}
          />

          <button
            type="button"
            onClick={handleLaunch}
            disabled={isLaunching || !selectedRaceFile}
            className="btn-next-lap"
            style={{
              width: "100%",
              justifyContent: "center",
              padding: "12px 16px",
              fontSize: "0.9rem",
            }}
          >
            {isLaunching ? "Initialising session..." : "Launch Pit Wall"}
          </button>
        </div>
      </div>
    </main>
  );
}
