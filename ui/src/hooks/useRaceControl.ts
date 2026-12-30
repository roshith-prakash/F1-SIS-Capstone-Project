"use client";

import { useEffect, useCallback } from "react";
import { useRaceSocket } from "./useRaceSocket";
import { useRaceStore } from "@/store/raceStore";

export function useRaceControl() {
  const { advance, isConnected } = useRaceSocket();
  const {
    isCalculating,
    isRaceComplete,
    currentLap,
    totalLaps,
    lapData,
    batchRemaining,
    batchTotal,
    batchDone,
    startBatch,
    cancelBatch,
  } = useRaceStore();

  const remainingLaps = totalLaps > 0
    ? Math.max(0, totalLaps - (lapData ? currentLap : Math.max(0, currentLap - 1)))
    : 99;

  const advanceLaps = useCallback(
    (count: number) => {
      if (isCalculating || isRaceComplete || batchRemaining > 0) return;
      const requested = Math.max(1, Math.floor(count));
      const steps = totalLaps > 0 ? Math.min(requested, remainingLaps) : requested;
      if (steps > 0) {
        startBatch(steps);
      }
    },
    [isCalculating, isRaceComplete, batchRemaining, totalLaps, remainingLaps, startBatch]
  );

  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if (
        e.target instanceof HTMLInputElement ||
        e.target instanceof HTMLSelectElement ||
        e.target instanceof HTMLTextAreaElement
      ) {
        return;
      }

      if (e.code === "Space" || e.code === "ArrowRight") {
        e.preventDefault();
        if (!isCalculating && !isRaceComplete && batchRemaining === 0) {
          advance();
        }
      }
    };

    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [advance, isCalculating, isRaceComplete, batchRemaining]);

  return {
    advance,
    advanceLaps,
    cancelBatch,
    isCalculating,
    isRaceComplete,
    currentLap,
    totalLaps,
    remainingLaps,
    batchRemaining,
    batchTotal,
    batchDone,
    isConnected,
  };
}
