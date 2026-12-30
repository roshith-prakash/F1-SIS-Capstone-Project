"use client";

import { useEffect, useCallback, useRef } from "react";
import { useRaceStore } from "@/store/raceStore";
import { WS_BASE_URL } from "@/lib/constants";
import { advanceRaceLap, fetchRaceHistory, setRaceOverride } from "@/lib/api";

let socketInstance: WebSocket | null = null;
let reconnectTimer: ReturnType<typeof setTimeout> | null = null;

export function useRaceSocket() {
  const {
    startLapCalculation,
    updateProgress,
    applyLapComplete,
    setRaceComplete,
    setSocketStatus,
    setSessionInfo,
    setIsConfigured,
    setError,
    setActiveOverride,
    setAdoptedStrategyId,
    isCalculating,
    isRaceComplete,
    socketStatus,
    currentLap,
    totalLaps,
    lapData,
  } = useRaceStore();

  const connectRef = useRef<() => void>(() => {});

  const connect = useCallback(() => {
    if (typeof window === "undefined") return;
    if (
      socketInstance &&
      (socketInstance.readyState === WebSocket.OPEN ||
        socketInstance.readyState === WebSocket.CONNECTING)
    ) {
      return;
    }

    setSocketStatus("connecting");

    try {
      const ws = new WebSocket(WS_BASE_URL);
      socketInstance = ws;

      ws.onopen = () => {
        setSocketStatus("connected");
      };

      ws.onmessage = (event) => {
        try {
          const msg = JSON.parse(event.data);
          switch (msg.event) {
            case "connected":
              if (msg.total_laps && msg.is_initialised) {
                setSessionInfo(msg.current_lap || 1, msg.total_laps, msg.driver);
                setIsConfigured(true);
                if (!useRaceStore.getState().lapData) {
                  fetchRaceHistory()
                    .then((items) => {
                      items.forEach((item) => {
                        if (item.full_data) {
                          applyLapComplete(item.full_data);
                        }
                      });
                    })
                    .catch(() => {
                      // ignore if history unavailable
                    });
                }
              }
              break;

            case "lap_start":
              startLapCalculation(msg.lap, msg.total);
              break;

            case "progress":
              updateProgress(msg.message, msg.pct);
              break;

            case "lap_complete":
              applyLapComplete(msg.data);
              break;

            case "override_updated":
              if ("active_override" in msg) {
                setActiveOverride(msg.active_override ?? null);
              }
              if ("adopted_strategy_id" in msg) {
                setAdoptedStrategyId(msg.adopted_strategy_id ?? null);
              }
              break;

            case "race_complete":
              setRaceComplete(msg.total_laps);
              break;

            case "error":
              setError(msg.message || "An unknown error occurred during calculation");
              break;

            default:
              break;
          }
        } catch {
          // ignore parse errors
        }
      };

      ws.onerror = () => {
        setSocketStatus("error");
      };

      ws.onclose = () => {
        setSocketStatus("disconnected");
        if (useRaceStore.getState().isCalculating) {
          setError("WebSocket connection lost during lap calculation.");
        }
        socketInstance = null;
        if (reconnectTimer) clearTimeout(reconnectTimer);
        reconnectTimer = setTimeout(() => {
          connectRef.current();
        }, 3000);
      };
    } catch {
      setSocketStatus("error");
    }
  }, [
    startLapCalculation,
    updateProgress,
    applyLapComplete,
    setRaceComplete,
    setSocketStatus,
    setSessionInfo,
    setIsConfigured,
    setError,
    setActiveOverride,
    setAdoptedStrategyId,
  ]);

  useEffect(() => {
    connectRef.current = connect;
    connect();
  }, [connect]);

  const armOverride = useCallback(
    async (
      action: string,
      compound?: string,
      strategy_id?: string,
      target_lap?: number
    ) => {
      if (socketInstance && socketInstance.readyState === WebSocket.OPEN) {
        socketInstance.send(
          JSON.stringify({ event: "set_override", action, compound, strategy_id, target_lap })
        );
      } else {
        try {
          const res = await setRaceOverride(action, compound, strategy_id, target_lap);
          if ("active_override" in res) {
            setActiveOverride(res.active_override ?? null);
          }
          if ("adopted_strategy_id" in res) {
            setAdoptedStrategyId(res.adopted_strategy_id ?? null);
          } else if (action === "adopt_strategy") {
            setAdoptedStrategyId(res.strategy_id ?? strategy_id ?? null);
          }
        } catch (err: unknown) {
          const message = err instanceof Error ? err.message : "Failed to set strategy override";
          setError(message);
          throw err;
        }
      }
    },
    [setActiveOverride, setAdoptedStrategyId, setError]
  );

  const advance = useCallback(async () => {
    if (isCalculating || isRaceComplete) return;

    if (socketInstance && socketInstance.readyState === WebSocket.OPEN) {
      socketInstance.send(JSON.stringify({ event: "advance" }));
    } else {
      // Fallback to HTTP REST endpoint
      try {
        const nextLap = lapData ? currentLap + 1 : currentLap || 1;
        startLapCalculation(nextLap, totalLaps);
        const data = await advanceRaceLap();
        if ("status" in data) {
          if (data.status === "complete") {
            setRaceComplete(data.lap);
          }
        } else if (data.lap) {
          applyLapComplete(data);
        }
      } catch (err: unknown) {
        const message = err instanceof Error ? err.message : "Failed to advance lap via REST";
        setError(message);
      }
    }
  }, [
    isCalculating,
    isRaceComplete,
    currentLap,
    totalLaps,
    lapData,
    startLapCalculation,
    applyLapComplete,
    setRaceComplete,
    setError,
  ]);

  return {
    advance,
    armOverride,
    isConnected: socketStatus === "connected",
  };
}
