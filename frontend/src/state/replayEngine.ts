import { useCallback, useEffect, useState } from "react";
import { clampNumber } from "../lib/math";
import type { ParsedTelemetryEnvelope } from "../types/telemetry";

export const REPLAY_SPEEDS = [0.5, 1, 2, 4] as const;
export type ReplaySpeed = (typeof REPLAY_SPEEDS)[number];

export function computeReplayDelayMs(
  speed: ReplaySpeed,
  nextEnvelope: ParsedTelemetryEnvelope | undefined,
): number {
  let baseMs = 420;
  if (nextEnvelope) {
    if (nextEnvelope.event_type === "request_started") {
      baseMs = 240;
    } else if (nextEnvelope.event_type === "stream_complete") {
      baseMs = 360;
    } else if (
      nextEnvelope.event_type === "pivot_protected" ||
      nextEnvelope.event_type === "exit_triggered" ||
      nextEnvelope.event_type === "fail_open"
    ) {
      baseMs = 680;
    } else if (nextEnvelope.event_type === "step_evaluated") {
      const evalBonus = Math.min(180, Math.round(nextEnvelope.payload.eval_ms * 12));
      baseMs = clampNumber(380 + evalBonus, 380, 620);
    }
  }
  const scaled = Math.round(baseMs / speed);
  return clampNumber(scaled, 60, 1800);
}

export interface ReplayController {
  cursor: number;
  maxCursor: number;
  isPlaying: boolean;
  speed: ReplaySpeed;
  play: () => void;
  pause: () => void;
  togglePlay: () => void;
  stepForward: () => void;
  stepBack: () => void;
  scrubTo: (nextCursor: number) => void;
  jumpToEnd: () => void;
  reset: () => void;
  setSpeed: (nextSpeed: ReplaySpeed) => void;
}

export function useReplayController(
  events: readonly ParsedTelemetryEnvelope[],
  resetKey: string,
): ReplayController {
  const maxCursor = events.length;
  const [cursor, setCursor] = useState<number>(maxCursor);
  const [isPlaying, setIsPlaying] = useState<boolean>(false);
  const [speed, setSpeedState] = useState<ReplaySpeed>(1);

  useEffect(() => {
    setIsPlaying(false);
    setCursor(maxCursor);
  }, [resetKey, maxCursor]);

  useEffect(() => {
    if (!isPlaying) {
      return;
    }
    if (cursor >= maxCursor) {
      setIsPlaying(false);
      return;
    }
    const nextEnv = events[cursor];
    const delayMs = computeReplayDelayMs(speed, nextEnv);
    const timerId = window.setTimeout(() => {
      setCursor((prev) => {
        const next = Math.min(maxCursor, prev + 1);
        if (next >= maxCursor) {
          setIsPlaying(false);
        }
        return next;
      });
    }, delayMs);

    return () => {
      window.clearTimeout(timerId);
    };
  }, [isPlaying, cursor, maxCursor, speed, events]);

  const play = useCallback(() => {
    if (maxCursor === 0) {
      return;
    }
    setCursor((prev) => (prev >= maxCursor ? 0 : prev));
    setIsPlaying(true);
  }, [maxCursor]);

  const pause = useCallback(() => {
    setIsPlaying(false);
  }, []);

  const togglePlay = useCallback(() => {
    if (isPlaying) {
      setIsPlaying(false);
    } else {
      play();
    }
  }, [isPlaying, play]);

  const stepForward = useCallback(() => {
    setIsPlaying(false);
    setCursor((prev) => Math.min(maxCursor, prev + 1));
  }, [maxCursor]);

  const stepBack = useCallback(() => {
    setIsPlaying(false);
    setCursor((prev) => Math.max(0, prev - 1));
  }, []);

  const scrubTo = useCallback(
    (nextCursor: number) => {
      setIsPlaying(false);
      setCursor(clampNumber(Math.round(nextCursor), 0, maxCursor));
    },
    [maxCursor],
  );

  const jumpToEnd = useCallback(() => {
    setIsPlaying(false);
    setCursor(maxCursor);
  }, [maxCursor]);

  const reset = useCallback(() => {
    setIsPlaying(false);
    setCursor(0);
  }, []);

  const setSpeed = useCallback((nextSpeed: ReplaySpeed) => {
    setSpeedState(nextSpeed);
  }, []);

  return {
    cursor,
    maxCursor,
    isPlaying,
    speed,
    play,
    pause,
    togglePlay,
    stepForward,
    stepBack,
    scrubTo,
    jumpToEnd,
    reset,
    setSpeed,
  };
}
