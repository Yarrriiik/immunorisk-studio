import { useEffect, useLayoutEffect, useRef } from "react";
import { LivingStructure } from "./atlas-canvas.js";
export function Scene({
  cohort,
  screen,
  filled,
  changed,
  light,
  skin,
  paused,
}: {
  cohort: number;
  screen: string;
  filled: number;
  changed: boolean;
  light: boolean;
  skin: boolean;
  paused: boolean;
}) {
  const canvas = useRef<HTMLCanvasElement>(null),
    host = useRef<HTMLDivElement>(null);
  const scene = useRef<ReturnType<typeof LivingStructure.create> | null>(null);
  useEffect(() => {
    scene.current = LivingStructure.create(canvas.current!);
    return () => {
      scene.current?.dispose();
      scene.current = null;
    };
  }, []);
  useEffect(() => {
    scene.current?.quality(light);
  }, [light]);
  useEffect(() => {
    scene.current?.select(cohort);
  }, [cohort]);
  useEffect(() => {
    scene.current?.intensity(filled);
    scene.current?.changed(changed);
    scene.current?.skin(skin);
    scene.current?.pause(paused);
  }, [filled, changed, skin, paused]);
  useLayoutEffect(() => {
    let frame = 0,
      animation: Animation | null = null;
    const previous = host.current?.getBoundingClientRect();
    const align = () => {
      const dock = document.querySelector(".structure-dock"),
        h = host.current;
      if (!dock || !h) {
        scene.current?.visible(false);
        if (h) h.hidden = true;
        return;
      }
      const b = dock.getBoundingClientRect();
      h.hidden = false;
      h.dataset.mode = screen === "home" ? "hero" : "work";
      Object.assign(h.style, {
        left: `${b.left}px`,
        top: `${b.top}px`,
        width: `${b.width}px`,
        height: `${b.height}px`,
      });
      scene.current?.mode(screen === "home" ? "hero" : "work");
      scene.current?.visible(b.bottom > 0 && b.top < innerHeight);
      scene.current?.refresh();
    };
    const schedule = () => {
      if (!frame)
        frame = requestAnimationFrame(() => {
          frame = 0;
          align();
        });
    };
    align();
    const h = host.current,
      b = h?.getBoundingClientRect();
    if (
      previous &&
      b &&
      previous.width &&
      !document.documentElement.classList.contains("no-motion") &&
      !matchMedia("(prefers-reduced-motion:reduce)").matches
    ) {
      animation = h!.animate(
        [
          {
            transform: `translate(${previous.left - b.left}px,${previous.top - b.top}px) scale(${previous.width / b.width},${previous.height / b.height})`,
          },
          { transform: "none" },
        ],
        {
          duration: screen === "home" ? 650 : 350,
          easing: "cubic-bezier(.22,.75,.15,1)",
        },
      );
    }
    const resize = new ResizeObserver(schedule);
    const main = document.querySelector("main");
    if (main) resize.observe(main);
    window.addEventListener("scroll", schedule, { passive: true });
    window.addEventListener("resize", schedule);
    return () => {
      cancelAnimationFrame(frame);
      animation?.cancel();
      resize.disconnect();
      window.removeEventListener("scroll", schedule);
      window.removeEventListener("resize", schedule);
    };
  }, [screen]);
  return (
    <div id="structure-host" ref={host} hidden aria-hidden="true">
      <canvas id="persistent-structure" ref={canvas} />
    </div>
  );
}
export function Dock({ compact = false }: { compact?: boolean }) {
  return (
    <div className="structure-dock" data-compact={compact} aria-hidden="true" />
  );
}
export function Mark() {
  return (
    <svg viewBox="0 0 64 64" fill="none" aria-hidden="true">
      <path
        d="M32 5C46 5 57 18 57 32S44 57 32 57 7 44 7 32 18 7 32 7Z"
        stroke="currentColor"
        strokeWidth="2"
      />
      <path
        d="M15 16C29 4 49 15 48 33S25 55 17 42 28 14 41 23 39 48 27 41 24 23 34 26"
        stroke="currentColor"
        strokeWidth="3"
      />
      <circle cx="32" cy="32" r="4" fill="currentColor" />
    </svg>
  );
}
