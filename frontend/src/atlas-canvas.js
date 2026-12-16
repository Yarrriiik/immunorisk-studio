/* Original procedural atlas. Segments describe input state, never model output. */
"use strict";
const LivingStructure = (() => {
  const tau = Math.PI * 2;
  const shapes = [
    (u, v) => {
      const r = 0.62 + 0.2 * Math.cos(3 * u),
        t = 0.115;
      return [
        (r + t * Math.cos(v)) * Math.cos(2 * u),
        (r + t * Math.cos(v)) * Math.sin(2 * u),
        0.29 * Math.sin(3 * u) + t * Math.sin(v),
      ];
    },
    (u, v) => {
      const r = 0.57 + 0.13 * Math.cos(4 * u),
        t = 0.22;
      return [
        (r + t * Math.cos(v)) * Math.cos(u),
        (r + t * Math.cos(v)) * Math.sin(u),
        t * Math.sin(v) + 0.23 * Math.sin(2 * u),
      ];
    },
    (u, v) => {
      const r = 0.64 + 0.12 * Math.cos(5 * u);
      return [
        r * Math.cos(u) * Math.sin(v),
        r * Math.sin(u) * Math.sin(v),
        0.65 * Math.cos(v) + 0.08 * Math.sin(3 * u),
      ];
    },
    (u, v) => {
      const t = 0.14 + 0.055 * Math.cos(4 * u);
      return [
        (0.62 + t * Math.cos(v)) * Math.cos(u),
        (0.62 + t * Math.cos(v)) * Math.sin(u),
        0.31 * Math.sin(3 * u) + t * Math.sin(v),
      ];
    },
  ];
  function create(canvas) {
    const ctx = canvas.getContext("2d");
    if (!ctx)
      return {
        select() {},
        intensity() {},
        mode() {},
        visible() {},
        focus() {},
        changed() {},
        quality() {},
        skin() {},
        pause() {},
        paused: () => true,
        refresh() {},
        dispose() {},
      };
    const query = matchMedia("(prefers-reduced-motion:reduce)"),
      coarse = matchMedia("(pointer:coarse)");
    let light = coarse.matches,
      paused = false,
      skin = true,
      mode = "hero",
      visible = true,
      dead = false,
      selected = 0,
      focus = -1,
      changed = false;
    let rings,
      strands,
      points,
      faces,
      sorted,
      width = 1,
      height = 1,
      frame = 0,
      last = 0,
      angle = 0.12,
      mx = 0,
      my = 0,
      tx = 0,
      ty = 0,
      power = 1,
      activePower = 1,
      dirty = true;
    let sampleTotal = 0,
      sampleCount = 0,
      worst = 0,
      pixelRatio = 0;
    const still = () =>
      query.matches || document.documentElement.classList.contains("no-motion");
    const palette = () =>
      document.documentElement.dataset.theme === "dark"
        ? ["143,183,255", "119,164,255", "#c6ed96"]
        : ["22,65,209", "35,74,224", "#214ddd"];
    function build() {
      rings = light ? 54 : 90;
      strands = light ? 12 : 18;
      points = Array.from({ length: rings * strands }, (_, i) => {
        const u = (Math.floor(i / strands) / rings) * tau,
          v = ((i % strands) / strands) * tau,
          p = shapes[selected](u, v);
        return { u, v, p: p.slice(), target: p, screen: [0, 0, 0] };
      });
      sorted = points.slice();
      faces = [];
      for (let r = 0; r < rings; r++)
        for (let s = 0; s < strands; s++)
          faces.push({
            ids: [
              r * strands + s,
              ((r + 1) % rings) * strands + s,
              ((r + 1) % rings) * strands + ((s + 1) % strands),
              r * strands + ((s + 1) % strands),
            ],
            depth: 0,
            light: Math.max(0, Math.cos((s / strands) * tau - 0.7)),
            group: Math.min(2, Math.floor((r / rings) * 3)),
          });
      canvas.dataset.vertices = String(points.length);
      dirty = true;
    }
    function project(p, x, y, z) {
      const turn = angle + mx * 0.3 + selected * 0.34,
        tilt = 0.95 + my * 0.2 - selected * 0.07,
        c = Math.cos(turn),
        s = Math.sin(turn),
        xx = x * c - z * s,
        zz = x * s + z * c,
        yy = y * Math.cos(tilt) - zz * Math.sin(tilt),
        depth = y * Math.sin(tilt) + zz * Math.cos(tilt),
        perspective = 2.9 / (2.9 - depth);
      const scale = Math.min(height * 0.36, width * 0.32);
      p[0] =
        width * (selected === 1 ? 0.47 : selected === 3 ? 0.54 : 0.5) +
        xx * scale * perspective;
      p[1] = height * 0.5 + yy * scale * perspective;
      p[2] = depth;
    }
    function draw(now = 0, snap = false) {
      if (dead || !width || !height) return false;
      const begin = performance.now(),
        isStill = still(),
        dt = last ? Math.min((now - last) / 16.67, 3) : 1;
      last = now;
      const ease = isStill || snap ? 1 : 1 - Math.pow(0.86, dt);
      if (mode === "hero" && !isStill && !paused && !snap) angle += 0.0013 * dt;
      mx += (tx - mx) * ease;
      my += (ty - my) * ease;
      activePower += (power - activePower) * ease;
      const colors = palette();
      ctx.clearRect(0, 0, width, height);
      let remaining =
        Math.abs(tx - mx) + Math.abs(ty - my) + Math.abs(power - activePower);
      if (mode === "hero") {
        ctx.fillStyle = `rgba(${colors[0]},.12)`;
        for (let y = 20; y < height; y += 36)
          for (let x = 20; x < width; x += 36) ctx.fillRect(x, y, 1, 1);
      }
      for (const point of points) {
        for (let k = 0; k < 3; k++) {
          const d = point.target[k] - point.p[k];
          remaining = Math.max(remaining, Math.abs(d));
          point.p[k] += d * ease;
        }
        const breathe =
          mode === "hero" && !isStill && !paused
            ? 1 + 0.012 * Math.sin(now * 0.0005 + point.u * 2)
            : 1;
        project(
          point.screen,
          point.p[0] * breathe,
          point.p[1] * breathe,
          point.p[2],
        );
      }
      if (skin) {
        for (const f of faces)
          f.depth =
            (points[f.ids[0]].screen[2] +
              points[f.ids[1]].screen[2] +
              points[f.ids[2]].screen[2] +
              points[f.ids[3]].screen[2]) *
            0.25;
        faces.sort((a, b) => a.depth - b.depth);
        for (const f of faces) {
          ctx.beginPath();
          for (let i = 0; i < 4; i++) {
            const p = points[f.ids[i]].screen;
            i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1]);
          }
          ctx.closePath();
          const dim =
            mode === "work" && focus >= 0 && f.group !== focus ? 0.2 : 1;
          ctx.fillStyle = `rgba(${colors[0]},${(0.025 + f.light * 0.09) * dim})`;
          ctx.fill();
        }
      }
      ctx.lineWidth = mode === "hero" ? 0.7 : 0.65;
      for (let s = 0; s < strands; s++) {
        ctx.beginPath();
        for (let r = 0; r <= rings; r++) {
          const p = points[(r % rings) * strands + s].screen;
          r ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1]);
        }
        ctx.strokeStyle = `rgba(${colors[1]},.2)`;
        ctx.stroke();
      }
      for (let r = 0; r < rings; r += 3) {
        const group = Math.floor((r / rings) * 3),
          active = mode === "hero" || focus === group;
        ctx.beginPath();
        for (let s = 0; s <= strands; s++) {
          const p = points[r * strands + (s % strands)].screen;
          s ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1]);
        }
        ctx.strokeStyle = `rgba(${colors[0]},${active ? 0.35 : 0.1})`;
        ctx.stroke();
      }
      sorted.sort((a, b) => a.screen[2] - b.screen[2]);
      for (const point of sorted) {
        const p = point.screen,
          depth = Math.max(0, Math.min(1, (p[2] + 0.9) / 1.8)),
          group = Math.min(2, Math.floor((point.u / tau) * 3)),
          dim = mode === "work" && focus >= 0 && focus !== group ? 0.2 : 1;
        ctx.fillStyle = `rgba(${colors[0]},${(0.2 + depth * 0.65) * (mode === "work" ? 0.3 + activePower * 0.7 : 1) * dim})`;
        const size = 0.7 + depth * 0.75;
        ctx.fillRect(p[0], p[1], size, size);
      }
      for (let g = 0; g < 3; g++) {
        const p = points[Math.floor(((g + 0.2) / 3) * rings) * strands].screen;
        ctx.strokeStyle = colors[2];
        ctx.fillStyle = colors[2];
        ctx.beginPath();
        ctx.arc(p[0], p[1], changed && g === 1 ? 6 : 3, 0, tau);
        ctx.fill();
        ctx.beginPath();
        ctx.arc(p[0], p[1], focus === g ? 11 : 8, 0, tau);
        ctx.stroke();
        if (mode === "hero") {
          ctx.font = "10px Manrope";
          ctx.fillText(`0${g + 1}`, p[0] + 13, p[1] + 3);
        }
      }
      dirty = false;
      const elapsed = performance.now() - begin;
      sampleTotal += elapsed;
      sampleCount++;
      worst = Math.max(worst, elapsed);
      canvas.dataset.motion = isStill
        ? "static"
        : mode === "work"
          ? "settled"
          : paused
            ? "paused"
            : "active";
      canvas.dataset.drawMs = (sampleTotal / sampleCount).toFixed(2);
      canvas.dataset.maxDrawMs = worst.toFixed(2);
      canvas.dataset.frames = String(sampleCount);
      const status = document.getElementById("scene-performance");
      if (status)
        status.textContent = `${points.length} точек · отрисовка ${(sampleTotal / sampleCount).toFixed(1)} мс в среднем`;
      return !isStill && (remaining > 0.001 || (mode === "hero" && !paused));
    }
    function tick(now) {
      frame = 0;
      if (dead || document.hidden || !visible) return;
      if (now - last < 32) {
        frame = requestAnimationFrame(tick);
        return;
      }
      const again = draw(now);
      if (again) frame = requestAnimationFrame(tick);
    }
    function start() {
      dirty = true;
      if (dead || document.hidden || !visible) return;
      if (still()) {
        cancelAnimationFrame(frame);
        frame = 0;
        draw(0, true);
      } else if (!frame) frame = requestAnimationFrame(tick);
    }
    function resize() {
      const w = canvas.clientWidth,
        h = canvas.clientHeight,
        dpr = Math.min(devicePixelRatio || 1, light ? 1 : 1.5);
      if (w === width && h === height && dpr === pixelRatio) return;
      width = w;
      height = h;
      pixelRatio = dpr;
      canvas.width = Math.round(width * dpr);
      canvas.height = Math.round(height * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      draw(performance.now(), false);
      start();
    }
    const pointer = (e) => {
      if (mode !== "hero" || paused || coarse.matches || still()) return;
      const b = canvas.getBoundingClientRect();
      tx = (e.clientX - b.left) / width - 0.5;
      ty = (e.clientY - b.top) / height - 0.5;
      start();
    };
    const leave = () => {
      tx = ty = 0;
      start();
    };
    const visibility = () => {
      if (document.hidden) {
        cancelAnimationFrame(frame);
        frame = 0;
      } else start();
    };
    const observer = new ResizeObserver(resize),
      settings = new MutationObserver(start);
    observer.observe(canvas);
    settings.observe(document.documentElement, {
      attributes: true,
      attributeFilter: ["class", "data-theme"],
    });
    document.addEventListener("pointermove", pointer, { passive: true });
    canvas.addEventListener("pointerleave", leave);
    document.addEventListener("visibilitychange", visibility);
    query.addEventListener("change", start);
    build();
    resize();
    return {
      select(index) {
        selected = index;
        canvas.dataset.cohort = String(index);
        for (const p of points) p.target = shapes[index](p.u, p.v);
        start();
      },
      intensity(value) {
        power = Math.max(0, Math.min(1, value));
        start();
      },
      focus(value) {
        focus = value;
        start();
      },
      changed(value) {
        changed = value;
        start();
      },
      mode(value) {
        if (mode === value) return;
        mode = value;
        tx = ty = 0;
        canvas.dataset.mode = value;
        start();
      },
      visible(value) {
        visible = value;
        if (!value) {
          cancelAnimationFrame(frame);
          frame = 0;
        } else if (dirty || mode === "hero") start();
      },
      pause(value) {
        paused = value;
        start();
      },
      paused: () => paused,
      quality(value) {
        light = value;
        build();
        resize();
        start();
      },
      skin(value) {
        skin = value;
        start();
      },
      refresh: resize,
      dispose() {
        dead = true;
        cancelAnimationFrame(frame);
        observer.disconnect();
        settings.disconnect();
        document.removeEventListener("pointermove", pointer);
        canvas.removeEventListener("pointerleave", leave);
        document.removeEventListener("visibilitychange", visibility);
        query.removeEventListener("change", start);
      },
    };
  }
  return { create };
})();
export { LivingStructure };
