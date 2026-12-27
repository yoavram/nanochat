"""
Turn a matplotlib animation into an HTML player that waits for the presenter.

The player shows the animation one step at a time: Next plays until the next stop and waits.
The file has no dependencies. It opens in a browser, and works inside a notebook with
IPython.display.HTML. It stores the shapes of every frame, not pictures, so it is small and
sharp at any size.

Only what the animations use is supported: text, lines, bars, rounded boxes, circles and
polygons, on axes that fill the figure, with one unit per inch.
"""
import base64
import gzip
import json
from pathlib import Path

from matplotlib.colors import to_hex
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle


def frame_shapes(ax):
    """Everything drawn on the axes, back to front, as a list of tuples."""
    shapes = []
    for patch in ax.patches:
        fill, edge = [to_hex(c) if c[3] else '' for c in (patch.get_facecolor(),
                                                          patch.get_edgecolor())]
        alpha = 1 if patch.get_alpha() is None else patch.get_alpha()
        if isinstance(patch, Polygon):
            points = tuple(round(float(v), 3) for v in patch.get_xy().ravel())
            shapes.append((patch.get_zorder(), ('line', points, '', 0, fill,
                                                round(float(alpha), 2))))
            continue
        if isinstance(patch, Circle):                 # a box that is all corners
            (x, y), radius = patch.center, patch.radius
            shapes.append((patch.get_zorder(), (
                'box', *(round(float(v), 3) for v in (x - radius, y - radius, 2 * radius,
                                                     2 * radius)),
                fill, edge, patch.get_linewidth(), radius, round(float(alpha), 2))))
            continue
        assert isinstance(patch, (FancyBboxPatch, Rectangle)), f'not supported: {patch}'
        rounded = isinstance(patch, FancyBboxPatch)
        shapes.append((patch.get_zorder(), (
            'box', *(round(float(v), 3) for v in (patch.get_x(), patch.get_y(), patch.get_width(),
                                                 patch.get_height())),
            fill, edge if rounded else '', patch.get_linewidth(), 0.05 if rounded else 0,
            round(float(alpha), 2))))
    for line in ax.lines:
        alpha = 1 if line.get_alpha() is None else line.get_alpha()
        points = tuple(round(float(v), 3) for v in line.get_xydata().ravel())
        shapes.append((line.get_zorder(), ('line', points, to_hex(line.get_color()),
                                           line.get_linewidth(), '', round(float(alpha), 2))))
    for text in ax.texts:
        alpha = 1 if text.get_alpha() is None else text.get_alpha()
        x, y = text.get_position()
        shapes.append((text.get_zorder(), (
            'text', round(float(x), 3), round(float(y), 3), text.get_text(), text.get_fontsize(),
            to_hex(text.get_color()), text.get_ha(), int(text.get_weight() == 'bold'),
            round(float(alpha), 2))))
    return [shape for _, shape in sorted(shapes, key=lambda s: s[0])]


def write_player(path, frames, fps, stops, size=(12, 7.2)):
    """Write the player. `frames` has the shapes of each frame, `stops` the times in seconds
    at which the player waits."""
    ids, sequence = {}, []
    for shapes in frames:
        indices = [ids.setdefault(shape, len(ids)) for shape in shapes]
        if sequence and sequence[-1][1] == indices:
            sequence[-1][0] += 1                      # the same picture for one more frame
        else:
            sequence.append([1, indices])
    end = (len(frames) - 1) / fps
    assert list(stops) == sorted(set(stops)) and 0 < stops[0] and stops[-1] < end
    data = {'size': size, 'fps': fps, 'stops': [0, *(round(s, 2) for s in stops), end],
            'shapes': list(ids), 'frames': sequence}
    packed = json.dumps(data, separators=(',', ':')).encode()
    # Frames repeat a lot, so this makes the file about ten times smaller
    packed = base64.b64encode(gzip.compress(packed, mtime=0)).decode()
    Path(path).write_text(TEMPLATE.replace('__DATA__', packed), encoding='utf-8')


TEMPLATE = r'''<meta charset="utf-8">
<div class="step-player" tabindex="0" style="max-width:1080px;margin:0 auto;background:#fff;color:#1f2933;border:1px solid #d5dbe1;border-radius:6px;padding:8px;font:14px sans-serif;box-sizing:border-box">
<canvas style="display:block;width:100%;cursor:pointer"></canvas>
<div style="display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-top:6px">
<button data-do="back">&#9664; Back</button>
<button data-do="next">Next &#9654;</button>
<button data-do="play">Play all</button>
<input type="range" min="0" step="0.01" value="0" aria-label="Time" style="flex:1;min-width:120px">
<span data-show="step" style="min-width:96px;text-align:right"></span>
</div></div>
<script>
(async () => {
  const packed = Uint8Array.from(atob('__DATA__'), c => c.charCodeAt(0));
  const stream = new Blob([packed]).stream().pipeThrough(new DecompressionStream('gzip'));
  const data = await new Response(stream).json();
  const [W, H] = data.size, stops = data.stops, end = stops[stops.length - 1];
  const frames = [];
  for (const [n, shapes] of data.frames) for (let i = 0; i < n; i++) frames.push(shapes);

  function start(root) {
    root.dataset.ready = '1';
    const canvas = root.querySelector('canvas'), ctx = canvas.getContext('2d');
    const slider = root.querySelector('input'), step = root.querySelector('[data-show=step]');
    const button = name => root.querySelector(`[data-do=${name}]`);
    for (const b of root.querySelectorAll('button'))
      b.style.cssText = 'font:14px sans-serif;padding:5px 12px;color:#1f2933;background:#eef1f4;' +
                        'border:1px solid #b8c1ca;border-radius:4px;cursor:pointer';
    slider.max = end;
    let t = 0, target = null, all = false, last = 0;   // target: where to stop; null: waiting

    function draw() {
      const width = canvas.clientWidth || 1080, ratio = window.devicePixelRatio || 1;
      const unit = width * ratio / W;                  // pixels in one unit (one inch)
      const w = Math.round(W * unit), h = Math.round(H * unit);
      if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
      ctx.globalAlpha = 1;
      ctx.fillStyle = '#fff';
      ctx.fillRect(0, 0, w, h);
      const now = Math.min(frames.length - 1, Math.floor(t * data.fps + 1e-6));
      for (const i of frames[now]) {
        const s = data.shapes[i];
        ctx.globalAlpha = s[s.length - 1];
        if (s[0] === 'box') {
          const [, x, y, bw, bh, fill, edge, line, radius] = s;
          ctx.beginPath();
          const box = [x * unit, (H - y - bh) * unit, bw * unit, bh * unit];
          if (radius && ctx.roundRect) ctx.roundRect(...box, radius * unit); else ctx.rect(...box);
          if (fill) { ctx.fillStyle = fill; ctx.fill(); }
          if (edge) { ctx.strokeStyle = edge; ctx.lineWidth = line * unit / 72; ctx.stroke(); }
        } else if (s[0] === 'line') {
          const [, points, color, line, fill] = s;
          ctx.beginPath();
          for (let k = 0; k < points.length; k += 2)
            ctx.lineTo(points[k] * unit, (H - points[k + 1]) * unit);
          if (fill) { ctx.fillStyle = fill; ctx.fill(); }
          if (color) { ctx.strokeStyle = color; ctx.lineWidth = line * unit / 72; ctx.stroke(); }
        } else {
          const [, x, y, string, size, color, align, bold] = s;
          ctx.font = `${bold ? 'bold ' : ''}${size * unit / 72}px "DejaVu Sans", Verdana, sans-serif`;
          ctx.fillStyle = color;
          ctx.textAlign = align;
          const m = ctx.measureText('lp');             // center the line, whatever its letters
          ctx.fillText(string, x * unit, (H - y) * unit +
                       (m.actualBoundingBoxAscent - m.actualBoundingBoxDescent) / 2);
        }
      }
      slider.value = t;
      const reached = stops.filter(s => s <= t + 0.005).length;
      step.textContent = `Step ${reached} of ${stops.length}`;
      button('play').textContent = target !== null ? 'Pause' : 'Play all';
      button('back').disabled = t <= 0;
      button('next').disabled = t >= end;
    }
    function tick(now) {
      if (target === null) return;
      if (!root.isConnected) { target = null; return; }        // the notebook removed the cell
      // A frame can be stamped slightly before the click that started it: never go back.
      t = Math.min(target, t + Math.max(0, Math.min(0.1, (now - last) / 1000)));
      last = now;
      if (t >= target) target = null;
      draw();
      if (target !== null) requestAnimationFrame(tick);
    }
    function run(to, whole) {
      const idle = target === null;
      target = to;
      all = whole;
      last = performance.now();
      draw();
      if (idle) requestAnimationFrame(tick);
    }
    function wait(at) { target = null; t = at; draw(); }
    const after = at => stops.find(s => s > at + 0.005) ?? end;
    const before = at => stops.filter(s => s < at - 0.005).pop() ?? 0;
    const actions = {
      // A second press while a step is playing skips to its end.
      next: () => target !== null ? wait(all ? after(t) : target) : t < end && run(after(t), false),
      back: () => wait(before(t)),
      play: () => { if (target !== null) return wait(t); if (t >= end) t = 0; run(end, true); }
    };
    for (const name in actions) button(name).addEventListener('click', actions[name]);
    canvas.addEventListener('click', () => { root.focus(); actions[target === null ? 'next' : 'play'](); });
    slider.addEventListener('input', () => wait(Number(slider.value)));
    root.addEventListener('keydown', e => {
      const name = {ArrowRight: 'next', PageDown: 'next', ArrowLeft: 'back', PageUp: 'back',
                    ' ': 'play'}[e.key];
      if (!name) return;
      e.preventDefault();
      e.stopPropagation();                             // keep the notebook from moving
      actions[name]();
    });
    new ResizeObserver(draw).observe(root);
    draw();
  }
  document.querySelectorAll('.step-player:not([data-ready])').forEach(start);
})();
</script>
'''
