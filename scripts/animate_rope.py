"""
Draw how rotary position embeddings (RoPE) work, in two forms:

- rope-animation.html, a player that waits after every step
- rope-animation.gif, which plays by itself

The rotations are those of nanochat_model.py, the module that nanochat.ipynb generates.

Usage, from the repository root:

    python scripts/animate_rope.py                 # write both files
    python scripts/animate_rope.py --player        # only the player, which is faster
    python scripts/animate_rope.py --still 5 12.5  # only the frames at these times, as PNGs
"""
import multiprocessing
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyBboxPatch, Polygon
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from step_player import frame_shapes, write_player

OUT = ROOT / 'rope-animation.gif'
PLAYER = ROOT / 'rope-animation.html'
FPS = 12.5
PLAYER_FPS = 25
WORKERS = 4

# ---------------------------------------------------------------- the rotations

HEAD_DIM = 64                              # as in nanochat.ipynb
N_PAIRS = HEAD_DIM // 2
# The formula of precompute_rope, for positions between the integers while things move.
THETA = 1.0 / 10000.0 ** (np.arange(0, HEAD_DIM, 2) / HEAD_DIM)
MAX_DISTANCE = 128


def similarity():
    """Cosine similarity of a vector at position 0 and the same vector m positions later.
    The vector has the same length in every pair of coordinates."""
    import jax.numpy as jnp
    from nanochat_model import apply_rope, precompute_rope
    cos, sin = precompute_rope(MAX_DISTANCE + 1, HEAD_DIM)
    angles = np.outer(np.arange(MAX_DISTANCE + 1), THETA)
    assert np.allclose(cos[:, :N_PAIRS], np.cos(angles), atol=1e-3)
    assert np.allclose(sin[:, :N_PAIRS], np.sin(angles), atol=1e-3)
    rotated = np.array(apply_rope(jnp.ones((MAX_DISTANCE + 1, HEAD_DIM)), cos, sin))
    return rotated @ rotated[0] / HEAD_DIM


SIMILARITY = []


def set_similarity(values):
    """Hand the curve to a worker process, so it does not need JAX."""
    SIMILARITY[:] = values


# ---------------------------------------------------------------- drawing

INK, MUTED, FAINT = '#1f2933', '#66727f', '#d5dbe1'
BLUE, ORANGE, GREEN = '#2563c9', '#d9730d', '#1b7f4d'
plt.rcParams['font.family'] = 'DejaVu Sans'

# Scene boundaries, in seconds
T_DISTANCE, T_SPEEDS, T_CURVE, T_STOP = 13.0, 30.0, 49.0, 60.0


def stop_times():
    """When the player waits, so that there is time to explain."""
    return [2.5, 7.5, T_DISTANCE - 0.1,
            T_DISTANCE + 4.0, T_DISTANCE + 9.5, T_DISTANCE + 13.5, T_SPEEDS - 0.1,
            T_SPEEDS + 1.5, T_SPEEDS + 4.0, T_SPEEDS + 8.5, T_CURVE - 0.1,
            T_CURVE + 7.0]


def ramp(t, start, duration=0.6):
    """0 before `start`, 1 after `start + duration`, smooth in between."""
    u = np.clip((t - start) / duration, 0, 1)
    return float(u * u * (3 - 2 * u))


def writer(ax):
    def text(x, y, s, size=12, color=INK, alpha=1, **kw):
        if alpha > 0:
            ax.text(x, y, s, fontsize=size, color=color, alpha=alpha,
                    **{'ha': 'center', 'va': 'center', 'zorder': 6, **kw})
    return text


def dial(ax, x, y, r, alpha=1):
    ax.add_patch(Circle((x, y), r, fc='white', ec=FAINT, lw=1.5, alpha=alpha, zorder=2))


def arrow(ax, x, y, length, angle, color, lw=3, alpha=1):
    """An arrow from (x, y), `angle` in radians."""
    along = np.array([np.cos(angle), np.sin(angle)])
    across = np.array([-along[1], along[0]])
    start, tip = np.array([x, y]), np.array([x, y]) + length * along
    head = 0.07 * lw ** 0.6
    neck = tip - 1.7 * head * along
    ax.plot(*zip(start, neck), color=color, lw=lw, alpha=alpha, zorder=4)
    ax.add_patch(Polygon([tip, neck + head * across, neck - head * across], fc=color, ec='none',
                         alpha=alpha, zorder=4))


def arc(ax, x, y, r, a0, a1, color, lw=2, alpha=1):
    angles = np.linspace(a0, a1, 2 + int(abs(a1 - a0) * 6))
    ax.plot(x + r * np.cos(angles), y + r * np.sin(angles), color=color, lw=lw, alpha=alpha,
            zorder=3)


def caption(ax, t, steps):
    """The last of (start, text) whose time has come."""
    start, words = [s for s in steps if t >= s[0]][-1]
    writer(ax)(6, 0.62, words, 15, alpha=ramp(t, start, 0.4))


def draw_order(ax, t):
    """The same words in another order: without positions, the same vectors."""
    text = writer(ax)
    rotated = t >= 3.0
    text(6, 6.88, 'RoPE: rotate each vector by its position' if rotated else
         'Attention alone does not see the order of the words', 17, weight='bold')
    words = {'dog': (np.radians(20), BLUE), 'bites': (np.radians(95), MUTED),
             'man': (np.radians(160), ORANGE)}
    for y, sentence in [(4.75, ['dog', 'bites', 'man']), (2.10, ['man', 'bites', 'dog'])]:
        for m, word in enumerate(sentence):
            x = 3.0 + 3.0 * m
            base, color = words[word]
            turn = m * THETA[0] * ramp(t, 3.5 + 0.3 * m, 1.6)
            text(x, y + 1.20, word, 16, color, weight='bold')
            text(x + 0.95, y + 0.62, f'position {m}', 11, MUTED, ramp(t, 3.0), ha='left')
            dial(ax, x, y, 0.88)
            if turn:
                arrow(ax, x, y, 0.80, base, color, 2, alpha=0.25)
                arc(ax, x, y, 0.42, base, base + turn, color, 1.5, 0.6)
            arrow(ax, x, y, 0.80, base + turn, color, 3.5)
            text(x + 0.95, y + 0.25, '0°' if m == 0 else f'+ {np.degrees(turn):.0f}°', 13, color,
                 ramp(t, 3.3), ha='left', weight='bold')
    caption(ax, t, [
        (0, 'A word has the same query and key wherever it stands, so both sentences look alike.'),
        (3.0, f'Position m turns the vector by m · θ. Here θ is {np.degrees(THETA[0]):.0f}°.'),
        (8.0, 'Now “dog” at position 0 differs from “dog” at position 2.')])


def draw_distance(ax, t):
    """The dot product depends only on the distance between the query and the key."""
    text = writer(ax)
    text(6, 6.88, 'Only the distance between two words matters', 17, weight='bold')
    u = t - T_DISTANCE
    pair = 4                                         # a slower pair, so the angles are small
    theta, base = THETA[pair], np.radians(-10)
    # The key goes to 2 and the query to 5; both move by 5; then only the query comes back
    key = 2 * ramp(u, 1.0, 2.2) + 5 * ramp(u, 5.0, 3.5)
    query = 5 * ramp(u, 1.0, 2.2) + 5 * ramp(u, 5.0, 3.5) - 2 * ramp(u, 10.5, 2.2)
    distance = query - key

    x, y, r = 3.0, 3.75, 2.05
    dial(ax, x, y, r)
    between = base + key * theta, base + query * theta
    arc(ax, x, y, 0.85, *between, GREEN, 4)
    arrow(ax, x, y, 1.90, between[0], ORANGE, 4.5)
    arrow(ax, x, y, 1.90, between[1], BLUE, 4.5)
    text(1.35, 1.42, 'key', 14, ORANGE, weight='bold')
    text(4.60, 1.42, 'query', 14, BLUE, weight='bold')

    left, width = 6.15, 0.46
    text(left, 5.75, 'Positions in the text', 12, MUTED, ha='left')
    for m in range(12):
        ax.add_patch(FancyBboxPatch((left + width * m + 0.03, 4.80), width - 0.06, 0.44,
                                    boxstyle='round,pad=0,rounding_size=0.05', fc='white',
                                    ec=FAINT, lw=1.3))
        text(left + width * (m + 0.5), 5.02, str(m), 11, MUTED)
    for position, color, name, up in [(query, BLUE, 'query', 1), (key, ORANGE, 'key', -1)]:
        cx = left + width * (position + 0.5)
        tip = 5.02 + up * 0.25
        ax.add_patch(Polygon([(cx, tip), (cx - 0.11, tip + up * 0.19), (cx + 0.11, tip + up * 0.19)],
                             fc=color, ec='none', zorder=4))
        if up < 0:
            text(cx, tip - 0.36, name, 12, color, weight='bold')
        else:
            text(cx, tip + 0.36, name, 12, color, ramp(u, 0.9), weight='bold')
    for row, (name, value, color) in enumerate([
            ('distance', f'{distance:.0f}' if abs(distance - round(distance)) < 0.01 else
             f'{distance:.1f}', INK),
            ('angle between them', f'{np.degrees(distance * theta):.0f}°', GREEN),
            ('dot product', f'{np.cos(distance * theta):.2f}', INK)]):
        text(left, 3.45 - 0.62 * row, name, 15, MUTED, ha='left')
        text(11.6, 3.45 - 0.62 * row, value, 20, color, ha='right', weight='bold')
    caption(ax, t, [
        (T_DISTANCE, 'Take one vector as both query and key, and rotate each to its position.'),
        (T_DISTANCE + 4.6, 'Move both by 5: both arrows turn, but the angle between them stays.'),
        (T_DISTANCE + 10.1, 'Move only the query: the distance changes, and so does the dot product.'),
        (T_DISTANCE + 14.0, 'Attention uses the dot product, so it sees how far apart two words are.')])


def draw_speeds(ax, t):
    """The pairs of coordinates turn at different speeds."""
    text = writer(ax)
    text(6, 6.88, f'{HEAD_DIM} coordinates make {N_PAIRS} pairs, each with its own speed', 17,
         weight='bold')
    u = t - T_SPEEDS
    m = ramp(u, 2.0, 1.5) + 5 * ramp(u, 4.5, 3.5) + 54 * np.clip((u - 9.0) / 7.5, 0, 1)
    text(6, 6.10, f'position {m:.0f}', 18, BLUE, weight='bold')
    shown = [0, 4, 8, 16, N_PAIRS - 1]
    for n, i in enumerate(shown):
        x, y = 1.45 + 2.275 * n, 3.95
        a = ramp(u, 0.2 + 0.15 * n)
        dial(ax, x, y, 1.0, a)
        angle = m * THETA[i]
        if a:
            if 0 < angle:
                arc(ax, x, y, 0.42, 0, min(angle, 2 * np.pi), BLUE, 1.5, 0.5)
            arrow(ax, x, y, 0.92, 0, MUTED, 1.5, 0.35 * a)
            arrow(ax, x, y, 0.92, angle, BLUE, 3.5, a)
        text(x, 5.25, f'pair {i + 1}', 13, alpha=a, weight='bold')
        text(x, 2.62, 'one full turn every', 10.5, MUTED, a)
        turn = 2 * np.pi / THETA[i]
        text(x, 2.28, f'{turn:.1f}' if turn < 10 else f'{turn:,.0f}' if turn < 1000 else
             f'{round(turn, -3):,.0f}', 15, alpha=a, weight='bold')
        text(x, 1.94, 'positions', 10.5, MUTED, a)
    caption(ax, t, [
        (T_SPEEDS, f'Coordinates j and j + {N_PAIRS} make a pair: an arrow like the ones we saw.'),
        (T_SPEEDS + 2.0, 'One position further: the first pair turns a lot, the last hardly at all.'),
        (T_SPEEDS + 4.5, 'Fast pairs tell neighboring words apart, but soon come back to where they were.'),
        (T_SPEEDS + 9.0, 'Slow pairs tell distant words apart. Together they work like the hands of a clock.')])


def draw_curve(ax, t):
    """All the pairs together: the similarity falls with the distance."""
    text = writer(ax)
    text(6, 6.88, 'All pairs together: words nearby match more strongly', 17, weight='bold')
    u = t - T_CURVE
    left, bottom, width, height = 1.9, 1.95, 8.9, 3.9

    def xy(m, value):
        return left + width * m / MAX_DISTANCE, bottom + height * value

    for value in (0, 0.5, 1):
        x, y = xy(0, value)
        ax.plot([left, left + width], [y, y], color=FAINT, lw=1.2, zorder=1)
        text(left - 0.15, y, f'{value:g}', 12, MUTED, ha='right')
    for m in (0, 32, 64, 96, 128):
        text(xy(m, 0)[0], bottom - 0.25, str(m), 12, MUTED)
    text(left + width / 2, bottom - 0.62, 'distance in positions', 13, MUTED)
    text(left, bottom + height + 0.35, 'similarity of one vector with itself, further along', 13,
         MUTED, ha='left')
    shown = 1 + int(MAX_DISTANCE * np.clip((u - 1.0) / 4.5, 0, 1))
    points = [xy(m, SIMILARITY[m]) for m in range(shown)]
    for piece in zip(points, points[1:], points[2:]):   # pieces overlap, to hide the joints
        ax.plot(*zip(*piece), color=BLUE, lw=3, zorder=3)
    ax.add_patch(Circle(points[-1], 0.09, fc=BLUE, ec='none', zorder=4))
    caption(ax, t, [
        (T_CURVE, 'The same vector at two positions, with all pairs of equal length.'),
        (T_CURVE + 7.3, 'Nothing to learn: RoPE adds no parameters, and has a rotation for any position.')])


def draw(t):
    """Draw time t, and return the axes."""
    if not plt.get_fignums():
        plt.figure(figsize=(12, 7.2), dpi=90, facecolor='white').add_axes([0, 0, 1, 1])
    ax = plt.gcf().axes[0]
    ax.clear()
    ax.set(xlim=(0, 12), ylim=(0, 7.2))
    ax.axis('off')
    scene = (draw_order if t < T_DISTANCE else draw_distance if t < T_SPEEDS else
             draw_speeds if t < T_CURVE else draw_curve)
    scene(ax, t)
    ax.set(xlim=(0, 12), ylim=(0, 7.2))              # plotting lines may have changed them
    return ax


def frame(t):
    """The picture at time t."""
    fig = draw(t).figure
    fig.canvas.draw()
    return Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())


def shapes(t):
    """The shapes at time t, for the player."""
    return frame_shapes(draw(t))


def main():
    set_similarity([float(s) for s in similarity()])
    if '--still' in sys.argv:
        for t in map(float, sys.argv[sys.argv.index('--still') + 1:]):
            frame(t).save(f'rope-animation-{t:g}s.png')
        return

    only_player = '--player' in sys.argv
    context = multiprocessing.get_context('spawn')
    with context.Pool(WORKERS, set_similarity, (list(SIMILARITY),)) as pool:
        images = [] if only_player else pool.map(frame, np.arange(0, T_STOP, 1 / FPS), chunksize=10)
        steps = pool.map(shapes, np.arange(0, T_STOP, 1 / PLAYER_FPS), chunksize=50)
        pool.close()
        pool.join()
    write_player(PLAYER, steps, PLAYER_FPS, stop_times())
    print(f'{PLAYER.name}: {len(stop_times()) + 2} steps, {PLAYER.stat().st_size / 1e3:.0f} kB')
    if only_player:
        return

    # A frame that repeats the last one only makes that one last longer.
    frames, durations = [], []
    for img in images:
        if frames and img.tobytes() == frames[-1].tobytes():
            durations[-1] += round(1000 / FPS)
        else:
            frames.append(img)
            durations.append(round(1000 / FPS))
    # One palette for the whole film, from the last frame of each scene, plus a patch of each
    # color, so that none is lost for being rare.
    busy = Image.new('RGB', (frames[0].width, 4 * frames[0].height + 100))
    for i, t in enumerate([T_DISTANCE, T_SPEEDS, T_CURVE, T_STOP]):
        busy.paste(frame(t - 0.1), (0, i * frames[0].height))
    for i, color in enumerate([INK, MUTED, FAINT, BLUE, ORANGE, GREEN]):
        busy.paste(color, (180 * i, 4 * frames[0].height, 180 * (i + 1), busy.height))
    palette = busy.quantize(128, dither=Image.Dither.NONE)
    frames = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    frames[0].save(OUT, save_all=True, append_images=frames[1:], duration=durations, loop=0,
                   optimize=False)
    print(f'{OUT.name}: {len(frames)} frames, {sum(durations) / 1000:.1f} s, '
          f'{OUT.stat().st_size / 1e6:.2f} MB')


if __name__ == '__main__':
    main()
