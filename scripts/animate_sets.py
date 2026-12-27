"""
Draw sets-animation.gif: one poker hand going through the three models of sets.ipynb.

The attention weights and the predicted probabilities are not drawn by hand. They come
from the trained checkpoints, run with the model code of the notebook itself.

Usage, from the repository root:

    python scripts/animate_sets.py               # write sets-animation.gif
    python scripts/animate_sets.py --still 12.5  # only the frame at 12.5 s, as a PNG

It needs checkpoints/sets/*.pkl: train them in sets.ipynb, or run
`python download_data.py --checkpoints`.
"""
import itertools
import json
import pickle
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, PathPatch
from matplotlib.path import Path as Curve
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'sets-animation.gif'
FPS = 12.5

# ---------------------------------------------------------------- the trained models

# Take the model definitions from the notebook, so there is one copy of them.
MODEL_CELLS = ['cell-sets-008', 'cell-sets-012', 'cell-sets-017',
               'cell-sets-021', '14f1beff', 'f0302eed']
with open(ROOT / 'sets.ipynb', encoding='utf-8') as f:
    cells = {c.get('id'): ''.join(c['source']) for c in json.load(f)['cells']}
nb = {'jax': jax, 'jnp': jnp, 'np': np, 'n_classes': 10, 'key': jax.random.key(0)}
for cell_id in MODEL_CELLS:
    exec(cells[cell_id], nb)


def load_params(name):
    with open(ROOT / 'checkpoints' / 'sets' / f'{name}.pkl', 'rb') as f:
        return pickle.load(f)['params']


HANDS = ['Nothing', 'One pair', 'Two pairs', 'Three of a kind', 'Straight', 'Flush',
         'Full house', 'Four of a kind', 'Straight flush', 'Royal flush']

# The full house from the table at the top of the notebook.
CARDS = ['3♠', '3♦', '3♣', '7♥', '7♦']
SUITS = np.array([1, 2, 3, 0, 2])    # 0-3: hearts, spades, diamonds, clubs
RANKS = np.array([2, 2, 2, 6, 6])    # 0-12: ace to king
BEFORE = [0, 3, 1, 4, 2]             # which card is in each slot
AFTER = [2, 4, 3, 0, 1]

ffn_params, ds_params, st_params = map(load_params, ['ffn', 'deepsets', 'settransformer'])


def predict(forward, params, order):
    """Most likely hand and its probability, with the cards in this order."""
    p = np.array(jax.nn.softmax(nb[forward](params, SUITS[[order]], RANKS[[order]])[0]))
    return HANDS[p.argmax()], float(p.max())


def first_layer_attention(params, head):
    """(5, 5) attention weights of one head in the first block, in the order of CARDS."""
    x = nb['layer_norm'](nb['embed_cards'](params, SUITS, RANKS) @ params['proj'])
    blk, n_heads = params['blocks'][0], nb['st_n_heads']
    q, k = [(x @ blk[w]).reshape(5, n_heads, -1)[:, head] for w in ('W_q', 'W_k')]
    return np.array(jax.nn.softmax(q @ k.T / jnp.sqrt(q.shape[-1]), axis=-1))


PRED = {name: [predict(fwd, p, order) for order in (BEFORE, AFTER)] for name, fwd, p in [
    ('ffn', 'forward_ffn', ffn_params),
    ('ds', 'forward_deepsets', ds_params),
    ('st', 'forward_settransformer', st_params)]}
ATTN = first_layer_attention(st_params, head=1)
ffn_range = [predict('forward_ffn', ffn_params, list(o))[1]
             for o in itertools.permutations(range(5))]

# ---------------------------------------------------------------- drawing

INK, MUTED, FAINT = '#1f2933', '#66727f', '#d5dbe1'
RED, GOOD, BAD = '#c62f3b', '#1b7f4d', '#c2410c'
SHARED = '#2563c9'                   # the one comparison all pairs share
PAIRS = list(itertools.combinations(range(5), 2))
PAIR_COLORS = [plt.get_cmap('tab10')(i) for i in range(10)]
LEFT = {'ffn': 0.25, 'ds': 4.25, 'st': 8.25}    # each model has a column 3.5 wide
CARD_W, CARD_H, CARD_Y = 0.56, 0.80, 3.75
plt.rcParams['font.family'] = 'DejaVu Sans'

# Scene boundaries, in seconds
T_FFN, T_DS, T_ST, T_SHUFFLE, T_END, T_STOP = 2.5, 9.0, 14.5, 23.0, 27.5, 33.0


def ramp(t, start, duration=0.7):
    """0 before `start`, 1 after `start + duration`, smooth in between."""
    u = np.clip((t - start) / duration, 0, 1)
    return float(u * u * (3 - 2 * u))


def slot_x(col, slot):
    return LEFT[col] + 0.35 + 0.70 * slot


def box(ax, x, y, w, h, fc, ec, alpha=1, lw=1.3, z=3):
    """A rounded box centred on (x, y)."""
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, fc=fc, ec=ec, lw=lw, alpha=alpha,
                                boxstyle='round,pad=0,rounding_size=0.07', zorder=z))


def arc(ax, x0, x1, color, lw, alpha):
    """An arc above the cards, higher when they are further apart."""
    y = CARD_Y + CARD_H / 2 + 0.06
    top = y + 0.30 + 0.52 * abs(x1 - x0)
    curve = Curve([(x0, y), (x0, top), (x1, top), (x1, y)],
                  [Curve.MOVETO, Curve.CURVE4, Curve.CURVE4, Curve.CURVE4])
    ax.add_patch(PathPatch(curve, fc='none', ec=color, lw=lw, alpha=alpha, capstyle='round'))


def draw(ax, t):
    ax.clear()
    ax.set(xlim=(0, 12), ylim=(0, 7.2))
    ax.axis('off')

    def text(x, y, s, size=12, color=INK, alpha=1, **kw):
        if alpha > 0:
            ax.text(x, y, s, fontsize=size, color=color, alpha=alpha,
                    **{'ha': 'center', 'va': 'center', 'zorder': 6, **kw})

    shuffle = ramp(t, T_SHUFFLE + 1.0, 1.6)
    shuffled = shuffle == 1

    headline = ('Three models look at the same poker hand: a full house' if t < T_SHUFFLE else
                'Now shuffle the cards. It is still the same hand.' if t < T_END else
                'Only the Set Transformer ignores order and also compares cards')
    text(6, 6.88, headline, 17, weight='bold')

    # Position of every card, moving from its slot in BEFORE to its slot in AFTER
    def card_xy(col, card):
        a, b = BEFORE.index(card), AFTER.index(card)
        x = (1 - shuffle) * slot_x(col, a) + shuffle * slot_x(col, b)
        # Lift the cards that move right and lower the others, so they do not collide
        return x, CARD_Y + 0.30 * np.sign(b - a) * np.sin(np.pi * shuffle)

    titles = {'ffn': 'Flattened FFN', 'ds': 'Deep Sets', 'st': 'Set Transformer'}
    starts = {'ffn': T_FFN, 'ds': T_DS, 'st': T_ST}
    for col, start in starts.items():
        mid = LEFT[col] + 1.75
        on = 0.35 + 0.65 * ramp(t, start - 0.3, 0.5)          # a column lights up in its turn
        text(mid, 6.32, titles[col], 15, alpha=on, weight='bold')
        for card, name in enumerate(CARDS):
            appear = ramp(t, 0.3 + 0.2 * BEFORE.index(card), 0.4)
            x, y = card_xy(col, card)
            y += 0.3 * (1 - appear)
            box(ax, x, y, CARD_W, CARD_H, 'white', INK, on * appear, z=7 + card)
            text(x, y, name, 14, RED if name[1] in '♥♦' else INK, on * appear, weight='bold',
                 zorder=7.5 + card)
    for x in (4.0, 8.0):
        ax.plot([x, x], [0.35, 6.5], color=FAINT, lw=1)

    def flow(col, y0, y1, target, amount, color=MUTED):
        """Lines from the five slots into one box."""
        for i in range(5):
            x0 = slot_x(col, i)
            ax.plot([x0, x0 + amount * (target - x0)], [y0, y0 + amount * (y1 - y0)],
                    color=color, lw=1.3, zorder=1)

    def output(col, start):
        """The predicted hand and its probability, as a bar."""
        a = grow = ramp(t, start, 0.5)
        if a == 0:
            return
        hand, p0 = PRED[col][0]
        hand1, p1 = PRED[col][1]
        assert hand == hand1         # here shuffling changes the probability, not the class
        p = p1 if shuffled else p0
        if 0 < shuffle < 1:          # no prediction while the cards are moving
            a *= 0.2
        right = hand == 'Full house'
        color, mid = GOOD if right else BAD, LEFT[col] + 1.75
        shown = '>99.9%' if p > 0.999 else f'{100 * p:.0f}%'
        text(mid, 1.74, f"{'✓' if right else '✗'} {hand}  {shown}", 14, color, a, weight='bold')
        ax.barh(1.42, 3.0, 0.13, left=mid - 1.5, color=FAINT, alpha=a)
        ax.barh(1.42, 3.0 * p * grow, 0.13, left=mid - 1.5, color=color, alpha=a)

    def caption(col, steps):
        """The last of (start, text) whose time has come."""
        due = [(s, c) for s, c in steps if t >= s]
        if due:
            text(LEFT[col] + 1.75, 0.80, due[-1][1], 11.5, INK, ramp(t, due[-1][0], 0.4),
                 linespacing=1.4)

    # ---- Flattened FFN: slots, and a separate comparison for every pair of slots
    t0, mid = T_FFN, LEFT['ffn'] + 1.75
    a = ramp(t, t0 + 0.3)
    if a:
        for i in range(5):
            box(ax, slot_x('ffn', i), 3.02, 0.66, 0.34, '#eef1f4', MUTED, a)
            text(slot_x('ffn', i), 3.02, f'slot {i + 1}', 9.5, MUTED, a)
    for n, (i, j) in enumerate(PAIRS):
        a = ramp(t, t0 + 1.8 + 0.2 * n, 0.3)
        if a:                        # the arcs belong to slots, so they stay when cards move
            arc(ax, slot_x('ffn', i), slot_x('ffn', j), PAIR_COLORS[n], 2.2, a)
    a = ramp(t, t0 + 4.2)
    if a:
        flow('ffn', 2.85, 2.38, mid, a)
        box(ax, mid, 2.25, 1.7, 0.36, 'white', INK, a)
        text(mid, 2.25, 'dense layers', 11, alpha=a)
    output('ffn', t0 + 4.8)
    caption('ffn', [
        (t0 + 0.3, 'Cards are joined into one long vector,\nso every card sits in a slot.'),
        (t0 + 1.8, '10 pairs of slots, with different weights:\nthe same comparison is learned 10 times.'),
        (T_SHUFFLE + 2.6, 'New slots, different answer: '
         f'{100 * min(ffn_range):.0f}% to {100 * max(ffn_range):.0f}%\nacross all 120 orders of this hand.'),
        (T_END, 'Order matters: ✗ not invariant\nCompares cards: only slot by slot')])

    # ---- Deep Sets: each card alone, then a sum
    t0, mid = T_DS, LEFT['ds'] + 1.75
    for i in range(5):
        a = ramp(t, t0 + 0.3 + 0.25 * i, 0.4)
        if a:
            x = slot_x('ds', i)
            ax.plot([x, x], [3.33, 3.20], color=MUTED, lw=1.3, alpha=a)
            box(ax, x, 3.02, 0.46, 0.34, '#eef1f4', MUTED, a)
            text(x, 3.02, 'φ', 13, alpha=a)
    a = ramp(t, t0 + 2.6)
    if a:
        flow('ds', 2.85, 2.38, mid, a)
        box(ax, mid, 2.25, 1.7, 0.36, 'white', INK, a)
        text(mid, 2.25, 'sum', 11, alpha=a)
    text(mid, 4.95, 'no card sees another card', 11.5, MUTED, ramp(t, t0 + 1.6), style='italic')
    output('ds', t0 + 3.3)
    caption('ds', [
        (t0 + 0.3, 'The same small network φ\nprocesses each card on its own.'),
        (t0 + 2.6, 'Cards meet only in the sum,\nafter φ has finished.'),
        (T_SHUFFLE + 2.6, 'A sum does not depend on order:\nsame answer, still wrong.'),
        (T_END, 'Order ignored: ✓ invariant\nCompares cards: ✗ never')])

    # ---- Set Transformer: one shared comparison, then a mean
    t0, mid = T_ST, LEFT['st'] + 1.75
    weigh = ramp(t, t0 + 3.0, 1.0)
    for n, (i, j) in enumerate(PAIRS):
        a = ramp(t, t0 + 0.5 + 0.12 * n, 0.3)
        if a:                        # the arcs belong to cards, so they move with them
            ci, cj = BEFORE[i], BEFORE[j]
            w = (ATTN[ci, cj] + ATTN[cj, ci]) / 2
            arc(ax, card_xy('st', ci)[0], card_xy('st', cj)[0], SHARED,
                (1 - weigh) * 2.2 + weigh * (0.6 + 9 * w),
                a * ((1 - weigh) * 0.75 + weigh * min(1, 0.12 + 2 * w)))
    a = ramp(t, t0 + 5.7)
    if a:
        flow('st', 3.30, 2.38, mid, a)
        box(ax, mid, 2.25, 1.7, 0.36, 'white', INK, a)
        text(mid, 2.25, 'mean', 11, alpha=a)
    output('st', t0 + 6.3)
    caption('st', [
        (t0 + 0.5, 'Every pair is compared directly,\nalways with the same weights.'),
        (t0 + 3.0, 'Attention: 3s attend to 3s, 7s to 7s.\n(trained model, layer 1, head 2)'),
        (t0 + 5.7, 'Each card now knows its matches,\nand only then are the cards averaged.'),
        (T_SHUFFLE + 2.6, 'Attention follows the cards,\nso the answer does not change.'),
        (T_END, 'Order ignored: ✓ invariant\nCompares cards: ✓ before pooling')])


def main():
    fig = plt.figure(figsize=(12, 7.2), dpi=90, facecolor='white')
    ax = fig.add_axes([0, 0, 1, 1])

    def frame(t):
        draw(ax, t)
        fig.canvas.draw()
        return Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())

    if '--still' in sys.argv:
        t = float(sys.argv[sys.argv.index('--still') + 1])
        frame(t).save(f'sets-animation-{t:g}s.png')
        return

    for name, preds in PRED.items():
        print(name, *(f'{hand} {100 * p:.2f}%' for hand, p in preds))

    # A frame that repeats the last one only makes that one last longer.
    frames, durations = [], []
    for t in np.arange(0, T_STOP, 1 / FPS):
        img = frame(t)
        if frames and img.tobytes() == frames[-1].tobytes():
            durations[-1] += round(1000 / FPS)
        else:
            frames.append(img)
            durations.append(round(1000 / FPS))

    # One palette for the whole film, taken from the end, where every colour is on screen.
    palette = frames[-1].quantize(128, dither=Image.Dither.NONE)
    frames = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    frames[0].save(OUT, save_all=True, append_images=frames[1:], duration=durations, loop=0,
                   optimize=False)
    print(f'{OUT.name}: {len(frames)} frames, {sum(durations) / 1000:.1f} s, '
          f'{OUT.stat().st_size / 1e6:.2f} MB')


if __name__ == '__main__':
    main()
