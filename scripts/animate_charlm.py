"""
Draw charlm-animation.gif: how the RNN, the GRU and the Transformer read the same text.

The hidden states, the update gate, the attention weights and the predictions come from
the trained one-layer checkpoints, run with the model code of RNN.ipynb, GRU.ipynb and
text-transformer.ipynb. Scores and training times are read from
checkpoints/charlm_result_*.json.

Usage, from the repository root:

    python scripts/animate_charlm.py               # write charlm-animation.gif
    python scripts/animate_charlm.py --still 12.5  # only the frame at 12.5 s, as a PNG

It needs checkpoints/charlm/*-30000.pkl and checkpoints/charlm_split.npz: train the models
in the notebooks, or run `python download_data.py --checkpoints`.
"""
import json
import multiprocessing
import pickle
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, PathPatch, Rectangle
from matplotlib.path import Path as Curve
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
CKPT = ROOT / 'checkpoints'
OUT = ROOT / 'charlm-animation.gif'
FPS = 12.5
TEXT = 'the crow'
N = len(TEXT)

# ---------------------------------------------------------------- the trained models


def notebook_code(name, *functions):
    """Run the code cells of a notebook that define these functions, and return what they
    define. This way there is one copy of the models: the one in the notebooks."""
    with open(ROOT / name, encoding='utf-8') as f:
        sources = [''.join(c['source']) for c in json.load(f)['cells'] if c['cell_type'] == 'code']
    scope = {'jax': jax, 'jnp': jnp, 'np': np}
    for function in functions:
        if function not in scope:          # one cell can define several of them
            found = [s for s in sources if f'\ndef {function}(' in '\n' + s]
            assert len(found) == 1, f'{name}: {len(found)} cells define {function}'
            exec(found[0], scope)
    return scope


def load_params(name):
    with open(CKPT / 'charlm' / f'{name}-30000.pkl', 'rb') as f:
        return pickle.load(f)


with open(CKPT / 'charlm_config.json', encoding='utf-8') as f:
    CONFIG = json.load(f)
split = np.load(CKPT / 'charlm_split.npz')
chars = [str(c) for c in split['vocab']]
ids = np.array([chars.index(c) for c in TEXT])
sample_ids = split['val'][:2000]        # some ordinary text, to describe the units with

rnn_params, gru_params, tf_params = map(load_params, ['rnn', 'gru', 'transformer'])
rnn = notebook_code('RNN.ipynb', 'step')
gru = notebook_code('GRU.ipynb', 'step')
tf = notebook_code('text-transformer.ipynb', 'self_attention', 'layer_norm',
                   'transformer_block', 'transformer_model')


def run_recurrent(scope, params, ids, h_size):
    """States after every character (T, h_size), and the probabilities of the next one."""
    def body(h, x_id):
        logits, h = scope['step'](params, x_id, h)
        return h, (h, logits)
    _, (states, logits) = jax.lax.scan(body, jnp.zeros(h_size), jnp.asarray(ids, jnp.int32))
    return np.array(states), np.array(jax.nn.softmax(logits[-1]))


def update_gate(params, ids, states):
    """z for every character and unit (T, h_size), from the state before each update."""
    Wxz, Whz, bz = params[0], params[1], params[7]
    before = np.vstack([np.zeros(states.shape[1]), states[:-1]])
    return np.array(jax.nn.sigmoid(Wxz[:, ids].T + before @ Whz.T + bz))


def last_attention(params, ids, n_heads):
    """Attention of the last character to every character, averaged over the heads."""
    x = tf['layer_norm'](params['token_emb'][ids] + params['pos_emb'][:len(ids)])
    q, k = [(x @ params['layers'][0][w]).reshape(len(ids), n_heads, -1) for w in ('W_q', 'W_k')]
    # No mask needed: nothing comes after the last character.
    scores = jnp.einsum('hd,thd->ht', q[-1], k) / jnp.sqrt(q.shape[-1])
    return np.array(jax.nn.softmax(scores, axis=-1).mean(axis=0))


def eight(n):
    """Eight evenly spaced indices from 0 to n - 1: the state has too many units to draw."""
    return np.linspace(0, n - 1, 8).round().astype(int)


STATES, PROBS = {}, {}
rnn_states, PROBS['rnn'] = run_recurrent(rnn, rnn_params, ids, CONFIG['rnn_h_size'])
STATES['rnn'] = rnn_states[:, eight(CONFIG['rnn_h_size'])]

# GRU units are ordered by their mean gate, so the ones that keep the most are on top.
gru_states, PROBS['gru'] = run_recurrent(gru, gru_params, ids, CONFIG['gru_h_size'])
sample_states, _ = run_recurrent(gru, gru_params, sample_ids, CONFIG['gru_h_size'])
sample_z = update_gate(gru_params, sample_ids, sample_states)
units = sample_z.mean(axis=0).argsort()[eight(CONFIG['gru_h_size'])]
STATES['gru'] = gru_states[:, units]
KEPT = 1 - update_gate(gru_params, ids, gru_states)[:, units]
MEAN_KEPT = 1 - float(sample_z.mean())

n_heads = CONFIG['tf_n_heads']
PROBS['tf'] = np.array(jax.nn.softmax(tf['transformer_model'](tf_params, ids, n_heads)[-1]))
x = tf_params['token_emb'][ids] + tf_params['pos_emb'][:N]
x = tf['layer_norm'](tf['transformer_block'](x, tf_params['layers'][0], n_heads))
STATES['tf'] = np.array(x)[:, eight(x.shape[1])]
ATTN = last_attention(tf_params, ids, n_heads)

RESULTS = {}
for name, model in [('rnn', 'rnn'), ('gru', 'gru'), ('tf', 'transformer')]:
    for layers, suffix in [(1, ''), (3, '-3L')]:
        with open(CKPT / f'charlm_result_{model}{suffix}.json', encoding='utf-8') as f:
            RESULTS[name, layers] = json.load(f)
# Minutes can only be compared when they come from the same machine.
assert len({r['source'] for r in RESULTS.values()}) == 1, 'training times from several machines'

# ---------------------------------------------------------------- drawing

INK, MUTED, FAINT = '#1f2933', '#66727f', '#d5dbe1'
# Every color has one meaning, and the text on screen says which.
GOOD = '#1b7f4d'                     # green: predictions, and the best scores
KEPT_COLOR = '#d9730d'               # orange: what the GRU keeps
ATTENTION = '#2563c9'                # blue: attention, and the Transformer's training time
TITLES = {'rnn': 'RNN', 'gru': 'GRU', 'tf': 'Transformer'}
LEFT = {'rnn': 0.25, 'gru': 4.25, 'tf': 8.25}    # each model has a column 3.5 wide
TILE_Y, ROW_TOP, ROW_H = 4.62, 4.08, 0.19


def shade(value):
    """Grey for one number of a state: light is low, dark is high."""
    return plt.get_cmap('Greys')(float(np.clip(0.45 + value / 5, 0.12, 0.95)))


plt.rcParams['font.family'] = 'DejaVu Sans'

# Scene boundaries, in seconds
T_RNN, T_GRU, T_TF, T_ONE, T_THREE, T_STOP = 2.5, 11.0, 20.0, 29.0, 35.5, 47.0
STEP = 0.55                          # one character of a recurrent model
PER_MINUTE = 0.35                    # one minute of training


def ramp(t, start, duration=0.6):
    """0 before `start`, 1 after `start + duration`, smooth in between."""
    u = np.clip((t - start) / duration, 0, 1)
    return float(u * u * (3 - 2 * u))


def tile_x(col, i):
    return LEFT[col] + 1.75 + 0.42 * (i - (N - 1) / 2)


def writer(ax):
    def text(x, y, s, size=12, color=INK, alpha=1, **kw):
        if alpha > 0:
            ax.text(x, y, s, fontsize=size, color=color, alpha=alpha,
                    **{'ha': 'center', 'va': 'center', 'zorder': 6, **kw})
    return text


def draw_reading(ax, t):
    """The three models read TEXT."""
    text = writer(ax)
    text(6, 6.88, f'Three models read “{TEXT}” and predict the next character', 17, weight='bold')
    for x in (4.0, 8.0):
        ax.plot([x, x], [0.45, 6.5], color=FAINT, lw=1)

    starts = {'rnn': T_RNN, 'gru': T_GRU, 'tf': T_TF}
    done = {'rnn': T_RNN + 0.8 + N * STEP, 'gru': T_GRU + 0.8 + N * STEP, 'tf': T_TF + 5.0}
    for col, start in starts.items():
        mid = LEFT[col] + 1.75
        on = 0.35 + 0.65 * ramp(t, start - 0.3, 0.5)          # a column lights up in its turn
        text(mid, 6.32, TITLES[col], 15, alpha=on, weight='bold')

        # The first character is read at start + 0.8. The Transformer reads all at once.
        reading = (t - start - 0.8) / STEP
        for i, c in enumerate(TEXT):
            x = tile_x(col, i)
            current = col != 'tf' and i <= reading < i + 1
            ax.add_patch(FancyBboxPatch(
                (x - 0.17, TILE_Y - 0.21), 0.34, 0.42, boxstyle='round,pad=0,rounding_size=0.05',
                fc='#d5dbe1' if current else 'white', ec=INK, lw=1.3, zorder=4,
                alpha=on * ramp(t, 0.3 + 0.1 * i, 0.4)))
            text(x, TILE_Y, '␣' if c == ' ' else c, 13,
                 alpha=on * ramp(t, 0.3 + 0.1 * i, 0.4), weight='bold')

            shown = ramp(t, start + 0.8 + (0 if col == 'tf' else i * STEP), 0.3)
            if shown:
                for row, value in enumerate(STATES[col][i]):
                    ax.add_patch(Rectangle((x - 0.14, ROW_TOP - (row + 1) * ROW_H), 0.28, ROW_H,
                                           fc=shade(value), ec='white', lw=0.6,
                                           alpha=shown))
                if col == 'gru' and i > 0:                    # what the gate lets through
                    for row, kept in enumerate(KEPT[i]):
                        y = ROW_TOP - (row + 0.5) * ROW_H
                        ax.add_patch(Rectangle((x - 0.28, y - 0.07 * kept), 0.14, 0.14 * kept,
                                               fc=KEPT_COLOR, alpha=shown))
                if col == 'rnn' and i > 0:                    # the state it had to wait for
                    y = ROW_TOP - 4 * ROW_H
                    ax.annotate('', (x - 0.13, y), (x - 0.31, y), zorder=5, alpha=shown,
                                arrowprops=dict(arrowstyle='-|>', color=INK, lw=1.4,
                                                mutation_scale=9, shrinkA=0, shrinkB=0,
                                                alpha=shown))
        # How many steps have to wait for one another
        if reading >= 0:
            n = 1 if col == 'tf' else min(int(reading) + 1, N)
            text(mid, 2.30, f"{n} sequential step{'s' if n > 1 else ''}", 12,
                 weight='bold')

        a = ramp(t, done[col] + 0.3, 0.5)
        if a:
            best = int(PROBS[col].argmax())
            p = float(PROBS[col][best])
            text(mid, 1.80, f'{TEXT}', 14, MUTED, a, ha='right')
            text(mid, 1.80, f'{chars[best]}  {100 * p:.0f}%', 14, GOOD, a, ha='left',
                 weight='bold')
            ax.barh(1.45, 3.0, 0.13, left=mid - 1.5, color=FAINT, alpha=a)
            ax.barh(1.45, 3.0 * p * a, 0.13, left=mid - 1.5, color=GOOD, alpha=a)

    def caption(col, steps):
        """The last of (start, text) whose time has come."""
        due = [(s, c) for s, c in steps if t >= s]
        if due:
            text(LEFT[col] + 1.75, 0.80, due[-1][1], 11.5, alpha=ramp(t, due[-1][0], 0.4),
                 linespacing=1.4)

    # What the squares are
    a = ramp(t, T_RNN + 0.3)
    if a:
        text(8.35, 0.17, 'Each column of squares: 8 of the numbers the model computes at that character',
             11, MUTED, a, ha='right')
        text(8.95, 0.17, 'low', 11, MUTED, a, ha='right')
        for i, value in enumerate(np.linspace(-1.6, 2.5, 6)):
            ax.add_patch(Rectangle((9.05 + 0.28 * i, 0.08), 0.28, ROW_H, fc=shade(value),
                                   ec='white', lw=0.6, alpha=a))
        text(10.83, 0.17, 'high', 11, MUTED, a, ha='left')

    # The update rule, above the text
    a = ramp(t, T_RNN + 0.3)
    text(LEFT['rnn'] + 1.75, 5.55, 'new state = f(old state, character)', 11, MUTED, a)
    a = ramp(t, T_GRU + 0.3)
    text(LEFT['gru'] + 1.75, 5.72, 'new state =', 11, MUTED, a)
    text(LEFT['gru'] + 1.75, 5.42, '(1 − z) · old state + z · candidate', 11, MUTED, a)

    # Attention: the last character looks back at all of them
    for i in range(N - 1):
        a = ramp(t, T_TF + 2.8 + 0.1 * (N - 2 - i), 0.4)
        if a:
            x0, x1, y = tile_x('tf', i), tile_x('tf', N - 1), TILE_Y + 0.26
            top = y + 0.25 + 0.44 * (x1 - x0)
            curve = Curve([(x1, y), (x1, top), (x0, top), (x0, y)],
                          [Curve.MOVETO, Curve.CURVE4, Curve.CURVE4, Curve.CURVE4])
            ax.add_patch(PathPatch(curve, fc='none', ec=ATTENTION, lw=0.8 + 16 * ATTN[i],
                                   alpha=a * min(1, 0.3 + 2.5 * ATTN[i]), capstyle='round'))

    caption('rnn', [
        (T_RNN + 0.3, 'One character at a time: each step\nwaits for the state of the step before.'),
        (done['rnn'], 'All it remembers must fit in this state,\nwhich is recomputed at every step.')])
    caption('gru', [
        (T_GRU + 0.3, 'Also one at a time, but a gate z decides\nhow much of each number to replace.'),
        (done['gru'], 'Orange bars: how much of each old number\n'
                      f'the gate keeps. The average is {100 * MEAN_KEPT:.0f}%.')])
    caption('tf', [
        (T_TF + 0.3, 'No state to wait for: all characters\nare processed at the same time.'),
        (T_TF + 2.8, 'Each one looks back at the earlier ones.\nBlue arcs: attention of the last character.')])


def draw_training(ax, t):
    """The same clock for all models: one layer each, then three."""
    text = writer(ax)
    end = {n: s + 0.8 + PER_MINUTE * max(RESULTS[c, n]['seconds'] for c in TITLES) / 60
           for n, s in [(1, T_ONE), (3, T_THREE)]}
    speedup = RESULTS['gru', 3]['seconds'] / RESULTS['tf', 3]['seconds']
    if t < end[1]:
        headline = 'Now train them: same text, same number of parameters'
    elif t < T_THREE:
        headline = 'One layer: the GRU predicts best, the Transformer trains fastest'
    elif t < end[3]:
        headline = 'Three layers, with the same number of parameters'
    else:
        headline = f'Three layers: the Transformer ties the GRU, {speedup:.0f} times faster'
    text(6, 6.88, headline, 17, weight='bold')
    text(6, 6.42, f"Windows of {CONFIG['context_length']} characters, so a recurrent layer takes "
         f"{CONFIG['context_length']} steps in a row and a Transformer layer takes 1", 12, MUTED)
    text(10.95, 5.88, 'bits per character\n(green: lowest, best)', 10.5, MUTED, linespacing=1.3)
    text(2.45, 5.88, 'training time', 10.5, MUTED, ha='left')

    for layers, start, top in [(1, T_ONE, 5.05), (3, T_THREE, 2.65)]:
        a = ramp(t, start, 0.5)
        if a == 0:
            continue
        text(0.2, top - 0.55, f"{layers} layer{'s' if layers > 1 else ''}", 14, alpha=a,
             weight='bold', ha='left', rotation=90)
        minutes_passed = max(0, t - start - 0.8) / PER_MINUTE
        for row, col in enumerate(TITLES):
            y = top - 0.62 * row
            r = RESULTS[col, layers]
            minutes = r['seconds'] / 60
            now = min(minutes, minutes_passed)
            text(2.25, y, TITLES[col], 13, alpha=a, ha='right', weight='bold')
            ax.barh(y, 0.42 * now, 0.36, left=2.45, alpha=a,
                    color=ATTENTION if col == 'tf' else MUTED)
            text(2.45 + 0.42 * now + 0.12, y, f'{now:.1f} min', 12, alpha=a, ha='left')
            if minutes_passed >= minutes:
                best = min(RESULTS[c, layers]['bpc'] for c in TITLES)
                # 0.015 is the noise band measured in text-transformer.ipynb
                winner = r['bpc'] - best < 0.015
                text(10.95, y, f"{r['bpc']:.2f}", 14, GOOD if winner else INK,
                     ramp(t, start + 0.8 + minutes * PER_MINUTE, 0.4),
                     weight='bold' if winner else 'normal')
    text(6, 0.55, 'The Transformer is not the better model at every size. '
         'It is the one that is cheap to make deeper.', 13, alpha=ramp(t, end[3] + 0.5),
         weight='bold')


def draw(ax, t):
    ax.clear()
    ax.set(xlim=(0, 12), ylim=(0, 7.2))
    ax.axis('off')
    (draw_reading if t < T_ONE else draw_training)(ax, t)


def frame(t):
    """The picture at time t."""
    if not plt.get_fignums():
        plt.figure(figsize=(12, 7.2), dpi=90, facecolor='white').add_axes([0, 0, 1, 1])
    fig = plt.gcf()
    draw(fig.axes[0], t)
    fig.canvas.draw()
    return Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())


def main():
    if '--still' in sys.argv:
        t = float(sys.argv[sys.argv.index('--still') + 1])
        frame(t).save(f'charlm-animation-{t:g}s.png')
        return

    for name, p in PROBS.items():
        print(f'{name}: next is {chars[p.argmax()]!r} with probability {p.max():.3f}')
    print(f'kept by the update gate {MEAN_KEPT:.3f}; attention of the last character {ATTN.round(2)}')

    # A frame that repeats the last one only makes that one last longer.
    frames, durations = [], []
    with multiprocessing.get_context('spawn').Pool(4) as pool:
        images = pool.map(frame, np.arange(0, T_STOP, 1 / FPS), chunksize=10)
    for img in images:
        if frames and img.tobytes() == frames[-1].tobytes():
            durations[-1] += round(1000 / FPS)
        else:
            frames.append(img)
            durations.append(round(1000 / FPS))

    # One palette for the whole film, from the last frames of its two scenes.
    both = Image.new('RGB', (frames[0].width, 2 * frames[0].height))
    both.paste(frame(T_ONE - 0.1), (0, 0))
    both.paste(frames[-1], (0, frames[0].height))
    palette = both.quantize(192, dither=Image.Dither.NONE)
    frames = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    frames[0].save(OUT, save_all=True, append_images=frames[1:], duration=durations, loop=0,
                   optimize=False)
    print(f'{OUT.name}: {len(frames)} frames, {sum(durations) / 1000:.1f} s, '
          f'{OUT.stat().st_size / 1e6:.2f} MB')


if __name__ == '__main__':
    main()
