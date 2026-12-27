"""
Draw how a BPE tokenizer is trained, and how it encodes text, in two forms:

- bpe-animation.html, a player that waits after every step, shown in bpe-tokenizer.ipynb
- bpe-animation.gif, which plays by itself, for places where the player does not work

Every merge, count and token is computed with bpe.py, the module that bpe-tokenizer.ipynb
generates. The last scene trains the notebook's TinyStories tokenizer (validation split,
1024 tokens), which takes most of the running time. It does not read or write
checkpoints/bpe_tokenizer.pkl.

Usage, from the repository root:

    python scripts/animate_bpe.py                  # write both files
    python scripts/animate_bpe.py --player         # only the player, which is faster
    python scripts/animate_bpe.py --still 5 12.5   # only the frames at these times, as PNGs

It needs data/TinyStoriesV2-GPT4-valid.txt: run `python download_data.py`.
"""
import multiprocessing
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import bpe
from step_player import frame_shapes, write_player

OUT = ROOT / 'bpe-animation.gif'
PLAYER = ROOT / 'bpe-animation.html'
FPS = 12.5
PLAYER_FPS = 25
WORKERS = 4

# ---------------------------------------------------------------- the toy tokenizer

# Words that share pieces, and how often each one occurs. The counts are chosen so that
# the shared pieces are merged first, and the vocabulary is full before any whole word is.
WORDS = {'lower': 5, 'lowest': 4, 'older': 4, 'oldest': 3, 'taller': 3, 'tallest': 3}
TOY = ' '.join(word for word, count in WORDS.items() for _ in range(count))
NEW_WORD, BAD_WORD = 'slowest', 'löw'
toy_vocab, toy_merges = bpe.bpe_train(TOY, vocab_size=20, verbose=False)
N_CHARS, _ = bpe.vocab_layout(toy_vocab, toy_merges)
assert not set(WORDS) & set(toy_vocab)


def tokens_after(text, vocab, merges, k):
    """The tokens of `text`, as strings, when only the first k merges are applied."""
    n_chars, _ = bpe.vocab_layout(vocab, merges)
    known = vocab[:n_chars + k]
    return [known[i] for i in bpe.bpe_encode(text, known, merges[:k], verbose=False)]


def pair_counts(k):
    """Adjacent pairs of the toy corpus after k merges, most frequent first. As in
    bpe_train, pairs are counted inside words, and of equal counts the first wins."""
    counts = {}
    for word, n in WORDS.items():
        tokens = tokens_after(word, toy_vocab, toy_merges, k)
        for pair in zip(tokens, tokens[1:]):
            counts[pair] = counts.get(pair, 0) + n
    return sorted(counts.items(), key=lambda item: -item[1])


TOY_TOKENS = [{word: tokens_after(word, toy_vocab, toy_merges, k) for word in WORDS}
              for k in range(len(toy_merges) + 1)]
TOY_COUNTS = [pair_counts(k) for k in range(len(toy_merges))]
TOY_PAIRS = [(toy_vocab[a], toy_vocab[b]) for a, b in toy_merges]
assert [counts[0][0] for counts in TOY_COUNTS] == TOY_PAIRS
try:
    bpe.bpe_encode(BAD_WORD, toy_vocab, toy_merges)
    raise AssertionError(f'{BAD_WORD} should not be in the vocabulary')
except ValueError:
    pass

# ---------------------------------------------------------------- the real tokenizer

SENTENCE = 'The princess lived in a tall castle.'
VOCAB_SIZES = [None, 128, 256, 512, 1024]  # None: characters only. The sweep of the notebook.


def train_tinystories():
    """The tokenizer of the notebook: same cleaning, same sample, same held-out stories."""
    with open(ROOT / 'data' / 'TinyStoriesV2-GPT4-valid.txt', encoding='utf-8') as f:
        stories = [s.strip() for s in f.read().split(bpe.END_OF_TEXT) if s.strip()]
    stories, chars = bpe.clean_corpus(stories, min_count=100, verbose=False)
    train, heldout = stories[:-500], '\n'.join(stories[-500:])
    sample = '\n'.join(train[:len(train) // 10])
    vocab, merges = bpe.bpe_train(sample, vocab_size=1024, special_tokens=(bpe.END_OF_TEXT,),
                                  chars=chars, verbose=False)
    return vocab, merges, heldout


def stage(vocab, merges, heldout, size):
    """What a vocabulary of this size does. Merges are learned one after the other, so a
    smaller tokenizer is just the first merges of the big one."""
    n_chars, n_special = bpe.vocab_layout(vocab, merges)
    k = 0 if size is None else size - n_chars - n_special
    n_tokens = len(tokens_after(heldout, vocab, merges, k))
    return {'size': size, 'merges': k, 'tokens': tokens_after(SENTENCE, vocab, merges, k),
            'ratio': len(heldout) / n_tokens}


STAGES = []


def set_stages(stages):
    """Hand the trained tokenizer to a worker process, so it does not train its own."""
    STAGES[:] = stages


# ---------------------------------------------------------------- drawing

INK, MUTED, FAINT = '#1f2933', '#66727f', '#d5dbe1'
BLUE, PALE = '#2563c9', '#cfe0fa'          # blue: the pair being merged, and the new token
BAD = '#c2410c'
plt.rcParams['font.family'] = 'DejaVu Sans'

# Scene 1: when each merge starts, and how long it takes. The first ones are slower.
MERGE_TIMES = [6.5, 4.5, 3.5] + [1.8] * 7
MERGE_STARTS = [2.0 + sum(MERGE_TIMES[:k]) for k in range(len(MERGE_TIMES))]
T_ENCODE = MERGE_STARTS[-1] + MERGE_TIMES[-1] + 5.0
RULE_TIME = 1.1
T_BAD = T_ENCODE + 2.0 + RULE_TIME * len(MERGE_TIMES) + 1.5
T_REAL = T_BAD + 4.5
STAGE_TIME = 2.4
T_STOP = T_REAL + 1.0 + STAGE_TIME * len(VOCAB_SIZES) + 5.0



def stop_times():
    """When the player waits, so that there is time to explain."""
    stops = []
    for k, (start, duration) in enumerate(zip(MERGE_STARTS, MERGE_TIMES)):
        # The first merges stop after counting, after choosing and after merging
        stops += [start + u * duration for u in ((0.40, 0.68, 0.98) if k < 3 else (0.98,))]
    stops[-1] = T_ENCODE - 0.1                              # the end of the training
    rules = T_ENCODE + 2.0
    stops += [rules - 0.1]
    stops += [rules + RULE_TIME * (k + 0.96) for k in range(5)]
    stops += [T_BAD - 0.1, T_REAL - 0.1, T_REAL + 0.9]
    stops += [T_REAL + 1.0 + k * STAGE_TIME + 1.4 for k in range(1, len(VOCAB_SIZES))]
    return stops


def ramp(t, start, duration=0.5):
    """0 before `start`, 1 after `start + duration`, smooth in between."""
    u = np.clip((t - start) / duration, 0, 1)
    return float(u * u * (3 - 2 * u))


def writer(ax):
    def text(x, y, s, size=12, color=INK, alpha=1, **kw):
        if alpha > 0:
            ax.text(x, y, s, fontsize=size, color=color, alpha=alpha,
                    **{'ha': 'center', 'va': 'center', 'zorder': 6, **kw})
    return text


def tiles(ax, tokens, x, y, width, height, size, pair=None, light=0, close=0, alpha=1):
    """Draw tokens as boxes, `width` for each character, starting at x. Occurrences of
    `pair` turn blue with `light` and grow into one another with `close`."""
    text, gap = writer(ax), 0.05
    first, second, i = set(), set(), 0
    while pair and i < len(tokens) - 1:    # find the pairs as bpe_train does, left to right
        if (tokens[i], tokens[i + 1]) == pair:
            first.add(i)
            second.add(i + 1)
            i += 1
        i += 1
    for i, token in enumerate(tokens):
        x1 = x + width * len(token)
        left = x + gap * (1 - close if i in second else 1)
        right = x1 - gap * (1 - close if i in first else 1)
        blue = i in first or i in second
        space = token.isspace()
        ax.add_patch(FancyBboxPatch(
            (left, y - height / 2), right - left, height,
            boxstyle='round,pad=0,rounding_size=0.05', zorder=3, alpha=alpha,
            fc=PALE if blue and light > 0.5 else 'white',
            ec=BLUE if blue and light > 0.5 else FAINT if space else INK, lw=1.4))
        for j, c in enumerate(token):
            text(x + width * (j + 0.5), y, '␣' if c == ' ' else c, size,
                 MUTED if space else INK, alpha, weight='normal' if space else 'bold')
        x = x1


def token_box(ax, token, x, y, size=12, color=INK, fill='white', alpha=1):
    """One token as a box as wide as its text. Returns where the next one starts."""
    w = 0.22 + 0.15 * len(token)
    ax.add_patch(FancyBboxPatch((x, y - 0.19), w, 0.38, fc=fill, ec=color, lw=1.3, zorder=3,
                                boxstyle='round,pad=0,rounding_size=0.05', alpha=alpha))
    writer(ax)(x + w / 2, y, '␣' if token == ' ' else token, size, alpha=alpha, weight='bold')
    return x + w + 0.12


def draw_training(ax, t):
    """The merge loop on the toy corpus."""
    text = writer(ax)
    text(6, 6.88, 'Training: merge the most frequent pair, again and again', 17, weight='bold')
    n = len(toy_merges)
    k = sum(t >= s for s in MERGE_STARTS) - 1               # the merge we are in
    u = (t - MERGE_STARTS[k]) / MERGE_TIMES[k] if k >= 0 else 0
    finished = k == n - 1 and u >= 1
    # Each merge: count, choose the winner, replace it
    chosen, close = (u > 0.42), ramp(u, 0.70, 0.18)
    done = k + (u >= 0.88) if k >= 0 else 0                 # merges completed so far
    pair = TOY_PAIRS[k] if k >= 0 and done == k else None

    text(0.4, 6.25, 'Words in the training text', 12, MUTED, ha='left')
    for row, (word, count) in enumerate(WORDS.items()):
        y = 5.70 - 0.62 * row
        text(0.75, y, f'{count} ×', 13, MUTED, ha='right')
        tiles(ax, TOY_TOKENS[done][word], 0.90, y, 0.44, 0.48, 15, pair, chosen, close)
    total = sum(count * len(TOY_TOKENS[done][word]) for word, count in WORDS.items())
    text(0.4, 1.95, f'{total} tokens in all', 13, ha='left', weight='bold')

    text(4.7, 6.25, 'Adjacent pairs' if finished else 'Most frequent adjacent pairs', 12, MUTED,
         ha='left')
    if k >= 0 and not finished:
        for row, ((a, b), count) in enumerate(TOY_COUNTS[k][:6]):
            y, win = 5.70 - 0.62 * row, row == 0 and chosen
            grow = ramp(u, 0.05 + 0.03 * row, 0.15)
            text(5.60, y, f'{a} + {b}', 13, BLUE if win else INK, grow, ha='right',
                 weight='bold' if win else 'normal')
            ax.barh(y, 0.13 * count * grow, 0.30, left=5.75, color=BLUE if win else FAINT)
            text(5.88 + 0.13 * count, y, f'{count}', 12, BLUE if win else INK, grow, ha='left')
    elif finished:
        text(4.7, 5.70, 'We stop here: the vocabulary', 13, ha='left')
        text(4.7, 5.35, f'reached its limit of {len(toy_vocab)}.', 13, ha='left')

    text(8.3, 6.25, f'Vocabulary: {N_CHARS} characters' + (
        f" + {done} merge{'s' if done > 1 else ''}" if done else ''), 12, MUTED, ha='left')
    for i, c in enumerate(toy_vocab[:N_CHARS]):
        token_box(ax, c, 8.3 + 0.49 * (i % 5), 5.70 - 0.50 * (i // 5))
    x, y = 8.3, 4.50
    for i in range(done):
        token = toy_vocab[N_CHARS + i]
        if x + 0.22 + 0.15 * len(token) > 11.5:
            x, y = 8.3, y - 0.50
        # Blue until the next pair is chosen
        new = i == done - 1 and not finished and (done > k or not chosen)
        x = token_box(ax, token, x, y, color=BLUE if new else INK, fill=PALE if new else 'white')

    if k < 0:
        caption = 'At first, every character is a token.'
    elif finished:
        caption = 'No whole word is a token. The words share pieces: low, old, tall, er, est.'
    elif not chosen:
        caption = '1. Count every adjacent pair.'
    elif u < 0.70:
        tie = sum(c == TOY_COUNTS[k][0][1] for _, c in TOY_COUNTS[k]) > 1
        caption = f"2. Choose the most frequent: {' + '.join(TOY_PAIRS[k])}" + (
            ' (of equal pairs, the first).' if tie else '.')
    else:
        caption = f'3. Merge it everywhere. “{"".join(TOY_PAIRS[k])}” joins the vocabulary.'
    text(6, 0.70, caption, 15)


def draw_encoding(ax, t):
    """Encode a word that was not in the toy corpus, and refuse a character that was not."""
    text = writer(ax)
    text(6, 6.88, 'Encoding a new word: replay the merges, in the same order', 17, weight='bold')
    start = T_ENCODE + 2.0
    k = int(np.floor((t - start) / RULE_TIME)) if t >= start else -1
    u = (t - start) / RULE_TIME - k
    n = len(toy_merges)

    text(1.0, 6.05, 'Merges, as learned', 12, MUTED, ha='left')
    states = [tokens_after(NEW_WORD, toy_vocab, toy_merges, i) for i in range(n + 1)]
    for i, (a, b) in enumerate(TOY_PAIRS):
        y, current, used = 5.50 - 0.50 * i, i == k, states[i] != states[i + 1]
        if current:
            ax.add_patch(FancyBboxPatch((0.85, y - 0.22), 4.1, 0.44, fc='#eef1f4', ec='none',
                                        boxstyle='round,pad=0,rounding_size=0.05'))
        text(1.0, y, f'{i + 1}.  {a} + {b} → {a + b}', 14, ha='left',
             weight='bold' if current else 'normal')
        if i <= k:
            text(4.80, y, 'used' if used else 'no such pair', 12, BLUE if used else MUTED,
                 ramp(u if current else 1, 0.25, 0.2), ha='right')

    done = min(n, max(0, k + (u >= 0.85) if k >= 0 else 0))
    pair = TOY_PAIRS[k] if 0 <= k < n and done == k else None
    width = 0.80
    text(8.6, 6.05, f'“{NEW_WORD}” was not in the training text', 12, MUTED)
    tiles(ax, states[done], 8.6 - width * len(NEW_WORD) / 2, 5.0, width, 0.95, 26, pair,
          ramp(u, 0.2, 0.1), ramp(u, 0.55, 0.3))
    if done == n:
        a = ramp(t, start + RULE_TIME * n + 0.2)
        text(8.6, 4.05, f"{len(states[-1])} tokens: {' + '.join(states[-1])}", 14, alpha=a,
             weight='bold')
        text(8.6, 3.60, 'A new word is built from pieces of other words.', 13, MUTED, a)
    a = ramp(t, T_BAD)
    if a:
        x = 8.6 - width * len(BAD_WORD) / 2
        for i, c in enumerate(BAD_WORD):
            known = c in toy_vocab
            ax.add_patch(FancyBboxPatch(
                (x + width * i + 0.05, 1.95), width - 0.10, 0.85, alpha=a, lw=1.4,
                boxstyle='round,pad=0,rounding_size=0.05', fc='white', ec=INK if known else BAD))
            text(x + width * (i + 0.5), 2.37, c, 26, INK if known else BAD, a, weight='bold')
        text(8.6, 1.45, f'Error: “{BAD_WORD[1]}” is not in the vocabulary', 14, BAD, a,
             weight='bold')
        text(8.6, 1.00, 'A new character cannot be built from pieces.', 13, MUTED, a)


def draw_real(ax, t):
    """The TinyStories tokenizer, at growing vocabulary sizes."""
    text = writer(ax)
    text(6, 6.88, 'The same algorithm on real text: TinyStories', 17, weight='bold')
    k = int(np.clip((t - T_REAL - 1.0) // STAGE_TIME, 0, len(STAGES) - 1))
    finished = t > T_STOP - 5.0
    now = STAGES[k]
    changed = [] if k == 0 else STAGES[k - 1]['tokens']

    n_chars = STAGES[1]['size'] - 1 - STAGES[1]['merges']
    text(0.6, 6.10, f'{n_chars} characters, no merges' if k == 0 else
         f"Vocabulary of {now['size']:,}, after {now['merges']} merges", 14, ha='left',
         weight='bold')
    text(11.4, 6.10, f"{len(SENTENCE)} characters → {len(now['tokens'])} tokens", 14, ha='right',
         weight='bold')
    width = 10.8 / len(SENTENCE)
    # Blue for a moment: tokens that did not exist at the previous size
    x, fresh = 0.6, not finished and t - T_REAL - 1.0 - k * STAGE_TIME < 1.5
    old_ends = set(np.cumsum([len(tok) for tok in changed]))
    pos = 0
    for token in now['tokens']:
        pos += len(token)
        inside = range(pos - len(token) + 1, pos)
        new = fresh and k > 0 and any(p in old_ends for p in inside)
        ax.add_patch(FancyBboxPatch(
            (x + 0.025, 5.15), width * len(token) - 0.05, 0.56, lw=1.3, zorder=3,
            boxstyle='round,pad=0,rounding_size=0.05', fc=PALE if new else 'white',
            ec=BLUE if new else FAINT if token == ' ' else INK))
        for j, c in enumerate(token):
            text(x + width * (j + 0.5), 5.43, '␣' if c == ' ' else c, 13,
                 MUTED if c == ' ' else INK, weight='normal' if c == ' ' else 'bold')
        x += width * len(token)

    text(0.6, 4.35, 'Characters per token, on 500 stories not used in training', 12, MUTED,
         ha='left')
    for i, s in enumerate(STAGES[:k + 1]):
        y = 3.80 - 0.52 * i
        a = ramp(t, T_REAL + 1.0 + i * STAGE_TIME) if i else 1
        text(3.1, y, 'characters only' if s['size'] is None else f"vocabulary {s['size']:,}",
             13, alpha=a, ha='right')
        ax.barh(y, 3.3 * s['ratio'] * a, 0.32, left=3.3, alpha=a, color=MUTED)
        text(3.45 + 3.3 * s['ratio'] * a, y, f"{s['ratio']:.2f}", 13, alpha=a, ha='left',
             weight='bold')
    text(6, 0.70, f"{STAGES[-1]['ratio']:.1f} characters per token: the model sees about twice "
         'as much text in the same window', 14, alpha=ramp(t, T_STOP - 5.0), weight='bold')


def draw(t):
    """Draw time t, and return the axes."""
    if not plt.get_fignums():
        plt.figure(figsize=(12, 7.2), dpi=90, facecolor='white').add_axes([0, 0, 1, 1])
    fig = plt.gcf()
    ax = fig.axes[0]
    ax.clear()
    ax.set(xlim=(0, 12), ylim=(0, 7.2))
    ax.axis('off')
    scene = draw_training if t < T_ENCODE else draw_encoding if t < T_REAL else draw_real
    scene(ax, t)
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
    print('Training the TinyStories tokenizer...')
    trained = train_tinystories()
    context = multiprocessing.get_context('spawn')
    with context.Pool(WORKERS) as pool:
        set_stages(pool.starmap(stage, [(*trained, size) for size in VOCAB_SIZES], chunksize=1))
        pool.close()
        pool.join()
    for s in STAGES:
        print(f"vocabulary {s['size']}: {s['merges']} merges, {s['ratio']:.3f} characters per "
              f"token, {len(s['tokens'])} tokens in the sentence")

    if '--still' in sys.argv:
        for t in map(float, sys.argv[sys.argv.index('--still') + 1:]):
            frame(t).save(f'bpe-animation-{t:g}s.png')
        return

    with context.Pool(WORKERS, set_stages, (list(STAGES),)) as pool:
        only_player = '--player' in sys.argv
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

    # One palette for the whole film, from one busy frame of each scene.
    times = [MERGE_STARTS[0] + 0.6 * MERGE_TIMES[0], T_REAL - 0.1, T_REAL + 1.5 + STAGE_TIME]
    busy = Image.new('RGB', (frames[0].width, len(times) * frames[0].height))
    for i, t in enumerate(times):
        busy.paste(frame(t), (0, i * frames[0].height))
    palette = busy.quantize(128, dither=Image.Dither.NONE)
    frames = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    frames[0].save(OUT, save_all=True, append_images=frames[1:], duration=durations, loop=0,
                   optimize=False)
    print(f'{OUT.name}: {len(frames)} frames, {sum(durations) / 1000:.1f} s, '
          f'{OUT.stat().st_size / 1e6:.2f} MB')


if __name__ == '__main__':
    main()
