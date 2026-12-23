"""
Check that every notebook runs with downloaded checkpoints instead of training.

For each notebook, make a temporary copy, drop the cells tagged `skip-when-loading`,
uncomment the ones tagged `load-checkpoint`, and execute the copy on the CPU. Report
pass or fail, the time, and any cell slower than two minutes.

Usage:  python scripts/check_load_path.py [notebook ...]

Run it from a fresh clone, after `python download_data.py`: it replaces local
checkpoints that differ from the published ones. To test against local copies of the
release files, set NANOCHAT_CHECKPOINTS_URL=file:///path/to/files.
"""
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOKS = ['sets', 'RNN', 'GRU', 'text-transformer',
             'nanochat', 'nanochat-sft', 'nanochat-chat']
SLOW = 120      # seconds


def uncomment(source):
    """Remove the leading `# ` from code; `##` lines are instructions and stay."""
    return '\n'.join(line if line.startswith('##') else line.removeprefix('#').removeprefix(' ')
                     for line in source.split('\n'))


def loading_copy(path):
    nb = nbformat.read(path, as_version=4)
    cells = []
    for cell in nb.cells:
        tags = cell.metadata.get('tags', [])
        if 'skip-when-loading' in tags:
            continue
        if 'load-checkpoint' in tags:
            cell.source = uncomment(cell.source)
        cells.append(cell)
    nb.cells = cells
    return nb


def seconds(cell):
    t = cell.metadata.get('execution', {})
    start, end = t.get('iopub.execute_input'), t.get('shell.execute_reply')
    if not (start and end):
        return 0.0
    return (datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds()


def check(name):
    nb = loading_copy(ROOT / f'{name}.ipynb')
    client = NotebookClient(nb, timeout=None, kernel_name='python3',
                            resources={'metadata': {'path': str(ROOT)}})
    t0, error = time.time(), None
    try:
        client.execute()
    except Exception as e:
        error = e
    print(f"{'FAIL' if error else 'pass'}  {name:<18}{(time.time() - t0) / 60:6.1f} min", flush=True)
    for cell in nb.cells:
        if cell.cell_type == 'code' and seconds(cell) > SLOW:
            print(f'      {seconds(cell) / 60:.1f} min in the cell starting: '
                  f'{cell.source.splitlines()[0]}', flush=True)
    if error:
        print(error, flush=True)
    return error is None


if __name__ == '__main__':
    os.environ['JAX_PLATFORMS'] = 'cpu'
    names = [n.removesuffix('.ipynb') for n in sys.argv[1:]] or NOTEBOOKS
    results = [check(name) for name in names]
    sys.exit(0 if all(results) else 1)
