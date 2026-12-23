"""
Check that the agent's `run_bash` works on this machine. Meant for Windows, where it
has to find Git Bash and stop commands that run too long.

Runs the cells of `minisweagent.ipynb` that define `run_bash`, then a few fixed,
harmless commands. No model is involved.

Usage:  python scripts/check_agent_shell.py
"""
import os
import sys
import time
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)

nb = nbformat.read(ROOT / 'minisweagent.ipynb', as_version=4)
code = [c.source for c in nb.cells if c.cell_type == 'code']
ns = {}
exec(next(s for s in code if s.startswith('import json')), ns)
exec(next(s for s in code if 'def run_bash(' in s), ns)
run_bash = ns['run_bash']

if os.name == 'nt':
    print('Git Bash:', ns['find_git_bash']())

failed = []


def check(name, ok, detail=''):
    print(f"{'pass' if ok else 'FAIL'}  {name}  {ascii(detail)}", flush=True)
    if not ok:
        failed.append(name)


def output(name, command, expected):
    out = run_bash(command)
    check(name, expected in out, out[-300:])


output('echo', "echo 'hello from bash'", 'hello from bash')
if os.name == 'nt':
    output('it is Git Bash, not WSL', 'uname -s', 'MINGW')
output('files of this folder', 'ls *.ipynb', 'minisweagent.ipynb')
output('pipes and quotes', "printf 'a\\nb\\n' | grep -c .", '2')
output('stderr is captured', 'ls no-such-file', 'no-such-file')

out = run_bash('python -c "import sys; print(sys.prefix)"').strip()
check('python is this Python', os.path.normcase(out) == os.path.normcase(sys.prefix), out)
output('non-English output', 'python -c "print(chr(0x5e9) + chr(0x2192))"', '\u05e9\u2192')

for name, command in [('timeout: one command', 'sleep 60'),
                      ('timeout: a command with children', 'sleep 60; echo done'),
                      ('timeout: python', 'python -c "import time; time.sleep(60)"; echo done')]:
    t0 = time.time()
    out = run_bash(command, timeout=3)
    took = time.time() - t0
    check(name, 'timed out' in out and took < 15, f'{took:.0f} s: {out}')

# After a timeout, the rest of the command must not run
marker = ROOT / 'check_agent_shell.tmp'
marker.unlink(missing_ok=True)
run_bash(f'sleep 6; echo late > {marker.name}', timeout=2)
time.sleep(8)
check('timeout: the command is really stopped', not marker.exists())
marker.unlink(missing_ok=True)

print(f'{len(failed)} failed')
sys.exit(bool(failed))
