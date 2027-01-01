"""Run the four-mode Gemma benchmark or benchmark one local pack."""
import argparse
from pathlib import Path
import os
import subprocess
import sys

root = Path(__file__).resolve().parent
python = root/'.venv'/('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('pack', nargs='?', type=Path, help='Optional local .aria file')
args = parser.parse_args()
if not python.is_file():
    sys.exit('Run python prepare.py first.')
if args.pack:
    command = ['aria.py', 'bench', args.pack.resolve(), '--tokens', '129', '--bench', '7']
else:
    command = ['tests/evaluate.py', '--bench-only']
subprocess.run([python, *command], cwd=root, check=True)
if not args.pack:
    print('Results in reports/aria-performance.csv')
