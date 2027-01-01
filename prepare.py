"""Set up Aria's local Python environment without downloading models."""
import argparse
from pathlib import Path
import os
import shutil
import subprocess
import sys

root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--tests', action='store_true', help='Include reference validation dependencies')
args = parser.parse_args()
venv = root/'.venv'
python = venv / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
requirements = root / ('tests-requirements.txt' if args.tests else 'requirements.txt')
uv = shutil.which('uv')
if not python.is_file():
    if uv:
        subprocess.run([uv, 'venv', '--python', '3.12', venv], check=True)
    else:
        if not (3,10) <= sys.version_info[:2] <= (3,13):
            sys.exit('Install uv or run this script with Python 3.12.')
        subprocess.run([sys.executable, '-m', 'venv', venv], check=True)
installer = [uv, 'pip', 'install', '--python', python] if uv else [python, '-m', 'pip', 'install']
subprocess.run([*installer, '-r', requirements], check=True)
print('Environment ready. Run python build.py to compile Aria.')
