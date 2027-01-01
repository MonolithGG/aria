"""Compile Aria against a neighboring Duna checkout."""
import argparse
import os
from pathlib import Path
import runpy
import subprocess
import sys

root = Path(__file__).resolve().parent
duna = Path(os.getenv('DUNA_ROOT', root.parent/'duna')).resolve()
windows = os.name == 'nt'
library = duna/'out'/('duna.lib' if windows else 'libduna.a')
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--compile-only', action='store_true', help='Skip the smoke benchmark')
args = parser.parse_args()


def run(*command):
    subprocess.run(command, cwd=root, check=True)


if not (duna/'include/duna.hpp').is_file():
    sys.exit('Clone Duna next to Aria or set DUNA_ROOT to its source directory.')
if not library.exists():
    run(sys.executable, duna/'build.py', '--compile-only')
for folder in ('bin', 'build'):
    (root/folder).mkdir(exist_ok=True)
run(sys.executable, 'tools/shaders.py')
if windows:
    runpy.run_path(str(duna/'build.py'))['compiler_environment']()
    run('cl', '/nologo', '/std:c++20', '/EHsc', '/O2', '/MD', '/W4', '/utf-8',
        '/I'+str(duna/'include'), '/Fobuild/aria.obj', 'engine/main.cpp', library, '/Febin/aria.exe')
else:
    run(os.getenv('CXX','c++'), '-std=c++20', '-O3', '-I'+str(duna/'include'),
        'engine/main.cpp', library, '-lvulkan', '-ldl', '-pthread', '-o', 'bin/aria')
if not args.compile_only:
    if any(p for directory in ('models','cache') for p in (root/directory).glob('*.aria')):
        run(sys.executable, 'aria.py', '--smoke', '--bench', '3', '--tokens', '65')
    else:
        print('Benchmark skipped. Pack a local model first.')
