# -*- coding: utf-8 -*-
"""Real-data check on the CCV sample that ships with this repository.

Runs the two reported CCV cells through solver.run_cell and compares the printed ten-readout mean
ACC with the value recorded in configs/datasets/ccv.json, with the same tolerance as
`solver.run_cell --tol` (0.05 accuracy points). BLAS/OpenMP are forced to one thread so that the
numbers match verification/local_run.txt.

Run from anywhere:  python tests/test_real_data.py
Exit status: 0 when both cells pass, 1 otherwise.
"""
import os
import re
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG = os.path.join('configs', 'datasets', 'ccv.json')
DATA = os.path.join(REPO, 'data', 'CCV.mat')
TOL = 0.05
EXPECTED = {'polar': 24.080909, 'ls': 20.404547}
SINGLE_THREAD = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS')

ACC_RE = re.compile(r'^ACC\s*:\s*mean\s+([-+0-9.eE]+)', re.M)
EXP_RE = re.compile(r'^expected\s*:\s*([-+0-9.eE]+)', re.M)


def run_cell(arm):
    env = dict(os.environ)
    env.update({k: '1' for k in SINGLE_THREAD})
    cmd = [sys.executable, '-m', 'solver.run_cell', '--config', CONFIG, '--arm', arm]
    print('$ ' + ' '.join(cmd), flush=True)
    p = subprocess.run(cmd, cwd=REPO, env=env, timeout=1800,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(p.stdout.rstrip(), flush=True)
    return p.returncode, p.stdout


def main():
    fails = []
    if not os.path.exists(DATA):
        print('FAIL: %s is missing; it should ship with the repository.' % DATA)
        return 1
    for arm, want in EXPECTED.items():
        rc, out = run_cell(arm)
        got_acc, got_exp = ACC_RE.search(out), EXP_RE.search(out)
        ok = rc == 0 and got_acc is not None and got_exp is not None
        acc = float(got_acc.group(1)) if got_acc else None
        exp = float(got_exp.group(1)) if got_exp else None
        if ok:
            ok = abs(exp - want) <= 1e-6 and abs(acc - want) <= TOL
        name = 'CCV %-5s ACC vs %.6f (tol %.2f)' % (arm, want, TOL)
        print('%-58s %s' % (name, 'PASS' if ok else 'FAIL'), flush=True)
        if not ok:
            fails.append(name)
    print('\nREALDATA', 'PASS' if not fails else 'FAIL: ' + '; '.join(fails), flush=True)
    return 0 if not fails else 1


if __name__ == '__main__':
    sys.exit(main())
