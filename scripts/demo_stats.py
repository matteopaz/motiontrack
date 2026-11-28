"""Lengths of robomimic's human demos on the same clock as our episodes.

Our clock runs from the first accepted command to the first success, so each
demo is trimmed the same way: leading steps that command no motion are dropped,
and so is everything after the first step the task reports success.

    .venv-panda/bin/python scripts/demo_stats.py            # table + data/robomimic/demo_stats.csv
"""
import csv
import pathlib
import h5py
import numpy as np

DATA = pathlib.Path(__file__).resolve().parent.parent / 'data' / 'robomimic'
HZ = 20
# A step is idle while it commands under 5% of the per-step range (2.5 mm, 0.025 rad)
# and leaves the gripper command where it started.
IDLE = .05
SETS = [('lift', 'Lift'), ('can', 'Can'), ('square', 'Square'), ('tool_hang', 'Tool Hang')]


def trim(actions, rewards):
    """(first, last) step indices of the trimmed demo; last is the first success step."""
    moving = (np.abs(actions[:, :6]).max(1) > IDLE) | (actions[:, 6] != actions[0, 6])
    first = int(np.argmax(moving)) if moving.any() else 0
    done = np.flatnonzero(rewards > 0)
    last = int(done[0]) if len(done) else len(actions) - 1
    return first, last


def demo_row(demo):
    actions, rewards, eef = demo['actions'][:], demo['rewards'][:], demo['obs/robot0_eef_pos'][:]
    first, last = trim(actions, rewards)
    # Cross-check of the start: the step the gripper has left its first position by 2 mm.
    moved = np.flatnonzero(np.linalg.norm(eef - eef[0], axis=1) > .002)
    path = np.linalg.norm(np.diff(eef[first:last + 1], axis=0), axis=1).sum()
    return dict(raw=len(actions), trimmed=last - first + 1, lead=first, tail=len(actions) - 1 - last,
                moved=int(moved[0]) if len(moved) else 0, path=path, success=bool((rewards > 0).any()))


def groups(file):
    names = [name.decode() for name in file['mask/train'][:]] + [name.decode() for name in file['mask/valid'][:]]
    yield 'all', names
    for tier in ('better', 'okay', 'worse'):
        if f'mask/{tier}' in file:
            yield tier, [name.decode() for name in file[f'mask/{tier}'][:]]


def main():
    rows = []
    for key, label in SETS:
        for kind in ('ph', 'mh'):
            path = DATA / f'{key}_{kind}.hdf5'
            if not path.exists():
                continue
            with h5py.File(path, 'r') as file:
                demos = {name: demo_row(file['data'][name]) for name in file['data']}
                for group, names in groups(file):
                    stat = lambda field: np.array([demos[name][field] for name in names], float)
                    rows.append(dict(
                        task=label, set=kind.upper(), group=group, demos=len(names),
                        raw_steps=stat('raw').mean(), raw_std=stat('raw').std(),
                        trimmed_steps=stat('trimmed').mean(), trimmed_std=stat('trimmed').std(),
                        trimmed_median=np.median(stat('trimmed')),
                        raw_s=stat('raw').mean() / HZ, trimmed_s=stat('trimmed').mean() / HZ,
                        lead_cut=stat('lead').mean(), tail_cut=stat('tail').mean(),
                        lead_by_motion=stat('moved').mean(), path_m=stat('path').mean(),
                        reach_success=stat('success').mean()))
    with open(DATA / 'demo_stats.csv', 'w', newline='') as out:
        writer = csv.DictWriter(out, rows[0].keys())
        writer.writeheader()
        writer.writerows({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()} for row in rows)
    print(f"{'task':10}{'set':4}{'group':8}{'n':>4}{'raw':>10}{'trimmed':>12}{'median':>7}{'sec':>6}{'lead':>6}{'tail':>6}{'lead2':>6}{'path m':>8}{'succ':>6}")
    for r in rows:
        print(f"{r['task']:10}{r['set']:4}{r['group']:8}{r['demos']:4}{r['raw_steps']:6.0f}±{r['raw_std']:<4.0f}"
              f"{r['trimmed_steps']:6.0f}±{r['trimmed_std']:<4.0f}{r['trimmed_median']:7.0f}{r['trimmed_s']:6.1f}{r['lead_cut']:6.1f}"
              f"{r['tail_cut']:6.1f}{r['lead_by_motion']:6.1f}{r['path_m']:8.2f}{r['reach_success']:6.2f}")


if __name__ == '__main__':
    main()
