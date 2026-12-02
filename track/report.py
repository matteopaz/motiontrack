"""Numbers from a recorded pose test, for checking the tracking after the fact.

    python track/report.py [NAME]        NAME is a folder in recordings/track; the newest by default

Prints, for every prompted pose, what was asked and what was read while the pose was held, and overall how
often the pose was believed, how good the fit was, how steady the readings were and how late they were.
"""
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / 'recordings' / 'track'


def middle(values):
    return statistics.median(values) if values else None


def show(value, digits=0):
    return '   —' if value is None else f'{value:+.{digits}f}' if digits == 0 else f'{value:.{digits}f}'


def main():
    folder = ROOT / sys.argv[1] if len(sys.argv) > 1 else max((p for p in ROOT.iterdir() if p.is_dir()), key=lambda p: p.name)
    rows = [json.loads(line) for line in open(folder / 'results.jsonl')]
    summary = json.loads((folder / 'summary.json').read_text()) if (folder / 'summary.json').exists() else None
    print(f'Recording {folder.name}: {len(rows)} frames', '' if summary else '(no summary: the test did not finish)')
    if summary:
        print(f"Setup: {summary['setup']}   median delay {summary['delayMs']} ms   poses read as asked: {summary['passed']} of {len(summary['poses'])}")
        print(f"\n{'pose':58}{'tracked':>8}{'roll':>6}{'pitch':>6}{'yaw':>6}  pinch   wobble r/p/y (deg)   verdict")
        for index, pose in enumerate(summary['poses']):
            if index in summary.get('skipped', []):
                print(f"{index + 1:2}. {pose['say'][:54]:54} skipped")
                continue
            wobble = pose['wobble']
            flags = ''.join(axis[0] for axis, ok in pose['ok'].items() if not ok)
            print(f"{index + 1:2}. {pose['say'][:54]:54}{pose['tracked']:>7}%{show(pose['roll']):>6}{show(pose['pitch']):>6}{show(pose['yaw']):>6}"
                  f"  {'—' if pose['closed'] is None else 'closed' if pose['closed'] else 'open':6}"
                  f"  {wobble['roll']}/{wobble['pitch']}/{wobble['yaw']}".ljust(22) +
                  f"  {'ok' if pose['pass'] else 'OFF (' + (flags or 'tracking') + ')'}")
    seen = [row for row in rows if row.get('landmarks')]
    placed = [row for row in rows if row.get('tracked')]
    print(f"\nHand found by the detector in {len(seen)} of {len(rows)} frames; pose believed in {len(placed)} ({100 * len(placed) / max(1, len(rows)):.0f}%).")
    states = [row.get('status') for row in rows if row.get('status')]
    if states:
        print('Tracker state per frame: ' + ', '.join(f'{name} {states.count(name)}' for name in sorted(set(states))))
    fitted = [row for row in rows if row.get('seen') is not None]
    if fitted:
        print(f"Lines of sight whose measured distance agrees with the fit (of 21): median {middle([row['seen'] for row in fitted])}, least {min(row['seen'] for row in fitted)}")
        print(f"Fit's distance from the detector's joints in the picture, mm: median {1000 * middle([row['off'] for row in fitted]):.1f}, worst {1000 * max(row['off'] for row in fitted):.1f}")
    spent = [row['fitMs'] for row in rows if isinstance(row.get('fitMs'), (int, float))]
    if spent:
        print(f'Fit time per frame, ms: median {middle(spent):.0f}, 95th percentile {sorted(spent)[int(.95 * len(spent))]:.0f}')
    delays = [row['delay'] for row in rows if isinstance(row.get('delay'), (int, float))]
    if delays:
        print(f'Camera to page, ms: median {middle(delays):.0f}, 95th percentile {sorted(delays)[int(.95 * len(delays))]:.0f}')
    # Longest run of frames without a believed pose, and frame-to-frame jumps of the unsmoothed orientation.
    longest = run = 0
    for row in rows:
        run = 0 if row.get('tracked') else run + 1
        longest = max(longest, run)
    print(f'Longest stretch without a believed pose: {longest} frames')
    jumps = []
    for before, after in zip(placed, placed[1:]):
        if after['t'] - before['t'] < 80:
            jumps.append(max(abs(((after['raw'][axis] - before['raw'][axis] + 540) % 360) - 180) for axis in ('roll', 'pitch', 'yaw')))
    if jumps:
        print(f'Frame-to-frame change of the unsmoothed angles, degrees: median {middle(jumps):.1f}, 95th percentile {sorted(jumps)[int(.95 * len(jumps))]:.1f}, largest {max(jumps):.0f}, over 20: {sum(j > 20 for j in jumps)}')
    labels = [row['label'][0] for row in seen if row.get('label')]
    if labels:
        print('Detector said: ' + ', '.join(f'{name} {labels.count(name)}' for name in sorted(set(labels))))
    pictures = sorted(p.name for p in folder.glob('pose-*.jpg'))
    print(f"Snapshots: {', '.join(pictures) if pictures else 'none'} in {folder}")


if __name__ == '__main__':
    main()
