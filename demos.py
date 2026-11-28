"""robomimic's human demonstrations (v1.5 low-dim files in data/robomimic)."""
import pathlib
import h5py
import numpy as np

DATA = pathlib.Path(__file__).resolve().parent / 'data' / 'robomimic'
FILES = {'Lift': 'lift', 'Can': 'can', 'Square': 'square', 'ToolHang': 'tool_hang'}
SETS = {'ph': 'Expert', 'mh': 'Mixed'}
HZ = 20
# A step is idle while it commands under 5% of the per-step range (2.5 mm, 0.025 rad)
# and leaves the gripper command where it started.
IDLE = .05


def path(task, dataset):
    return DATA / f'{FILES.get(task)}_{dataset}.hdf5'


def trim(actions, rewards):
    """(first, last) steps of a demo on our clock: first command to first success."""
    moving = (np.abs(actions[:, :6]).max(1) > IDLE) | (actions[:, 6] != actions[0, 6])
    first = int(np.argmax(moving)) if moving.any() else 0
    done = np.flatnonzero(rewards > 0)
    last = int(done[0]) if len(done) else len(actions) - 1
    return first, last


def available(task):
    """{dataset: number of demos} for the files present."""
    counts = {}
    for dataset in SETS:
        if task in FILES and path(task, dataset).exists():
            with h5py.File(path(task, dataset), 'r') as file:
                counts[dataset] = len(file['data'])
    return counts


def load(task, dataset, index):
    """One demo: simulator states, actions, MuJoCo model and trimmed duration in seconds."""
    with h5py.File(path(task, dataset), 'r') as file:
        demo = file['data'][f'demo_{int(index)}']
        states, actions, rewards = demo['states'][:], demo['actions'][:], demo['rewards'][:]
        xml = demo.attrs['model_file']
    first, last = trim(actions, rewards)
    return dict(states=states, actions=actions, xml=xml, seconds=(last - first + 1) / HZ)
