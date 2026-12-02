"""Train robomimic's behaviour cloning on a prepared set, with the robomimic paper's own settings.

    .venv-bc/bin/python bc/train.py lift-nico --algo bc        MLP 1024 x 1024 with a 5-mode mixture head
    .venv-bc/bin/python bc/train.py lift-nico --algo bc_rnn    LSTM 2 x 400 over 10 steps, mixture head

The network, optimiser, inputs, batch size and schedule are set by the functions robomimic's
generate_paper_configs.py uses for its state-input runs on human data, and the training loop is robomimic's
train(). Changed here, and nothing else: the data file; no rollouts inside training (rollout.py runs them in our
simulator, which robomimic's own rollouts cannot); a checkpoint every --save-every epochs for those rollouts.
Output: bc/out/<name>/<algo>-s<seed>/<start time>/{models,logs}.
"""
import argparse
import shutil

import common

common.skip_language_model()  # robomimic would otherwise load a language model that state-input BC never uses


def build(dataset, folder, run, algo, task, seed, epochs, save_every):
    """robomimic's paper config for state-input BC or BC-RNN on human data, pointed at our file."""
    from robomimic.config import config_factory
    from robomimic.scripts import generate_paper_configs as paper

    config = paper.modify_config_for_default_low_dim_exp(config_factory('bc'))
    settings = paper.modify_bc_rnn_config_for_dataset if algo == 'bc_rnn' else paper.modify_bc_config_for_dataset
    config = settings(config, task_name=task.lower(), dataset_type='ph', hdf5_type='low_dim')
    with config.values_unlocked():
        config.train.data = [dict(path=str(dataset))]
        config.train.output_dir = str(folder)
        config.train.seed = seed
        config.train.num_epochs = epochs
        config.train.hdf5_filter_key = 'train'            # the paper's runs also train on 90% and validate on 10%
        config.train.hdf5_validation_filter_key = 'valid'
        config.train.hdf5_load_next_obs = False           # BC never reads the next observation; ours has none saved
        config.experiment.name = run
        config.experiment.validate = True
        config.experiment.rollout.enabled = False
        config.experiment.render_video = False
        config.experiment.save.every_n_epochs = save_every
        config.experiment.save.on_best_rollout_success_rate = False
        config.experiment.logging.log_tb = False
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('name', help='a set made by prepare.py')
    parser.add_argument('--algo', choices=('bc', 'bc_rnn'), default='bc')
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--epochs', type=int, default=2000, help='of 100 gradient steps each (the paper: 2000)')
    parser.add_argument('--save-every', type=int, default=50, help='epochs between checkpoints (the paper: 50)')
    parser.add_argument('--force', action='store_true', help='replace an earlier run of the same name')
    args = parser.parse_args()

    folder = common.OUT / args.name
    dataset, run = folder / 'data.hdf5', f'{args.algo}-s{args.seed}'
    meta = common.read_meta(dataset)
    if (folder / run).exists():
        if not args.force:
            raise SystemExit(f'{folder / run} exists: pass --force to replace it, or another --seed')
        shutil.rmtree(folder / run)

    import robomimic.utils.torch_utils as TorchUtils
    from robomimic.scripts.train import train

    config = build(dataset, folder, run, args.algo, meta['task'], args.seed, args.epochs, args.save_every)
    config.lock()
    train(config, device=TorchUtils.get_torch_device(try_to_use_cuda=False))


if __name__ == '__main__':
    main()
