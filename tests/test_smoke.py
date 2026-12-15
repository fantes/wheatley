"""Smoke tests: each Domain trains for a couple of PPO iterations and validates.

They check that training runs end to end, not how well it learns.
"""

import sys

import pytest

TINY_TRAINING = [
    "--device", "cpu",
    "--n_workers", "1",
    "--n_steps_episode", "64",
    "--batch_size", "32",
    "--n_epochs", "1",
    "--total_timesteps", "128",
    "--validation_freq", "1",
    "--hidden_dim_features_extractor", "8",
    "--n_layers_features_extractor", "2",
    "--disable_visdom",
    "--seed", "0",
]  # fmt: skip


def run(main_module, args_module, argv):
    original_argv = sys.argv
    sys.argv = ["python3"] + argv
    try:
        args = args_module.parse_args(args_module.argument_parser())
    finally:
        sys.argv = original_argv
    return main_module.main(args)


@pytest.mark.parametrize(
    "problem_args",
    [
        pytest.param(
            ["--random_taillard", "--n_j", "3", "--n_m", "3", "--n_validation_env", "2"],
            id="random_taillard",
        ),
        pytest.param(
            ["--load_problem", "instances/psp/small/small.sm", "--duration_type", "stochastic"],
            id="sm_file",
        ),
        pytest.param(
            # An episode has about 100 steps: the rollout must hold a whole one.
            ["--load_problem", "instances/jssp/stochastic/10x10/10x10_0.npz", "--duration_type", "stochastic",
             "--n_steps_episode", "128", "--total_timesteps", "256"],
            id="cpaior_npz",
        ),
    ],
)  # fmt: skip
def test_psp_trains(tmp_path, problem_args):
    import args as psp_args
    from psp import train_psp

    run(
        train_psp,
        psp_args,
        TINY_TRAINING
        + problem_args
        + ["--path", str(tmp_path), "--exp_name_appendix", "smoke"],
    )
    assert (tmp_path / "smoke" / "agent.pkl").exists()


@pytest.mark.parametrize(
    "nonchrono",
    [
        None,
        pytest.param(
            "path",
            marks=pytest.mark.xfail(
                strict=True,
                reason="path mode broke when batching was removed (e1a3586): "
                "the GNN now gives node features per graph",
            ),
        ),
        "wp",
        "wpr",
    ],
)
def test_maze_trains(tmp_path, monkeypatch, nonchrono):
    from pp import args_pp, train_pp

    # Generated mazes are cached under ./data/: keep them out of the repo.
    monkeypatch.chdir(tmp_path)

    argv = TINY_TRAINING + [
        "--maze_size_train", "4",
        "--maze_size_test", "4",
        "--n_train_mazes", "1",
        "--n_test_mazes", "2",
        "--n_validation_env", "2",
        "--pp_agent_types", "0",
        "--path", str(tmp_path),
        "--exp_name_appendix", "smoke",
    ]  # fmt: skip
    if nonchrono is not None:
        argv += ["--nonchrono", nonchrono]
    run(train_pp, args_pp, argv)
    assert (tmp_path / "smoke" / "agent.pkl").exists()
