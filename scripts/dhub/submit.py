"""Running one stage here, or registering it on DigitalHub and starting it there."""

from __future__ import annotations

import os
import ssl
import sys
from argparse import ArgumentParser, Namespace
from collections.abc import Callable
from functools import partial

import digitalhub as dh
import urllib3.connection
from dotenv import load_dotenv
from hydra.core.hydra_config import HydraConfig
from mars_multisensor_mae.configs.schema import DigitalHubConfig
from mars_multisensor_mae.logs.tracker import flat_run_name
from omegaconf import DictConfig, OmegaConf

from shared.configs.paths import ENV_PATH, REPO_ROOT
from shared.configs.schema import Phase, PretrainedConfig

MINTED_FROM = ("DHCORE_ISSUER", "DHCORE_CLIENT_ID")
PYTHONPATH = "/shared:/shared/src:/shared/scripts"

MAE_REQUIREMENT = "mars-multisensor-mae @"

MAE_MAIN = "refs/heads/main.tar.gz"

SECRETS = [
    "DHCORE_PERSONAL_ACCESS_TOKEN",
    "WANDB_API_KEY",
    "WANDB_ENTITY",
    "WANDB_PROJECT",
]

if PYTHONPATH in os.environ.get("PYTHONPATH", ""):
    # A platform job only: the proxy's certificate fails Python 3.13's strict check
    urllib3.connection.create_urllib3_context = partial(
        urllib3.connection.create_urllib3_context,
        verify_flags=ssl.VERIFY_X509_PARTIAL_CHAIN,
    )


def benchmark_flags_parser(
    description: str, tasks: bool = False, protocols: bool = False
) -> ArgumentParser:
    """Return a parser of a benchmark script's flags, beside Hydra's overrides.

    Args:
        description: What the script does, shown by --help.
        tasks: Whether the script runs some tasks alone.
        protocols: Whether the script runs some protocols alone.

    Returns:
        parser: The parser of the model benchmarked, the phase and where it runs.
    """
    parser = ArgumentParser(description=description, allow_abbrev=False)
    parser.add_argument(
        "--run-name",
        required=True,
        help="the pretrained run benchmarked, <group>/<name>, naming the tracked runs",
    )
    parser.add_argument(
        "--baseline",
        choices=["random", "momo"],
        help="the baseline benchmarked in place of the logged model",
    )
    parser.add_argument(
        "--phase",
        choices=list(Phase),
        help="the one phase run, both when not given",
    )
    if tasks:
        parser.add_argument(
            "--tasks",
            action="append",
            help="one task run, repeated; all when not given",
        )
    if protocols:
        parser.add_argument(
            "--protocols",
            action="append",
            choices=["probe", "fine-tune"],
            help="one protocol trained and evaluated, repeated; both when not given",
        )
    parser.add_argument(
        "--dh", action="store_true", help="submit to DigitalHub instead of running here"
    )
    parser.add_argument(
        "--ref", default="main", help="with --dh, the branch or tag the platform clones"
    )
    parser.add_argument(
        "--mae-ref",
        default="main",
        help="with --dh, the branch, tag or commit of the MAE the platform installs",
    )
    return parser


def stripped_script_flags(parser: ArgumentParser) -> Namespace:
    """Read the script's flags off the command line, leaving Hydra its overrides.

    Args:
        parser: The script's flags.

    Returns:
        flags: What the command line set them to, their defaults elsewhere.
    """
    flags, sys.argv[1:] = parser.parse_known_args()
    return flags


def requested_read_workers(config: PretrainedConfig, stage: str) -> int:
    """Return how many processes read tiles beside one stage's work, twice its cores.

    Args:
        config: The run's config.
        stage: Which stage, as `configs/digitalhub.yaml` names it.

    Returns:
        workers: Twice the cores the stage is given.
    """
    return 2 * int(config.digitalhub.stages[stage].resources["cpu"])


def run_stage(
    stage: str, run: Callable, composed: DictConfig, flags: Namespace
) -> None:
    """Run one stage here, or start it from a pushed branch or tag with the MAE of one.

    Args:
        stage: Which stage, naming its handler, registration and resources.
        run: The handler, which a run here calls the function under.
        composed: What Hydra composed, the platform's config under `digitalhub`.
        flags: The script's flags, as the command line set them.
    """
    switches = vars(flags).copy()
    dh_run, ref, mae_ref = (switches.pop(key) for key in ("dh", "ref", "mae_ref"))
    arguments = {**switches, "overrides": list(HydraConfig.get().overrides.task)}
    load_dotenv(ENV_PATH)
    if not dh_run:
        # The platform calls the handler, a run here the function under it.
        run.__wrapped__(**arguments)
        return
    platform = OmegaConf.to_object(
        OmegaConf.merge(
            OmegaConf.structured(DigitalHubConfig),
            OmegaConf.to_container(composed.digitalhub, resolve=True),
        )
    )
    asked = platform.stages[stage]
    # The job installs the repository's requirements itself, so no image is built
    function = dh.get_or_create_project(platform.project).new_function(
        name=asked.function,
        kind="python",
        python_version=platform.python_version,
        base_image=platform.base_image,
        code_src=f"git+{platform.repository}#{ref}",
        handler="scripts.dhub.job:run_installed_stage",
        requirements=str(REPO_ROOT / "requirements.txt"),
    )
    job = function.run(
        action="job",
        name=flat_run_name(arguments["run_name"]),
        profile=asked.profile,
        resources=asked.resources,
        secrets=SECRETS,
        envs=[
            {"name": "PYTHONPATH", "value": PYTHONPATH},
            {"name": "PYTORCH_CUDA_ALLOC_CONF", "value": "expandable_segments:True"},
            *({"name": name, "value": os.environ[name]} for name in MINTED_FROM),
        ],
        parameters={
            "stage": stage,
            "arguments": arguments,
            "requirements": [
                line.replace(MAE_MAIN, f"{mae_ref}.tar.gz")
                if line.startswith(MAE_REQUIREMENT)
                else line
                for line in function.spec.requirements
            ],
        },
        wait=False,
    )
    print(job.key)
