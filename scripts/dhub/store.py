"""What a run reads from DigitalHub: the builds, SWIM's ice labels and Mars-Bench."""

from __future__ import annotations

import fcntl
import io
import tempfile
from dataclasses import replace
from pathlib import Path
from urllib.parse import urlparse

import digitalhub as dh
from botocore.exceptions import ClientError, ResponseStreamingError
from ice_consistency.artifacts import read_ice_labels
from ice_consistency.configs import SPLIT_LABELS_FILE, SPLITS
from ice_consistency.models import IceLabel
from mars_multisensor_mae.dataset.store import DatasetBuild
from urllib3.exceptions import SSLError

from shared.configs.paths import build_root
from shared.configs.schema import PretrainedConfig

BROKEN_READS = (ClientError, ResponseStreamingError, SSLError)
REFRESH_LOCK = Path(tempfile.gettempdir()) / "dhcore-refresh.lock"


def published_dataset_build(config: PretrainedConfig, build: str) -> DatasetBuild:
    """Return one published build of the dataset, read from the platform's store.

    Args:
        config: The run's config.
        build: The build to read, published as <version>-dataset-<build>.

    Returns:
        build: The build, off disk where already fetched and from the store otherwise.
    """
    return published_build(config, f"{config.dataset.version}-dataset-{build}")


def published_location(
    config: PretrainedConfig, name: str, subfolder: str = ""
) -> tuple[str, str]:
    """Return where one folder of a published artifact sits in the platform's store.

    Args:
        config: The run's config.
        name: The artifact.
        subfolder: The folder of the artifact, or "" for its top.

    Returns:
        bucket: The bucket the artifact sits in.
        prefix: The folder's key, ending in a slash.
    """
    project = dh.get_or_create_project(config.digitalhub.project)
    published = urlparse(project.get_artifact(name).spec.path)
    held_in = f"{subfolder}/" if subfolder else ""
    return published.netloc, published.path.strip("/") + "/" + held_in


def downloaded_folder(config: PretrainedConfig, name: str, subfolder: str) -> Path:
    """Return one folder of a published artifact on disk, downloaded once whole.

    Args:
        config: The run's config.
        name: The artifact.
        subfolder: The folder of the artifact.

    Returns:
        root: The folder, under the dataset root beside the builds.
    """
    root = build_root(name, config.dataset.root) / subfolder
    if root.exists():
        return root
    bucket, prefix = published_location(config, name, subfolder)
    client = dh.get_s3_client()
    # A broken download is never left where a later run would take it as whole
    partial = root.with_name(f"{root.name}.partial")
    for page in client.get_paginator("list_objects_v2").paginate(
        Bucket=bucket, Prefix=prefix
    ):
        for held in page.get("Contents", []):
            path = partial / held["Key"].removeprefix(prefix)
            path.parent.mkdir(parents=True, exist_ok=True)
            client.download_file(bucket, held["Key"], str(path))
    partial.rename(root)
    return root


def published_build(
    config: PretrainedConfig, name: str, subfolder: str = ""
) -> DatasetBuild:
    """Return one published build, read from a folder of the platform's store.

    Args:
        config: The run's config.
        name: The artifact the build is published in.
        subfolder: The folder of the artifact the build sits in, or "" for its top.

    Returns:
        build: The build, off disk where already fetched and from the store otherwise.
    """
    bucket, prefix = published_location(config, name, subfolder)
    client = dh.get_s3_client()

    def fetch(path: str) -> bytes:
        """Return what one object of the build holds, straight from the store.

        Args:
            path: The object, relative to the build.

        Returns:
            data: The object's bytes.

        Raises:
            RuntimeError: When the read breaks again once the credentials are minted.
        """
        nonlocal client
        key = prefix + path
        try:
            return client.get_object(Bucket=bucket, Key=key)["Body"].read()
        except BROKEN_READS:
            # The store's credentials lapse and its streams break mid run.
            with REFRESH_LOCK.open("w") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                dh.refresh_token()
                client = dh.get_s3_client()
            try:
                return client.get_object(Bucket=bucket, Key=key)["Body"].read()
            except BROKEN_READS as refused:
                raise RuntimeError(f"{key}: {refused}") from None

    held = DatasetBuild(
        root=build_root(name, config.dataset.root) / subfolder,
        fetch=fetch,
        clips=config.dataset.clip,
        sharad_atmosphere_cropping=config.dataset.sharad_atmosphere_cropping,
        acquisition={
            name: tuple(fields) if config.model.acquisition_encoding else ()
            for name, fields in config.dataset.acquisition.items()
        },
    )
    if config.dataset.stats_version != config.dataset.version:
        trained = replace(
            config,
            dataset=replace(config.dataset, version=config.dataset.stats_version),
        )
        held.stats = published_dataset_build(trained, config.dataset.build).read_stats()
    return held


def published_ice_splits(config: PretrainedConfig) -> dict[str, list[IceLabel]]:
    """Return the tiles of each SWIM split with their ice, read straight into memory.

    Args:
        config: The run's config.

    Returns:
        splits: The labelled tiles of train, val and test, each in its written order.
    """
    bucket, prefix = published_location(
        config, f"{config.dataset.version}-ice-consistency"
    )
    client = dh.get_s3_client()
    return {
        split: read_ice_labels(
            io.BytesIO(
                client.get_object(
                    Bucket=bucket, Key=prefix + SPLIT_LABELS_FILE.format(split=split)
                )["Body"].read()
            )
        )
        for split in SPLITS
    }
