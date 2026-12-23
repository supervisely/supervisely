# coding: utf-8
import os
import shutil

import requests

from supervisely.api.api import Api
from supervisely.io._archive import extract_tar
from supervisely.io.fs import (
    ensure_base_path,
    get_file_name,
    get_subdirs,
    remove_dir,
    silent_remove,
)
from supervisely.task.progress import Progress


def download(github_url, dest_dir, github_token=None, version="master", log_progress=True):
    tar_path = os.path.join(dest_dir, 'repo.tar.gz')
    download_tar(github_url, tar_path, github_token, version, log_progress)

    # The enclosing GitHub directory is removed below; retained links must not
    # depend on anything outside that directory.
    extract_tar(tar_path, dest_dir, isolate_top_level=True)

    subdirs = get_subdirs(dest_dir)
    if len(subdirs) != 1:
        raise RuntimeError("Repo is downloaded and extracted, but resulting directory not found")
    extracted_path = os.path.join(dest_dir, subdirs[0])

    for filename in os.listdir(extracted_path):
        shutil.move(os.path.join(extracted_path, filename), os.path.join(dest_dir, filename))
    remove_dir(extracted_path)
    silent_remove(tar_path)


def download_tar(
    github_url: str,
    tar_path: str,
    github_token: str = None,
    version: str = "master",
    log_progress: bool = True,
) -> None:
    """
    Download a tarball from a GitHub repository.

    :param github_url: Github repository URL
    :type github_url: str
    :param tar_path: Path to save the downloaded tar file
    :type tar_path: str
    :param github_token: Github token for authentication
    :type github_token: str
    :param version: Branch or tag to download
    :type version: str
    :param log_progress: Whether to log progress during download
    :type log_progress: bool
    """
    headers = {}
    if github_token is not None:
        headers = {"Authorization": "token {}".format(github_token)}

    ensure_base_path(tar_path)

    if ".git" not in github_url:
        github_url += ".git"
    tar_url = github_url.replace(".git", "/archive/{}.tar.gz".format(version))
    r = requests.get(tar_url, headers=headers, stream=True)
    if r.status_code != requests.codes.ok:  # pylint: disable=no-member
        Api._raise_for_status(r)

    if log_progress:
        progress = Progress("Downloading (KB)", len(r.content) / 1024)
    with open(tar_path, 'wb') as f:
        for chunk in r.iter_content(chunk_size=8192):
            f.write(chunk)
            if log_progress:
                progress.iters_done_report(len(chunk) / 1024)
