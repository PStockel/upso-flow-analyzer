"""Provide utility functions for retrieving code version information from
Git repository and Docker image."""

import os

import git


def get_git_info():
    """
    Retrieves the current Git commit and branch information.

    Returns:
        tuple[str, str]: The current Git commit and branch information.
    """

    try:
        git_repo = git.Repo(search_parent_directories=True)
        commit = git_repo.head.commit.hexsha
        branch = git_repo.active_branch.name
        return commit, branch
    except Exception:
        return "unknown", "unknown"


def get_code_version() -> str:
    """
    Retrieves the current code version information.

    Returns:
        str: The current code version as a string.
    """

    image_name = os.getenv("DAGSTER_CURRENT_IMAGE", None)
    if image_name is None:
        commit, branch = get_git_info()
        return (
            f"{branch}:{commit[:7]}" if branch != "unknown" and commit != "unknown" else "unknown"
        )
    else:
        return image_name
