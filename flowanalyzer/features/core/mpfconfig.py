"""Operations to fetch MPF configuration from remote API."""

import os
from logging import Logger

import requests
from azure.identity import DefaultAzureCredential
from config.algorithm import MpfAlgorithmCfg


def fetch_mpf_config_from_api(
    config_id: str,
    logger: Logger | None = None,
) -> MpfAlgorithmCfg:
    """
    Fetches the MPF configuration from the remote API using Azure AD authentication.

    Args:
        config_id (str): The ID of the configuration to fetch.
        logger (Logger | None, optional): Logger for logging messages. Defaults to None.
    Returns:
        MpfAlgorithmCfg: Configuration object containing the configuration data
    """

    client_id = os.getenv("AUTHENTICATION_CLIENT_ID", "898c52cd-cf14-41b5-90ad-428a1e2a5c35")
    base_url = os.getenv(
        "CONFIG_MANAGER_BASE_URL", "https://fm-cloud-config.dev.flow.rosen-nxt.com/"
    )

    scope = f"{client_id}/.default"
    credentials = DefaultAzureCredential()
    try:
        token = credentials.get_token(scope)
    except Exception as e:
        raise RuntimeError(f"Error obtaining Azure AD token: {e}") from e

    url = f"{base_url}/api/config/by_id/{config_id}"

    msg = f"Loading mpf_config with ID {config_id} from {url}"
    logger.info(msg) if logger else print(msg)
    try:
        response = requests.get(url, timeout=10, headers={"Authorization": f"Bearer {token.token}"})
        response.raise_for_status()
        return MpfAlgorithmCfg.create_from_json(response.json()["config_json"])
    except requests.RequestException as e:
        raise RuntimeError(f"Error fetching mpf_config for {config_id}: {e}") from e
