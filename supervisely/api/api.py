# coding: utf-8

from __future__ import annotations

import asyncio
import datetime
import gc
import glob
import json
import os
import re
import shutil
import threading
import time
import weakref
from logging import Logger
from pathlib import Path
from typing import (
    Any,
    AsyncGenerator,
    AsyncIterable,
    Dict,
    Generator,
    Iterable,
    Literal,
    Mapping,
    Optional,
    Tuple,
    Union,
)
from urllib.parse import urljoin, urlparse

import httpx
import jwt
import requests
from dotenv import get_key, load_dotenv, set_key
from packaging.version import Version
from requests_toolbelt import MultipartEncoder, MultipartEncoderMonitor
from urllib3.util import Timeout

import supervisely.api.advanced_api as advanced_api
import supervisely.api.agent_api as agent_api
import supervisely.api.annotation_api as annotation_api
import supervisely.api.app_api as app_api
import supervisely.api.audio_api as audio_api
import supervisely.api.dataset_api as dataset_api
import supervisely.api.entities_collection_api as entities_collection_api
import supervisely.api.file_api as file_api
import supervisely.api.github_api as github_api
import supervisely.api.guides_api as guides_api
import supervisely.api.image_annotation_tool_api as image_annotation_tool_api
import supervisely.api.image_api as image_api
import supervisely.api.import_storage_api as import_stoarge_api
import supervisely.api.issues_api as issues_api
import supervisely.api.labeling_job_api as labeling_job_api
import supervisely.api.labeling_queue_api as labeling_queue_api
import supervisely.api.mesh.mesh_api as mesh_api
import supervisely.api.nn.neural_network_api as neural_network_api
import supervisely.api.object_class_api as object_class_api
import supervisely.api.plugin_api as plugin_api
import supervisely.api.pointcloud.pointcloud_api as pointcloud_api
import supervisely.api.pointcloud.pointcloud_episode_api as pointcloud_episode_api
import supervisely.api.project_api as project_api
import supervisely.api.remote_storage_api as remote_storage_api
import supervisely.api.report_api as report_api
import supervisely.api.role_api as role_api
import supervisely.api.storage_api as storage_api
import supervisely.api.task_api as task_api
import supervisely.api.team_api as team_api
import supervisely.api.user_api as user_api
import supervisely.api.video.video_api as video_api
import supervisely.api.video_annotation_tool_api as video_annotation_tool_api
import supervisely.api.volume.volume_api as volume_api
import supervisely.api.webhook_api as webhook_api
import supervisely.api.workspace_api as workspace_api
import supervisely.io.env as sly_env
from supervisely._utils import (
    CrossLoopSemaphore,
    camel_to_snake,
    is_community,
    is_development,
)
from supervisely.api.module_api import ApiField
from supervisely.io.network_exceptions import (
    CONNECTION_ERROR_PATTERNS,
    STREAMING_ERROR_PATTERNS,
    RetryableRequestException,
    process_requests_exception,
    process_requests_exception_async,
    process_unhandled_request,
)
from supervisely.project.project_meta import ProjectMeta
from supervisely.sly_logger import logger

SUPERVISELY_TASK_ID = "SUPERVISELY_TASK_ID"
SUPERVISELY_PUBLIC_API_RETRIES = "SUPERVISELY_PUBLIC_API_RETRIES"
SUPERVISELY_PUBLIC_API_RETRY_SLEEP_SEC = "SUPERVISELY_PUBLIC_API_RETRY_SLEEP_SEC"
SERVER_ADDRESS = "SERVER_ADDRESS"
SUPERVISELY_API_SERVER_ADDRESS = "SUPERVISELY_API_SERVER_ADDRESS"
API_TOKEN = "API_TOKEN"
TASK_ID = "TASK_ID"
SUPERVISELY_ENV_FILE = os.path.join(Path.home(), "supervisely.env")


# Set in `optimization_context` while an ApiContext is open.
API_CONTEXT_MARKER = "api_context_open"


class ApiContext:
    """
    Context manager for the API object for optimization purposes.

    Use this context manager when you need to perform a series of operations on the same project or dataset.
    It allows you to avoid redundant API calls to get the same project or dataset info multiple times.
    """

    def __init__(
        self,
        api: Api,
        project_id: Optional[int] = None,
        dataset_id: Optional[int] = None,
        project_meta: Optional[ProjectMeta] = None,
        with_alpha_masks: Optional[bool] = True,
    ):
        """
        :param api: API object.
        :type api: :class:`~supervisely.api.api.Api`
        :param project_id: Project ID.
        :type project_id: int, optional
        :param dataset_id: Dataset ID.
        :type dataset_id: int, optional
        :param project_meta: ProjectMeta object.
        :type project_meta: :class:`~supervisely.project.project_meta.ProjectMeta`, optional
        :raises RuntimeError: if api is None.

        :Usage Example:

            .. code-block:: python

                import os
                from dotenv import load_dotenv

                import supervisely as sly

                # Load secrets and create API object from .env file (recommended)
                # Learn more here: https://developer.supervisely.com/getting-started/basics-of-authentication
                if sly.is_development():
                    load_dotenv(os.path.expanduser("~/supervisely.env"))

                api = sly.Api.from_env()

                with ApiContext(
                    api,
                    project_id=33333,
                    dataset_id=99999,
                    project_meta=project_meta,
                    with_alpha_masks=True,
                ):
                    api.annotation.upload_paths(image_ids, ann_paths, anns_progress)
                    # another code here
        """
        if api is None:
            raise RuntimeError("Api object is None")
        self.api = api
        self.project_id = project_id
        self.dataset_id = dataset_id
        self.project_meta = project_meta
        self.with_alpha_masks = with_alpha_masks

    def __enter__(self):
        self.api.optimization_context = {
            "project_id": self.project_id,
            "dataset_id": self.dataset_id,
            "project_meta": self.project_meta,
            "with_alpha_masks": self.with_alpha_masks,
            # What says a context is open: annotation downloads also write into the dict
            # outside one, so its being non-empty proves nothing.
            API_CONTEXT_MARKER: True,
        }
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.api.optimization_context = {}


class UserSession:
    """
    UserSession object contains info that is returned after user authentication.
    """

    def __init__(self, server_address: str):
        """
        :param server_address: Server address.
        :type server_address: str
        :raises RuntimeError: if server address is invalid.
        """
        self.api_token = None
        self.team_id = None
        self.workspace_id = None
        self.server_address = server_address

        if not self._normalize_and_validate_server_url():
            raise RuntimeError(f"Invalid server url: {server_address}")

    def __str__(self):
        return f"UserSession(server={self.server_address})"

    def __repr__(self):
        return self.__str__()

    def _normalize_and_validate_server_url(self) -> bool:
        """
        Validate server address.

        :returns: True if server address is valid, False otherwise.
        """
        self.server_address = Api.normalize_server_address(self.server_address)
        if not self.server_address.startswith("https://"):
            response = requests.get(self.server_address, allow_redirects=False)
            if (300 <= response.status_code < 400) or (
                response.headers.get("Location", "").startswith("https://")
            ):
                self.server_address = self.server_address.replace("http://", "https://")
        result = urlparse(self.server_address)
        if all([result.scheme, result.netloc]):
            try:
                response = requests.get(self.server_address)
                if response.status_code == 200:
                    return True
            except requests.RequestException:
                pass
        return False

    def _setattrs_user_session(self, decoded_token):
        """
        Add decoded info to UserSession object.

        :param decoded_token: Decoded token.
        :type decoded_token: dict
        :returns: None
        :rtype: None
        """
        for key, value in decoded_token.items():
            if key == "group":
                self.team = value
                self.team_id = value["id"]
            elif key == "workspace":
                self.workspace = value
                self.workspace_id = value["id"]
            else:
                key = camel_to_snake(key)
                setattr(self, key, value)

    def log_in(self, login: str, password: str) -> UserSession:
        """
        Authenticate user and return UserSession object with decoded info from JWT token.

        :param login: User login.
        :type login: str
        :param password: User password.
        :type password: str
        :returns: UserSession object
        :rtype: :class:`~supervisely.api.api.UserSession`
        """
        login_url = urljoin(self.server_address, "api/account")
        payload = {"login": login, "password": password}
        response = requests.post(login_url, data=payload)
        del password
        gc.collect()
        if response.status_code == 200:
            data = response.json()
            jwt_token = data.get("token", None)
            decoded_token = jwt.decode(jwt_token, options={"verify_signature": False})
            self._setattrs_user_session(decoded_token)
            return self
        else:
            raise RuntimeError(f"Failed to authenticate user: status code {response.status_code}")


class Api:
    """
    Main Supervisely API client (aggregates sub-APIs and handles auth, retries and common configuration).
    """

    _checked_servers = set()

    # one throttle per server and token: a process holds many Api objects per instance
    _semaphores: "weakref.WeakValueDictionary[Tuple[str, Optional[str]], CrossLoopSemaphore]" = (
        weakref.WeakValueDictionary()
    )
    _semaphores_lock = threading.Lock()

    def __init__(
        self,
        server_address: Optional[str] = None,
        token: Optional[str] = None,
        retry_count: Optional[int] = 10,
        retry_sleep_sec: Optional[int] = None,
        external_logger: Optional[Logger] = None,
        ignore_task_id: bool = False,
        api_server_address: Optional[str] = None,
        check_instance_version: Union[bool, str] = False,
    ):
        """
        :param server_address: Address of the server.
        :type server_address: str
        :param token: Unique secret token associated with your agent.
        :type token: str
        :param retry_count: The number of attempts to connect to the server.
        :type retry_count: int, optional
        :param retry_sleep_sec: The number of seconds to delay between attempts to connect to the server.
        :type retry_sleep_sec: int, optional
        :param external_logger: Logger class object.
        :type external_logger: logger, optional
        :param ignore_task_id:
        :type ignore_task_id: bool, optional
        :param api_server_address: Address of the API server.
        :type api_server_address: str, optional
        :param check_instance_version: Check if the given version is lower or equal to the current
            Supervisely instance version. If set to True, will try to read the version from the environment variable
            "MINIMUM_INSTANCE_VERSION_FOR_SDK". If set to a string, will use this string as the version to check.
            If set to False, will skip the check.
        :type check_instance_version: bool or str, optional
        :raises ValueError: if token is None or it length != 128

        :Usage Example:

            .. code-block:: python

                import os
                from dotenv import load_dotenv

                import supervisely as sly

                # Load secrets and create API object from .env file (recommended)
                # Learn more here: https://developer.supervisely.com/getting-started/basics-of-authentication
                if sly.is_development():
                    load_dotenv(os.path.expanduser("~/supervisely.env"))

                api = sly.Api.from_env()

                # Or you can pass values into the API constructor (optional, not recommended)
                server_address = "https://app.supervisely.com"
                token = "4r47N...xaTatb"
                api = sly.Api(server_address, token)
        """
        self.logger = external_logger or logger

        if server_address is None:
            server_address = os.environ.get(SERVER_ADDRESS, None)
        if token is None:
            token = os.environ.get(API_TOKEN, None)

        if server_address is None:
            raise ValueError(
                "SERVER_ADDRESS env variable is undefined, https://developer.supervisely.com/getting-started/basics-of-authentication"
            )

        self.server_address = Api.normalize_server_address(server_address)

        self._api_server_address = None
        if api_server_address is None:
            api_server_address = os.environ.get(SUPERVISELY_API_SERVER_ADDRESS, None)

        if api_server_address is not None:
            self._api_server_address = Api.normalize_server_address(api_server_address)

        if retry_count is None:
            retry_count = int(os.getenv(SUPERVISELY_PUBLIC_API_RETRIES, "10"))
        if retry_sleep_sec is None:
            retry_sleep_sec = int(os.getenv(SUPERVISELY_PUBLIC_API_RETRY_SLEEP_SEC, "1"))

        self.token = token
        self.headers = {}
        if token is not None:
            self.headers["x-api-key"] = token
        self.task_id = os.getenv(SUPERVISELY_TASK_ID)
        if self.task_id is not None and ignore_task_id is False:
            self.headers["x-task-id"] = self.task_id
        self.context = {}
        self.additional_fields = {}
        self.optimization_context = {}

        self.team = team_api.TeamApi(self)
        self.workspace = workspace_api.WorkspaceApi(self)
        self.project = project_api.ProjectApi(self)
        self.nn = neural_network_api.NeuralNetworkApi(self)
        self.task = task_api.TaskApi(self)
        self.dataset = dataset_api.DatasetApi(self)
        self.image = image_api.ImageApi(self)
        self.annotation = annotation_api.AnnotationApi(self)
        self.plugin = plugin_api.PluginApi(self)
        self.agent = agent_api.AgentApi(self)
        self.role = role_api.RoleApi(self)
        self.user = user_api.UserApi(self)
        self.labeling_job = labeling_job_api.LabelingJobApi(self)
        self.labeling_queue = labeling_queue_api.LabelingQueueApi(self)
        self.guides = guides_api.GuidesApi(self)
        self.video = video_api.VideoApi(self)
        self.audio = audio_api.AudioApi(self)
        # self.project_class = project_class_api.ProjectClassApi(self)
        self.object_class = object_class_api.ObjectClassApi(self)
        self.report = report_api.ReportApi(self)
        self.pointcloud = pointcloud_api.PointcloudApi(self)
        self.pointcloud_episode = pointcloud_episode_api.PointcloudEpisodeApi(self)
        self.mesh = mesh_api.MeshApi(self)
        self.app = app_api.AppApi(self)
        self.file = file_api.FileApi(self)
        self.storage = storage_api.StorageApi(self)
        self.img_ann_tool = image_annotation_tool_api.ImageAnnotationToolApi(self)
        self.vid_ann_tool = video_annotation_tool_api.VideoAnnotationToolApi(self)
        self.advanced = advanced_api.AdvancedApi(self)
        self.import_storage = import_stoarge_api.ImportStorageApi(self)
        self.remote_storage = remote_storage_api.RemoteStorageApi(self)
        self.github = github_api.GithubApi(self)
        self.volume = volume_api.VolumeApi(self)
        self.issues = issues_api.IssuesApi(self)
        self.entities_collection = entities_collection_api.EntitiesCollectionApi(self)
        self.webhook = webhook_api.WebhookApi(self)

        self.retry_count = retry_count
        self.retry_sleep_sec = retry_sleep_sec

        skip_from_env = sly_env.supervisely_skip_https_user_helper_check()
        self._skip_https_redirect_check = (
            skip_from_env or self.server_address in Api._checked_servers
        )
        self.logger.trace(
            f"Skip HTTPS redirect check on API init: {self._skip_https_redirect_check}. ENV: {skip_from_env}. Checked servers: {Api._checked_servers}"
        )
        self._require_https_redirect_check = (
            False
            if self._skip_https_redirect_check
            else not self.server_address.startswith("https://")
        )

        # one client per event loop: httpx binds a client to the loop that created it
        self._async_clients: Dict[
            Optional[int], Tuple[Optional[Any], httpx.AsyncClient]
        ] = {}
        self._async_clients_lock = threading.Lock()
        self._warned_about_shared_client = False
        self.httpx_client: httpx.Client = None
        self._semaphore = None
        self._instance_version = None
        self._version_check_completed = False
        self._version_check_lock = threading.Lock()
        # threading.Lock: nothing is awaited under it, and asyncio.Lock is loop bound
        self._client_recreation_lock = threading.Lock()
        self._last_client_recreation_time = None  # honored as a global cooldown if set
        # clients are per event loop, so the cooldown is too: one loop healing its pool must
        # not stop another loop from healing its own
        self._client_recreation_times: Dict[Optional[int], float] = {}
        self._client_recreation_cooldown = 30  # seconds between client recreations

        if check_instance_version:
            self._check_version(None if check_instance_version is True else check_instance_version)

    @classmethod
    def normalize_server_address(cls, server_address: str) -> str:
        """ """
        result = server_address.strip("/")
        if ("http://" not in result) and ("https://" not in result):
            result = "http://" + result
        return result

    @classmethod
    def from_env(
        cls,
        retry_count: int = 10,
        ignore_task_id: bool = False,
        env_file: str = SUPERVISELY_ENV_FILE,
        check_instance_version: Union[bool, str] = False,
    ) -> Api:
        """
        Initialize API use environment variables.

        :param retry_count: The number of attempts to connect to the server.
        :type retry_count: int
        :param ignore_task_id:
        :type ignore_task_id: bool
        :param env_file: Path to your .env file.
        :type env_file: str
        :param check_instance_version: Check if the given version is lower or equal to the current
            version of the Supervisely instance.
        :type check_instance_version: bool or str, optional
        :returns: Api object
        :rtype: :class:`~supervisely.api.api.Api`

        :Usage Example:

            .. code-block:: python

                import os
                from dotenv import load_dotenv

                import supervisely as sly

                # Load secrets and create API object from .env file (recommended)
                # Learn more here: https://developer.supervisely.com/getting-started/basics-of-authentication
                if sly.is_development():
                    load_dotenv(os.path.expanduser("~/supervisely.env"))

                api = sly.Api.from_env()
        """

        server_address = sly_env.server_address(raise_not_found=False)
        token = sly_env.api_token(raise_not_found=False)

        if is_development() and None in (server_address, token):
            env_path = os.path.expanduser(env_file)
            if os.path.exists(env_path):
                _, extension = os.path.splitext(env_path)
                if extension == ".env":
                    load_dotenv(env_path)
                    server_address = sly_env.server_address()
                    token = sly_env.api_token()
                else:
                    raise ValueError(f"'{env_path}' is not an '*.env' file")
            else:
                raise FileNotFoundError(f"File not found: '{env_path}'")

        if server_address is None:
            raise ValueError(
                "SERVER_ADDRESS env variable is undefined. Learn more here: https://developer.supervisely.com/getting-started/basics-of-authentication"
            )
        if token is None:
            raise ValueError(
                "API_TOKEN env variable is undefined. Learn more here: https://developer.supervisely.com/getting-started/basics-of-authentication"
            )

        return cls(
            server_address,
            token,
            retry_count=retry_count,
            ignore_task_id=ignore_task_id,
            check_instance_version=check_instance_version,
        )

    def add_header(self, key: str, value: str) -> None:
        """
        Add given key and value to headers dictionary.

        :param key: New key.
        :type key: str
        :param value: New value.
        :type value: str
        :raises RuntimeError: if key is already set
        :returns: None
        :rtype: None
        """
        if key in self.headers:
            raise RuntimeError(
                f"Header {key!r} is already set for the API object. "
                f"Current value: {self.headers[key]!r}. Tried to set value: {value!r}"
            )
        self.headers[key] = value

    def add_additional_field(self, key: str, value: str) -> None:
        """
        Add given key and value to additional_fields dictionary.

        :param key: New key.
        :type key: str
        :param value: New value.
        :type value: str
        :returns: None
        :rtype: None
        """
        self.additional_fields[key] = value

    @property
    def instance_version(self) -> str:
        """Return Supervisely instance version, e.g. "6.9.13".
        If the version cannot be determined, return "unknown".

        :returns: Supervisely instance version or "unknown" if the version cannot be determined.
        :rtype: str

        :Usage Example:

            .. code-block:: python

                import os
                from dotenv import load_dotenv

                import supervisely as sly

                # Load secrets and create API object from .env file (recommended)
                # Learn more here: https://developer.supervisely.com/getting-started/basics-of-authentication
                if sly.is_development():
                    load_dotenv(os.path.expanduser("~/supervisely.env"))

                api = sly.Api.from_env()
                print(api.instance_version)
                # Output:
                # '6.9.13'
        """
        try:
            if self._instance_version is None:
                self._instance_version = (
                    self.post("instance.version", {}).json().get(ApiField.VERSION)
                )
        except Exception as e:
            logger.warning(f"Failed to get instance version from server: {e}")
            self._instance_version = "unknown"
        return self._instance_version

    def is_version_supported(self, version: Optional[str] = None) -> Union[bool, None]:
        """Check if the given version is lower or equal to the current Supervisely instance version.
        If the version omitted, will try to read it from the environment variable "MINIMUM_INSTANCE_VERSION_FOR_SDK".
        If the version is lower or equal, return True, otherwise False.
        If the version of the instance cannot be determined, return False.

        :param version: Version to check.
        :type version: Optional[str], e.g. "6.9.13"
        :returns: True if the given version is lower or equal to the current Supervisely
            instance version, otherwise False.
        :rtype: bool

        :Usage Example:

            .. code-block:: python

                import supervisely as sly

                api = sly.Api(server_address='https://app.supervisely.com', token='4r47N...xaTatb')
                version_to_check = "6.9.13"
                print(api.is_version_supported(version_to_check))
                # Output: True
        """
        instance_version = self.instance_version
        if instance_version == "unknown":
            return

        if not version:
            version = sly_env.mininum_instance_version_for_sdk()
            if not version:
                logger.debug(
                    "Cant find MINIMUM_INSTANCE_VERSION_FOR_SDK in environment variables, "
                    "check of the minimum version is skipped."
                )
                return

        try:
            version = str(version)
        except Exception:
            logger.warning(
                f"Provided version {version!r} is not a valid version string "
                f"(expected format: 'x.y.z'). The output of this function will be incorrect."
            )
            return

        return Version(instance_version) >= Version(version)

    def cleanup_unused_data(self) -> int:
        """Start the instance-wide cleanup of the data that is not referenced by any entity
        anymore, e.g. the data left by the permanently removed teams, workspaces, projects and
        datasets. The cleanup is performed in the background, the method returns as soon as the
        task is created.

        The method is available only for the instance administrator (root user), a regular user
        token is not enough.

        :returns: ID of the created cleanup task.
        :rtype: int

        :Usage Example:

            .. code-block:: python

                import os
                from dotenv import load_dotenv

                import supervisely as sly

                # Load secrets and create API object from .env file (recommended)
                # Learn more here: https://developer.supervisely.com/getting-started/basics-of-authentication
                if sly.is_development():
                    load_dotenv(os.path.expanduser("~/supervisely.env"))

                api = sly.Api.from_env()

                task_id = api.cleanup_unused_data()
                print(task_id)
                # Output: 34698
        """
        response = self.post("instance.data.cleanup-unused", {})
        return response.json()[ApiField.TASK_ID]

    def _check_version(self, version: Optional[str] = None) -> None:
        """Check if the given version is compatible with the current Supervisely instance version.
        Compatible means that the given version is lower or equal to the current Supervisely instance version.
        If check was not successful, log a debug message, if the version is not supported, log a warning message.

        :param version: Version to check.
        :type version: Optional[str], e.g. "6.9.13"
        """

        # Thread-safe one-time check with double-checked locking pattern
        if self._version_check_completed:
            return

        with self._version_check_lock:
            # Double-check inside the lock
            if self._version_check_completed:
                return

            self._version_check_completed = True

            # Since it's a informational message, we don't raise an exception if the check fails
            # in any case, we don't want to interrupt the user's workflow.
            try:
                check_result = self.is_version_supported(version)
                if check_result is None:
                    logger.debug(
                        "Failed to check if the instance version meets the minimum requirements "
                        "of current SDK version. "
                        "Ensure that the MINIMUM_INSTANCE_VERSION_FOR_SDK environment variable is set. "
                        "Usually you can ignore this message, but if you're adding new features, "
                        "which will require upgrade of the Supervisely instance, you should update "
                        "it supervisely.__init__.py file."
                    )
                if check_result is False:
                    message = (
                        "The current version of the Supervisely instance is not supported by the SDK. "
                        "Some features may not work correctly."
                    )
                    if not is_community():
                        message += (
                            " Please upgrade the Supervisely instance to the latest version (recommended) "
                            "or downgrade the SDK to the version that supports the current instance (not recommended). "
                            "Refer to this docs for more information: "
                            "https://docs.supervisely.com/enterprise-edition/get-supervisely/upgrade "
                            "Check out changelog for the latest version of Supervisely: "
                            "https://app.supervisely.com/changelog"
                        )
                        logger.warning(message)
            except Exception as e:
                logger.debug(
                    f"Tried to check version compatibility between SDK and instance, but failed: {e}"
                )

    def post(
        self,
        method: str,
        data: Dict,
        retries: Optional[int] = None,
        stream: Optional[bool] = False,
        raise_error: Optional[bool] = False,
        timeout: Optional[float] = None,
    ) -> requests.Response:
        """
        Performs POST request to server with given parameters.

        :param method: Method name.
        :type method: str
        :param data: Dictionary to send in the body of the :class:`Request`.
        :type data: dict
        :param retries: The number of attempts to connect to the server.
        :type retries: int, optional
        :param stream: Define, if you'd like to get the raw socket response from the server.
        :type stream: bool, optional
        :param raise_error: Define, if you'd like to raise error if connection is failed. Retries will be ignored.
        :type raise_error: bool, optional
        :param timeout: Seconds each attempt may take to connect and start answering. By default there is no limit.
        :type timeout: float, optional
        :returns: Response object
        :rtype: :class:`Response<Response>`
        """
        if not self._skip_https_redirect_check:
            self._check_https_redirect()
        if retries is None:
            retries = self.retry_count

        url = self.api_server_address + "/v3/" + method
        # One limit over connecting and waiting; a plain number would be a limit for each.
        request_timeout = None if timeout is None else Timeout(total=timeout)
        logger.trace(f"POST {url}")

        for retry_idx in range(retries):
            response = None
            try:
                if type(data) is bytes:
                    response = requests.post(
                        url,
                        data=data,
                        headers=self.headers,
                        stream=stream,
                        timeout=request_timeout,
                    )
                elif type(data) is MultipartEncoderMonitor or type(data) is MultipartEncoder:
                    response = requests.post(
                        url,
                        data=data,
                        headers={**self.headers, "Content-Type": data.content_type},
                        stream=stream,
                        timeout=request_timeout,
                    )
                else:
                    json_body = data
                    if type(data) is dict:
                        json_body = {**data, **self.additional_fields}
                    response = requests.post(
                        url,
                        json=json_body,
                        headers=self.headers,
                        stream=stream,
                        timeout=request_timeout,
                    )

                if response.status_code != requests.codes.ok:  # pylint: disable=no-member
                    # The version check is a request of its own, with retries and no time
                    # limit: a call that has one leaves it to the next call.
                    if timeout is None and not self._version_check_completed:
                        self._check_version()
                    Api._raise_for_status(response)
                return response
            except requests.RequestException as exc:
                if (
                    isinstance(exc, requests.exceptions.HTTPError)
                    and response.status_code == 400
                    and self.token is None
                ):
                    self.logger.warning(
                        "API_TOKEN env variable is undefined. See more: https://developer.supervisely.com/getting-started/basics-of-authentication"
                    )
                if raise_error:
                    raise exc
                else:
                    process_requests_exception(
                        self.logger,
                        exc,
                        method,
                        url,
                        verbose=True,
                        swallow_exc=True,
                        sleep_sec=min(self.retry_sleep_sec * (2**retry_idx), 60),
                        response=response,
                        retry_info={"retry_idx": retry_idx + 1, "retry_limit": retries},
                    )
            except Exception as exc:
                process_unhandled_request(self.logger, exc)
        raise requests.exceptions.RetryError("Retry limit exceeded ({!r})".format(url))

    def get(
        self,
        method: str,
        params: Dict,
        retries: Optional[int] = None,
        stream: Optional[bool] = False,
        use_public_api: Optional[bool] = True,
        data: Optional[Dict] = None,
    ) -> requests.Response:
        """
        Performs GET request to server with given parameters.

        :param method:
        :type method: str
        :param params: Dictionary to send in the body of the :class:`Request`.
        :type params: dict
        :param retries: The number of attempts to connect to the server.
        :type retries: int, optional
        :param stream: Define, if you'd like to get the raw socket response from the server.
        :type stream: bool, optional
        :param use_public_api:
        :type use_public_api: bool, optional
        :param data: Dictionary to send in the body of the :class:`Request`.
        :type data: dict, optional
        :returns: Response object
        :rtype: :class:`Response<Response>`
        """
        if not self._skip_https_redirect_check:
            self._check_https_redirect()
        if retries is None:
            retries = self.retry_count

        url = self.api_server_address + "/v3/" + method
        if use_public_api is False:
            url = os.path.join(self.server_address, method)
        logger.trace(f"GET {url}")

        for retry_idx in range(retries):
            response = None
            try:
                json_body = params
                if type(params) is dict:
                    json_body = {**params, **self.additional_fields}
                response = requests.get(
                    url, params=json_body, data=data, headers=self.headers, stream=stream
                )

                if response.status_code != requests.codes.ok:  # pylint: disable=no-member
                    Api._raise_for_status(response)
                return response
            except requests.RequestException as exc:
                if (
                    isinstance(exc, requests.exceptions.HTTPError)
                    and response.status_code == 400
                    and self.token is None
                ):
                    self.logger.warning(
                        "API_TOKEN env variable is undefined. See more: https://developer.supervisely.com/getting-started/basics-of-authentication"
                    )
                process_requests_exception(
                    self.logger,
                    exc,
                    method,
                    url,
                    verbose=True,
                    swallow_exc=True,
                    sleep_sec=min(self.retry_sleep_sec * (2**retry_idx), 60),
                    response=response,
                    retry_info={"retry_idx": retry_idx + 2, "retry_limit": retries},
                )
            except Exception as exc:
                process_unhandled_request(self.logger, exc)

    @staticmethod
    def _raise_for_status(response: requests.Response):
        """
        Raise error and show message with error code if given response can not connect to server.
        :param response: Request class object
        """
        http_error_msg = ""
        if isinstance(response.reason, bytes):
            try:
                reason = response.reason.decode("utf-8")
            except UnicodeDecodeError:
                reason = response.reason.decode("iso-8859-1")
        else:
            reason = response.reason

        if 400 <= response.status_code < 500:
            http_error_msg = "%s Client Error: %s for url: %s (%s)" % (
                response.status_code,
                reason,
                response.url,
                response.content.decode("utf-8"),
            )

        elif 500 <= response.status_code < 600:
            http_error_msg = "%s Server Error: %s for url: %s (%s)" % (
                response.status_code,
                reason,
                response.url,
                response.content.decode("utf-8"),
            )

        if http_error_msg:
            raise requests.exceptions.HTTPError(http_error_msg, response=response)

    @staticmethod
    def _raise_for_status_httpx(response: httpx.Response):
        """
        Raise error and show message with error code if given response can not connect to server.
        :param response: Response class object
        """
        http_error_msg = ""

        if hasattr(response, "reason_phrase"):
            reason = response.reason_phrase
        else:
            reason = "Can't get reason"

        def decode_response_content(response: httpx.Response):
            try:
                return response.content.decode("utf-8")
            except Exception as e:
                if hasattr(response, "is_stream_consumed"):
                    return f"Stream is consumed. {e}"
                else:
                    return f"Can't decode response content: {e}"

        if 400 <= response.status_code < 500:
            http_error_msg = "%s Client Error: %s for url: %s (%s)" % (
                response.status_code,
                reason,
                response.url,
                decode_response_content(response),
            )

        elif 500 <= response.status_code < 600:
            http_error_msg = "%s Server Error: %s for url: %s (%s)" % (
                response.status_code,
                reason,
                response.url,
                decode_response_content(response),
            )

        if http_error_msg:
            raise httpx.HTTPStatusError(
                message=http_error_msg, response=response, request=response.request
            )

    @staticmethod
    def parse_error(
        response: requests.Response,
        default_error: Optional[str] = "Error",
        default_message: Optional[str] = "please, contact administrator",
    ):
        """
        Processes error from response.

        :param response: Request object.
        :type method: Request
        :param default_error: Error description.
        :type method: str, optional
        :param default_message: Message to user.
        :type method: str, optional
        :returns: Number of error and message about curren connection mistake
        :rtype: int, str
        """
        ERROR_FIELD = "error"
        MESSAGE_FIELD = "message"
        DETAILS_FIELD = "details"

        try:
            data_str = response.content.decode("utf-8")
            data = json.loads(data_str)
            error = data.get(ERROR_FIELD, default_error)
            details = data.get(DETAILS_FIELD, {})
            if type(details) is dict:
                message = details.get(MESSAGE_FIELD, default_message)
            else:
                message = details[0].get(MESSAGE_FIELD, default_message)

            return error, message
        except Exception:
            return "", ""

    def pop_header(self, key: str) -> str:
        """ """
        if key not in self.headers:
            raise KeyError(f"Header {key!r} not found")
        return self.headers.pop(key)

    def _check_https_redirect(self):
        """
        Check if HTTP server should be redirected to HTTPS.
        If the server has already been checked before (for any instance of this class),
        skip the check to avoid redundant network requests.
        """
        if self._require_https_redirect_check is True:
            if self.server_address in Api._checked_servers:
                self._require_https_redirect_check = False
                return

            try:
                response = requests.get(
                    self.server_address.replace("http://", "https://"),
                    allow_redirects=False,
                    timeout=(5, 15),
                )
                response.raise_for_status()
                self.server_address = self.server_address.replace("http://", "https://")
                msg = (
                    "You're using HTTP server address while the server requires HTTPS. "
                    "Supervisely automatically changed the server address to HTTPS for you. "
                    f"Consider updating your server address to {self.server_address}"
                )
                self.logger.warning(msg)
            except:
                pass
            finally:
                Api._checked_servers.add(self.server_address)
                self._require_https_redirect_check = False

    @classmethod
    def from_credentials(
        cls,
        server_address: str,
        login: str,
        password: str,
        override: bool = False,
        env_file: str = SUPERVISELY_ENV_FILE,
        check_instance_version: Union[bool, str] = False,
    ) -> Api:
        """
        Create Api object using credentials and optionally save them to ".env" file with overriding environment variables.
        If ".env" file already exists, backup will be created automatically.
        All backups will be stored in the same directory with postfix "_YYYYMMDDHHMMSS". You can have not more than 5 last backups.
        This method can be used also to update ".env" file.

        :param server_address: Supervisely server url.
        :type server_address: str
        :param login: User login.
        :type login: str
        :param password: User password.
        :type password: str
        :param override: If False, return :class:`~supervisely.api.api.Api` object. If True, additionally create ".env" file or overwrite existing (backup file will be created automatically), and override environment variables.
        :type override: bool, optional
        :param env_file: Path to your .env file.
        :type env_file: str, optional
        :param check_instance_version: Check if the given version is lower or equal to the current
            version of the Supervisely instance.
        :type check_instance_version: bool or str, optional
        :returns: Api object
        :rtype: :class:`~supervisely.api.api.Api`

        :Usage Example:

            .. code-block:: python

                import supervisely as sly

                server_address = 'https://app.supervisely.com'
                login = 'user'
                password = 'pass'

                api = sly.Api.from_credentials(server_address, login, password)
        """

        session = UserSession(server_address).log_in(login, password)
        del password
        gc.collect()

        api = cls(
            session.server_address,
            session.api_token,
            ignore_task_id=True,
            check_instance_version=check_instance_version,
        )

        if override:
            if os.path.isfile(env_file):
                # create backup
                timestamp = datetime.datetime.now().strftime("%Y%m%d%H%M%S")
                backup_file = f"{env_file}_{timestamp}"
                shutil.copy2(env_file, backup_file)
                if api.token != get_key(env_file, API_TOKEN):
                    # create new file
                    os.remove(env_file)
                    Path(env_file).touch()
                # remove old backups
                all_backups = sorted(glob.glob(f"{env_file}_" + "[0-9]" * 14))
                while len(all_backups) > 5:
                    os.remove(all_backups.pop(0))
            set_key(env_file, SERVER_ADDRESS, session.server_address)
            set_key(env_file, API_TOKEN, session.api_token)
            if session.team_id:
                set_key(env_file, "INIT_GROUP_ID", f"{session.team_id}")
            if session.workspace_id:
                set_key(env_file, "INIT_WORKSPACE_ID", f"{session.workspace_id}")
            load_dotenv(env_file, override=override)
        return api

    @property
    def api_server_address(self) -> str:
        """
        Get API server address.

        :returns: API server address.
        :rtype: str

        :Usage Example:

            .. code-block:: python

                import os
                from dotenv import load_dotenv

                import supervisely as sly

                # Load secrets and create API object from .env file (recommended)
                # Learn more here: https://developer.supervisely.com/getting-started/basics-of-authentication
                if sly.is_development():
                    load_dotenv(os.path.expanduser("~/supervisely.env"))

                api = sly.Api.from_env()
                print(api.api_server_address)
                # Output: 'https://app.supervisely.com/public/api'
        """

        if self._api_server_address is not None:
            return self._api_server_address

        return f"{self.server_address}/public/api"

    def post_httpx(
        self,
        method: str,
        json: Dict = None,
        content: Union[str, bytes, Iterable[bytes], AsyncIterable[bytes]] = None,
        files: Union[Mapping] = None,
        params: Union[str, bytes] = None,
        headers: Optional[Dict[str, str]] = None,
        retries: Optional[int] = None,
        raise_error: Optional[bool] = False,
        timeout: httpx._types.TimeoutTypes = 60,
    ) -> httpx.Response:
        """
        Performs POST request to server with given parameters using httpx.

        :param method: Method name.
        :type method: str
        :param json: Dictionary to send in the body of request.
        :type json: dict, optional
        :param content: Bytes with data content or dictionary with params.
        :type content: bytes or dict, optional
        :param files: Files to send in the body of request.
        :type files: dict, optional
        :param params: URL query parameters.
        :type params: str, bytes, optional
        :param headers: Custom headers to include in the request.
        :type headers: dict, optional
        :param retries: The number of attempts to connect to the server.
        :type retries: int, optional
        :param raise_error: Define, if you'd like to raise error if connection is failed.
        :type raise_error: bool, optional
        :param timeout: Overall timeout for the request.
        :type timeout: float, optional
        :returns: Response object
        :rtype: :class:`httpx.Response`
        """
        self._set_client()

        if retries is None:
            retries = self.retry_count

        url = self.api_server_address + "/v3/" + method
        logger.trace(f"POST {url}")

        if headers is None:
            headers = self.headers.copy()
        else:
            headers = {**self.headers, **headers}

        for retry_idx in range(retries):
            response = None
            try:
                response = self.httpx_client.post(
                    url,
                    content=content,
                    files=files,
                    json=json,
                    params=params,
                    headers=headers,
                    timeout=timeout,
                )
                if response.status_code != httpx.codes.OK:
                    if not self._version_check_completed:
                        self._check_version()
                    Api._raise_for_status_httpx(response)
                return response
            except (httpx.RequestError, httpx.HTTPStatusError) as exc:
                if (
                    isinstance(exc, httpx.HTTPStatusError)
                    and response.status_code == 400
                    and self.token is None
                ):
                    self.logger.warning(
                        "API_TOKEN env variable is undefined. See more: https://developer.supervisely.com/getting-started/basics-of-authentication"
                    )
                if raise_error:
                    raise exc
                else:
                    process_requests_exception(
                        self.logger,
                        exc,
                        method,
                        url,
                        verbose=True,
                        swallow_exc=True,
                        sleep_sec=min(self.retry_sleep_sec * (2**retry_idx), 60),
                        response=response,
                        retry_info={"retry_idx": retry_idx + 1, "retry_limit": retries},
                    )
            except Exception as exc:
                process_unhandled_request(self.logger, exc)
        raise httpx.RequestError(
            f"Retry limit exceeded ({url})",
            request=getattr(response, "request", None),
        )

    def get_httpx(
        self,
        method: str,
        params: httpx._types.QueryParamTypes,
        retries: Optional[int] = None,
        use_public_api: Optional[bool] = True,
        timeout: httpx._types.TimeoutTypes = 60,
    ) -> httpx.Response:
        """
        Performs GET request to server with given parameters.

        :param method: Method name.
        :type method: str
        :param params: URL query parameters.
        :type params: httpx._types.QueryParamTypes
        :param retries: The number of attempts to connect to the server.
        :type retries: int, optional
        :param use_public_api: Define if public API should be used. Default is True.
        :type use_public_api: bool, optional
        :param timeout: Overall timeout for the request.
        :type timeout: float, optional
        :returns: Response object
        :rtype: :class:`Response<Response>`
        """
        self._set_client()

        if retries is None:
            retries = self.retry_count

        url = self.api_server_address + "/v3/" + method
        if use_public_api is False:
            url = os.path.join(self.server_address, method)
        logger.trace(f"GET {url}")

        if isinstance(params, Dict):
            request_params = {**params, **self.additional_fields}
        else:
            request_params = params

        for retry_idx in range(retries):
            response = None
            try:
                response = self.httpx_client.get(
                    url,
                    params=request_params,
                    headers=self.headers,
                    timeout=timeout,
                )
                if response.status_code != httpx.codes.OK:
                    Api._raise_for_status_httpx(response)
                return response
            except (httpx.RequestError, httpx.HTTPStatusError) as exc:
                if (
                    isinstance(exc, httpx.HTTPStatusError)
                    and response.status_code == 400
                    and self.token is None
                ):
                    self.logger.warning(
                        "API_TOKEN env variable is undefined. See more: https://developer.supervisely.com/getting-started/basics-of-authentication"
                    )
                process_requests_exception(
                    self.logger,
                    exc,
                    method,
                    url,
                    verbose=True,
                    swallow_exc=True,
                    sleep_sec=min(self.retry_sleep_sec * (2**retry_idx), 60),
                    response=response,
                    retry_info={"retry_idx": retry_idx + 2, "retry_limit": retries},
                )
            except Exception as exc:
                process_unhandled_request(self.logger, exc)

    def stream(
        self,
        method: str,
        method_type: Literal["GET", "POST"],
        data: Union[bytes, Dict],
        headers: Optional[Dict[str, str]] = None,
        retries: Optional[int] = None,
        range_start: Optional[int] = None,
        range_end: Optional[int] = None,
        raise_error: Optional[bool] = False,
        chunk_size: int = 8192,
        use_public_api: Optional[bool] = True,
        timeout: httpx._types.TimeoutTypes = 60,
    ) -> Generator:
        """
        Performs streaming GET or POST request to server with given parameters.
        Multipart is not supported.

        :param method: Method name for the request.
        :type method: str
        :param method_type: Request type ('GET' or 'POST').
        :type method_type: str
        :param data: Bytes with data content or dictionary with params.
        :type data: bytes or dict
        :param headers: Custom headers to include in the request.
        :type headers: dict, optional
        :param retries: The number of retry attempts.
        :type retries: int, optional
        :param range_start: Start byte position for streaming.
        :type range_start: int, optional
        :param range_end: End byte position for streaming.
        :type range_end: int, optional
        :param raise_error: If True, raise raw error if the request fails.
        :type raise_error: bool, optional
        :param chunk_size: Size of the chunks to stream.
        :type chunk_size: int, optional
        :param use_public_api: Define if public API should be used.
        :type use_public_api: bool, optional
        :param timeout: Overall timeout for the request.
        :type timeout: float, optional
        :returns: Generator object.
        :rtype: :class:`Generator`
        """
        self._set_client()

        if retries is None:
            retries = self.retry_count

        url = self.api_server_address + "/v3/" + method
        if not use_public_api:
            url = os.path.join(self.server_address, method)

        if headers is None:
            headers = self.headers.copy()
        else:
            headers = {**self.headers, **headers}

        logger.trace(f"{method_type} {url}")

        if isinstance(data, (bytes, Generator)):
            content = data
            json_body = None
            params = None
        elif isinstance(data, Dict):
            json_body = {**data, **self.additional_fields}
            content = None
            params = None
        else:
            params = data
            content = None
            json_body = None

        if range_start is not None or range_end is not None:
            headers["Range"] = f"bytes={range_start or ''}-{range_end or ''}"
            logger.debug(f"Setting Range header: {headers['Range']}")

        # first byte the next attempt asks for; grows with every partial attempt
        resume_offset = range_start or 0
        for retry_idx in range(retries):
            total_streamed = 0
            try:
                if method_type == "POST":
                    response = self.httpx_client.stream(
                        method_type,
                        url,
                        content=content,
                        json=json_body,
                        params=params,
                        headers=headers,
                        timeout=timeout,
                    )

                elif method_type == "GET":
                    response = self.httpx_client.stream(
                        method_type,
                        url,
                        params=json_body or params,
                        headers=headers,
                        timeout=timeout,
                    )
                else:
                    raise NotImplementedError(
                        f"Unsupported method type: {method_type}. Supported types: 'GET', 'POST'"
                    )

                with response as resp:
                    expected_size = int(resp.headers.get("content-length", 0))
                    if resp.status_code not in [
                        httpx.codes.OK,
                        httpx.codes.PARTIAL_CONTENT,
                    ]:
                        if not self._version_check_completed:
                            self._check_version()
                        Api._raise_for_status_httpx(resp)

                    hhash = resp.headers.get("x-content-checksum-sha256", None)
                    try:
                        for chunk in resp.iter_raw(chunk_size):
                            yield chunk, hhash
                            total_streamed += len(chunk)
                    except Exception as e:
                        raise RetryableRequestException(repr(e))

                    if expected_size != 0 and total_streamed != expected_size:
                        raise ValueError(
                            f"Streamed size does not match the expected: {total_streamed} != {expected_size}"
                        )
                    logger.trace(f"Streamed size: {total_streamed}, expected size: {expected_size}")
                    return
            except (httpx.RequestError, httpx.HTTPStatusError, RetryableRequestException) as e:
                if (
                    isinstance(e, httpx.HTTPStatusError)
                    and resp.status_code == 400
                    and self.token is None
                ):
                    self.logger.warning(
                        "API_TOKEN env variable is undefined. See more: https://developer.supervisely.com/getting-started/basics-of-authentication"
                    )
                resume_offset += total_streamed
                headers["Range"] = f"bytes={resume_offset}-{range_end or ''}"
                logger.debug(f"Setting Range header {headers['Range']} for retry")
                if raise_error:
                    raise e
                else:
                    process_requests_exception(
                        self.logger,
                        e,
                        method,
                        url,
                        verbose=True,
                        swallow_exc=True,
                        sleep_sec=min(self.retry_sleep_sec * (2**retry_idx), 60),
                        response=locals().get("resp"),
                        retry_info={"retry_idx": retry_idx + 1, "retry_limit": retries},
                    )
            except Exception as e:
                process_unhandled_request(self.logger, e)
        raise httpx.RequestError(
            message=f"Retry limit exceeded ({url})",
            request=resp.request if locals().get("resp") else None,
        )

    async def post_async(
        self,
        method: str,
        json: Dict = None,
        content: Union[str, bytes, Iterable[bytes], AsyncIterable[bytes]] = None,
        files: Union[Mapping] = None,
        params: Union[str, bytes] = None,
        headers: Optional[Dict[str, str]] = None,
        retries: Optional[int] = None,
        raise_error: Optional[bool] = False,
        timeout: httpx._types.TimeoutTypes = 60,
    ) -> httpx.Response:
        """
        Performs POST request to server with given parameters using httpx.

        :param method: Method name.
        :type method: str
        :param json: Dictionary to send in the body of request.
        :type json: dict, optional
        :param content: Bytes with data content or dictionary with params.
        :type content: bytes or dict, optional
        :param files: Files to send in the body of request.
        :type files: dict, optional
        :param params: URL query parameters.
        :type params: str, bytes, optional
        :param headers: Custom headers to include in the request.
        :type headers: dict, optional
        :param retries: The number of attempts to connect to the server.
        :type retries: int, optional
        :param raise_error: Define, if you'd like to raise error if connection is failed.
        :type raise_error: bool, optional
        :param timeout: Overall timeout for the request.
        :type timeout: float, optional
        :returns: Response object
        :rtype: :class:`httpx.Response`
        """
        self._set_async_client()

        if retries is None:
            retries = self.retry_count

        url = self.api_server_address + "/v3/" + method
        logger.trace(f"POST {url}")

        if headers is None:
            headers = self.headers.copy()
        else:
            headers = {**self.headers, **headers}

        for retry_idx in range(retries):
            response = None
            try:
                response = await self.async_httpx_client.post(
                    url,
                    content=content,
                    files=files,
                    json=json,
                    params=params,
                    headers=headers,
                    timeout=timeout,
                )
                if response.status_code != httpx.codes.OK:
                    if not self._version_check_completed:
                        self._check_version()
                    Api._raise_for_status_httpx(response)
                return response
            except (httpx.RequestError, httpx.HTTPStatusError) as exc:
                if (
                    isinstance(exc, httpx.HTTPStatusError)
                    and response.status_code == 400
                    and self.token is None
                ):
                    self.logger.warning(
                        "API_TOKEN env variable is undefined. See more: https://developer.supervisely.com/getting-started/basics-of-authentication"
                    )

                client_recreated = await self._recreate_client_if_needed(exc)
                if raise_error:
                    raise exc
                else:
                    await process_requests_exception_async(
                        self.logger,
                        exc,
                        method,
                        url,
                        verbose=True,
                        swallow_exc=True,
                        sleep_sec=min(self.retry_sleep_sec * (2**retry_idx), 60),
                        response=response,
                        retry_info={"retry_idx": retry_idx + 1, "retry_limit": retries},
                    )
                    if client_recreated:
                        self.logger.warning(
                            f"Recreated httpx client due to: {exc.__class__.__name__}"
                        )
            except Exception as exc:
                process_unhandled_request(self.logger, exc)
        raise httpx.RequestError(
            f"Retry limit exceeded ({url})",
            request=getattr(response, "request", None),
        )

    async def stream_async(
        self,
        method: str,
        method_type: Literal["GET", "POST"],
        data: Union[bytes, Dict],
        headers: Optional[Dict[str, str]] = None,
        retries: Optional[int] = None,
        range_start: Optional[int] = None,
        range_end: Optional[int] = None,
        chunk_size: int = 8192,
        use_public_api: Optional[bool] = True,
        timeout: httpx._types.TimeoutTypes = 60,
        **kwargs,
    ) -> AsyncGenerator:
        """
        Performs asynchronous streaming GET or POST request to server with given parameters.
        Yield chunks of data and hash of the whole content to check integrity of the data stream.

        :param method: Method name for the request.
        :type method: str
        :param method_type: Request type ('GET' or 'POST').
        :type method_type: str
        :param data: Bytes with data content or dictionary with params.
        :type data: bytes or dict
        :param headers: Custom headers to include in the request.
        :type headers: dict, optional
        :param retries: The number of retry attempts.
        :type retries: int, optional
        :param range_start: Start byte position for streaming.
        :type range_start: int, optional
        :param range_end: End byte position for streaming, inclusive. Without range_start,
            streaming starts at byte 0.
        :type range_end: int, optional
        :param chunk_size: Size of the chunk to read from the stream. Default is 8192.
        :type chunk_size: int, optional
        :param use_public_api: Define if public API should be used.
        :type use_public_api: bool, optional
        :param timeout: Overall timeout for the request.
        :type timeout: float, optional
        :param content: Request body passed via kwargs. May be bytes, an iterator,
            or a zero-arg callable returning a fresh body iterator — a callable is
            invoked on every attempt so retries resend the full body.
        :returns: Async generator object.
        :rtype: :class:`AsyncGenerator`
        """
        self._set_async_client()

        if retries is None:
            retries = self.retry_count

        url = self.api_server_address + "/v3/" + method
        if not use_public_api:
            url = os.path.join(self.server_address, method)
        logger.trace(f"{method_type} {url}")

        if headers is None:
            headers = self.headers.copy()
        else:
            headers = {**self.headers, **headers}

        params = kwargs.get("params", None)
        if "content" in kwargs or "json_body" in kwargs:
            content = kwargs.get("content", None)
            json_body = kwargs.get("json_body", None)
        else:
            if isinstance(data, (bytes, Generator)):
                content = data
                json_body = None
            elif isinstance(data, Dict):
                json_body = {**data, **self.additional_fields}
                content = None
            else:
                raise ValueError("Data should be either bytes or dict")

        # a Range passed in headers is resumed like range_start and range_end, which replace
        # it when given; one that is not a single "bytes=<start>-[<end>]" range is sent as it
        # is, and is neither placed nor resumed
        unplaced_range = None
        for name in [name for name in headers if name.lower() == "range"]:
            caller_range = headers.pop(name)
            if range_start is not None or range_end is not None:
                continue
            match = re.fullmatch(
                r"\s*bytes\s*=\s*(\d+)\s*-\s*(\d*)\s*", caller_range, re.IGNORECASE
            )
            if match is None:
                unplaced_range = caller_range
                headers["Range"] = caller_range
            else:
                range_start = int(match.group(1))
                range_end = int(match.group(2)) if match.group(2) else None

        if range_start is None and range_end is not None:
            # range_end is the last byte to stream, so the range starts at the first byte
            # rather than being a suffix of range_end bytes that cannot be placed or resumed
            range_start = 0

        if range_start is not None:
            headers["Range"] = f"bytes={range_start}-{'' if range_end is None else range_end}"
            logger.debug(f"Setting Range header: {headers['Range']}")

        # first byte the next attempt asks for; grows with every partial attempt
        resume_offset = range_start or 0
        # a download attempt that received data has resumed, not failed, so only attempts
        # that received nothing count against retries; a gateway that cuts every long
        # request would abort a large download after `retries` cuts otherwise.
        # Every attempt counts against a hard ceiling all the same
        retry_idx = 0
        attempts = 0
        # size of the whole content, once a response tells it
        content_size = None
        while retry_idx < retries and attempts < retries * 100:
            attempts += 1
            total_streamed = 0
            # content may be a zero-arg factory returning a fresh body iterator,
            # so each retry sends the full body instead of an exhausted generator
            request_content = content() if callable(content) else content
            try:
                if method_type == "POST":
                    response = self.async_httpx_client.stream(
                        method_type,
                        url,
                        content=request_content,
                        json=json_body,
                        headers=headers,
                        timeout=timeout,
                        params=params,
                    )
                elif method_type == "GET":
                    response = self.async_httpx_client.stream(
                        method_type,
                        url,
                        content=request_content,
                        json=json_body,
                        headers=headers,
                        timeout=timeout,
                        params=params,
                    )
                else:
                    raise NotImplementedError(
                        f"Unsupported method type: {method_type}. Supported types: 'GET', 'POST'"
                    )

                async with response as resp:
                    expected_size = int(resp.headers.get("content-length", 0))
                    if (
                        resp.status_code == httpx.codes.REQUESTED_RANGE_NOT_SATISFIABLE
                        and content is None
                        and range_end is None
                        and resume_offset > (range_start or 0)
                        and Api._unsatisfied_range_size(resp) == resume_offset
                    ):
                        # every byte had arrived; only the end of the last stream was lost
                        logger.debug(f"Streamed the whole content of {resume_offset} bytes")
                        return
                    if resp.status_code not in [
                        httpx.codes.OK,
                        httpx.codes.PARTIAL_CONTENT,
                    ]:
                        if not self._version_check_completed:
                            self._check_version()
                        Api._raise_for_status_httpx(resp)

                    # received hash of the content to check integrity of the data stream
                    hhash = resp.headers.get("x-content-checksum-sha256", None)
                    # Uploads (request has a body) can't resume the response via Range,
                    # so a mid-stream response error would make the consumer accumulate
                    # attempt-1 partial + attempt-2 full. Buffer the (small) upload
                    # response and yield it once, only after a fully successful read.
                    is_upload = content is not None
                    response_buffer = bytearray() if is_upload else None
                    # offset of the first byte of this body in the whole content: a server or
                    # proxy may answer a Range request with the whole content, or with a range
                    # that starts elsewhere; the consumer appends, so yield only from
                    # resume_offset up to range_end
                    position = resume_offset
                    if not is_upload and unplaced_range is None:
                        if resp.status_code == httpx.codes.OK:
                            position = 0
                            content_size = expected_size or content_size
                        else:
                            start, total = Api._parse_content_range(resp)
                            content_size = total or content_size
                            if start is not None:
                                position = start
                            elif content_size and expected_size and range_end is None:
                                # no Content-Range: an open range ends with the content
                                position = max(content_size - expected_size, 0)
                        if position > resume_offset:
                            raise RetryableRequestException(
                                f"Content-Range starts at {position}, requested {resume_offset}"
                            )
                    received = 0
                    reached_range_end = False
                    try:
                        async for chunk in resp.aiter_raw(chunk_size):
                            received += len(chunk)
                            if not is_upload:
                                if position < resume_offset:
                                    dropped = min(resume_offset - position, len(chunk))
                                    chunk = chunk[dropped:]
                                    position += dropped
                                if range_end is not None and position + len(chunk) > range_end:
                                    chunk = chunk[: max(range_end + 1 - position, 0)]
                                    reached_range_end = True
                                position += len(chunk)
                            if chunk:
                                if is_upload:
                                    response_buffer.extend(chunk)
                                else:
                                    yield chunk, hhash
                                total_streamed += len(chunk)
                            if reached_range_end:
                                break
                    except Exception as e:
                        raise RetryableRequestException(repr(e))

                    if not reached_range_end and expected_size != 0 and received != expected_size:
                        raise ValueError(
                            f"Streamed size does not match the expected: {received} != {expected_size}"
                        )
                    if is_upload:
                        yield bytes(response_buffer), hhash
                    logger.trace(f"Streamed size: {total_streamed}, expected size: {expected_size}")
                    return
            except (httpx.RequestError, httpx.HTTPStatusError, RetryableRequestException) as e:
                if (
                    isinstance(e, httpx.HTTPStatusError)
                    and resp.status_code == 400
                    and self.token is None
                ):
                    self.logger.warning(
                        "API_TOKEN env variable is undefined. See more: https://developer.supervisely.com/getting-started/basics-of-authentication"
                    )

                client_recreated = await self._recreate_client_if_needed(e)
                if content is None:
                    # Range resume only makes sense for downloads; for uploads
                    # (request has a body stream) total_streamed counts response
                    # bytes and a Range header would be meaningless
                    resume_offset += total_streamed
                    if unplaced_range is not None:
                        if total_streamed > 0:
                            raise httpx.RequestError(
                                f"Cannot resume Range '{unplaced_range}' after a partial answer"
                                f" ({url})",
                                request=resp.request if locals().get("resp") else None,
                            ) from e
                    elif (
                        range_end is None
                        and content_size is not None
                        and resume_offset >= content_size
                    ):
                        # every byte has arrived; only the end of the stream was lost
                        logger.debug(f"Streamed the whole content of {content_size} bytes")
                        return
                    else:
                        headers["Range"] = (
                            f"bytes={resume_offset}-{'' if range_end is None else range_end}"
                        )
                        logger.debug(f"Setting Range header {headers['Range']} for retry")
                await process_requests_exception_async(
                    self.logger,
                    e,
                    method,
                    url,
                    verbose=True,
                    swallow_exc=True,
                    sleep_sec=min(self.retry_sleep_sec * (2**retry_idx), 60),
                    response=locals().get("resp"),
                    retry_info={"retry_idx": retry_idx + 1, "retry_limit": retries},
                )
                if client_recreated:
                    self.logger.warning(f"Recreated httpx client due to: {e.__class__.__name__}")
                if content is not None or total_streamed == 0:
                    retry_idx += 1
            except Exception as e:
                process_unhandled_request(self.logger, e)
        raise httpx.RequestError(
            message=f"Retry limit exceeded ({url})",
            request=resp.request if locals().get("resp") else None,
        )

    @staticmethod
    def _parse_content_range(resp) -> Tuple[Optional[int], Optional[int]]:
        """
        First byte and whole size from the Content-Range header of a partial response.

        :param resp: Response with status 206.
        :returns: Offset of the first byte of the body in the whole content and the size
            of the whole content; None for what the header does not give.
        :rtype: Tuple[Optional[int], Optional[int]]
        """
        content_range = resp.headers.get("content-range", "")
        match = re.match(r"\s*bytes\s+(\d+)-\d+/(\d+|\*)", content_range, re.IGNORECASE)
        if match is None:
            return None, None
        total = match.group(2)
        return int(match.group(1)), int(total) if total.isdigit() else None

    @staticmethod
    def _unsatisfied_range_size(resp) -> Optional[int]:
        """
        Whole size from the Content-Range header of a 416 response ("bytes */<size>").

        :param resp: Response with status 416.
        :returns: Size of the whole content, or None when the header does not give it.
        :rtype: Optional[int]
        """
        content_range = resp.headers.get("content-range", "")
        match = re.match(r"\s*bytes\s+\*/(\d+)", content_range, re.IGNORECASE)
        return None if match is None else int(match.group(1))

    @staticmethod
    def _current_loop() -> Tuple[Optional[int], Optional[asyncio.AbstractEventLoop]]:
        """
        Key of the event loop running in this thread, or (None, None) in a sync context.
        """
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return None, None
        return id(loop), loop

    def _forget_client_of_a_foreign_loop(self, key: Optional[int], loop) -> None:
        """
        Drop the entry when a new loop got the id of a collected one.

        Python reuses the id of a collected loop readily, and the entry of the old loop
        would hand its client, and its recreation cooldown, to a loop it is not bound to.

        :param key: Registry key of the current loop.
        :type key: Optional[int]
        :param loop: Event loop running in this thread.
        :type loop: Optional[asyncio.AbstractEventLoop]
        """
        if key is None:
            return
        with self._async_clients_lock:
            entry = self._async_clients.get(key)
            if entry is None:
                return
            loop_ref, _ = entry
            if loop_ref is not None and loop_ref() is not loop:
                self._async_clients.pop(key, None)
                self._client_recreation_times.pop(key, None)

    def _drop_stale_async_clients(self) -> None:
        """
        Forget clients whose event loop is gone or closed.

        A client can only be closed from its own loop, and a loop that is merely stopped may
        still hold suspended tasks, so driving it from here would resume them on this thread.
        Their sockets are left to the garbage collector, which finalizes the transports once
        the loop is collected.
        """
        with self._async_clients_lock:
            for key, (loop_ref, _) in list(self._async_clients.items()):
                if loop_ref is None:
                    continue  # assigned outside of a loop, it is not bound to one
                loop = loop_ref()
                if loop is None or loop.is_closed():
                    self._async_clients.pop(key, None)
                    self._client_recreation_times.pop(key, None)

    @property
    def async_httpx_client(self) -> Optional[httpx.AsyncClient]:
        """
        Async httpx client of the event loop running in the current thread.

        :returns: Client of the current event loop or None if it is not created yet.
        :rtype: Optional[httpx.AsyncClient]
        """
        key, loop = self._current_loop()
        self._forget_client_of_a_foreign_loop(key, loop)
        with self._async_clients_lock:
            entry = self._async_clients.get(key)
            if entry is None and key is not None:
                # a client assigned outside of a running loop is not bound to one and stays
                # shared. _set_async_client() never creates such an entry, it only appears
                # when app or test code assigns api.async_httpx_client directly
                entry = self._async_clients.get(None)
                if entry is not None and not self._warned_about_shared_client:
                    self._warned_about_shared_client = True
                    self.logger.warning(
                        "Using an httpx client that was assigned outside of an event loop. "
                        "It is shared by every loop of this process, which is exactly what "
                        "binds a client to a foreign loop: assign it from the loop that uses it."
                    )
        return entry[1] if entry is not None else None

    @async_httpx_client.setter
    def async_httpx_client(self, client: Optional[httpx.AsyncClient]) -> None:
        key, loop = self._current_loop()
        with self._async_clients_lock:
            if client is None:
                self._async_clients.pop(key, None)
                if key is not None:
                    # also drop a shared client assigned outside of a loop
                    self._async_clients.pop(None, None)
                return
            loop_ref = None
            if loop is not None:
                try:
                    loop_ref = weakref.ref(loop)
                except TypeError:  # pragma: no cover - exotic loop implementations
                    loop_ref = lambda bound=loop: bound
            self._async_clients[key] = (loop_ref, client)

    def _set_async_client(self):
        """
        Set async httpx client with HTTP/2 for the current event loop if it is not set yet.
        """
        if self.async_httpx_client is None:
            self._drop_stale_async_clients()
            semaphore_size = self.get_default_semaphore_size()
            limits = httpx.Limits(
                max_connections=semaphore_size + 2,
                max_keepalive_connections=semaphore_size,
                keepalive_expiry=5.0,  # as default
            )
            self.async_httpx_client = httpx.AsyncClient(http2=True, limits=limits)

    def _set_client(self):
        """
        Set sync httpx client with HTTP/2 if it is not set yet.
        """
        if self.httpx_client is None:
            semaphore_size = self.get_default_semaphore_size()
            limits = httpx.Limits(
                max_connections=semaphore_size + 2,
                max_keepalive_connections=semaphore_size,
                keepalive_expiry=5.0,  # as default
            )
            self.httpx_client = httpx.Client(http2=True, limits=limits)

    async def _close_client_gracefully(self, client: httpx.AsyncClient, delay: int = 30) -> None:
        """
        Close httpx client gracefully after a delay to allow active requests to finish.
        Runs in background to avoid blocking current request.

        :param client: The client to close.
        :type client: httpx.AsyncClient
        :param delay: Seconds to wait before closing. Default is 30.
        :type delay: int
        """
        try:
            await asyncio.sleep(delay)
            await client.aclose()
            self.logger.debug(f"Gracefully closed old httpx client after {delay}s")
        except Exception as e:
            self.logger.debug(f"Error during graceful client closure: {e}")

    async def _recreate_client_if_needed(self, exc: Exception) -> bool:
        """
        Check if httpx client should be recreated based on error type and recreate if needed.
        Used to handle HTTP/2 connection errors and corrupted connection pools.
        Thread-safe for concurrent async requests with cooldown period to prevent excessive recreations.

        :param exc: Exception that was raised during request.
        :type exc: Exception
        :return: True if client was recreated, False otherwise.
        :rtype: bool
        """
        should_recreate = False
        exc_str = str(exc).lower()

        # HTTP/2 specific protocol errors - always recreate
        if isinstance(exc, httpx.RemoteProtocolError):
            should_recreate = True
        # Connection errors - recreate on critical patterns
        elif isinstance(exc, (httpx.ConnectError, httpx.ReadError, httpx.WriteError)):
            should_recreate = any(err in exc_str for err in CONNECTION_ERROR_PATTERNS)
        # RetryableRequestException wraps errors from streaming (aiter_raw)
        # These are rare mid-stream errors, not initial connection errors
        elif isinstance(exc, RetryableRequestException):
            should_recreate = any(pattern in exc_str for pattern in STREAMING_ERROR_PATTERNS)

        if not should_recreate:
            return False

        # Use lock to prevent concurrent recreation by parallel requests
        with self._client_recreation_lock:
            # Check cooldown period - don't recreate if recently recreated
            current_time = time.time()
            key, loop = self._current_loop()
            self._forget_client_of_a_foreign_loop(key, loop)
            last_recreation = self._client_recreation_times.get(key)
            if self._last_client_recreation_time is not None:
                last_recreation = max(last_recreation or 0, self._last_client_recreation_time)
            if last_recreation is not None:
                time_since_last_recreation = current_time - last_recreation
                if time_since_last_recreation < self._client_recreation_cooldown:
                    self.logger.debug(
                        f"Skipping client recreation (cooldown: {time_since_last_recreation:.1f}s / {self._client_recreation_cooldown}s)"
                    )
                    return False

            # Check again inside lock - another request might have already recreated the client
            if self.async_httpx_client is not None:
                # Save old client reference and replace with new one immediately
                old_client = self.async_httpx_client
                self.async_httpx_client = None
                self._set_async_client()
                self._client_recreation_times[key] = current_time

                # Schedule old client closure in background to avoid blocking
                # This allows active requests to finish gracefully while preventing memory leaks
                asyncio.create_task(self._close_client_gracefully(old_client))
                return True
            return False

    def get_default_semaphore(self) -> CrossLoopSemaphore:
        """
        Get default global API semaphore for async requests.
        If the semaphore is not set, it will be initialized.

        The semaphore is shared by every Api object of this process with the same server
        address and token: the limit belongs to the Supervisely instance the requests go
        to, and a process usually holds several Api objects for the same instance.

        During initialization, the semaphore size will be set from the environment variable SUPERVISELY_ASYNC_SEMAPHORE.
        If the environment variable is not set, the default value will be set based on the server address.
        Depending on the server address, the semaphore size will be set to 10 for HTTPS and 5 for HTTP.

        :returns: Semaphore object.
        :rtype: :class:`~supervisely._utils.CrossLoopSemaphore`
        """
        if self._semaphore is None:
            self._initialize_semaphore()
        return self._semaphore

    def _initialize_semaphore(self):
        """
        Get or create the semaphore shared by every Api object with the same server
        address and token.

        The size of a freshly created semaphore comes from the environment variable
        SUPERVISELY_ASYNC_SEMAPHORE, and if it is not set, from the server address:

            - If server supports HTTPS, create a semaphore with value 10.
            - If server supports HTTP, create a semaphore with value 5.
        """
        # the redirect rewrites server_address, which is part of the key, so resolve it here
        # and not only on the branch of _default_semaphore_size() that needs the address
        if not self._skip_https_redirect_check:
            self._check_https_redirect()
        size = self._default_semaphore_size()
        key = (self.server_address, self.token)
        with Api._semaphores_lock:
            semaphore = Api._semaphores.get(key)
            if semaphore is None:
                semaphore = CrossLoopSemaphore(size)
                Api._semaphores[key] = semaphore
        self._semaphore = semaphore

    def _default_semaphore_size(self) -> int:
        """
        Default number of concurrent async requests for this server address.

        :returns: Semaphore size.
        :rtype: int
        """
        semaphore_size = sly_env.semaphore_size()
        if semaphore_size is not None:
            size = semaphore_size
            logger.debug(
                f"Setting global API semaphore size to {size} from environment variable"
            )
        else:
            if not self._skip_https_redirect_check:
                self._check_https_redirect()
            if self.server_address.startswith("https://"):
                size = 10
                if "app.supervise" in self.server_address:
                    size = 7
                logger.debug(f"Setting global API semaphore size to {size} for HTTPS")
            else:
                size = 5
                logger.debug(f"Setting global API semaphore size to {size} for HTTP")
        return size

    def set_semaphore_size(self, size: int = None):
        """
        Set the size of the global API semaphore.
        If the size is not set, will set from the environment variable SUPERVISELY_ASYNC_SEMAPHORE.
        If the environment variable is not set, will set the default value.

        The semaphore is shared by every Api object with the same server address and token,
        because the limit it enforces belongs to the Supervisely instance and not to a
        python object. Changing the size therefore affects all of them, in this process.

        :param size: Size of the semaphore.
        :type size: int, optional
        """
        if self._semaphore is None:
            self._initialize_semaphore()
        if size is None:
            size = self._default_semaphore_size()
        # resize in place to keep current holders and waiters valid
        self._semaphore.resize(size)

    def get_default_semaphore_size(self) -> int:
        """
        Get the configured size of the global API semaphore (the number of permits it was
        created with), as opposed to ``get_default_semaphore()._value`` which reflects the
        currently available permits and may be lower while requests are in-flight.

        Initializes the semaphore if it has not been created yet. The value is read from
        the shared semaphore, so it cannot drift apart from it.

        :returns: Configured semaphore size.
        :rtype: int
        """
        if self._semaphore is None:
            self._initialize_semaphore()
        return self._semaphore.limit

    @property
    def semaphore(self) -> CrossLoopSemaphore:
        """
        Get the global API semaphore for async requests.

        :returns: Semaphore object.
        :rtype: :class:`~supervisely._utils.CrossLoopSemaphore`
        """
        return self._semaphore
