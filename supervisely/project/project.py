# coding: utf-8

from __future__ import annotations

import asyncio
import gc
import io
import json
import os
import pickle
import random
import shutil
import tempfile
import threading
from collections import Counter, defaultdict, deque, namedtuple
from enum import Enum
from functools import partial
from pathlib import Path
from typing import (
    Callable,
    Dict,
    Generator,
    List,
    Literal,
    NamedTuple,
    Optional,
    Tuple,
    Union,
)

from concurrent.futures import ThreadPoolExecutor

import aiofiles
import numpy as np
from PIL import Image as PILImage
from tqdm import tqdm

import supervisely as sly
from supervisely._utils import (
    abs_url,
    batched,
    get_or_create_event_loop,
    get_semaphore_limit,
    is_development,
    removesuffix,
    run_bounded,
    snake_to_human,
)
from supervisely.annotation.annotation import (
    ANN_EXT,
    Annotation,
    AnnotationJsonFields,
    TagCollection,
)
from supervisely.annotation.obj_class import ObjClass
from supervisely.annotation.obj_class_collection import ObjClassCollection
from supervisely.api.api import Api, ApiContext, ApiField
from supervisely.api.image_api import (
    OFFSETS_PKL_BATCH_SIZE,
    OFFSETS_PKL_SUFFIX,
    BlobImageInfo,
    ImageInfo,
)
from supervisely.api.project_api import ProjectInfo
from supervisely.collection.key_indexed_collection import (
    KeyIndexedCollection,
    KeyObject,
)
from supervisely.geometry.bitmap import Bitmap
from supervisely.imaging import image as sly_image
from supervisely.io.fs import (
    BaseRestrictedUnpickler,
    clean_dir,
    copy_file,
    copy_file_async,
    dir_empty,
    dir_exists,
    ensure_base_path,
    file_exists,
    get_file_name_with_ext,
    list_dir_recursively,
    list_files,
    list_files_recursively,
    mkdir,
    silent_remove,
    subdirs_tree,
)
from supervisely.io.fs_cache import FileCache
from supervisely.io.json import dump_json_file, dump_json_file_async, load_json_file
from supervisely.io.pickle_compat import restore_legacy_defaults
from supervisely.project.project_meta import ProjectMeta
from supervisely.project.project_type import ProjectType
from supervisely.project.versioning import image_snapshot_io
from supervisely.project.versioning.common import (
    CUSTOM_DATA_VERSION_RESTORED_KEY,
    DEFAULT_IMAGE_SCHEMA_VERSION,
    IMAGE_SCHEMA_VERSION_V1,
    IMAGE_SCHEMA_VERSION_V2,
    IMAGE_SCHEMA_VERSION_V2_1,
    get_image_snapshot_schema,
)
from supervisely.project.versioning.tag_schema import OWNER_FIGURE, OWNER_ITEM
from supervisely.project.versioning.container import (
    SNIFF_SIZE,
    is_snapshot_container,
    read_manifest_schema_version,
    unpack_snapshot,
    unpack_snapshot_file,
)
from supervisely.sly_logger import logger
from supervisely.task.progress import tqdm_sly

TF_BLOB_DIR = "blob-files"  # directory for project blob files in team files

# Images per listing request when building a snapshot. Independent of the figures batch
# size, which is bounded by what the figures endpoint accepts: an ImageInfo costs a few
# kilobytes, so a larger page trades negligible memory for far fewer round trips.
# Measured on a 40k-image dataset, one list request per figures request cost 105 s.
LIST_PAGE_SIZE = 1000


class CustomUnpickler(BaseRestrictedUnpickler):
    """
    Custom Unpickler for loading pickled objects of the same class with differing definitions.

    Inherits the allowlist security mechanism from
    :class:`~supervisely.io.fs.BaseRestrictedUnpickler` (CWE-502 mitigation) and
    adds backward-compatibility handling for NamedTuple classes whose field set
    has changed between SDK versions (missing or extra fields).
    """

    # Modules allowed during deserialization of .bin project files.
    _ALLOWED_MODULE_PREFIXES = (
        "supervisely",
        "builtins",
        "collections",
        "_collections",
        "datetime",
    )

    def __init__(self, file, **kwargs):
        """
        :param file: File-like object.
        :type file: file-like object
        :param kwargs: Passed to Unpickler.
        :type kwargs: dict
        """
        super().__init__(file, **kwargs)
        self.warned_classes = set()  # To prevent multiple warnings for the same class
        self.sdk_update_notified = False

    def find_class(self, module, name):
        prefix = "Pickled"
        cls = super().find_class(module, name)  # * security check + class resolution
        if hasattr(cls, "_fields") and "Info" in cls.__name__:
            orig_new = cls.__new__

            def new(cls, *args, **kwargs):
                orig_class_name = cls.__name__[len(prefix) :]
                # Case when new definition of class has more fields than the old one
                if len(args) < len(cls._fields):
                    default_values = cls._field_defaults
                    # Set missed attrs to None
                    num_missing = len(cls._fields) - len(args)
                    args = list(args) + [None] * num_missing
                    # Replace only the added None values with default values where applicable
                    args[-num_missing:] = [
                        (
                            default_values.get(field, arg)
                            if arg is None and field in default_values
                            else arg
                        )
                        for field, arg in zip(cls._fields[-num_missing:], args[-num_missing:])
                    ]
                    if orig_class_name not in self.warned_classes:
                        new_fields = cls._fields[len(cls._fields) - num_missing :]
                        logger.warning(
                            f"New fields {new_fields} for the '{orig_class_name}' class objects are set to their default values or None due to an updated definition of this class."
                        )
                        self.warned_classes.add(orig_class_name)
                # Case when the object of new class definition creating within old class definition
                elif len(args) > len(cls._fields):
                    end_index = len(args)
                    args = args[: len(cls._fields)]
                    if orig_class_name not in self.warned_classes:
                        logger.warning(
                            f"Extra fields idx {list(range(len(cls._fields), end_index))} are ignored for '{orig_class_name}' class objects due to an outdated class definition"
                        )
                        self.warned_classes.add(orig_class_name)
                        if not self.sdk_update_notified:
                            logger.warning(
                                "It is recommended to update the SDK version to restore the project version correctly."
                            )
                            self.sdk_update_notified = True
                return orig_new(cls, *args, **kwargs)

            # Create a new subclass dynamically to prevent redefining the current class
            NewCls = type(f"{prefix}{cls.__name__}", (cls,), {"__new__": new})
            return NewCls

        return cls


# @TODO: rename img_path to item_path (maybe convert namedtuple to class and create fields and props)
class ItemPaths(NamedTuple):
    """
    Paths to an item's data file and its annotation file within a local Supervisely dataset.
    """
    #: str: Full image file path of item
    img_path: str

    #: str: Full annotation file path of item
    ann_path: str


class ItemInfo(NamedTuple):
    """
    Basic information about a dataset item and where it is stored on disk.
    """
    #: str: Item's dataset name
    dataset_name: str

    #: str: Item name
    name: str

    #: str: Full image file path of item
    img_path: str

    #: str: Full annotation file path of item
    ann_path: str


class OpenMode(Enum):
    """
    Defines the mode of using the :class:`~supervisely.project.project.Project` and :class:`~supervisely.project.project.Dataset`.
    """

    #: int: READ open mode.
    #: Loads project from given project directory. Checks that item and annotation directories
    #: exist and dataset is not empty. Consistency checks. Checks that every image has
    #: an annotation and the correspondence is one to one.
    READ = 1

    #: int: CREATE open mode.
    #: Creates a leaf directory and empty meta.json file. Generates error if
    #: project directory already exists and is not empty.
    CREATE = 2


def _get_effective_ann_name(img_name, ann_names):
    new_format_name = img_name + ANN_EXT
    if new_format_name in ann_names:
        return new_format_name
    else:
        old_format_name = os.path.splitext(img_name)[0] + ANN_EXT
        return old_format_name if (old_format_name in ann_names) else None


# How many annotation batches a snapshot reads at once. The work is round trips, not
# CPU, so a handful of workers is what turns a long serial wait into a short one; the
# writer that consumes them stays single-threaded.
SNAPSHOT_FETCH_WORKERS = int(os.environ.get("SLY_SNAPSHOT_FETCH_WORKERS", "8"))

# How many label bindings a restore sets at once. figures.bind takes one group per call,
# so a project with thousands of bound pairs is thousands of round trips.
_RESTORE_BIND_WORKERS = int(os.environ.get("SLY_RESTORE_BIND_WORKERS", "8"))

# Attempts of the one cheap call that checks the server is up before the bindings not yet
# sent are dropped. Few: the failed bindings it follows have already waited out the full
# retries, so a server still not answering here is down. Also the attempts of each binding
# sent while the server answers that check but bindings keep failing with no answer.
_RESTORE_BIND_PROBE_RETRIES = 3


def _few_attempts(api: Api) -> int:
    """_RESTORE_BIND_PROBE_RETRIES, or the API's own retries when it is set to fewer."""
    retry_count = getattr(api, "retry_count", None)
    if not isinstance(retry_count, int):
        return _RESTORE_BIND_PROBE_RETRIES
    return max(1, min(_RESTORE_BIND_PROBE_RETRIES, retry_count))


def _server_answers(api: Api) -> bool:
    """Whether the server answers at all: any answer below 500 that the API does not retry
    shows it is up. The ones it retries (408, 429, 499) end as no answer, like an outage."""
    try:
        api.post("instance.version", {}, retries=_few_attempts(api))
    except Exception as e:
        status = getattr(getattr(e, "response", None), "status_code", None)
        return status is not None and status < 500
    return True


def _bind_restored_figures(api: Api, groups: List[List[int]]) -> int:
    """Bind each group of restored figures into one label group; returns how many were not.

    A restore creates figures unbound, so the snapshot's bindings are put back here, one
    figures.bind call per group. Every group is on one image and has at least two
    figures - the endpoint accepts nothing else. A binding that cannot be set leaves its
    figures unbound rather than failing a restore whose images and labels are already
    uploaded; how many were lost is logged.

    Each call gets the API's usual retries, like every other call of the restore, so a
    short outage costs time rather than bindings. The bindings not yet sent are dropped
    only when the server is the problem:

    - a 404 before any binding was set: the server has no such endpoint;
    - a call that failed with no answer (its retries ran out, or no response at all) or
      with a 5xx the API does not retry, then a call started after it failed the same
      way, with no binding set in between, and then one cheap call to the server failed
      too. One group the server keeps failing is therefore not mistaken for a server that
      fails everything, and neither is a run of them: groups are sent image by image, so
      one heavily annotated image can fail several calls in a row on a healthy server.

    When that cheap call shows the server is up, the bindings keep being sent, each with
    a few attempts instead of the full retries until one is set again: a figures.bind
    the server keeps failing would otherwise hold every worker for minutes per group.
    The groups that fail that way are sent once more at the end when a binding got
    through after them: the trouble was passing. That second pass starts with the usual
    retries and follows the same rules. Only a figures.bind still failing when the
    restore ends loses them, for the time waiting on it would have cost. When the cheap
    call fails after bindings sent with a few attempts, they go back to the full retries
    rather than being dropped: those few attempts are no proof of an outage longer than
    the usual retries ride out. A binding set after the failures that called for the
    check makes it unnecessary, and a check that a binding overtook is not acted on.

    Any other failure - a 4xx the API does not retry, or a 404 once bindings were set -
    is about that group, and the others are still sent; being an answer, it also shows
    the server is up.
    """
    if not groups:
        return 0

    lock = threading.Lock()
    # One check of the server at a time: the failures that wait for it are not sending.
    probe_lock = threading.Lock()
    stop = threading.Event()
    state = {
        "started": 0,
        "bound": 0,
        "failed": 0,
        "not_sent": 0,
        # Calls started up to this number were in flight at a server-side failure that
        # nothing has disproved yet; a later call failing the same way confirms it.
        "suspect_after": None,
        "no_endpoint": False,
        "stopped_by": None,
        # The server answered the check, yet bindings fail with no answer: send with few
        # attempts until one is set again.
        "bind_failing": False,
        # Groups that failed with no answer on few attempts, each with the bindings set
        # by then; None once they had their second pass.
        "few_failed": [],
        "second_pass": False,
        "not_sent_again": 0,
        "logged": False,
        "warned_failing": False,
    }

    def _bind(ids) -> None:
        with lock:
            if stop.is_set():
                state["not_sent_again" if state["second_pass"] else "not_sent"] += 1
                return
            state["started"] += 1
            call_number = state["started"]
            bound_before = state["bound"]
            retries = _few_attempts(api) if state["bind_failing"] else None
        try:
            api.post("figures.bind", {ApiField.IDS: ids}, retries=retries)
        except Exception as e:
            status = getattr(getattr(e, "response", None), "status_code", None)
            with lock:
                state["failed"] += 1
                first = not state["logged"]
                state["logged"] = True
                no_endpoint = status == 404 and state["bound"] == 0
                server_side = (status is None or status >= 500) and state["bound"] == bound_before
                confirmed = server_side and (
                    state["suspect_after"] is not None and call_number > state["suspect_after"]
                )
                if status is not None and status < 500:
                    state["suspect_after"] = None
                elif server_side and state["suspect_after"] is None:
                    state["suspect_after"] = state["started"]
                if no_endpoint and not stop.is_set():
                    stop.set()
                    state["stopped_by"] = e
                    state["no_endpoint"] = True
                if (
                    retries is not None
                    and (status is None or status >= 500)
                    and state["few_failed"] is not None
                ):
                    state["few_failed"].append((ids, state["bound"]))
                log_it = first and not no_endpoint
            if log_it:
                logger.warning(f"Failed to restore a label binding of figures {ids}: {e}")
            if confirmed:
                warn_failing = False
                with probe_lock:
                    with lock:
                        # A binding set since this call failed (server_side means none
                        # had been by then) already shows what the check would.
                        if stop.is_set() or state["bound"] != bound_before:
                            return
                    server_up = _server_answers(api)
                    with lock:
                        if state["bound"] != bound_before or stop.is_set():
                            # A binding got through meanwhile: the answer is stale.
                            pass
                        elif server_up:
                            # The calls that failed are about their groups.
                            state["suspect_after"] = None
                            state["bind_failing"] = True
                            warn_failing = not state["warned_failing"]
                            state["warned_failing"] = True
                        elif retries is not None:
                            # Sent with a few attempts: the outage may be a short one.
                            state["suspect_after"] = None
                            state["bind_failing"] = False
                        else:
                            stop.set()
                            state["stopped_by"] = e
                if warn_failing:
                    logger.warning(
                        "Label bindings keep failing while the server answers: sending them "
                        f"with {_few_attempts(api)} attempts each until one is set."
                    )
        else:
            with lock:
                state["bound"] += 1
                state["suspect_after"] = None
                state["bind_failing"] = False

    # The first call alone: a server without the endpoint answers 404, and sending the
    # rest only to collect thousands of the same answer would be the whole cost.
    _bind(groups[0])
    rest = groups[1:]
    if rest:
        with ThreadPoolExecutor(max_workers=max(1, _RESTORE_BIND_WORKERS)) as pool:
            list(pool.map(_bind, rest))

    # A second pass, starting with the usual retries, for the groups that failed on few
    # attempts before bindings went through again.
    again = [ids for ids, bound_then in state["few_failed"] if state["bound"] > bound_then]
    state["few_failed"] = None
    if again and not stop.is_set():
        state["failed"] -= len(again)
        state["suspect_after"] = None
        state["bind_failing"] = False
        state["second_pass"] = True
        with ThreadPoolExecutor(max_workers=max(1, _RESTORE_BIND_WORKERS)) as pool:
            list(pool.map(_bind, again))

    not_bound = state["failed"] + state["not_sent"] + state["not_sent_again"]
    if state["no_endpoint"]:
        logger.warning(
            f"The server has no figures.bind endpoint: {not_bound} label bindings were not "
            "restored, the labels are restored unbound."
        )
    elif not_bound:
        not_sent = ""
        if state["not_sent"]:
            not_sent += f" Not sent, because no call was getting through: {state['not_sent']}."
        if state["not_sent_again"]:
            not_sent += (
                " Failed on few attempts and not sent again, because no call was getting "
                f"through: {state['not_sent_again']}."
            )
        if not_sent:
            not_sent = f"{not_sent[:-1]} (last error: {state['stopped_by']})."
        logger.warning(
            f"Label bindings not restored: {not_bound} of {len(groups)}; their labels are "
            f"restored unbound.{not_sent}"
        )
    return not_bound


class Dataset(KeyObject):
    """
    A dataset directory inside a local Supervisely project.

    Provides access to items (e.g. images), their annotations and related metadata on disk.
    """
    annotation_class = Annotation
    item_info_class = ImageInfo

    item_dir_name = "img"
    ann_dir_name = "ann"
    item_info_dir_name = "img_info"
    seg_dir_name = "seg"
    meta_dir_name = "meta"
    datasets_dir_name = "datasets"
    blob_dir_name = "blob"

    def __init__(
        self,
        directory: str,
        mode: Optional[OpenMode] = None,
        parents: Optional[List[str]] = None,
        dataset_id: Optional[int] = None,
        api: Optional[sly.Api] = None,
    ):
        """
        Dataset is where your labeled and unlabeled images and other data files live. :class:`~supervisely.project.project.Dataset` object is immutable.

        :param directory: Path to dataset directory.
        :type directory: str
        :param mode: Determines working mode for the given dataset.
        :type mode: :class:`~supervisely.project.project.OpenMode`, optional. If not provided, dataset_id must be provided.
        :param parents: List of parent directories, e.g. ["ds1", "ds2", "ds3"].
        :type parents: List[str]
        :param dataset_id: Dataset ID if the Dataset is opened in API mode.
            If dataset_id is specified then api must be specified as well.
        :type dataset_id: Optional[int]
        :param api: API object if the Dataset is opened in API mode.
        :type api: :class:`~supervisely.api.api.Api`, optional.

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

                dataset_path = "/home/admin/work/supervisely/projects/lemons_annotated/ds1"

                # Open Dataset locally in read mode
                ds = sly.Dataset(dataset_path, sly.OpenMode.READ)

                # Open Dataset with API
                ds = sly.Dataset(dataset_path, dataset_id=1, api=api)
        """
        if dataset_id is not None:
            raise NotImplementedError(
                "Opening dataset from the API is not implemented yet. Please use the local mode "
                "by providing the 'directory' and 'mode' arguments."
                "This feature will be available later."
            )
        if type(mode) is not OpenMode and mode is not None:
            raise TypeError(
                "Argument 'mode' has type {!r}. Correct type is OpenMode".format(type(mode))
            )
        if mode is None and dataset_id is None:
            raise ValueError("Either 'mode' or 'dataset_id' must be provided")
        if dataset_id is not None and api is None:
            raise ValueError("Argument 'api' must be provided if 'dataset_id' is provided")

        self.parents = parents or []

        self.dataset_id = dataset_id
        self._api = api

        self._directory = directory
        self._item_to_ann = {}  # item file name -> annotation file name

        parts = directory.split(os.path.sep)
        if self.datasets_dir_name not in parts:
            project_dir, ds_name = os.path.split(directory.rstrip("/"))
            full_ds_name = short_ds_name = ds_name
        else:
            nested_ds_dir_index = parts.index(self.datasets_dir_name)
            ds_dir_index = nested_ds_dir_index - 1

            project_dir = os.path.join(*parts[:ds_dir_index])
            full_ds_name = os.path.join(
                *[p for p in parts[ds_dir_index:] if p != self.datasets_dir_name]
            )
            short_ds_name = os.path.basename(directory)

        self._project_dir = project_dir
        self._name = full_ds_name
        self._short_name = short_ds_name
        self._blob_offset_paths = []

        if self.dataset_id is not None:
            self._read_api()
        elif mode is OpenMode.READ:
            self._read()
        else:
            self._create()

    @classmethod
    def ignorable_dirs(cls) -> List[str]:
        """
        Returns the list of ignorable directories.
        """
        ignorable_dirs = [getattr(cls, attr) for attr in dir(cls) if attr.endswith("_dir_name")]
        return [p for p in ignorable_dirs if isinstance(p, str)]

    @classmethod
    def datasets_dir(cls) -> List[str]:
        """
        Returns the name of the datasets directory.
        """
        return cls.datasets_dir_name

    @property
    def project_dir(self) -> str:
        """
        Path to the project containing the dataset.

        :returns: Path to the project.
        :rtype: str

        :Usage Example:

            .. code-block:: python

                import supervisely as sly

                dataset_path = "/home/admin/work/supervisely/projects/lemons_annotated/ds0"
                ds = sly.Dataset(dataset_path, sly.OpenMode.READ)
                print(ds.project_dir)
                # Output: "/home/admin/work/supervisely/projects/lemons_annotated"
        """
        return self._project_dir

    @property
    def name(self) -> str:
        """
        Full Dataset name, which includes it's parents,
        e.g. ds1/ds2/ds3.

        Use :attr:`short_name` to get only the name of the dataset.

        :returns: Dataset Name.
        :rtype: str

        :Usage Example:

            .. code-block:: python

                import supervisely as sly

                dataset_path = "/home/admin/work/supervisely/projects/lemons_annotated/ds1"
                ds = sly.Dataset(dataset_path, sly.OpenMode.READ)
                print(ds.name)
                # Output: "ds1"
        """
        return self._name

    @property
    def short_name(self) -> str:
        """
        Short dataset name, which does not include it's parents.
        To get the full name of the dataset, use :attr:`name`.

        :returns: Dataset Name.
        :rtype: str

        :Usage Example:

            .. code-block:: python

                import supervisely as sly

                dataset_path = "/home/admin/work/supervisely/projects/lemons_annotated/ds1"
                ds = sly.Dataset(dataset_path, sly.OpenMode.READ)
                print(ds.name)
                # Output: "ds1"
        """
        return self._short_name

    @property
    def path(self) -> str:
        """Returns a relative local path to the dataset.

        :returns: Relative local path to the dataset.
        :rtype: str
        """
        return self._get_dataset_path(self.short_name, self.parents)

    @staticmethod
    def _get_dataset_path(dataset_name: str, parents: List[dir]):
        """Returns a relative local path to the dataset.

        :param dataset_name: Dataset name.
        :type dataset_name: str
        """
        relative_path = os.path.sep.join(f"{parent}/datasets" for parent in parents)
        return os.path.join(relative_path, dataset_name)

    def key(self) -> str:
        """
        Returns the key (name) of the dataset.
        """
        return self.name

    @property
    def directory(self) -> str:
        """
        Path to the dataset directory.

        :returns: Path to the dataset directory.
        :rtype: str

        :Usage Example:

            .. code-block:: python

                import supervisely as sly

                dataset_path = "/home/admin/work/supervisely/projects/lemons_annotated/ds1"
                ds = sly.Dataset(dataset_path, sly.OpenMode.READ)

                print(ds.directory)
                # Output: '/home/admin/work/supervisely/projects/lemons_annotated/ds1'
        """
        return self._directory

    @property
    def item_dir(self) -> str:
        """
        Path to the dataset items directory.

        :returns: Path to the dataset directory with items.
        :rtype: str

        :Usage Example:

            .. code-block:: python

                import supervisely as sly

                dataset_path = "/home/admin/work/supervisely/projects/lemons_annotated/ds1"
                ds = sly.Dataset(dataset_path, sly.OpenMode.READ)

                print(ds.item_dir)
                # Output: '/home/admin/work/supervisely/projects/lemons_annotated/ds1/img'
        """
        return os.path.join(self.directory, self.item_dir_name)

    @property
    def img_dir(self) -> str:
        """
        Path to the dataset images directory.
        Property is alias of item_dir.

        :returns: Path to the dataset directory with images.
        :rtype: str

        :Usage Example:

            .. code-block:: python

                import supervisely as sly

                dataset_path = "/home/admin/work/supervisely/projects/lemons_annotated/ds1"
                ds = sly.Dataset(dataset_path, sly.OpenMode.READ)

                print(ds.img_dir)
                # Output: '/home/admin/work/supervisely/projects/lemons_annotated/ds1/img'
        """
        return self.item_dir

    @property
    def ann_dir(self) -> str:
        """
        Path to the dataset annotations directory.

        :returns: Path to the dataset directory with annotations.
        :rtype: str

        :Usage Example:

            .. code-block:: python

                import supervisely as sly

                dataset_path = "/home/admin/work/supervisely/projects/lemons_annotated/ds1"
                ds = sly.Dataset(dataset_path, sly.OpenMode.READ)

                print(ds.ann_dir)
                # Output: '/home/admin/work/supervisely/projects/lemons_annotated/ds1/ann'
        """
        return os.path.join(self.directory, self.ann_dir_name)

    @property
    def img_info_dir(self):
        """
        Path to the dataset image info directory.
        Property is alias of item_info_dir.

        :returns: Path to the dataset directory with images info.
        :rtype: str

        :Usage Example:

            .. code-block:: python

                import supervisely as sly

                dataset_path = "/home/admin/work/supervisely/projects/lemons_annotated/ds1"
                ds = sly.Dataset(dataset_path, sly.OpenMode.READ)

                print(ds.img_info_dir)
                # Output: '/home/admin/work/supervisely/projects/lemons_annotated/ds1/img_info'
        """
        return self.item_info_dir

    @property
    def item_info_dir(self):
        """
        Path to the dataset item info directory.

        :returns: Path to the dataset directory with items info.
        :rtype: str

        :Usage Example:

            .. code-block:: python

                import supervisely as sly

                dataset_path = "/home/admin/work/supervisely/projects/lemons_annotated/ds1"
                ds = sly.Dataset(dataset_path, sly.OpenMode.READ)

                print(ds.item_info_dir)
                # Output: '/home/admin/work/supervisely/projects/lemons_annotated/ds1/img_info'
        """
        return os.path.join(self.directory, self.item_info_dir_name)

    @property
    def seg_dir(self):
        """
        Path to the dataset segmentation masks directory.

        :returns: Path to the dataset directory with masks.
        :rtype: str

        :Usage Example:

            .. code-block:: python

                import supervisely as sly

                dataset_path = "/home/admin/work/supervisely/projects/lemons_annotated/ds1"
                ds = sly.Dataset(dataset_path, sly.OpenMode.READ)

                print(ds.seg_dir)
                # Output: '/home/admin/work/supervisely/projects/lemons_annotated/ds1/seg'
        """
        return os.path.join(self.directory, self.seg_dir_name)

    @property
    def meta_dir(self):
        """
        Path to the dataset segmentation masks directory.

        :returns: Path to the dataset directory with masks.
        :rtype: str

        :Usage Example:

            .. code-block:: python

                import supervisely as sly

                dataset_path = "/home/admin/work/supervisely/projects/lemons_annotated/ds1"
                ds = sly.Dataset(dataset_path, sly.OpenMode.READ)

                print(ds.meta_dir)
                # Output: '/home/admin/work/supervisely/projects/lemons_annotated/ds1/meta'
        """
        return os.path.join(self.directory, self.meta_dir_name)

    @property
    def blob_offsets(self):
        """
        List of paths to the dataset blob offset files.

        :returns: List of paths to the dataset blob offset files.
        :rtype: :class:`List[str]`
        """
        return self._blob_offset_paths

    @blob_offsets.setter
    def blob_offsets(self, value: List[str]):
        """
        Set the list of paths to the dataset blob offset files.
        """
        self._blob_offset_paths = value

    @classmethod
    def _has_valid_ext(cls, path: str) -> bool:
        """
        The function _has_valid_ext checks if a given file has a supported extension('.jpg', '.jpeg', '.mpo', '.bmp', '.png', '.webp')
        :param path: the path to the file
        :returns: bool (True if a given file has a supported extension, False - in otherwise)
        """
        return sly_image.has_valid_ext(path)

    def _read(self):
        """
        Fills out the dictionary items: item file name -> annotation file name. Checks item and annotation directoris existing and dataset not empty.
        Consistency checks. Every item must have an annotation, and the correspondence must be one to one.
        If not - it generate exception error.
        """
        blob_offset_paths = list_files(
            self.directory, filter_fn=lambda x: x.endswith(OFFSETS_PKL_SUFFIX)
        )
        has_blob_offsets = len(blob_offset_paths) > 0

        if not dir_exists(self.item_dir) and not has_blob_offsets:
            raise FileNotFoundError("Item directory not found: {!r}".format(self.item_dir))
        if not dir_exists(self.ann_dir):
            raise FileNotFoundError("Annotation directory not found: {!r}".format(self.ann_dir))

        raw_ann_paths = list_files(self.ann_dir, [ANN_EXT])
        raw_ann_names = set(os.path.basename(path) for path in raw_ann_paths)

        if dir_exists(self.item_dir):
            img_paths = list_files(self.item_dir, filter_fn=self._has_valid_ext)
            img_names = [os.path.basename(path) for path in img_paths]
        else:
            img_names = []

        # If we have blob offset files, add the image names from those
        if has_blob_offsets:
            self.blob_offsets = blob_offset_paths
            for offset_file_path in self.blob_offsets:
                try:
                    blob_img_info_lists = BlobImageInfo.load_from_pickle_generator(offset_file_path)
                    for blob_img_info_list in blob_img_info_lists:
                        for blob_img_info in blob_img_info_list:
                            img_names.append(blob_img_info.name)
                except Exception as e:
                    logger.warning(f"Failed to read blob offset file {offset_file_path}: {str(e)}")

        if len(img_names) == 0 and len(raw_ann_names) == 0:
            logger.debug(f"Dataset '{self.name}' is empty")
            # raise RuntimeError("Dataset {!r} is empty".format(self.name))

        if len(img_names) == 0:  # items_names polyfield
            img_names = [os.path.splitext(ann_name)[0] for ann_name in raw_ann_names]

        # Consistency checks. Every image must have an annotation, and the correspondence must be one to one.
        effective_ann_names = set()
        for img_name in img_names:
            ann_name = _get_effective_ann_name(img_name, raw_ann_names)
            if ann_name is None:
                raise RuntimeError(
                    "Item {!r} in dataset {!r} does not have a corresponding annotation file.".format(
                        img_name, self.name
                    )
                )
            if ann_name in effective_ann_names:
                raise RuntimeError(
                    "Annotation file {!r} in dataset {!r} matches two different image files.".format(
                        ann_name, self.name
                    )
                )
            effective_ann_names.add(ann_name)
            self._item_to_ann[img_name] = ann_name

    def _read_api(self) -> None:
        """Method to read the dataset, which opened from the API."""
        self._image_infos = self._api.image.get_list(self.dataset_id)
        img_names = [img_info.name for img_info in self._image_infos]
        for img_name in img_names:
            ann_name = f"{img_name}.json"
            self._item_to_ann[img_name] = ann_name

    @property
    def image_infos(self) -> List[ImageInfo]:
        """If the dataset is opened from the API, returns the list of ImageInfo objects.
        Otherwise raises an exception.

        :raises ValueError: If the dataset is opened in local mode.
        :returns: List of ImageInfo objects.
        :rtype: List[:class:`~supervisely.api.image_api.ImageInfo`]
        """
        if not self.dataset_id:
            raise ValueError(
                "This dataset was open in local mode. It does not have access to the API."
            )
        return self._image_infos

    def _create(self):
        """
        Creates a leaf directory and all intermediate ones for items and annotations.
        """
        mkdir(self.ann_dir)
        mkdir(self.item_dir)

    def get_items_names(self) -> list:
        """
        List of dataset item names.

        :returns: List of item names.
        :rtype: List[str]

        :Usage Example:

            .. code-block:: python

                import supervisely as sly

                dataset_path = "/home/admin/work/supervisely/projects/lemons_annotated/ds1"
                ds = sly.Dataset(dataset_path, sly.OpenMode.READ)

                print(ds.get_item_names())
                # Output: ['IMG_0002.jpg', 'IMG_0005.jpg', 'IMG_0008.jpg', ...]
        """
        return list(self._item_to_ann.keys())

    def item_exists(self, item_name: str) -> bool:
        """
        Checks if given item name belongs to the dataset.

        :param item_name: Item name.
        :type item_name: str
        :returns: True if item exist, otherwise False.
        :rtype: bool

        :Usage Example:

            .. code-block:: python

                import supervisely as sly

                dataset_path = "/home/admin/work/supervisely/projects/lemons_annotated/ds1"
                ds = sly.Dataset(dataset_path, sly.OpenMode.READ)

                ds.item_exists("IMG_0748")      # False
                ds.item_exists("IMG_0748.jpeg") # True
        """
        return item_name in self._item_to_ann

    def get_item_path(self, item_name: str) -> str:
        """
        Path to the given item.

        :param item_name: Item name.
        :type item_name: str
        :returns: Path to the given item.
        :rtype: str
        :raises RuntimeError: if item not found in the project

        :Usage Example:

            .. code-block:: python

                import supervisely as sly

                dataset_path = "/home/admin/work/supervisely/projects/lemons_annotated/ds1"
                ds = sly.Dataset(dataset_path, sly.OpenMode.READ)

                print(ds.get_item_path("IMG_0748"))
                # Output: RuntimeError: Item IMG_0748 not found in the project.

                print(ds.get_item_path("IMG_0748.jpeg"))
                # Output: '/home/admin/work/supervisely/projects/lemons_annotated/ds1/img/IMG_0748.jpeg'
        """
        if not self.item_exists(item_name):
            raise RuntimeError("Item {} not found in the project.".format(item_name))

        return os.path.join(self.item_dir, item_name)

    def get_img_path(self, item_name: str) -> str:
        """
        Path to the given image.
        Method is alias of get_item_path(item_name).

        :param item_name: Image name.
        :type item_name: str
        :returns: Path to the given image.
        :rtype: str
        :raises RuntimeError: if item not found in the project.

        :Usage Example:

            .. code-block:: python

                import supervisely as sly

                dataset_path = "/home/admin/work/supervisely/projects/lemons_annotated/ds1"
                ds = sly.Dataset(dataset_path, sly.OpenMode.READ)

                print(ds.get_img_path("IMG_0748"))
                # Output: RuntimeError: Item IMG_0748 not found in the project.

                print(ds.get_img_path("IMG_0748.jpeg"))
                # Output: '/home/admin/work/supervisely/projects/lemons_annotated/ds1/ann/IMG_0748.jpeg.json'
        """
        return self.get_item_path(item_name)

    def get_ann(self, item_name, project_meta: ProjectMeta) -> Annotation:
        """
        Read annotation of item from json.

        :param item_name: Item name.
        :type item_name: str
        :param project_meta: Project meta.
        :type project_meta: :class:`~supervisely.project.project_meta.ProjectMeta`
        :returns: Annotation object.
        :rtype: :class:`~supervisely.annotation.annotation.Annotation`
        :raises RuntimeError: if item not found in the project

        :Usage Example:

            .. code-block:: python

                import supervisely as sly

                project_path = "/home/admin/work/supervisely/projects/lemons_annotated"
                project = sly.Project(project_path, sly.OpenMode.READ)

                ds = project.datasets.get('ds1')

                annotation = ds.get_ann("IMG_0748", project.meta)
                # Output: RuntimeError: Item IMG_0748 not found in the project.

                annotation = ds.get_ann("IMG_0748.jpeg", project.meta)
                print(annotation.to_json())
                # Output: {
                #     "description": "",
                #     "size": {
                #         "height": 500,
                #         "width": 700
                #     },
                #     "tags": [],
                #     "objects": [],
                #     "customBigData": {}
                # }
        """
        ann_path = self.get_ann_path(item_name)
        return self.annotation_class.load_json_file(ann_path, project_meta)

    def get_ann_path(self, item_name: str) -> str:
        """
        Path to the given annotation json file.

        :param item_name: Item name.
        :type item_name: str
        :returns: Path to the given annotation json file.
        :rtype: str
        :raises RuntimeError: if item not found in the project

        :Usage Example:

            .. code-block:: python

                import supervisely as sly

                dataset_path = "/home/admin/work/supervisely/projects/lemons_annotated/ds1"
                ds = sly.Dataset(dataset_path, sly.OpenMode.READ)

                print(ds.get_ann_path("IMG_0748"))
                # Output: RuntimeError: Item IMG_0748 not found in the project.

                print(ds.get_ann_path("IMG_0748.jpeg"))
                # Output: '/home/admin/work/supervisely/projects/lemons_annotated/ds1/ann/IMG_0748.jpeg.json'
        """
        ann_path = self._item_to_ann.get(item_name, None)
        if ann_path is None:
            raise RuntimeError("Item {} not found in the project.".format(item_name))

        ann_path = ann_path.strip("/")
        return os.path.join(self.ann_dir, ann_path)

    def get_img_info_path(self, img_name: str) -> str:
        """
        Get path to the image info json file without checking if the file exists.
        Method is alias of get_item_info_path(item_name).

        :param item_name: Image name.
        :type item_name: str
        :returns: Path to the given image info json file.
        :rtype: str
        :raises RuntimeError: if image not found in the project.

        :Usage Example:

            .. code-block:: python

                import supervisely as sly

                dataset_path = "/home/admin/work/supervisely/projects/lemons_annotated/ds1"
                ds = sly.Dataset(dataset_path, sly.OpenMode.READ)

                print(ds.get_img_info_path("IMG_0748"))
                # Output: RuntimeError: Item IMG_0748 not found in the project.

                print(ds.get_img_info_path("IMG_0748.jpeg"))
                # Output: '/home/admin/work/supervisely/projects/lemons_annotated/ds1/img_info/IMG_0748.jpeg.json'
        """
        return self.get_item_info_path(img_name)

    def get_item_info_path(self, item_name: str) -> str:
        """
        Get path to the item info json file without checking if the file exists.

        :param item_name: Item name.
        :type item_name: str
        :returns: Path to the given item info json file.
        :rtype: str
        :raises RuntimeError: if item not found in the project.

        :Usage Example:

            .. code-block:: python

                import supervisely as sly

                dataset_path = "/home/admin/work/supervisely/projects/lemons_annotated/ds1"
                ds = sly.Dataset(dataset_path, sly.OpenMode.READ)

                print(ds.get_item_info_path("IMG_0748"))
                # Output: RuntimeError: Item IMG_0748 not found in the project.

                print(ds.get_item_info_path("IMG_0748.jpeg"))
                # Output: '/home/admin/work/supervisely/projects/lemons_annotated/ds1/img_info/IMG_0748.jpeg.json'
        """
        info_path = self._item_to_ann.get(item_name, None)
        if info_path is None:
            raise RuntimeError("Item {} not found in the project.".format(item_name))

        return os.path.join(self.item_info_dir, info_path)

    def get_item_meta_path(self, item_name: str) -> str:
        """
        Get path to the item info json file without checking if the file exists.

        :param item_name: Item name.
        :type item_name: str
        :returns: Path to the given item info json file.
        :rtype: str
        :raises RuntimeError: if item not found in the project.

        :Usage Example:

            .. code-block:: python

                import supervisely as sly

                dataset_path = "/home/admin/work/supervisely/projects/lemons_annotated/ds1"
                ds = sly.Dataset(dataset_path, sly.OpenMode.READ)

                print(ds.get_item_info_path("IMG_0748"))
                # Output: RuntimeError: Item IMG_0748 not found in the project.

                print(ds.get_item_info_path("IMG_0748.jpeg"))
                # Output: '/home/admin/work/supervisely/projects/lemons_annotated/ds1/img_info/IMG_0748.jpeg.json'
        """
        meta_path = self._item_to_ann.get(item_name, None)

        return os.path.join(self.meta_dir, meta_path)

    def get_image_info(self, item_name: str) -> ImageInfo:
        """
        Information for Item with given name.

        :param item_name: Item name.
        :type item_name: str
        :returns: ImageInfo object.
        :rtype: :class:`~supervisely.api.image_api.ImageInfo`

        :Usage Example:

            .. code-block:: python

                import supervisely as sly

                dataset_path = "/home/admin/work/supervisely/projects/lemons_annotated/ds0"
                ds = sly.Dataset(dataset_path, sly.OpenMode.READ)

                print(ds.get_image_info("IMG_0748.jpeg"))
                # Output:
                # ImageInfo(
                #     id=770915,
                #     name='IMG_0748.jpeg',
                #     link=None,
                #     hash='ZdpMD+ZMJx0R8BgsCzJcqM7qP4M8f1AEtoYc87xZmyQ=',
                #     mime='image/jpeg',
                #     ext='jpeg',
                #     size=148388,
                #     width=1067,
                #     height=800,
                #     labels_count=4,
                #     dataset_id=2532,
                #     created_at='2021-03-02T10:04:33.973Z',
                #     updated_at='2021-03-02T10:04:33.973Z',
                #     meta={},
                #     path_original='/h5un6l2bnaz1vj8a9qgms4-public/images/original/7/h/Vo/...jpeg',
                #     full_storage_url='http://app.supervisely.com/h5un6l2bnaz1vj8a9qgms4-public/images/original/7/h/Vo/...jpeg'),
                #     tags=[]
                # )
        """
        return self.get_item_info(item_name)

    def get_item_info(self, item_name: str) -> ImageInfo:
        """
        Information for Item with given name.

        :param item_name: Item name.
        :type item_name: str
        :returns: ImageInfo object.
        :rtype: :class:`~supervisely.api.image_api.ImageInfo`

        :Usage Example:

            .. code-block:: python

                import supervisely as sly

                dataset_path = "/home/admin/work/supervisely/projects/lemons_annotated/ds0"
                ds = sly.Dataset(dataset_path, sly.OpenMode.READ)

                print(ds.get_item_info("IMG_0748.jpeg"))
                # Output:
                # ImageInfo(
                #     id=770915,
                #     name='IMG_0748.jpeg',
                #     link=None,
                #     hash='ZdpMD+ZMJx0R8BgsCzJcqM7qP4M8f1AEtoYc87xZmyQ=',
                #     mime='image/jpeg',
                #     ext='jpeg',
                #     size=148388,
                #     width=1067,
                #     height=800,
                #     labels_count=4,
                #     dataset_id=2532,
                #     created_at='2021-03-02T10:04:33.973Z',
                #     updated_at='2021-03-02T10:04:33.973Z',
                #     meta={},
                #     path_original='/h5un6l2bnaz1vj8a9qgms4-public/images/original/7/h/Vo/...jpeg',
                #     full_storage_url='http://app.supervisely.com/h5un6l2bnaz1vj8a9qgms4-public/images/original/7/h/Vo/...jpeg'),
                #     tags=[]
                # )
        """
        item_info_path = self.get_item_info_path(item_name)
        item_info_dict = load_json_file(item_info_path)
        item_info_named_tuple = namedtuple(self.item_info_class.__name__, item_info_dict)
        return item_info_named_tuple(**item_info_dict)

    def get_seg_path(self, item_name: str) -> str:
        """
        Get path to the png segmentation mask file without checking if the file exists.
        Use :class:`~supervisely.project.project.Project.to_segmentation_task()`
        to create segmentation masks from annotations in your project.

        :param item_name: Item name.
        :type item_name: str
        :returns: Path to the given png mask file.
        :rtype: str
        :raises RuntimeError: if item not found in the project.

        :Usage Example:

            .. code-block:: python

                import supervisely as sly

                dataset_path = "/home/admin/work/supervisely/projects/lemons_annotated/ds1"
                ds = sly.Dataset(dataset_path, sly.OpenMode.READ)

                print(ds.get_seg_path("IMG_0748"))
                # Output: RuntimeError: Item IMG_0748 not found in the project.

                print(ds.get_seg_path("IMG_0748.jpeg"))
                # Output: '/home/admin/work/supervisely/projects/lemons_annotated/ds1/seg/IMG_0748.jpeg.png'
        """
        ann_path = self._item_to_ann.get(item_name, None)
        if ann_path is None:
            raise RuntimeError("Item {} not found in the project.".format(item_name))
        return os.path.join(self.seg_dir, f"{item_name}.png")

    def add_item_file(
        self,
        item_name: str,
        item_path: str,
        ann: Optional[Union[Annotation, str]] = None,
        _validate_item: Optional[bool] = True,
        _use_hardlink: Optional[bool] = False,
        item_info: Optional[Union[ImageInfo, Dict, str]] = None,
        img_info: Optional[Union[ImageInfo, Dict, str]] = None,
    ) -> None:
        """
        Adds given item file to dataset items directory, and adds given annotation to dataset
        annotations directory. if ann is None, creates empty annotation file.

        :param item_name: Item name.
        :type item_name: str
        :param item_path: Path to the item.
        :type item_path: str
        :param ann: Annotation object or path to annotation json file.
        :type ann: :class:`~supervisely.annotation.annotation.Annotation` or str, optional
        :param _validate_item: Checks input files format.
        :type _validate_item: bool, optional
        :param _use_hardlink: If True creates a hardlink pointing to src named dst, otherwise don't.
        :type _use_hardlink: bool, optional
        :param item_info: ImageInfo object or ImageInfo object converted to dict or path to item info json file for copying to dataset item info directory.
        :type item_info: :class:`~supervisely.api.image_api.ImageInfo` or dict or str, optional
        :param img_info: Deprecated version of item_info parameter. Can be removed in future versions.
        :type img_info: :class:`~supervisely.api.image_api.ImageInfo` or dict or str, optional
        :returns: None
        :rtype: NoneType
        :raises RuntimeError: if item_name already exists in dataset or item name has unsupported extension.

        :Usage Example:

            .. code-block:: python

                import supervisely as sly

                dataset_path = "/home/admin/work/supervisely/projects/lemons_annotated/ds1"
                ds = sly.Dataset(dataset_path, sly.OpenMode.READ)

                ann = "/home/admin/work/supervisely/projects/lemons_annotated/ds1/ann/IMG_8888.jpeg.json"
                ds.add_item_file("IMG_8888.jpeg", "/home/admin/work/supervisely/projects/lemons_annotated/ds1/img/IMG_8888.jpeg", ann=ann)
                print(ds.item_exists("IMG_8888.jpeg"))
                # Output: True
        """
        # item_path is None when image is cached
        if item_path is None and ann is None and img_info is None:
            raise RuntimeError("No item_path or ann or img_info provided.")

        if item_info is not None and img_info is not None:
            raise RuntimeError(
                "At least one parameter of two (item_info and img_info) must be None."
            )

        if img_info is not None:
            logger.warning(
                "img_info parameter of add_item_file() method is deprecated and can be removed in future versions. Use item_info parameter instead."
            )
            item_info = img_info

        self._add_item_file(
            item_name,
            item_path,
            _validate_item=_validate_item,
            _use_hardlink=_use_hardlink,
        )
        self._add_ann_by_type(item_name, ann)
        self._add_item_info(item_name, item_info)

    def add_item_np(
        self,
        item_name: str,
        img: np.ndarray,
        ann: Optional[Union[Annotation, str]] = None,
        img_info: Optional[Union[ImageInfo, Dict, str]] = None,
    ) -> None:
        """
        Adds given numpy matrix as an image to dataset items directory, and adds given annotation to dataset ann directory. if ann is None, creates empty annotation file.

        :param item_name: Item name.
        :type item_name: str
        :param img: numpy Image matrix in RGB format.
        :type img: np.ndarray
        :param ann: Annotation object or path to annotation json file.
        :type ann: :class:`~supervisely.annotation.annotation.Annotation` or str, optional
        :param img_info: ImageInfo object or ImageInfo object converted to dict or path to item info json file for copying to dataset item info directory.
        :type img_info: :class:`~supervisely.api.image_api.ImageInfo` or dict or str, optional
        :returns: None
        :rtype: NoneType
        :raises RuntimeError: if item_name already exists in dataset or item name has unsupported extension

        :Usage Example:

            .. code-block:: python

                import supervisely as sly

                dataset_path = "/home/admin/work/supervisely/projects/lemons_annotated/ds1"
                ds = sly.Dataset(dataset_path, sly.OpenMode.READ)

                img_path = "/home/admin/Pictures/Clouds.jpeg"
                img_np = sly.image.read(img_path)
                ds.add_item_np("IMG_050.jpeg", img_np)
                print(ds.item_exists("IMG_050.jpeg"))
                # Output: True
        """
        if img is None and ann is None and img_info is None:
            raise RuntimeError("No img or ann or img_info provided.")

        self._add_img_np(item_name, img)
        self._add_ann_by_type(item_name, ann)
        self._add_item_info(item_name, img_info)

    def add_item_raw_bytes(
        self,
        item_name: str,
        item_raw_bytes: bytes,
        ann: Optional[Union[Annotation, str]] = None,
        img_info: Optional[Union[ImageInfo, Dict, str]] = None,
    ) -> None:
        """
        Adds given binary object as an image to dataset items directory, and adds given annotation to dataset ann directory. if ann is None, creates empty annotation file.

        :param item_name: Item name.
        :type item_name: str
        :param item_raw_bytes: Binary object.
        :type item_raw_bytes: bytes
        :param ann: Annotation object or path to annotation json file.
        :type ann: :class:`~supervisely.annotation.annotation.Annotation` or str, optional
        :param img_info: ImageInfo object or ImageInfo object converted to dict or path to item info json file for copying to dataset item info directory.
        :type img_info: :class:`~supervisely.api.image_api.ImageInfo` or dict or str, optional
        :returns: None
        :rtype: NoneType
        :raises RuntimeError: if item_name already exists in dataset or item name has unsupported extension

        :Usage Example:

            .. code-block:: python

                import supervisely as sly

                dataset_path = "/home/admin/work/supervisely/projects/lemons_annotated/ds1"
                ds = sly.Dataset(dataset_path, sly.OpenMode.READ)

                img_path = "/home/admin/Pictures/Clouds.jpeg"
                img_np = sly.image.read(img_path)
                img_bytes = sly.image.write_bytes(img_np, "jpeg")
                ds.add_item_raw_bytes("IMG_050.jpeg", img_bytes)
                print(ds.item_exists("IMG_050.jpeg"))
                # Output: True
        """
        if item_raw_bytes is None and ann is None and img_info is None:
            raise RuntimeError("No item_raw_bytes or ann or img_info provided.")

        self._add_item_raw_bytes(item_name, item_raw_bytes)
        self._add_ann_by_type(item_name, ann)
        self._add_item_info(item_name, img_info)

    def get_classes_stats(
        self,
        project_meta: Optional[ProjectMeta] = None,
        return_objects_count: Optional[bool] = True,
        return_figures_count: Optional[bool] = True,
        return_items_count: Optional[bool] = True,
    ):
        """
        Get classes stats for the project.

        :param project_meta: Project meta.
        :type project_meta: :class:`~supervisely.project.project_meta.ProjectMeta`
        :param return_objects_count: Return objects count.
        :type return_objects_count: bool
        :param return_figures_count: Return figures count.
        :type return_figures_count: bool
        :param return_items_count: Return items count.
        :type return_items_count: bool
        :returns: Dictionary with classes stats.
        """
        if project_meta is None:
            project = Project(self.project_dir, OpenMode.READ)
            project_meta = project.meta
        class_items = {}
        class_objects = {}
        class_figures = {}
        for obj_class in project_meta.obj_classes:
            class_items[obj_class.name] = 0
            class_objects[obj_class.name] = 0
            class_figures[obj_class.name] = 0
        for item_name in self:
            item_ann = self.get_ann(item_name, project_meta)
            item_class = {}
            for label in item_ann.labels:
                class_objects[label.obj_class.name] += 1
                item_class[label.obj_class.name] = True
            for obj_class in project_meta.obj_classes:
                if obj_class.name in item_class.keys():
                    class_items[obj_class.name] += 1

        result = {}
        if return_items_count:
            result["items_count"] = class_items
        if return_objects_count:
            result["objects_count"] = class_objects
        if return_figures_count:
            class_figures = class_objects.copy()  # for Images project
            result["figures_count"] = class_figures
        return result

    def _get_empty_annotaion(self, item_name):
        """
        Create empty annotation from given item. Generate exception error if item not found in project
        
        :param item_name: Name of the item.
        :type item_name: str
        :returns: Annotation object
        :rtype: :class:`~supervisely.annotation.annotation.Annotation`
        """
        img_size = sly_image.read(self.get_img_path(item_name)).shape[:2]
        return self.annotation_class(img_size)

    def _add_ann_by_type(self, item_name, ann):
        """
        Add given annotation to dataset annotations dir and to dictionary items: item file name -> annotation file name
        
        :param item_name: Name of the item.
        :type item_name: str
        :param ann: Annotation object, str, dict, None (generate exception error if param type is another)
        :type ann: :class:`~supervisely.annotation.annotation.Annotation` or str or dict or None
        """
        # This is a new-style annotation name, so if there was no image with this name yet, there should not have been
        # an annotation either.
        self._item_to_ann[item_name] = item_name + ANN_EXT
        if ann is None:
            self.set_ann(item_name, self._get_empty_annotaion(item_name))
        elif type(ann) is self.annotation_class:
            self.set_ann(item_name, ann)
        elif type(ann) is str:
            self.set_ann_file(item_name, ann)
        elif type(ann) is dict:
            self.set_ann_dict(item_name, ann)
        else:
            raise TypeError("Unsupported type {!r} for ann argument".format(type(ann)))

    def _add_item_info(self, item_name, item_info=None):
        if item_info is None:
            return

        dst_info_path = self.get_item_info_path(item_name)
        ensure_base_path(dst_info_path)
        if type(item_info) is dict:
            dump_json_file(item_info, dst_info_path, indent=4)
        elif type(item_info) is str and os.path.isfile(item_info):
            shutil.copy(item_info, dst_info_path)
        else:
            # item info named tuple (ImageInfo, VideoInfo, PointcloudInfo, ..)
            dump_json_file(item_info._asdict(), dst_info_path, indent=4)

    async def _add_item_info_async(self, item_name, item_info=None):
        if item_info is None:
            return

        dst_info_path = self.get_item_info_path(item_name)
        ensure_base_path(dst_info_path)
        if type(item_info) is dict:
            dump_json_file(item_info, dst_info_path, indent=4)
        elif type(item_info) is str and os.path.isfile(item_info):
            shutil.copy(item_info, dst_info_path)
        else:
            # item info named tuple (ImageInfo, VideoInfo, PointcloudInfo, ..)
            dump_json_file(item_info._asdict(), dst_info_path, indent=4)

    def _check_add_item_name(self, item_name):
        """
        Generate exception error if item name already exists in dataset or has unsupported extension
        :param item_name: str
        """
        if item_name in self._item_to_ann:
            raise RuntimeError(
                "Item {!r} already exists in dataset {!r}.".format(item_name, self.name)
            )
        if not self._has_valid_ext(item_name):
            raise RuntimeError("Item name {!r} has unsupported extension.".format(item_name))

    def _add_item_raw_bytes(self, item_name, item_raw_bytes):
        """
        Write given binary object to dataset items directory, Generate exception error if item_name already exists in
        dataset or item name has unsupported extension. Make sure we actually received a valid image file, clean it up and fail if not so.
        :param item_name: str
        :param item_raw_bytes: binary object
        """
        if item_raw_bytes is None:
            return

        self._check_add_item_name(item_name)
        item_name = item_name.strip("/")
        dst_img_path = os.path.join(self.item_dir, item_name)
        os.makedirs(os.path.dirname(dst_img_path), exist_ok=True)
        with open(dst_img_path, "wb") as fout:
            fout.write(item_raw_bytes)
        self._validate_added_item_or_die(dst_img_path)

    async def _add_item_raw_bytes_async(self, item_name, item_raw_bytes):
        """
        Write given binary object to dataset items directory, Generate exception error if item_name already exists in
        dataset or item name has unsupported extension. Make sure we actually received a valid image file, clean it up and fail if not so.
        :param item_name: str
        :param item_raw_bytes: binary object
        """
        if item_raw_bytes is None:
            return

        self._check_add_item_name(item_name)
        item_name = item_name.strip("/")
        dst_img_path = os.path.join(self.item_dir, item_name)
        os.makedirs(os.path.dirname(dst_img_path), exist_ok=True)
        async with aiofiles.open(dst_img_path, "wb") as fout:
            await fout.write(item_raw_bytes)

        self._validate_added_item_or_die(dst_img_path)

    async def add_item_raw_bytes_async(
        self,
        item_name: str,
        item_raw_bytes: bytes,
        ann: Optional[Union[Annotation, str]] = None,
        img_info: Optional[Union[ImageInfo, Dict, str]] = None,
    ) -> None:
        """
        Adds given binary object as an image to dataset items directory, and adds given annotation to dataset ann directory.
        If ann is None, creates empty annotation file.

        :param item_name: Item name.
        :type item_name: str
        :param item_raw_bytes: Binary object.
        :type item_raw_bytes: bytes
        :param ann: Annotation object or path to annotation json file.
        :type ann: :class:`~supervisely.annotation.annotation.Annotation` or str, optional
        :param img_info: ImageInfo object or ImageInfo object converted to dict or path to item info json file for copying to dataset item info directory.
        :type img_info: :class:`~supervisely.api.image_api.ImageInfo` or dict or str, optional
        :returns: None
        :rtype: NoneType
        :raises RuntimeError: if item_name already exists in dataset or item name has unsupported extension

        :Usage Example:

            .. code-block:: python

                import supervisely as sly
                from supervisely._utils import run_coroutine

                dataset_path = "/home/admin/work/supervisely/projects/lemons_annotated/ds1"
                ds = sly.Dataset(dataset_path, sly.OpenMode.READ)

                img_path = "/home/admin/Pictures/Clouds.jpeg"
                img_np = sly.image.read(img_path)
                img_bytes = sly.image.write_bytes(img_np, "jpeg")
                coroutine = ds.add_item_raw_bytes_async("IMG_050.jpeg", img_bytes)
                run_coroutine(coroutine)

                print(ds.item_exists("IMG_050.jpeg"))
                # Output: True
        """
        if item_raw_bytes is None and ann is None and img_info is None:
            raise RuntimeError("No item_raw_bytes or ann or img_info provided.")

        await self._add_item_raw_bytes_async(item_name, item_raw_bytes)
        await self._add_ann_by_type_async(item_name, ann)
        self._add_item_info(item_name, img_info)

    def generate_item_path(self, item_name: str) -> str:
        """
        Generates full path to the given item.

        :param item_name: Item name.
        :type item_name: str
        :returns: Full path to the given item
        :rtype: str

        :Usage Example:

            .. code-block:: python

                import supervisely as sly

                dataset_path = "/home/admin/work/supervisely/projects/lemons_annotated/ds1"
                ds = sly.Dataset(dataset_path, sly.OpenMode.READ)

                print(ds.generate_item_path("IMG_0748.jpeg"))
                # Output: '/home/admin/work/supervisely/projects/lemons_annotated/ds1/img/IMG_0748.jpeg'
        """
        # TODO: what the difference between this and ds.get_item_path() ?
        return os.path.join(self.item_dir, item_name)

    def _add_img_np(self, item_name, img):
        """
        Write given image(RGB format(numpy matrix)) to dataset items directory. Generate exception error if item_name
        already exists in dataset or item name has unsupported extension
        :param item_name: str
        :param img: image in RGB format(numpy matrix)
        """
        if img is None:
            return

        self._check_add_item_name(item_name)
        dst_img_path = os.path.join(self.item_dir, item_name)
        sly_image.write(dst_img_path, img)

    def _add_item_file(self, item_name, item_path, _validate_item=True, _use_hardlink=False):
        """
        Add given item file to dataset items directory. Generate exception error if item_name already exists in dataset
        or item name has unsupported extension
        :param item_name: str
        :param item_path: str
        :param _validate_item: bool
        :param _use_hardlink: bool
        """
        if item_path is None:
            return

        self._check_add_item_name(item_name)
        dst_item_path = os.path.join(self.item_dir, item_name)
        if (
            item_path != dst_item_path and item_path is not None
        ):  # used only for agent + api during download project + None to optimize internal usage
            hardlink_done = False
            if _use_hardlink:
                try:
                    os.link(item_path, dst_item_path)
                    hardlink_done = True
                except OSError:
                    pass
            if not hardlink_done:
                copy_file(item_path, dst_item_path)
            if _validate_item:
                self._validate_added_item_or_die(item_path)

    def _validate_added_item_or_die(self, item_path):
        """
        Make sure we actually received a valid image file, clean it up and fail if not so
        :param item_path: str
        """
        # Make sure we actually received a valid image file, clean it up and fail if not so.
        try:
            sly_image.validate_format(item_path)
        except (sly_image.UnsupportedImageFormat, sly_image.ImageReadException):
            os.remove(item_path)
            raise

    async def _validate_added_item_or_die_async(self, item_path):
        """
        Make sure we actually received a valid image file, clean it up and fail if not so
        :param item_path: str
        """
        # Make sure we actually received a valid image file, clean it up and fail if not so.
        try:
            sly_image.validate_format(item_path)
        except (sly_image.UnsupportedImageFormat, sly_image.ImageReadException):
            os.remove(item_path)
            raise

    def set_ann(self, item_name: str, ann: Annotation) -> None:
        """
        Replaces given annotation for given item name to dataset annotations directory in json format.

        :param item_name: Item name.
        :type item_name: str
        :param ann: Annotation object.
        :type ann: :class:`~supervisely.annotation.annotation.Annotation`
        :returns: None
        :rtype: NoneType

        :Usage Example:

            .. code-block:: python

                import supervisely as sly

                dataset_path = "/home/admin/work/supervisely/projects/lemons_annotated/ds1"
                ds = sly.Dataset(dataset_path, sly.OpenMode.READ)

                height, width = 500, 700
                new_ann = sly.Annotation((height, width))
                ds.set_ann("IMG_0748.jpeg", new_ann)
        """
        if type(ann) is not self.annotation_class:
            raise TypeError(
                f"Type of 'ann' should be {self.annotation_class.__name__}, not a {type(ann).__name__}"
            )
        dst_ann_path = self.get_ann_path(item_name)
        dump_json_file(ann.to_json(), dst_ann_path, indent=4)

    def set_ann_file(self, item_name: str, ann_path: str) -> None:
        """
        Replaces given annotation json file for given item name to dataset annotations directory in json format.

        :param item_name: Item Name.
        :type item_name: str
        :param ann_path: Path to the Annotation json file.
        :type ann_path: str
        :returns: None
        :rtype: NoneType
        :raises RuntimeError: if ann_path is not str

        :Usage Example:

            .. code-block:: python

                import supervisely as sly

                dataset_path = "/home/admin/work/supervisely/projects/lemons_annotated/ds1"
                ds = sly.Dataset(dataset_path, sly.OpenMode.READ)

                new_ann = "/home/admin/work/supervisely/projects/kiwi_annotated/ds1/ann/IMG_1812.jpeg.json"
                ds.set_ann_file("IMG_1812.jpeg", new_ann)
        """
        if type(ann_path) is not str:
            raise TypeError("Annotation path should be a string, not a {}".format(type(ann_path)))
        dst_ann_path = self.get_ann_path(item_name)
        copy_file(ann_path, dst_ann_path)

    def set_ann_dict(self, item_name: str, ann: Dict) -> None:
        """
        Replaces given annotation json for given item name to dataset annotations directory in json format.

        :param item_name: Item name.
        :type item_name: str
        :param ann: Annotation as a dict in json format.
        :type ann: dict
        :returns: None
        :rtype: NoneType
        :raises RuntimeError: if ann_path is not str

        :Usage Example:

            .. code-block:: python

                import supervisely as sly

                dataset_path = "/home/admin/work/supervisely/projects/lemons_annotated/ds1"
                ds = sly.Dataset(dataset_path, sly.OpenMode.READ)

                new_ann_json = {
                    "description":"",
                    "size":{"height":500, "width":700},
                    "tags":[],
                    "objects":[],
                    "customBigData":{}
                }

                ds.set_ann_dict("IMG_8888.jpeg", new_ann_json)
        """
        if type(ann) is not dict:
            raise TypeError("Ann should be a dict, not a {}".format(type(ann)))
        dst_ann_path = self.get_ann_path(item_name)
        os.makedirs(os.path.dirname(dst_ann_path), exist_ok=True)
        dump_json_file(ann, dst_ann_path, indent=4)

    def get_item_paths(self, item_name: str) -> ItemPaths:
        """
        Generates :class:`~supervisely.project.project.ItemPaths` object with paths to item and annotation directories for item with given name.

        :param item_name: Item name.
        :type item_name: str
        :returns: ItemPaths object
        :rtype: :class:`~supervisely.project.project.ItemPaths`

        :Usage Example:

            .. code-block:: python

                import supervisely as sly

                dataset_path = "/home/admin/work/supervisely/projects/lemons_annotated/ds1"
                ds = sly.Dataset(dataset_path, sly.OpenMode.READ)

                img_path, ann_path = dataset.get_item_paths("IMG_0748.jpeg")
                print("img_path:", img_path)
                print("ann_path:", ann_path)
                # Output:
                # img_path: /home/admin/work/supervisely/projects/lemons_annotated/ds1/img/IMG_0748.jpeg
                # ann_path: /home/admin/work/supervisely/projects/lemons_annotated/ds1/ann/IMG_0748.jpeg.json
        """
        return ItemPaths(
            img_path=self.get_item_path(item_name),
            ann_path=self.get_ann_path(item_name),
        )

    def __len__(self):
        return len(self._item_to_ann)

    def __next__(self):
        for item_name in self._item_to_ann.keys():
            yield item_name

    def __iter__(self):
        return next(self)

    def items(self) -> Generator[Tuple[str, str, str]]:
        """
        This method is used to iterate over dataset items, receiving item name, path to image and path to annotation
        json file. It is useful when you need to iterate over dataset items and get paths to images and annotations.

        :returns: Generator object, that yields tuple of item name, path to image and path to annotation json file.
        :rtype: Generator[Tuple[str]]

        :Usage Example:

            .. code-block:: python

                import supervisely as sly

                input = "path/to/local/directory"
                # Creating Supervisely project from local directory.
                project = sly.Project(input, sly.OpenMode.READ)

                for dataset in project.datasets:
                    for item_name, image_path, ann_path in dataset.items():
                        print(f"Item '{item_name}': image='{image_path}', ann='{ann_path}'")
        """
        for item_name in self._item_to_ann.keys():
            img_path, ann_path = self.get_item_paths(item_name)
            yield item_name, img_path, ann_path

    def delete_item(self, item_name: str) -> bool:
        """
        Delete image, image info and annotation from :class:`~supervisely.project.project.Dataset`.

        :param item_name: Item name.
        :type item_name: str
        :returns: True if item was successfully deleted, False if item wasn't found in dataset.
        :rtype: bool

        :Usage Example:

            .. code-block:: python

                import supervisely as sly

                dataset_path = "/home/admin/work/supervisely/projects/lemons_annotated/ds1"
                ds = sly.Dataset(dataset_path, sly.OpenMode.READ)

                print(dataset.delete_item("IMG_0748"))
                # Output: False

                print(dataset.delete_item("IMG_0748.jpeg"))
                # Output: True
        """
        if self.item_exists(item_name):
            data_path, ann_path = self.get_item_paths(item_name)
            item_info_path = self.get_item_info_path(item_name)
            silent_remove(data_path)
            silent_remove(ann_path)
            silent_remove(item_info_path)
            self._item_to_ann.pop(item_name)
            return True
        return False

    @staticmethod
    def get_url(project_id: int, dataset_id: int) -> str:
        """
        Get URL to dataset items list in Supervisely.

        :param project_id: Project ID in Supervisely.
        :type project_id: int
        :param dataset_id: Dataset ID in Supervisely.
        :type dataset_id: int
        :returns: URL to dataset items list.
        :rtype: str

        :Usage Example:

            .. code-block:: python

                from supervisely import Dataset

                project_id = 10093
                dataset_id = 45330
                ds_items_link = Dataset.get_url(project_id, dataset_id)

                print(ds_items_link)
                # Output: "/projects/10093/datasets/45330"
        """
        res = f"/projects/{project_id}/datasets/{dataset_id}"
        if is_development():
            res = abs_url(res)
        return res

    async def set_ann_file_async(self, item_name: str, ann_path: str) -> None:
        """
        Replaces given annotation json file for given item name to dataset annotations directory in json format.

        :param item_name: Item Name.
        :type item_name: str
        :param ann_path: Path to the Annotation json file.
        :type ann_path: str
        :returns: None
        :rtype: NoneType
        :raises RuntimeError: if ann_path is not str

        :Usage Example:

            .. code-block:: python

                import supervisely as sly
                from supervisely._utils import run_coroutine

                dataset_path = "/home/admin/work/supervisely/projects/lemons_annotated/ds1"
                ds = sly.Dataset(dataset_path, sly.OpenMode.READ)
                new_ann = "/home/admin/work/supervisely/projects/kiwi_annotated/ds1/ann/IMG_1812.jpeg.json"

                coroutine = ds.set_ann_file_async("IMG_1812.jpeg", new_ann)
                run_coroutine(coroutine)
        """
        if type(ann_path) is not str:
            raise TypeError("Annotation path should be a string, not a {}".format(type(ann_path)))
        dst_ann_path = self.get_ann_path(item_name)
        await copy_file_async(ann_path, dst_ann_path)

    async def set_ann_dict_async(self, item_name: str, ann: Dict) -> None:
        """
        Replaces given annotation json for given item name to dataset annotations directory in json format.

        :param item_name: Item name.
        :type item_name: str
        :param ann: Annotation as a dict in json format.
        :type ann: dict
        :returns: None
        :rtype: NoneType
        :raises RuntimeError: if ann_path is not str

        :Usage Example:

            .. code-block:: python

                import supervisely as sly
                from supervisely._utils import run_coroutine

                dataset_path = "/home/admin/work/supervisely/projects/lemons_annotated/ds1"
                ds = sly.Dataset(dataset_path, sly.OpenMode.READ)

                new_ann_json = {
                    "description":"",
                    "size":{"height":500, "width":700},
                    "tags":[],
                    "objects":[],
                    "customBigData":{}
                }

                coroutine = ds.set_ann_dict_async("IMG_8888.jpeg", new_ann_json)
                run_coroutine(coroutine)
        """
        if type(ann) is not dict:
            raise TypeError("Ann should be a dict, not a {}".format(type(ann)))
        dst_ann_path = self.get_ann_path(item_name)
        os.makedirs(os.path.dirname(dst_ann_path), exist_ok=True)
        await dump_json_file_async(ann, dst_ann_path, indent=4)

    async def set_ann_async(self, item_name: str, ann: Annotation) -> None:
        """
        Replaces given annotation for given item name to dataset annotations directory in json format.

        :param item_name: Item name.
        :type item_name: str
        :param ann: Annotation object.
        :type ann: :class:`~supervisely.annotation.annotation.Annotation`
        :returns: None
        :rtype: NoneType

        :Usage Example:

            .. code-block:: python

                import supervisely as sly
                from supervisely._utils import run_coroutine

                dataset_path = "/home/admin/work/supervisely/projects/lemons_annotated/ds1"
                ds = sly.Dataset(dataset_path, sly.OpenMode.READ)

                height, width = 500, 700
                new_ann = sly.Annotation((height, width))

                coroutine = ds.set_ann_async("IMG_0748.jpeg", new_ann)
                run_coroutine(coroutine)
        """
        if type(ann) is not self.annotation_class:
            raise TypeError(
                f"Type of 'ann' should be {self.annotation_class.__name__}, not a {type(ann).__name__}"
            )
        dst_ann_path = self.get_ann_path(item_name)
        await dump_json_file_async(ann.to_json(), dst_ann_path, indent=4)

    async def _add_ann_by_type_async(self, item_name, ann):
        """
        Add given annotation to dataset annotations dir and to dictionary items: item file name -> annotation file name
        
        :param item_name: Name of the item.
        :type item_name: str
        :param ann: Annotation object, str, dict, None (generate exception error if param type is another)
        :type ann: :class:`~supervisely.annotation.annotation.Annotation` or str or dict or None
        """
        # This is a new-style annotation name, so if there was no image with this name yet, there should not have been
        # an annotation either.
        self._item_to_ann[item_name] = item_name + ANN_EXT
        if ann is None:
            await self.set_ann_async(item_name, self._get_empty_annotaion(item_name))
        elif type(ann) is self.annotation_class:
            await self.set_ann_async(item_name, ann)
        elif type(ann) is str:
            await self.set_ann_file_async(item_name, ann)
        elif type(ann) is dict:
            await self.set_ann_dict_async(item_name, ann)
        else:
            raise TypeError("Unsupported type {!r} for ann argument".format(type(ann)))

    async def _add_item_file_async(
        self, item_name, item_path, _validate_item=True, _use_hardlink=False
    ):
        """
        Add given item file to dataset items directory. Generate exception error if item_name already exists in dataset
        or item name has unsupported extension
        
        :param item_name: Name of the item.
        :type item_name: str
        :param item_path: Path to the item.
        :type item_path: str
        :param _validate_item: Checks input files format.
        :type _validate_item: bool
        :param _use_hardlink: If True creates a hardlink pointing to src named dst, otherwise don't.
        :type _use_hardlink: bool
        """
        if item_path is None:
            return

        self._check_add_item_name(item_name)
        dst_item_path = os.path.join(self.item_dir, item_name)
        if (
            item_path != dst_item_path and item_path is not None
        ):  # used only for agent + api during download project + None to optimize internal usage
            hardlink_done = False
            if _use_hardlink:
                try:
                    loop = get_or_create_event_loop()
                    await loop.run_in_executor(None, os.link, item_path, dst_item_path)
                    hardlink_done = True
                except OSError:
                    pass
            if not hardlink_done:
                await copy_file_async(item_path, dst_item_path)
            if _validate_item:
                await self._validate_added_item_or_die_async(item_path)

    async def add_item_file_async(
        self,
        item_name: str,
        item_path: str,
        ann: Optional[Union[Annotation, str]] = None,
        _validate_item: Optional[bool] = True,
        _use_hardlink: Optional[bool] = False,
        item_info: Optional[Union[ImageInfo, Dict, str]] = None,
        img_info: Optional[Union[ImageInfo, Dict, str]] = None,
    ) -> None:
        """
        Adds given item file to dataset items directory, and adds given annotation to dataset annotations directory.
        If ann is None, creates empty annotation file.

        :param item_name: Item name.
        :type item_name: str
        :param item_path: Path to the item.
        :type item_path: str
        :param ann: Annotation object or path to annotation json file.
        :type ann: :class:`~supervisely.annotation.annotation.Annotation` or str, optional
        :param _validate_item: Checks input files format.
        :type _validate_item: bool, optional
        :param _use_hardlink: If True creates a hardlink pointing to src named dst, otherwise don't.
        :type _use_hardlink: bool, optional
        :param item_info: ImageInfo object or ImageInfo object converted to dict or path to item info json file for copying to dataset item info directory.
        :type item_info: :class:`~supervisely.api.image_api.ImageInfo` or dict or str, optional
        :param img_info: Deprecated version of item_info parameter. Can be removed in future versions.
        :type img_info: :class:`~supervisely.api.image_api.ImageInfo` or dict or str, optional
        :returns: None
        :rtype: NoneType
        :raises RuntimeError: if item_name already exists in dataset or item name has unsupported extension.

        :Usage Example:

            .. code-block:: python

                import supervisely as sly

                dataset_path = "/home/admin/work/supervisely/projects/lemons_annotated/ds1"
                ds = sly.Dataset(dataset_path, sly.OpenMode.READ)

                ann = "/home/admin/work/supervisely/projects/lemons_annotated/ds1/ann/IMG_8888.jpeg.json"
                loop = sly.utils.get_or_create_event_loop()
                loop.run_until_complete(
                    ds.add_item_file_async("IMG_8888.jpeg", "/home/admin/work/supervisely/projects/lemons_annotated/ds1/img/IMG_8888.jpeg", ann=ann)
                )
                print(ds.item_exists("IMG_8888.jpeg"))
                # Output: True
        """
        # item_path is None when image is cached
        if item_path is None and ann is None and img_info is None:
            raise RuntimeError("No item_path or ann or img_info provided.")

        if item_info is not None and img_info is not None:
            raise RuntimeError(
                "At least one parameter of two (item_info and img_info) must be None."
            )

        if img_info is not None:
            logger.warning(
                "img_info parameter of add_item_file() method is deprecated and can be removed in future versions. Use item_info parameter instead."
            )
            item_info = img_info

        await self._add_item_file_async(
            item_name,
            item_path,
            _validate_item=_validate_item,
            _use_hardlink=_use_hardlink,
        )
        await self._add_ann_by_type_async(item_name, ann)
        await self._add_item_info_async(item_name, item_info)

    def to_coco(
        self,
        meta: ProjectMeta,
        return_type: Literal["path", "dict"] = "path",
        dest_dir: Optional[str] = None,
        copy_images: bool = False,
        with_captions=False,
        log_progress: bool = False,
        progress_cb: Optional[Callable] = None,
    ) -> Tuple[Dict, Union[None, Dict]]:
        """
        Convert Supervisely dataset to COCO format.

        Note:   Depending on the `return_type` and `with_captions` parameters, the function returns different values.
                If `return_type` is "path", the COCO annotation files will be saved to the disk.
                If `return_type` is "dict", the function returns COCO dataset in dictionary format.
                If `with_captions` is True, the function returns Tuple (instances and captions).

        :param meta: Project meta information.
        :type meta: :class:`~supervisely.project.project_meta.ProjectMeta`
        :param return_type: Return type (`path` or `dict`).
        :type return_type: str, optional
        :param dest_dir: Path to save COCO dataset.
        :type dest_dir: str, optional
        :param copy_images: If True, copies images to the COCO dataset directory.
        :type copy_images: bool, optional
        :param with_captions: If True, returns captions
        :type with_captions: bool, optional
        :param log_progress: If True, log progress.
        :type log_progress: str, optional
        :param progress_cb: Progress callback.
        :type progress_cb: :class:`Callable`, optional
        :returns: COCO dataset in dictionary format.
        :rtype: dict

        :Usage Example:

            .. code-block:: python

                import supervisely as sly

                project_path = "/home/admin/work/supervisely/projects/lemons_annotated"
                project = sly.Project(project_path, sly.OpenMode.READ)

                for ds in project.datasets:
                    dest_dir = "/home/admin/work/supervisely/projects/lemons_annotated/ds1"
                    coco: Tuple[Dict, Dict] = ds.to_coco(project.meta, dest_dir=dest_dir)
        """

        from supervisely.convert import dataset_to_coco

        return dataset_to_coco(
            self,
            meta=meta,
            return_type=return_type,
            dest_dir=dest_dir,
            copy_images=copy_images,
            with_captions=with_captions,
            log_progress=log_progress,
            progress_cb=progress_cb,
        )

    def to_yolo(
        self,
        meta: ProjectMeta,
        dest_dir: Optional[str] = None,
        task_type: Literal["detect", "segment", "pose"] = "detect",
        log_progress: bool = False,
        progress_cb: Optional[Callable] = None,
        is_val: Optional[bool] = None,
        disabled_keypoints: Union[str, Dict[str, str]] = "include",
    ):
        """
        Convert Supervisely dataset to YOLO format.

        :param meta: Project meta information.
        :type meta: :class:`~supervisely.project.project_meta.ProjectMeta`
        :param dest_dir: Path to save YOLO dataset.
        :type dest_dir: str, optional
        :param task_type: Task type.
        :type task_type: str, optional
        :param log_progress: If True, log progress.
        :type log_progress: str, optional
        :param progress_cb: Progress callback.
        :type progress_cb: :class:`Callable`, optional
        :param is_val: If True, the dataset is a validation dataset.
        :type is_val: bool, optional
        :param disabled_keypoints: How disabled graph nodes are exported, for the "pose" task
                                   type. Either "include" (labelled but not visible, trained)
                                   or "ignore" (not labelled, skipped), or a dict mapping a
                                   class name to one of them. Classes missing from the dict
                                   use "include". Ignored for other task types.
        :type disabled_keypoints: str or dict, optional
        :returns: YOLO dataset in dictionary format.
        :rtype: dict

        :Usage Example:

            .. code-block:: python

                import supervisely as sly

                project_path = "/home/admin/work/supervisely/projects/lemons_annotated"
                project = sly.Project(project_path, sly.OpenMode.READ)

                for ds in project.datasets:
                    dest_dir = "/home/admin/work/supervisely/projects/lemons_annotated/ds1"
                    ds.to_yolo(project.meta, dest_dir=dest_dir)
        """

        from supervisely.convert import dataset_to_yolo

        return dataset_to_yolo(
            self,
            meta=meta,
            dest_dir=dest_dir,
            task_type=task_type,
            log_progress=log_progress,
            progress_cb=progress_cb,
            is_val=is_val,
            disabled_keypoints=disabled_keypoints,
        )

    def to_pascal_voc(
        self,
        meta: ProjectMeta,
        dest_dir: Optional[str] = None,
        train_val_split_coef: float = 0.8,
        log_progress: bool = False,
        progress_cb: Optional[Union[Callable, tqdm]] = None,
    ) -> Tuple[Dict, Union[None, Dict]]:
        """
        Convert Supervisely dataset to Pascal VOC format.

        :param meta: Project meta information.
        :type meta: :class:`~supervisely.project.project_meta.ProjectMeta`
        :param dest_dir: Destination directory.
        :type dest_dir: str, optional
        :param train_val_split_coef: Coefficient for splitting images into train and validation sets.
        :type train_val_split_coef: float, optional
        :param log_progress: If True, log progress.
        :type log_progress: str, optional
        :param progress_cb: Progress callback.
        :type progress_cb: :class:`Callable`, optional
        :returns: None
        :rtype: NoneType

        :Usage Example:

            .. code-block:: python

                import supervisely as sly

                project_path = "/home/admin/work/supervisely/projects/lemons_annotated"
                project = sly.Project(project_path, sly.OpenMode.READ)

                for ds in project.datasets:
                    dest_dir = "/home/admin/work/supervisely/projects/lemons_annotated/ds1"
                    ds.to_pascal_voc(project.meta, dest_dir=dest_dir)
        """
        from supervisely.convert import dataset_to_pascal_voc

        dataset_to_pascal_voc(
            self,
            meta=meta,
            dest_dir=dest_dir,
            train_val_split_coef=train_val_split_coef,
            log_progress=log_progress,
            progress_cb=progress_cb,
        )

    def get_blob_img_bytes(self, image_name: str) -> bytes:
        """
        Get image bytes from blob file.

        :param image_name: Image name with extension.
        :type image_name: str
        :returns: Bytes of the image.
        :rtype: bytes

        :Usage Example:

            .. code-block:: python

                import supervisely as sly

                dataset_path = "/path/to/project/lemons_annotated/ds1"
                dataset = sly.Dataset(dataset_path, sly.OpenMode.READ)
                image_name = "IMG_0748.jpeg"

                img_bytes = dataset.get_blob_img_bytes(image_name)
        """

        if self.project_dir is None:
            raise RuntimeError("Project directory is not set. Cannot get blob image bytes.")

        blob_image_info = None

        for offset in self.blob_offsets:
            for batch in BlobImageInfo.load_from_pickle_generator(offset):
                for file in batch:
                    if file.name == image_name:
                        blob_image_info = file
                        blob_file_name = removesuffix(Path(offset).name, OFFSETS_PKL_SUFFIX)
                        break
        if blob_image_info is None:
            logger.debug(
                f"Image '{image_name}' not found in blob offsets. "
                f"Make sure that the image is stored in the blob file."
            )
            return None

        blob_file_path = os.path.join(self.project_dir, self.blob_dir_name, blob_file_name + ".tar")
        if file_exists(blob_file_path):
            with open(blob_file_path, "rb") as f:
                f.seek(blob_image_info.offset_start)
                img_bytes = f.read(blob_image_info.offset_end - blob_image_info.offset_start)
        else:
            logger.debug(
                f"Blob file '{blob_file_path}' not found. "
                f"Make sure that the blob file exists in the specified directory."
            )
            img_bytes = None
        return img_bytes

    def get_blob_img_np(self, image_name: str) -> np.ndarray:
        """
        Get image as numpy array from blob file.

        :param image_name: Image name with extension.
        :type image_name: str
        :returns: Numpy array of the image.
        :rtype: :class:`numpy.ndarray`

        :Usage Example:

            .. code-block:: python

                import supervisely as sly

                dataset_path = "/path/to/project/lemons_annotated/ds1"
                dataset = sly.Dataset(dataset_path, sly.OpenMode.READ)
                image_name = "IMG_0748.jpeg"
                img_np = dataset.get_blob_img_np(image_name)
        """
        img_bytes = self.get_blob_img_bytes(image_name)
        if img_bytes is None:
            return None
        return sly_image.read_bytes(img_bytes)


class Project:
    """
    A local Supervisely project directory that contains one or more datasets.

    Provides access to project metadata and a collection of datasets on disk.
    """
    dataset_class = Dataset
    blob_dir_name = "blob"

    class DatasetDict(KeyIndexedCollection):
        """
        :class:`~supervisely.project.project.Dataset` collection of :class:`~supervisely.project.project.Project`.
        """

        item_type = Dataset

        def __next__(self):
            for dataset in self.items():
                yield dataset

        def items(self) -> List[KeyObject]:
            return sorted(self._collection.values(), key=lambda x: x.parents)

    def __init__(
        self,
        directory: str,
        mode: Optional[OpenMode] = None,
        project_id: Optional[int] = None,
        api: Optional[sly.Api] = None,
    ):
        """
        Project is a parent directory for dataset. Project object is immutable.

        :param directory: Path to project directory.
        :type directory: str
        :param mode: Determines working mode for the given project.
        :type mode: :class:`~supervisely.project.project.OpenMode`

        :Usage Example:

            .. code-block:: python

                import supervisely as sly

                project_path = "/home/admin/work/supervisely/projects/lemons_annotated"
                project = sly.Project(project_path, sly.OpenMode.READ)
        """
        if project_id is not None:
            raise NotImplementedError(
                "Opening project from the API is not implemented yet. Please use local mode "
                "by providing directory and mode parameters. "
                "This feature will be implemented later."
            )
        if mode is None and project_id is None:
            raise ValueError("One of the parameters 'mode' or 'project_id' should be set.")
        if type(mode) is not OpenMode and mode is not None:
            raise TypeError(
                "Argument 'mode' has type {!r}. Correct type is OpenMode".format(type(mode))
            )
        if project_id is not None and api is None:
            raise ValueError("Parameter 'api' should be set if 'project_id' is set.")

        parent_dir, name = Project._parse_path(directory)
        self._parent_dir = parent_dir
        self._blob_dir = os.path.join(directory, self.blob_dir_name)
        self._api = api
        self.project_id = project_id

        if project_id is not None:
            self._info = api.project.get_info_by_id(project_id)
            self._name = self._info.name
        else:
            self._info = None
            self._name = name
        self._datasets = Project.DatasetDict()  # ds_name -> dataset object
        self._meta = None
        self._blob_files = []
        if project_id is not None:
            self._read_api()
        elif mode is OpenMode.READ:
            self._read()
        else:
            self._create()

    @staticmethod
    def get_url(id: int) -> str:
        """
        Get URL to datasets list in Supervisely.

        :param id: Project ID in Supervisely.
        :type id: int
        :returns: URL to datasets list.
        :rtype: str

        :Usage Example:

            .. code-block:: python

                from supervisely import Project

                project_id = 10093
                datasets_link = Project.get_url(project_id)

                print(datasets_link)
                # Output: "/projects/10093/datasets"
        """
        res = f"/projects/{id}/datasets"
        if is_development():
            res = abs_url(res)
        return res

    @property
    def parent_dir(self) -> str:
        """
        Project parent directory.

        :returns: Path to project parent directory
        :rtype: str

        :Usage Example:

            .. code-block:: python

                import supervisely as sly

                project = sly.Project("/home/admin/work/supervisely/projects/lemons_annotated", sly.OpenMode.READ)
                print(project.parent_dir)
                # Output: '/home/admin/work/supervisely/projects'
        """
        return self._parent_dir

    @property
    def blob_dir(self) -> str:
        """
        Directory for project blobs.
        Blobs are .tar files with images. Used for fast data transfer.

        :returns: Path to project blob directory
        :rtype: str

        :Usage Example:

            .. code-block:: python

                import supervisely as sly

                project = sly.Project("/home/admin/work/supervisely/projects/lemons_annotated", sly.OpenMode.READ)
                print(project.blob_dir)
                # Output: '/home/admin/work/supervisely/projects/lemons_annotated/blob'
        """
        return self._blob_dir

    @property
    def name(self) -> str:
        """
        Project name.

        :returns: Project name.
        :rtype: str

        :Usage Example:

            .. code-block:: python

                import supervisely as sly

                project = sly.Project("/home/admin/work/supervisely/projects/lemons_annotated", sly.OpenMode.READ)
                print(project.name)
                # Output: 'lemons_annotated'
        """
        return self._name

    @property
    def type(self) -> str:
        """
        Project type.

        :returns: Project type.
        :rtype: str

        :Usage Example:

            .. code-block:: python

                import supervisely as sly

                project = sly.Project("/home/admin/work/supervisely/projects/lemons_annotated", sly.OpenMode.READ)
                print(project.type)
                # Output: 'images'
        """
        return ProjectType.IMAGES.value

    @property
    def datasets(self) -> Project.DatasetDict:
        """
        Project datasets.

        :returns: Datasets
        :rtype: :class:`~supervisely.project.project.Project.DatasetDict`

        :Usage Example:

            .. code-block:: python

                import supervisely as sly

                project = sly.Project("/home/admin/work/supervisely/projects/lemons_annotated", sly.OpenMode.READ)
                for dataset in project.datasets:
                    print(dataset.name)

                # Output: ds1
                #         ds2
        """

        return self._datasets

    @property
    def meta(self) -> ProjectMeta:
        """
        Project meta.

        :returns: Project meta.
        :rtype: :class:`~supervisely.project.project_meta.ProjectMeta`

        :Usage Example:

            .. code-block:: python

                import supervisely as sly

                project = sly.Project("/home/admin/work/supervisely/projects/lemons_annotated", sly.OpenMode.READ)
                print(project.meta)
                # Output:
                # +-------+--------+----------------+--------+
                # |  Name | Shape  |     Color      | Hotkey |
                # +-------+--------+----------------+--------+
                # |  kiwi | Bitmap |  [255, 0, 0]   |        |
                # | lemon | Bitmap | [81, 198, 170] |        |
                # +-------+--------+----------------+--------+
                # Tags
                # +------+------------+-----------------+--------+---------------+--------------------+
                # | Name | Value type | Possible values | Hotkey | Applicable to | Applicable classes |
                # +------+------------+-----------------+--------+---------------+--------------------+
        """
        return self._meta

    @property
    def directory(self) -> str:
        """
        Path to the project directory.

        :returns: Path to the project directory
        :rtype: str

        :Usage Example:

            .. code-block:: python

                import supervisely as sly

                project = sly.Project("/home/admin/work/supervisely/projects/lemons_annotated", sly.OpenMode.READ)
                print(project.directory)
                # Output: '/home/admin/work/supervisely/projects/lemons_annotated'
        """
        return os.path.join(self.parent_dir, self.name)

    @property
    def total_items(self) -> int:
        """
        Total number of items in project.

        :returns: Total number of items in project
        :rtype: int

        :Usage Example:

            .. code-block:: python

                import supervisely as sly

                project = sly.Project("/home/admin/work/supervisely/projects/lemons_annotated", sly.OpenMode.READ)
                print(project.total_items)
                # Output: 12
        """
        return sum(len(ds) for ds in self._datasets)

    @property
    def blob_files(self) -> List[str]:
        """
        List of blob files.

        :returns: List of blob files
        :rtype: list

        :Usage Example:

            .. code-block:: python

                import supervisely as sly

                project = sly.Project("/home/admin/work/supervisely/projects/lemons_annotated", sly.OpenMode.READ)
                print(project.blob_files)
                # Output: []
        """
        return self._blob_files

    @blob_files.setter
    def blob_files(self, blob_files: List[str]) -> None:
        """
        Sets blob files to the project.

        :param blob_files: List of blob files.
        :type
        :returns: None
        :rtype: NoneType

        :Usage Example:

            .. code-block:: python

                import supervisely as sly

                project = sly.Project("/home/admin/work/supervisely/projects/lemons_annotated", sly.OpenMode.READ)
                project.blob_files = ["blob_file.tar"]
        """
        self._blob_files = blob_files

    def add_blob_file(self, file_name: str) -> None:
        """
        Adds blob file to the project.

        :param file_name: File name.
        :type file_name: str
        :returns: None
        :rtype: NoneType

        :Usage Example:

            .. code-block:: python

                import supervisely as sly

                project = sly.Project("/home/admin/work/supervisely/projects/lemons_annotated", sly.OpenMode.READ)
                project.add_blob_file("blob_file.tar")
        """
        self._blob_files.append(file_name)

    def get_classes_stats(
        self,
        dataset_names: Optional[List[str]] = None,
        return_objects_count: Optional[bool] = True,
        return_figures_count: Optional[bool] = True,
        return_items_count: Optional[bool] = True,
    ):
        """
        Get classes stats for the project.

        :param dataset_names: List of dataset names.
        :type dataset_names: List[str]
        :param return_objects_count: Return objects count.
        :type return_objects_count: bool
        :param return_figures_count: Return figures count.
        :type return_figures_count: bool
        :param return_items_count: Return items count.
        :type return_items_count: bool
        :returns: Dictionary with classes stats.
        :rtype: dict

        :Usage Example:

            .. code-block:: python

                import supervisely as sly

                project = sly.Project("/home/admin/work/supervisely/projects/lemons_annotated", sly.OpenMode.READ)
                classes_stats = project.get_classes_stats()
                print(classes_stats)
                # Output:
                # {
                #     "images": {
                #         "apple": 10,
                #         "banana": 20,
                #     },
                #     "labels": {
                #         "apple": 10,
                #         "banana": 20,
                #     },
                # }
        """
        result = {}
        for ds in self.datasets:
            ds: Dataset
            if dataset_names is not None and ds.name not in dataset_names:
                continue
            ds_stats = ds.get_classes_stats(
                self.meta,
                return_objects_count,
                return_figures_count,
                return_items_count,
            )
            for stat_name, classes_stats in ds_stats.items():
                if stat_name not in result.keys():
                    result[stat_name] = {}
                for class_name, class_count in classes_stats.items():
                    if class_name not in result[stat_name].keys():
                        result[stat_name][class_name] = 0
                    result[stat_name][class_name] += class_count

        return result

    def _get_project_meta_path(self):
        """
        :returns: str (path to project meta file(meta.json))
        """
        return os.path.join(self.directory, "meta.json")

    def _read(self):
        meta_json = load_json_file(self._get_project_meta_path())
        self._meta = ProjectMeta.from_json(meta_json)
        if dir_exists(self.blob_dir):
            self.blob_files = [Path(file).name for file in list_files(self.blob_dir)]
        else:
            self.blob_files = []

        ignore_dirs = self.dataset_class.ignorable_dirs()  # dir names that can not be datasets

        ignore_content_dirs = ignore_dirs.copy()  # dir names which can not contain datasets
        ignore_content_dirs.pop(ignore_content_dirs.index(self.dataset_class.datasets_dir()))

        possible_datasets = subdirs_tree(self.directory, ignore_dirs, ignore_content_dirs)

        for ds_name in possible_datasets:
            parents = ds_name.split(os.path.sep)
            parents = [p for p in parents if p != self.dataset_class.datasets_dir()]
            if len(parents) > 1:
                parents.pop(-1)
            else:
                parents = None
            try:
                current_dataset = self.dataset_class(
                    os.path.join(self.directory, ds_name),
                    OpenMode.READ,
                    parents=parents,
                )
                if current_dataset.name not in self._datasets._collection:
                    self._datasets = self._datasets.add(current_dataset)
                else:
                    logger.debug(
                        f"Dataset '{current_dataset.name}' already exists in project '{self.name}'. Skip adding to collection."
                    )
            except Exception as ex:
                logger.warning(ex)

        if self.total_items == 0:
            raise RuntimeError("Project is empty")

    def _read_api(self):
        self._meta = ProjectMeta.from_json(self._api.project.get_meta(self.project_id))
        for parents, dataset_info in self._api.dataset.tree(self.project_id):
            relative_path = self.dataset_class._get_dataset_path(dataset_info.name, parents)
            dataset_path = os.path.join(self.directory, relative_path)
            current_dataset = self.dataset_class(
                dataset_path, parents=parents, dataset_id=dataset_info.id, api=self._api
            )
            self._datasets = self._datasets.add(current_dataset)

    def _create(self):
        if dir_exists(self.directory):
            if len(list_files_recursively(self.directory)) > 0:
                raise RuntimeError(
                    "Cannot create new project {!r}. Directory {!r} already exists and is not empty".format(
                        self.name, self.directory
                    )
                )
        else:
            mkdir(self.directory)
        self.set_meta(ProjectMeta())
        self.blob_files = []

    def validate(self):
        # @TODO: remove?
        pass

    def set_meta(self, new_meta: ProjectMeta) -> None:
        """
        Saves given project meta to project directory in json format.

        :param new_meta: Project meta.
        :type new_meta: :class:`~supervisely.project.project_meta.ProjectMeta`
        :returns: None
        :rtype: NoneType

        :Usage Example:

            .. code-block:: python

                import supervisely as sly

                proj_lemons = sly.Project("/home/admin/work/supervisely/projects/lemons_annotated", sly.OpenMode.READ)
                proj_kiwi = sly.Project("/home/admin/work/supervisely/projects/kiwi_annotated", sly.OpenMode.READ)

                proj_lemons.set_meta(proj_kiwi.meta)

                print(project.proj_lemons)
                # Output:
                # +-------+--------+----------------+--------+
                # |  Name | Shape  |     Color      | Hotkey |
                # +-------+--------+----------------+--------+
                # |  kiwi | Bitmap |  [255, 0, 0]   |        |
                # +-------+--------+----------------+--------+
        """
        self._meta = new_meta
        dump_json_file(self.meta.to_json(), self._get_project_meta_path(), indent=4)

    def __iter__(self):
        return next(self)

    def __next__(self):
        for dataset in self._datasets:
            yield dataset

    def create_dataset(self, ds_name: str, ds_path: Optional[str] = None) -> Dataset:
        """
        Creates a subdirectory with given name and all intermediate subdirectories for items and annotations in project directory, and also adds created dataset
        to the collection of all datasets in the project.

        :param ds_name: Dataset name.
        :type ds_name: str
        :returns: Dataset.
        :rtype: :class:`~supervisely.project.project.Dataset`

        :Usage Example:

            .. code-block:: python

                import supervisely as sly

                project = sly.Project("/home/admin/work/supervisely/projects/lemons_annotated", sly.OpenMode.READ)

                for dataset in project.datasets:
                    print(dataset.name)

                # Output: ds1
                #         ds2

                project.create_dataset("ds3")
                for dataset in project.datasets:
                    print(dataset.name)

                # Output: ds1
                #         ds2
                #         ds3
        """
        if ds_path is None:
            ds_path = os.path.join(self.directory, ds_name)
        else:
            ds_path = os.path.join(self.directory, ds_path)

        ds = self.dataset_class(ds_path, OpenMode.CREATE)
        self._datasets = self._datasets.add(ds)
        return ds

    def copy_data(
        self,
        dst_directory: str,
        dst_name: Optional[str] = None,
        _validate_item: Optional[bool] = True,
        _use_hardlink: Optional[bool] = False,
    ) -> Project:
        """
        Makes a copy of the project.

        :param dst_directory: Path to project parent directory.
        :type dst_directory: str
        :param dst_name: Project name.
        :type dst_name: str, optional
        :param _validate_item: Checks input files format.
        :type _validate_item: bool, optional
        :param _use_hardlink: If True creates a hardlink pointing to src named dst, otherwise don't.
        :type _use_hardlink: bool, optional
        :returns: Project.
        :rtype: :class:`~supervisely.project.project.Project`

        :Usage Example:

            .. code-block:: python

                import supervisely as sly

                project = sly.Project("/home/admin/work/supervisely/projects/lemons_annotated", sly.OpenMode.READ)
                print(project.total_items)
                # Output: 6

                new_project = project.copy_data("/home/admin/work/supervisely/projects/", "lemons_copy")
                print(new_project.total_items)
                # Output: 6
        """
        dst_name = dst_name if dst_name is not None else self.name
        new_project = Project(os.path.join(dst_directory, dst_name), OpenMode.CREATE)
        new_project.set_meta(self.meta)

        for ds in self:
            new_ds = new_project.create_dataset(ds.name)

            for item_name in ds:
                item_path, ann_path = ds.get_item_paths(item_name)
                item_info_path = ds.get_item_info_path(item_name)

                item_path = item_path if os.path.isfile(item_path) else None
                ann_path = ann_path if os.path.isfile(ann_path) else None
                item_info_path = item_info_path if os.path.isfile(item_info_path) else None

                new_ds.add_item_file(
                    item_name,
                    item_path,
                    ann_path,
                    _validate_item=_validate_item,
                    _use_hardlink=_use_hardlink,
                    item_info=item_info_path,
                )
        return new_project

    @staticmethod
    def _parse_path(project_dir):
        """
        Split given path to project on parent directory and directory where project is located
        :param project_dir: str
        :returns: str, str
        """
        # alternative implementation
        # temp_parent_dir = os.path.dirname(parent_dir)
        # temp_name = os.path.basename(parent_dir)

        parent_dir, pr_name = os.path.split(project_dir.rstrip("/"))
        if not pr_name:
            raise RuntimeError("Unable to determine project name.")
        return parent_dir, pr_name

    @staticmethod
    def to_segmentation_task(
        src_project_dir: str,
        dst_project_dir: Optional[str] = None,
        inplace: Optional[bool] = False,
        target_classes: Optional[List[str]] = None,
        progress_cb: Optional[Union[tqdm, Callable]] = None,
        segmentation_type: Optional[str] = "semantic",
        bg_name: Optional[str] = "__bg__",
        bg_color: Optional[List[int]] = None,
    ) -> None:
        """
        Makes a copy of the project, converts annotations to :class:`~supervisely.geometry.bitmap.Bitmap` and updates project meta.
        You will able to get item's segmentation masks location by :class:`~supervisely.project.project.Dataset.get_seg_path(item_name)` method.

        :param src_project_dir: Path to source project directory.
        :type src_project_dir: str
        :param dst_project_dir: Path to destination project directory. Must be None If inplace=True.
        :type dst_project_dir: str, optional
        :param inplace: Modifies source project If True. Must be False If dst_project_dir is specified.
        :type inplace: bool, optional
        :param target_classes: Classes list to include to destination project. If segmentation_type="semantic",
                               background class will be added automatically (by default "__bg__").
        :type target_classes: List[str], optional
        :param progress_cb: Function for tracking download progress.
        :type progress_cb: tqdm or callable, optional
        :param segmentation_type: One of: {"semantic", "instance"}. If segmentation_type="semantic", background class
                                  will be added automatically (by default "__bg__") and instances will be converted to non overlapping semantic segmentation mask.
        :type segmentation_type: str
        :param bg_name: Default background class name, used for semantic segmentation.
        :type bg_name: str, optional
        :param bg_color: Default background class color, used for semantic segmentation.
        :type bg_color: list, optional. Default is [0, 0, 0]
        :returns: None
        :rtype: NoneType

        :Usage Example:

            .. code-block:: python

                import supervisely as sly

                source_project = sly.Project("/home/admin/work/supervisely/projects/lemons_annotated", sly.OpenMode.READ)
                seg_project_path = "/home/admin/work/supervisely/projects/lemons_segmentation"
                sly.Project.to_segmentation_task(
                    src_project_dir=source_project.directory,
                    dst_project_dir=seg_project_path
                )
                seg_project = sly.Project(seg_project_path, sly.OpenMode.READ)
        """

        _bg_class_name = bg_name
        bg_color = bg_color or [0, 0, 0]
        _bg_obj_class = ObjClass(_bg_class_name, Bitmap, color=bg_color)

        if dst_project_dir is None and inplace is False:
            raise ValueError(
                f"Original project in folder {src_project_dir} will be modified. Please, set 'inplace' "
                f"argument (inplace=True) directly"
            )
        if inplace is True and dst_project_dir is not None:
            raise ValueError("dst_project_dir has to be None if inplace is True")

        if dst_project_dir is not None:
            if not dir_exists(dst_project_dir):
                mkdir(dst_project_dir)
            elif not dir_empty(dst_project_dir):
                raise ValueError(f"Destination directory {dst_project_dir} is not empty")

        src_project = Project(src_project_dir, OpenMode.READ)
        dst_meta = src_project.meta.clone()

        dst_meta, dst_mapping = dst_meta.to_segmentation_task(target_classes=target_classes)

        if segmentation_type == "semantic" and dst_meta.obj_classes.get(_bg_class_name) is None:
            dst_meta = dst_meta.add_obj_class(_bg_obj_class)

        if target_classes is not None:
            if segmentation_type == "semantic":
                if _bg_class_name not in target_classes:
                    target_classes.append(_bg_class_name)

            # check that all target classes are in destination project meta
            for class_name in target_classes:
                if dst_meta.obj_classes.get(class_name) is None:
                    raise KeyError(f"Class {class_name} not found in destination project meta")

            dst_meta = dst_meta.clone(
                obj_classes=ObjClassCollection(
                    [dst_meta.obj_classes.get(class_name) for class_name in target_classes]
                )
            )

        if inplace is False:
            dst_project = Project(dst_project_dir, OpenMode.CREATE)
            dst_project.set_meta(dst_meta)

        for src_dataset in src_project.datasets:
            if inplace is False:
                dst_dataset = dst_project.create_dataset(src_dataset.name)

            for item_name in src_dataset:
                img_path, ann_path = src_dataset.get_item_paths(item_name)
                ann = Annotation.load_json_file(ann_path, src_project.meta)

                if segmentation_type == "semantic":
                    seg_ann = ann.add_bg_object(_bg_obj_class)

                    dst_mapping[_bg_obj_class] = _bg_obj_class
                    seg_ann = seg_ann.to_nonoverlapping_masks(dst_mapping)  # get_labels with bg

                    seg_ann = seg_ann.to_segmentation_task()
                elif segmentation_type == "instance":
                    seg_ann = ann.to_nonoverlapping_masks(
                        dst_mapping
                    )  # rendered instances and filter classes
                elif segmentation_type == "panoptic":
                    raise NotImplementedError

                seg_path = None
                if inplace is False:
                    if file_exists(img_path):
                        dst_dataset.add_item_file(item_name, img_path, seg_ann)
                    else:
                        # if local project has no images
                        dst_dataset._add_ann_by_type(item_name, seg_ann)
                    seg_path = dst_dataset.get_seg_path(item_name)
                else:
                    # replace existing annotation
                    src_dataset.set_ann(item_name, seg_ann)
                    seg_path = src_dataset.get_seg_path(item_name)

                # save rendered segmentation
                # seg_ann.to_indexed_color_mask(seg_path, palette=palette["colors"], colors=len(palette["names"]))
                seg_ann.to_indexed_color_mask(seg_path)
                if progress_cb is not None:
                    progress_cb(1)

        if inplace is True:
            src_project.set_meta(dst_meta)

    @staticmethod
    def to_detection_task(
        src_project_dir: str,
        dst_project_dir: Optional[str] = None,
        inplace: Optional[bool] = False,
        progress_cb: Optional[Union[tqdm, Callable]] = None,
    ) -> None:
        """
        Makes a copy of the project, converts annotations to :class:`~supervisely.geometry.rectangle.Rectangle` and updates project meta.

        :param src_project_dir: Path to source project directory.
        :type src_project_dir: str
        :param dst_project_dir: Path to destination project directory. Must be None If inplace=True.
        :type dst_project_dir: str, optional
        :param inplace: Modifies source project If True. Must be False If dst_project_dir is specified.
        :type inplace: bool, optional
        :param progress_cb: Function for tracking download progress.
        :type progress_cb: tqdm or callable, optional
        :returns: None
        :rtype: NoneType

        :Usage Example:

            .. code-block:: python

                import supervisely as sly

                source_project = sly.Project("/home/admin/work/supervisely/projects/lemons_annotated", sly.OpenMode.READ)
                det_project_path = "/home/admin/work/supervisely/projects/lemons_detection"
                sly.Project.to_detection_task(
                    src_project_dir=source_project.directory,
                    dst_project_dir=det_project_path
                )
                det_project = sly.Project(det_project_path, sly.OpenMode.READ)
        """
        if dst_project_dir is None and inplace is False:
            raise ValueError(
                f"Original project in folder {src_project_dir} will be modified. Please, set 'inplace' "
                f"argument (inplace=True) directly"
            )
        if inplace is True and dst_project_dir is not None:
            raise ValueError("dst_project_dir has to be None if inplace is True")

        if dst_project_dir is not None:
            if not dir_exists(dst_project_dir):
                mkdir(dst_project_dir)
            elif not dir_empty(dst_project_dir):
                raise ValueError(f"Destination directory {dst_project_dir} is not empty")

        src_project = Project(src_project_dir, OpenMode.READ)
        det_meta, det_mapping = src_project.meta.to_detection_task(convert_classes=True)

        if inplace is False:
            dst_project = Project(dst_project_dir, OpenMode.CREATE)
            dst_project.set_meta(det_meta)

        for src_dataset in src_project.datasets:
            if inplace is False:
                dst_dataset = dst_project.create_dataset(src_dataset.name)
            for item_name in src_dataset:
                img_path, ann_path = src_dataset.get_item_paths(item_name)
                ann = Annotation.load_json_file(ann_path, src_project.meta)
                det_ann = ann.to_detection_task(det_mapping)

                if inplace is False:
                    dst_dataset.add_item_file(item_name, img_path, det_ann)
                else:
                    # replace existing annotation
                    src_dataset.set_ann(item_name, det_ann)
                if progress_cb is not None:
                    progress_cb(1)

        if inplace is True:
            src_project.set_meta(det_meta)

    @staticmethod
    def remove_classes_except(
        project_dir: str,
        classes_to_keep: Optional[List[str]] = None,
        inplace: Optional[bool] = False,
    ) -> None:
        """
        Removes classes from Project with the exception of some classes.

        :param project_dir: Path to project directory.
        :type project_dir: str
        :param classes_to_keep: Classes to keep in project.
        :type classes_to_keep: List[str], optional
        :param inplace: Checkbox that determines whether to change the source data in project or not.
        :type inplace: bool, optional
        :returns: None
        :rtype: NoneType

        :Usage Example:

            .. code-block:: python

                import supervisely as sly

                project = sly.Project(project_path, sly.OpenMode.READ)
                project.remove_classes_except(project_path, inplace=True)
        """
        if classes_to_keep is None:
            classes_to_keep = []
        classes_to_remove = []
        project = Project(project_dir, OpenMode.READ)
        for obj_class in project.meta.obj_classes:
            if obj_class.name not in classes_to_keep:
                classes_to_remove.append(obj_class.name)
        Project.remove_classes(project_dir, classes_to_remove, inplace)

    @staticmethod
    def remove_classes(
        project_dir: str,
        classes_to_remove: Optional[List[str]] = None,
        inplace: Optional[bool] = False,
    ) -> None:
        """
        Removes given classes from Project.

        :param project_dir: Path to project directory.
        :type project_dir: str
        :param classes_to_remove: Classes to remove.
        :type classes_to_remove: List[str], optional
        :param inplace: Checkbox that determines whether to change the source data in project or not.
        :type inplace: bool, optional
        :returns: None
        :rtype: NoneType

        :Usage Example:

            .. code-block:: python

                import supervisely as sly

                project = sly.Project(project_path, sly.OpenMode.READ)
                classes_to_remove = ['lemon']
                project.remove_classes(project_path, classes_to_remove, inplace=True)
        """
        if classes_to_remove is None:
            classes_to_remove = []
        if inplace is False:
            raise ValueError(
                "Original data will be modified. Please, set 'inplace' argument (inplace=True) directly"
            )
        project = Project(project_dir, OpenMode.READ)
        for dataset in project.datasets:
            for item_name in dataset:
                img_path, ann_path = dataset.get_item_paths(item_name)
                ann = Annotation.load_json_file(ann_path, project.meta)
                new_labels = []
                for label in ann.labels:
                    if label.obj_class.name not in classes_to_remove:
                        new_labels.append(label)
                new_ann = ann.clone(labels=new_labels)
                dataset.set_ann(item_name, new_ann)
        new_classes = []
        for obj_class in project.meta.obj_classes:
            if obj_class.name not in classes_to_remove:
                new_classes.append(obj_class)
        new_meta = project.meta.clone(obj_classes=ObjClassCollection(new_classes))
        project.set_meta(new_meta)

    @staticmethod
    def _remove_items(
        project_dir,
        without_objects=False,
        without_tags=False,
        without_objects_and_tags=False,
        inplace=False,
    ):
        if inplace is False:
            raise ValueError(
                "Original data will be modified. Please, set 'inplace' argument (inplace=True) directly"
            )
        if without_objects is False and without_tags is False and without_objects_and_tags is False:
            raise ValueError(
                "One of the flags (without_objects / without_tags or without_objects_and_tags) have to be defined"
            )
        project = Project(project_dir, OpenMode.READ)
        for dataset in project.datasets:
            items_to_delete = []
            for item_name in dataset:
                img_path, ann_path = dataset.get_item_paths(item_name)
                ann = Annotation.load_json_file(ann_path, project.meta)
                if (
                    (without_objects and len(ann.labels) == 0)
                    or (without_tags and len(ann.img_tags) == 0)
                    or (without_objects_and_tags and ann.is_empty())
                ):
                    items_to_delete.append(item_name)
            for item_name in items_to_delete:
                dataset.delete_item(item_name)

    @staticmethod
    def remove_items_without_objects(project_dir: str, inplace: Optional[bool] = False) -> None:
        """
        Remove items(images and annotations) without objects from Project.

        :param project_dir: Path to project directory.
        :type project_dir: str
        :param inplace: Checkbox that determines whether to change the source data in project or not.
        :type inplace: bool, optional
        :returns: None
        :rtype: NoneType

        :Usage Example:

            .. code-block:: python

                import supervisely as sly

                sly.Project.remove_items_without_objects(project_path, inplace=True)
        """
        Project._remove_items(project_dir=project_dir, without_objects=True, inplace=inplace)

    @staticmethod
    def remove_items_without_tags(project_dir: str, inplace: Optional[bool] = False) -> None:
        """
        Remove items(images and annotations) without tags from Project.

        :param project_dir: Path to project directory.
        :type project_dir: str
        :param inplace: Checkbox that determines whether to change the source data in project or not.
        :type inplace: bool, optional
        :returns: None
        :rtype: NoneType

        :Usage Example:

            .. code-block:: python

                import supervisely as sly

                sly.Project.remove_items_without_tags(project_path, inplace=True)
        """
        Project._remove_items(project_dir=project_dir, without_tags=True, inplace=inplace)

    @staticmethod
    def remove_items_without_both_objects_and_tags(
        project_dir: str, inplace: Optional[bool] = False
    ) -> None:
        """
        Remove items(images and annotations) without objects and tags from Project.

        :param project_dir: Path to project directory.
        :type project_dir: str
        :param inplace: Checkbox that determines whether to change the source data in project or not.
        :type inplace: bool, optional
        :returns: None
        :rtype: NoneType

        :Usage Example:

            .. code-block:: python

                import supervisely as sly

                sly.Project.remove_items_without_both_objects_and_tags(project_path, inplace=True)
        """
        Project._remove_items(
            project_dir=project_dir, without_objects_and_tags=True, inplace=inplace
        )

    def get_item_paths(self, item_name) -> ItemPaths:
        """
        Get item paths for the project. Not Implemented for Project class.
        """
        # TODO: remove?
        raise NotImplementedError("Method available only for dataset")

    @staticmethod
    def get_train_val_splits_by_count(
        project_dir: str, train_count: int, val_count: int
    ) -> Tuple[List[ItemInfo], List[ItemInfo]]:
        """
        Get train and val items information from project by given train and val counts.

        :param project_dir: Path to project directory.
        :type project_dir: str
        :param train_count: Number of train items.
        :type train_count: int
        :param val_count: Number of val items.
        :type val_count: int
        :raises ValueError: if total_count != train_count + val_count
        :returns: Tuple with lists of train items information and val items information
        :rtype: Tuple[List[:class:`~supervisely.project.project.ItemInfo`], List[:class:`~supervisely.project.project.ItemInfo`]]

        :Usage Example:

            .. code-block:: python

                import supervisely as sly

                project_dir = "/home/admin/work/supervisely/projects/lemons_annotated"
                train_count = 4
                val_count = 2
                train_items, val_items = sly.Project.get_train_val_splits_by_count(
                    project_dir,
                    train_count,
                    val_count
                )
        """

        def _list_items_for_splits(project) -> List[ItemInfo]:
            items = []
            for dataset in project.datasets:
                for item_name in dataset:
                    items.append(
                        ItemInfo(
                            dataset_name=dataset.name,
                            name=item_name,
                            img_path=dataset.get_img_path(item_name),
                            ann_path=dataset.get_ann_path(item_name),
                        )
                    )
            return items

        project = Project(project_dir, OpenMode.READ)
        if project.total_items != train_count + val_count:
            raise ValueError("total_count != train_count + val_count")
        all_items = _list_items_for_splits(project)
        random.shuffle(all_items)
        train_items = all_items[:train_count]
        val_items = all_items[train_count:]
        return train_items, val_items

    @staticmethod
    def get_train_val_splits_by_tag(
        project_dir: str,
        train_tag_name: str,
        val_tag_name: str,
        untagged: Optional[str] = "ignore",
    ) -> Tuple[List[ItemInfo], List[ItemInfo]]:
        """
        Get train and val items information from project by given train and val tags names.

        :param project_dir: Path to project directory.
        :type project_dir: str
        :param train_tag_name: Train tag name.
        :type train_tag_name: str
        :param val_tag_name: Val tag name.
        :type val_tag_name: str
        :param untagged: Actions in case of absence of train_tag_name and val_tag_name in project.
        :type untagged: str, optional
        :raises ValueError: if untagged not in ["ignore", "train", "val"]
        :returns: Tuple with lists of train items information and val items information
        :rtype: Tuple[List[:class:`~supervisely.project.project.ItemInfo`], List[:class:`~supervisely.project.project.ItemInfo`]]

        :Usage Example:

            .. code-block:: python

                import supervisely as sly

                project_dir = "/home/admin/work/supervisely/projects/lemons_annotated"
                train_tag_name = 'train'
                val_tag_name = 'val'
                train_items, val_items = sly.Project.get_train_val_splits_by_tag(
                    project_dir,
                    train_tag_name,
                    val_tag_name
                )
        """
        untagged_actions = ["ignore", "train", "val"]
        if untagged not in untagged_actions:
            raise ValueError(
                f"Unknown untagged action {untagged}. Should be one of {untagged_actions}"
            )
        project = Project(project_dir, OpenMode.READ)
        train_items = []
        val_items = []
        for dataset in project.datasets:
            for item_name in dataset:
                img_path, ann_path = dataset.get_item_paths(item_name)
                info = ItemInfo(dataset.name, item_name, img_path, ann_path)

                ann = Annotation.load_json_file(ann_path, project.meta)
                if ann.img_tags.get(train_tag_name) is not None:
                    train_items.append(info)
                if ann.img_tags.get(val_tag_name) is not None:
                    val_items.append(info)
                if (
                    ann.img_tags.get(train_tag_name) is None
                    and ann.img_tags.get(val_tag_name) is None
                ):
                    # untagged item
                    if untagged == "ignore":
                        continue
                    elif untagged == "train":
                        train_items.append(info)
                    elif untagged == "val":
                        val_items.append(info)
        return train_items, val_items

    @staticmethod
    def get_train_val_splits_by_dataset(
        project_dir: str, train_datasets: List[str], val_datasets: List[str]
    ) -> Tuple[List[ItemInfo], List[ItemInfo]]:
        """
        Get train and val items information from project by given train and val datasets names.

        :param project_dir: Path to project directory.
        :type project_dir: str
        :param train_datasets: List of train datasets names.
        :type train_datasets: List[str]
        :param val_datasets: List of val datasets names.
        :type val_datasets: List[str]
        :raises KeyError: if dataset name not found in project
        :returns: Tuple with lists of train items information and val items information
        :rtype: Tuple[List[:class:`~supervisely.project.project.ItemInfo`], List[:class:`~supervisely.project.project.ItemInfo`]]

        :Usage Example:

            .. code-block:: python

                import supervisely as sly

                project_dir = "/home/admin/work/supervisely/projects/lemons_annotated"
                train_datasets = ['ds1', 'ds2']
                val_datasets = ['ds3', 'ds4']
                train_items, val_items = sly.Project.get_train_val_splits_by_dataset(
                    project_dir,
                    train_datasets,
                    val_datasets
                )
        """

        def _add_items_to_list(project, datasets_names, items_list):
            for dataset_name in datasets_names:
                dataset = project.datasets.get(dataset_name)
                if dataset is None:
                    raise KeyError(f"Dataset '{dataset_name}' not found")
                for item_name in dataset:
                    img_path, ann_path = dataset.get_item_paths(item_name)
                    info = ItemInfo(dataset.name, item_name, img_path, ann_path)
                    items_list.append(info)

        project = Project(project_dir, OpenMode.READ)
        train_items = []
        _add_items_to_list(project, train_datasets, train_items)
        val_items = []
        _add_items_to_list(project, val_datasets, val_items)
        return train_items, val_items

    @staticmethod
    def get_train_val_splits_by_collections(
        project_dir: str,
        train_collections: List[int],
        val_collections: List[int],
        project_id: int,
        api: Api,
    ) -> Tuple[List[ItemInfo], List[ItemInfo]]:
        """
        Get train and val items information from project by given train and val collections IDs.

        :param project_dir: Path to project directory.
        :type project_dir: str
        :param train_collections: List of train collections IDs.
        :type train_collections: List[int]
        :param val_collections: List of val collections IDs.
        :type val_collections: List[int]
        :param project_id: Project ID.
        :type project_id: int
        :param api: Supervisely API address and token.
        :type api: :class:`~supervisely.api.api.Api`
        :raises KeyError: if none of the items in a given train/val collection set could be
            resolved against the local project (e.g. their datasets were all renamed, moved,
            or deleted after the collection was created). Individual unresolvable items are
            skipped with a warning and do not fail the split on their own, as long as at least
            one item per non-empty collection list still resolves.
        :returns: Tuple with lists of train items information and val items information
        :rtype: Tuple[List[:class:`~supervisely.project.project.ItemInfo`], List[:class:`~supervisely.project.project.ItemInfo`]]
        """
        from supervisely.api.entities_collection_api import CollectionTypeFilter

        def build_ds_id_to_name():
            return {
                ds_info.id: "/".join(parents + [ds_info.name])
                for parents, ds_info in api.dataset.tree(project_id)
            }

        project = Project(project_dir, OpenMode.READ)
        ds_id_to_name = build_ds_id_to_name()

        train_items = []
        val_items = []

        for collection_ids, items_list in [
            (train_collections, train_items),
            (val_collections, val_items),
        ]:
            for collection_id in collection_ids:
                collection_items = api.entities_collection.get_items(
                    collection_id=collection_id,
                    project_id=project_id,
                    collection_type=CollectionTypeFilter.DEFAULT,
                )

                # A dataset referenced by the collection may be missing locally if it was
                # renamed/moved/created after `project_dir` was downloaded. Fetch just those
                # datasets instead of failing the whole split.
                missing_dataset_ids = {
                    item.dataset_id
                    for item in collection_items
                    if project.datasets.get(ds_id_to_name.get(item.dataset_id)) is None
                }
                if missing_dataset_ids:
                    logger.info(
                        f"Collection_id={collection_id} references dataset(s) {sorted(missing_dataset_ids)} "
                        f"missing from the local copy of project_id={project_id} (likely renamed/moved "
                        "after download). Downloading them now."
                    )
                    Project.download(
                        api,
                        project_id,
                        project_dir,
                        dataset_ids=list(missing_dataset_ids),
                        resume_download=True,
                    )
                    project = Project(project_dir, OpenMode.READ)
                    ds_id_to_name = build_ds_id_to_name()

                for item in collection_items:
                    ds_name = ds_id_to_name.get(item.dataset_id)
                    ds = project.datasets.get(ds_name) if ds_name is not None else None
                    if ds is None:
                        logger.warning(
                            f"Skipping item {item.name!r} from collection_id={collection_id}: "
                            f"dataset with id={item.dataset_id!r} was not found among the datasets "
                            f"of project_id={project_id}. It may have been renamed, moved, or deleted "
                            "after the collection was created."
                        )
                        continue
                    try:
                        img_path, ann_path = ds.get_item_paths(item.name)
                    except RuntimeError:
                        logger.warning(
                            f"Skipping item {item.name!r} from collection_id={collection_id}: "
                            f"not found in dataset {ds_name!r} of project_id={project_id}. It may "
                            "have been deleted or moved after the collection was created."
                        )
                        continue
                    info = ItemInfo(ds_name, item.name, img_path, ann_path)
                    items_list.append(info)

        if not train_items and train_collections:
            raise KeyError(
                f"None of the items in train collections {train_collections} of project_id={project_id} "
                "could be resolved (see warnings above for the skipped items)."
            )
        if not val_items and val_collections:
            raise KeyError(
                f"None of the items in val collections {val_collections} of project_id={project_id} "
                "could be resolved (see warnings above for the skipped items)."
            )

        return train_items, val_items

    @staticmethod
    def download(
        api: Api,
        project_id: int,
        dest_dir: str,
        dataset_ids: Optional[List[int]] = None,
        log_progress: bool = True,
        batch_size: Optional[int] = 50,
        cache: Optional[FileCache] = None,
        progress_cb: Optional[Union[tqdm, Callable]] = None,
        only_image_tags: Optional[bool] = False,
        save_image_info: Optional[bool] = False,
        save_images: bool = True,
        save_image_meta: bool = False,
        resume_download: bool = False,
        **kwargs,
    ) -> None:
        """
        Download project from Supervisely to the given directory.

        :param api: Supervisely API address and token.
        :type api: :class:`~supervisely.api.api.Api`
        :param project_id: Supervisely downloadable project ID.
        :type project_id: int
        :param dest_dir: Destination directory.
        :type dest_dir: str
        :param dataset_ids: Dataset IDs.
        :type dataset_ids: List[int], optional
        :param log_progress: Show uploading progress bar.
        :type log_progress: bool
        :param batch_size: The number of images in the batch when they are loaded to a host.
        :type batch_size: int, optional
        :param cache: FileCache object.
        :type cache: :class:`~supervisely.io.fs_cache.FileCache`, optional
        :param progress_cb: Function for tracking download progress.
        :type progress_cb: tqdm or callable, optional
        :param only_image_tags: Download project with only images tags (without objects tags).
        :type only_image_tags: bool, optional
        :param save_image_info: Download images infos or not.
        :type save_image_info: bool, optional
        :param save_images: Download images or not.
        :type save_images: bool, optional
        :param save_image_meta: Download images metadata in JSON format or not.
        :type save_image_meta: bool, optional
        :param download_blob_files: Default is False. It will download images in classic way.
                                If True, it will download blob files, if they are present in the project, to optimize download process.
        :type download_blob_files: bool, optional
        :param skip_create_readme: Skip creating README.md file. Default is False.
        :type skip_create_readme: bool, optional
        :returns: None
        :rtype: NoneType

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

                # Download Project
                project_id = 8888
                save_directory = "/home/admin/work/supervisely/source/project"
                sly.Project.download(api, project_id, save_directory)
                project_fs = sly.Project(save_directory, sly.OpenMode.READ)
        """
        download_project(
            api=api,
            project_id=project_id,
            dest_dir=dest_dir,
            dataset_ids=dataset_ids,
            log_progress=log_progress,
            batch_size=batch_size,
            cache=cache,
            progress_cb=progress_cb,
            only_image_tags=only_image_tags,
            save_image_info=save_image_info,
            save_images=save_images,
            save_image_meta=save_image_meta,
            resume_download=resume_download,
            **kwargs,
        )

    @staticmethod
    def download_bin(
        api: sly.Api,
        project_id: int,
        dest_dir: str = None,
        dataset_ids: Optional[List[int]] = None,
        batch_size: Optional[int] = 100,
        log_progress: Optional[bool] = True,
        progress_cb: Optional[Callable] = None,
        return_bytesio: Optional[bool] = False,
        schema_version: str = IMAGE_SCHEMA_VERSION_V1,
        fetch_workers: int = SNAPSHOT_FETCH_WORKERS,
    ) -> Union[str, io.BytesIO]:
        """
        Download project to the local directory in binary format. Faster than downloading project in the usual way.
        This type of project download is more suitable for creating local backups.
        It is also suitable for cases where you don't need access to individual project files, such as images or annotations.

        The default format (``schema_version="v1.0.0"``) is the legacy pickle format,
        kept as the default so existing SDK callers do not acquire a new optional
        dependency. ``schema_version="v2.1.0"`` is a ``.tar`` holding
        ``project_info.json``, ``project_meta.json``, ``manifest.json`` and Parquet tables
        for datasets, images, figures and alpha-mask geometries - the same container video
        and volume projects use. It needs the ``versioning`` extra (pyarrow).

        ``schema_version="v1.0.0"`` is the older format, a single pickle of:
        - ProjectInfo
        - ProjectMeta
        - List of DatasetInfo
        - List of ImageInfo
        - Dict of Figures
        - Dict of AlphaGeometries

        Nothing needs to be told which one a file is: ``upload_bin`` reads both, deciding
        per archive.

        :param api: Supervisely API address and token.
        :type api: :class:`~supervisely.api.api.Api`
        :param project_id: Project ID to download.
        :type project_id: int
        :param dest_dir: Destination path to local directory.
        :type dest_dir: str, optional
        :param dataset_ids: Specified list of Dataset IDs which will be downloaded. If you want to download nested datasets, you should specify all nested IDs.
        :type dataset_ids: List[int], optional
        :param batch_size: Size of a downloading batch.
        :type batch_size: int, optional
        :param log_progress: Show downloading logs in the output.
        :type log_progress: bool, optional
        :param progress_cb: Function for tracking download progress. Has a higher priority than log_progress.
        :type progress_cb: tqdm or callable, optional
        :param return_bytesio: If True, returns BytesIO object instead of saving it to the disk.
        :type return_bytesio: bool, optional
        :param schema_version: Snapshot format, ``"v1.0.0"`` (default), ``"v2.0.0"``
            or ``"v2.1.0"`` - see above. Parquet formats require the ``versioning`` extra.
        :type schema_version: str, optional
        :returns: Path to the binary file or BytesIO object.
        :rtype: str or io.BytesIO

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

                # Download Project in binary format
                project_id = 8888
                save_directory = "/home/admin/work/supervisely/source/project"
                project_bin_path = sly.Project.download_bin(api, project_id, save_directory)
        """
        if dest_dir is None and not return_bytesio:
            raise ValueError(
                "Local save directory dest_dir must be specified if return_bytesio is False"
            )

        if schema_version in (IMAGE_SCHEMA_VERSION_V2, IMAGE_SCHEMA_VERSION_V2_1):
            snapshot_io = Project.build_snapshot(
                api,
                project_id=project_id,
                dataset_ids=dataset_ids,
                batch_size=batch_size,
                log_progress=log_progress,
                progress_cb=progress_cb,
                schema_version=schema_version,
                fetch_workers=fetch_workers,
            )
            if return_bytesio:
                snapshot_io.seek(0)
                return snapshot_io

            project_info = api.project.get_info_by_id(project_id)
            os.makedirs(dest_dir, exist_ok=True)
            # A plain tar: the Parquet inside is already zstd-compressed per column.
            out_path = os.path.join(dest_dir, f"{project_info.id}_{project_info.name}.tar")
            with open(out_path, "wb") as dst:
                dst.write(snapshot_io.read())
            return out_path

        if schema_version != IMAGE_SCHEMA_VERSION_V1:
            raise RuntimeError(f"Unsupported image snapshot schema_version: {schema_version!r}")

        ds_filters = (
            [{"field": "id", "operator": "in", "value": dataset_ids}]
            if dataset_ids is not None
            else None
        )

        project_info = api.project.get_info_by_id(project_id)
        meta = ProjectMeta.from_json(api.project.get_meta(project_id, with_settings=True))

        dataset_infos = api.dataset.get_list(
            project_id, filters=ds_filters, recursive=True, include_custom_data=True
        )

        image_infos = []
        figures = {}
        alpha_geometries = {}
        for dataset_info in dataset_infos:
            ds_image_infos = api.image.get_list(dataset_info.id)
            image_infos.extend(ds_image_infos)

            ds_progress = progress_cb
            if log_progress and progress_cb is None:
                ds_progress = tqdm_sly(
                    desc="Downloading dataset: {!r}".format(dataset_info.name),
                    total=len(ds_image_infos),
                )

            for batch in batched(ds_image_infos, batch_size):
                image_ids = [image_info.id for image_info in batch]
                # integer_coords=False keeps exact subpixel coordinates so that
                # upload_bin can restore figures without a half-pixel shift
                ds_figures = api.image.figure.download(
                    dataset_info.id, image_ids, integer_coords=False
                )
                alpha_ids = [
                    figure.id
                    for figures in ds_figures.values()
                    for figure in figures
                    if figure.geometry_type == sly.AlphaMask.name()
                ]
                if len(alpha_ids) > 0:
                    geometries_list = api.image.figure.download_geometries_batch(alpha_ids)
                    alpha_geometries.update(dict(zip(alpha_ids, geometries_list)))
                figures.update(ds_figures)
                if ds_progress is not None:
                    ds_progress(len(batch))
        if dataset_infos != [] and ds_progress is not None:
            ds_progress.close()
        data = (project_info, meta, dataset_infos, image_infos, figures, alpha_geometries)
        file = (
            io.BytesIO()
            if return_bytesio
            else open(os.path.join(dest_dir, f"{project_info.id}_{project_info.name}"), "wb")
        )

        if isinstance(file, io.BytesIO):
            pickle.dump(data, file)
            # Rewound, like the v2.0.0 path: a returned stream is one to read, and a
            # caller passing it straight to upload_bin should not have to know that.
            file.seek(0)
        else:
            with file as f:
                pickle.dump(data, f)

        return file if return_bytesio else file.name

    @staticmethod
    def build_snapshot(
        api: sly.Api,
        project_id: int,
        dataset_ids: Optional[List[int]] = None,
        batch_size: Optional[int] = 100,
        log_progress: bool = True,
        progress_cb: Optional[Union[tqdm, Callable]] = None,
        schema_version: str = IMAGE_SCHEMA_VERSION_V2_1,
        fetch_workers: int = SNAPSHOT_FETCH_WORKERS,
    ) -> io.BytesIO:
        """
        Create an image project snapshot in Parquet + ``tar`` format and return it as BytesIO.

        Archive contents:
            - project_info.json
            - project_meta.json
            - manifest.json
            - datasets.parquet
            - images.parquet
            - figures.parquet
            - alpha_geometries.parquet

        Rows are written in row groups as they are collected, so peak memory is bounded by
        the batch size rather than by the size of the project.

        :param api: Supervisely API client.
        :type api: :class:`~supervisely.api.api.Api`
        :param project_id: Source project ID.
        :type project_id: int
        :param dataset_ids: Optional list of dataset IDs to include. Nested datasets must be listed explicitly.
        :type dataset_ids: Optional[List[int]]
        :param batch_size: Number of images per figures download call.
        :type batch_size: Optional[int]
        :param log_progress: Show progress bars when ``progress_cb`` is not provided.
        :type log_progress: bool
        :param progress_cb: Optional progress callback. Has a higher priority than ``log_progress``.
        :type progress_cb: Optional[Union[tqdm, Callable]]
        :param schema_version: Snapshot schema version, ``"v2.1.0"`` (default) or ``"v2.0.0"``.
        :type schema_version: str
        :returns: In-memory snapshot stream.
        :rtype: io.BytesIO
        """
        # Checked before the first API call: a missing extra is a configuration error, and
        # discovering it after downloading the project meta helps nobody.
        image_snapshot_io.import_pyarrow()

        alpha_mask_name = sly.AlphaMask.name()

        project_info = api.project.get_info_by_id(project_id)
        meta = ProjectMeta.from_json(api.project.get_meta(project_id, with_settings=True))
        # Figures carry class_id; a comparison between snapshots matches on the name,
        # because ids belong to the project the snapshot was taken from.
        class_name_by_id = {
            obj_class.sly_id: obj_class.name
            for obj_class in meta.obj_classes
            if obj_class.sly_id is not None
        }
        dataset_ids_filter = set(dataset_ids) if dataset_ids is not None else None

        with image_snapshot_io.ImageSnapshotWriter(schema_version) as writer:
            writer.set_project(project_info, meta)

            # api.dataset.tree() gives the parent chain the full path is built from but
            # not custom_data, so the two are collected separately, as in VideoProject.
            ds_custom_data_by_id: Dict[int, dict] = {}
            try:
                for ds in api.dataset.get_list(
                    project_id, recursive=True, include_custom_data=True
                ):
                    if getattr(ds, "custom_data", None):
                        ds_custom_data_by_id[ds.id] = ds.custom_data
            except Exception:
                logger.warning("Failed to read dataset custom_data; it will not be in the snapshot")

            for parents, ds_info in api.dataset.tree(project_id):
                if dataset_ids_filter is not None and ds_info.id not in dataset_ids_filter:
                    continue

                custom_data = ds_custom_data_by_id.get(ds_info.id)
                if custom_data is not None:
                    ds_info = ds_info._replace(custom_data=custom_data)
                writer.add_dataset(ds_info, Dataset._get_dataset_path(ds_info.name, parents))

                ds_progress = progress_cb
                if log_progress and progress_cb is None:
                    ds_progress = tqdm_sly(
                        desc="Downloading dataset: {!r}".format(ds_info.name),
                        total=getattr(ds_info, "images_count", None),
                    )

                # Listed page by page rather than all at once: holding every ImageInfo of
                # a dataset is exactly the kind of whole-project allocation this format
                # exists to avoid. The page is deliberately larger than the figures batch
                # - an ImageInfo is small, and one list request per figures request costs
                # real time on a project with tens of thousands of images.
                page_size = max(batch_size or 1, LIST_PAGE_SIZE)
                # `force_metadata_for_links` defaults the other way round on the generator
                # than on `get_list`, and without it a link-backed image is snapshotted with
                # no width, height, mime or size at all.
                for page in api.image.get_list_generator(
                    ds_info.id, batch_size=page_size, force_metadata_for_links=True
                ):
                    if not page:
                        continue
                    for image_info in page:
                        writer.add_image(image_info)
                        for tag_json in getattr(image_info, "tags", None) or []:
                            writer.add_tag(
                                tag_json, owner_type=OWNER_ITEM, owner_id=image_info.id
                            )

                    # Two bulk calls per batch, each a round trip: run the batches of a
                    # page concurrently and let the writer consume them in order. The
                    # writer stays single-threaded - Parquet writers are not reentrant -
                    # so only the waiting overlaps, which is where the time went.
                    def _fetch_batch(batch, ds_id=ds_info.id):
                        image_ids = [image_info.id for image_info in batch]
                        # integer_coords=False keeps exact subpixel coordinates so that a
                        # restore puts figures back without a half-pixel shift
                        ds_figures = api.image.figure.download(
                            ds_id, image_ids, integer_coords=False
                        )
                        # figures.list renders a figure tag as {id, tagId, value}; the
                        # annotation endpoint renders the same row with its name, its
                        # timestamps and its customData. Neither endpoint is a superset
                        # of the other - geometry_meta and priority only come from the
                        # first - so the tags come from a second bulk call per batch.
                        # No fallback to the lean form: a version is immutable, and one
                        # whose figure tags lack name and updated_at reads as every
                        # figure tag changed against its neighbours, forever.
                        figure_tags = api.annotation._figure_tags_batch(ds_id, image_ids)
                        # The masks are the heaviest round trip of the batch, so they are
                        # fetched here in the pool rather than by the writer's thread.
                        alpha_ids = [
                            figure.id
                            for image_figures in ds_figures.values()
                            for figure in image_figures
                            if figure.geometry_type == alpha_mask_name
                        ]
                        alpha_geometries = (
                            api.image.figure.download_geometries_batch(alpha_ids)
                            if alpha_ids
                            else []
                        )
                        return batch, ds_figures, figure_tags, alpha_ids, alpha_geometries

                    def _fetched_in_order(batches):
                        # A window of fetch_workers batches in flight, consumed in order:
                        # pool.map would submit the whole page at once and hold every
                        # finished batch - masks included - until the writer reached it.
                        with ThreadPoolExecutor(max_workers=fetch_workers) as fetch_pool:
                            window = deque()
                            for batch in batches:
                                window.append(fetch_pool.submit(_fetch_batch, batch))
                                if len(window) >= max(1, fetch_workers):
                                    yield window.popleft().result()
                            while window:
                                yield window.popleft().result()

                    for (
                        batch,
                        ds_figures,
                        figure_tags,
                        alpha_ids,
                        alpha_geometries,
                    ) in _fetched_in_order(batched(page, batch_size)):
                        for src_image_id, image_figures in ds_figures.items():
                            for figure in image_figures:
                                writer.add_figure(
                                    figure,
                                    src_image_id=src_image_id,
                                    class_name=class_name_by_id.get(figure.class_id),
                                    store_geometry=figure.geometry_type != alpha_mask_name,
                                )
                                for tag_json in figure_tags.get(figure.id, []):
                                    writer.add_tag(
                                        tag_json,
                                        owner_type=OWNER_FIGURE,
                                        owner_id=figure.id,
                                        src_item_id=src_image_id,
                                    )
                        for figure_id, geometry in zip(alpha_ids, alpha_geometries):
                            writer.add_alpha_geometry(figure_id, geometry)
                        if ds_progress is not None:
                            ds_progress(len(batch))

                if ds_progress is not None and ds_progress is not progress_cb:
                    ds_progress.close()

            return writer.finish()

    @staticmethod
    def repack_snapshot(
        source: Union[str, io.BytesIO],
        # v2.0.0, not v2.1.0: a pickle stored figure tags as figures.list rendered them, with
        # no name and no updated_at, so a converted snapshot must not pass as comparable.
        schema_version: str = IMAGE_SCHEMA_VERSION_V2,
    ) -> io.BytesIO:
        """
        Convert an image snapshot of any supported format into the Parquet container.

        Flipping the writer to ``v2.0.0`` does nothing for versions that already exist -
        they are pickles, and a reader of two old versions still pays the pickle cost.
        Converting one on first use and caching the result next to it is what brings
        those versions onto the fast path, once each.

        The conversion is local: the snapshot is read into the same payload a restore
        works from and written back out as tables. It does not touch the API, so it
        cannot recover anything the source did not store.

        :param source: Snapshot file path or in-memory snapshot stream, in either format.
        :type source: Union[str, io.BytesIO]
        :param schema_version: Target schema version, ``"v2.0.0"`` (default) or ``"v2.1.0"``.
        :type schema_version: str
        :returns: In-memory snapshot stream in the Parquet container.
        :rtype: io.BytesIO
        """
        alpha_mask_name = sly.AlphaMask.name()
        (
            project_info,
            meta,
            dataset_infos,
            image_infos,
            figures,
            alpha_geometries,
        ) = Project._read_snapshot(source)
        restore_legacy_defaults(meta, meta.project_settings, *meta.obj_classes, *meta.tag_metas)

        class_name_by_id = {
            obj_class.sly_id: obj_class.name
            for obj_class in meta.obj_classes
            if obj_class.sly_id is not None
        }
        full_paths = image_snapshot_io.dataset_full_paths(dataset_infos)

        with image_snapshot_io.ImageSnapshotWriter(schema_version) as writer:
            writer.set_project(project_info, meta)
            for ds_info in dataset_infos:
                writer.add_dataset(ds_info, full_paths[ds_info.id])
            for image_info in image_infos:
                writer.add_image(image_info)
                for tag_json in getattr(image_info, "tags", None) or []:
                    writer.add_tag(tag_json, owner_type=OWNER_ITEM, owner_id=image_info.id)
            written_alpha = set()
            for src_image_id, image_figures in figures.items():
                for figure in image_figures:
                    # Alpha geometry belongs in its own table - unless this payload has
                    # none for the figure, in which case whatever the figure row carries
                    # is all there is and dropping it would lose the mask.
                    out_of_line = (
                        figure.geometry_type == alpha_mask_name
                        and alpha_geometries.get(figure.id) is not None
                    )
                    writer.add_figure(
                        figure,
                        src_image_id=src_image_id,
                        class_name=class_name_by_id.get(figure.class_id),
                        store_geometry=not out_of_line,
                    )
                    # Written in figure order, not in the payload's own dict order: a
                    # reader walks the two tables together, and that only works while
                    # the alpha rows follow the same order as the figures they belong to.
                    for tag_json in getattr(figure, "tags", None) or []:
                        writer.add_tag(
                            tag_json,
                            owner_type=OWNER_FIGURE,
                            owner_id=figure.id,
                            src_item_id=src_image_id,
                        )
                    if out_of_line:
                        writer.add_alpha_geometry(figure.id, alpha_geometries[figure.id])
                        written_alpha.add(figure.id)
            for figure_id, geometry in alpha_geometries.items():
                if figure_id not in written_alpha:
                    logger.warning(
                        f"Alpha geometry for figure {figure_id} has no figure in the snapshot; "
                        "keeping it so the conversion loses nothing"
                    )
                    writer.add_alpha_geometry(figure_id, geometry)
            return writer.finish()

    @staticmethod
    def _read_snapshot(
        file: Union[str, io.BytesIO]
    ) -> Tuple[ProjectInfo, ProjectMeta, list, list, dict, dict]:
        """Load a snapshot of either format into the payload a restore works from.

        A Parquet snapshot (v2.0.0) is a tar - plain, or zstd-wrapped if it was written
        before the codec change - and a pickle backup (v1.0.0) starts with the pickle
        protocol marker, so the head of the file decides which reader runs. Everything
        after this point is one restore, shared by both formats.
        """
        if isinstance(file, io.BytesIO):
            # A snapshot is always read from its start. Rewinding here rather than
            # restoring the caller's position is what lets a stream straight out of
            # download_bin be handed back in without a seek of its own.
            file.seek(0)
            head = file.read(SNIFF_SIZE)
            file.seek(0)
        else:
            with open(file, "rb") as f:
                head = f.read(SNIFF_SIZE)

        if not is_snapshot_container(head):
            with file if isinstance(file, io.BytesIO) else open(file, "rb") as f:
                return CustomUnpickler(f).load()

        tmp_root = tempfile.mkdtemp()
        payload_dir = os.path.join(tmp_root, "payload")
        mkdir(payload_dir)
        try:
            if isinstance(file, io.BytesIO):
                unpack_snapshot(file.getvalue(), payload_dir)
            else:
                # From the path, not from a copy of the whole archive in memory: holding
                # the compressed bytes and the decompressed copy at once was two or three
                # times the snapshot's size, against a restore that is otherwise streamed.
                unpack_snapshot_file(file, payload_dir)
            # Raises on a version this SDK does not know, rather than reading whichever
            # columns happen to match.
            get_image_snapshot_schema(read_manifest_schema_version(payload_dir))
            return image_snapshot_io.read_payload(payload_dir)
        finally:
            shutil.rmtree(tmp_root, ignore_errors=True)

    @staticmethod
    def upload_bin(
        api: Api,
        file: Union[str, io.BytesIO],
        workspace_id: int,
        project_name: Optional[str] = None,
        with_custom_data: Optional[bool] = True,
        log_progress: Optional[bool] = True,
        progress_cb: Optional[Union[tqdm, Callable]] = None,
        skip_missed: Optional[bool] = False,
        project_description: Optional[str] = None,
    ) -> sly.ProjectInfo:
        """
        Uploads project to Supervisely from the given binary file and suitable only for projects downloaded in binary format.
        This method is a counterpart to :func:`download_bin`.
        Faster than uploading project in the usual way.

        :param api: Supervisely API address and token.
        :type api: :class:`~supervisely.api.api.Api`
        :param file: Path to the binary file or BytesIO object.
        :type file: str or io.BytesIO
        :param workspace_id: Workspace ID, where project will be uploaded.
        :type workspace_id: int
        :param project_name: Name of the project in Supervisely. Can be changed if project with the same name is already exists.
        :type project_name: str, optional
        :param with_custom_data: If True, custom data from source project will be added to a new project.
        :type with_custom_data: bool, optional
        :param log_progress: Show uploading progress bar.
        :type log_progress: bool, optional
        :param progress_cb: Function for tracking upload progress for datasets. Has a higher priority than log_progress.
        :type progress_cb: tqdm or callable, optional
        :param skip_missed: Skip missed images.
        :type skip_missed: bool, optional
        :param project_description: Description of the destination project in Supervisely.
        :type project_description: str, optional
        :returns: ProjectInfo object.
        :rtype: :class:`~supervisely.api.project_api.ProjectInfo`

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

                # Upload Project
                project_dir = "/path/to/project/dir"
                project_info = sly.Project.upload_bin(
                    api,
                    project_dir,
                    workspace_id=45,
                    project_name="My Project"
                )
        """

        alpha_mask_name = sly.AlphaMask.name()
        project_info: sly.ProjectInfo
        meta: ProjectMeta
        dataset_infos: List[sly.DatasetInfo]
        image_infos: List[ImageInfo]
        figures: Dict[int, List[sly.FigureInfo]]  # image_id: List of figure_infos
        alpha_geometries: Dict[int, List[dict]]  # figure_id: List of geometries
        (
            project_info,
            meta,
            dataset_infos,
            image_infos,
            figures,
            alpha_geometries,
        ) = Project._read_snapshot(file)
        # Backups written by older SDKs predate some attributes of these classes;
        # pickle skips __init__, so they arrive missing and must be backfilled.
        restore_legacy_defaults(meta, meta.project_settings, *meta.obj_classes, *meta.tag_metas)
        if project_name is None:
            project_name = project_info.name

        if project_description and project_info.description:
            project_description = f"{project_description}\n\n{project_info.description}"
        else:
            project_description = project_description or project_info.description
        new_project_info = api.project.create(
            workspace_id,
            project_name,
            description=project_description,
            change_name_if_conflict=True,
            readme=project_info.readme,
        )
        custom_data = new_project_info.custom_data
        version_num = project_info.version.get("version", None) if project_info.version else 0
        if with_custom_data:
            # Merge first so restored_from below always wins over an inherited stale one.
            custom_data.update(project_info.custom_data)
        custom_data[CUSTOM_DATA_VERSION_RESTORED_KEY] = {
            "project_id": project_info.id,
            "version_num": version_num + 1 if version_num is not None else "Unable to determine",
        }
        api.project.update_custom_data(new_project_info.id, custom_data, silent=True)
        new_meta = api.project.update_meta(new_project_info.id, meta)
        # remap tags
        old_tags = meta.tag_metas.to_json()
        new_tags = new_meta.tag_metas.to_json()
        old_new_tags_mapping = dict(
            map(lambda old_tag, new_tag: (old_tag["id"], new_tag["id"]), old_tags, new_tags)
        )

        # Detect duplicate tag applications in the backup - the same tag
        # (regardless of value) applied more than once to one image or one
        # figure/object. Only worth checking when the source doesn't already
        # allow it: if it does, the restored project inherits that below and
        # there's nothing to force or warn about. This can still happen with
        # the setting off, since uploading an annotation doesn't enforce the
        # check that adding a single tag does - so point out exactly where
        # each one is, for the user to review by hand, and force the setting
        # on below so nothing is lost.
        has_duplicate_tags = False
        if not (project_info.settings or {}).get("allowDuplicateTags"):
            tag_id_to_name = {t["id"]: t["name"] for t in old_tags}
            dataset_name_by_id = {d.id: d.name for d in dataset_infos}
            image_name_by_id = {img.id: img.name for img in image_infos}
            for image_info in image_infos:
                for tag_id, count in Counter(t.get("tagId") for t in image_info.tags).items():
                    if count > 1:
                        has_duplicate_tags = True
                        logger.warning(
                            f"Duplicate tag '{tag_id_to_name.get(tag_id, tag_id)}' is applied "
                            f"{count} times to image '{image_info.name}' (dataset "
                            f"'{dataset_name_by_id.get(image_info.dataset_id, image_info.dataset_id)}') "
                            "in the backup."
                        )
            for image_id, image_figures in figures.items():
                for figure in image_figures:
                    for tag_id, count in Counter(t.get("tagId") for t in figure.tags).items():
                        if count > 1:
                            has_duplicate_tags = True
                            logger.warning(
                                f"Duplicate tag '{tag_id_to_name.get(tag_id, tag_id)}' is applied "
                                f"{count} times to an object on image "
                                f"'{image_name_by_id.get(image_id, image_id)}' (dataset "
                                f"'{dataset_name_by_id.get(figure.dataset_id, figure.dataset_id)}') "
                                "in the backup."
                            )
            if has_duplicate_tags:
                logger.warning(
                    "The backup contains images/objects with the same tag applied "
                    "more than once - 'Multiple tags mode' will be enabled on the "
                    "restored project so nothing is lost. Review the items listed "
                    "above and decide by hand whether any of them need cleanup."
                )

        # Restore project-level settings from the backup. The server silently
        # ignores any key here it doesn't support, so it's safe to pass the whole
        # block through as-is. groupImagesByTagId is remapped like every other tag
        # reference, since it points at a tag id from the source project.
        # labelingInterface is dropped: it's already restored via ProjectMeta/
        # update_meta above, and re-sending it here as an explicit null makes the
        # server coerce it to the literal string "default" instead of leaving it
        # unset - ProjectSettings.to_json() avoids this by omitting the key
        # entirely when it's None, so mirror that here rather than resending it.
        # allowDuplicateTags is forced on if duplicates were found above,
        # regardless of what the source had it set to - otherwise the restore
        # would fail even though the source project's data already had them.
        if project_info.settings or has_duplicate_tags:
            new_settings = dict(project_info.settings or {})
            new_settings.pop("labelingInterface", None)
            if new_settings.get("groupImagesByTagId") is not None:
                new_settings["groupImagesByTagId"] = old_new_tags_mapping.get(
                    new_settings["groupImagesByTagId"]
                )
            if has_duplicate_tags:
                new_settings["allowDuplicateTags"] = True
            api.project.update_settings(new_project_info.id, new_settings)

        # remap classes
        old_classes = meta.obj_classes.to_json()
        new_classes = new_meta.obj_classes.to_json()
        old_new_classes_mapping = dict(
            map(
                lambda old_class, new_class: (old_class["id"], new_class["id"]),
                old_classes,
                new_classes,
            )
        )
        dataset_mapping = {}
        # Sort datasets by parent, so that datasets with parent = 0 are processed first
        sorted_dataset_infos = sorted(
            dataset_infos, key=lambda dataset: (dataset.parent_id is not None, dataset.parent_id)
        )

        for dataset_info in sorted_dataset_infos:
            dataset_info: sly.DatasetInfo
            parent_ds_info = dataset_mapping.get(dataset_info.parent_id, None)
            new_parent_id = parent_ds_info.id if parent_ds_info else None
            if new_parent_id is None and dataset_info.parent_id is not None:
                logger.warning(
                    f"Parent dataset for dataset '{dataset_info.name}' not found. Will be added to project root."
                )
            new_dataset_info = api.dataset.create(
                new_project_info.id,
                dataset_info.name,
                description=dataset_info.description,
                parent_id=new_parent_id,
                custom_data=dataset_info.custom_data if with_custom_data else None,
            )
            if new_dataset_info is None:
                raise RuntimeError(f"Failed to restore dataset {dataset_info.name}")
            dataset_mapping[dataset_info.id] = new_dataset_info
        info_values_by_dataset = defaultdict(
            lambda: {"infos": [], "ids": [], "names": [], "hashes": [], "metas": [], "links": []}
        )
        # New figure ids of each label binding, collected over every dataset and bound
        # once the figures exist.
        binding_groups = []

        if skip_missed:
            existing_hashes = api.image.check_existing_hashes(
                list(set([inf.hash for inf in image_infos if inf.hash and not inf.link]))
            )
            workspace_info = api.workspace.get_info_by_id(workspace_id)
            existing_links = api.image.check_existing_links(
                list(set([inf.link for inf in image_infos if inf.link])),
                team_id=workspace_info.team_id,
            )
        image_infos = sorted(image_infos, key=lambda info: info.link is not None)

        values_lists = ["infos", "ids", "names", "hashes", "metas", "links"]
        attributes = [None, "id", "name", "hash", "meta", "link"]
        for info in image_infos:
            # pylint: disable=possibly-used-before-assignment
            if skip_missed and info.hash and not info.link:
                if info.hash not in existing_hashes:
                    logger.warning(
                        f"Image with name {info.name} can't be uploaded. Hash {info.hash} not found"
                    )
                    continue
            if skip_missed and info.link:
                if info.link not in existing_links:
                    logger.warning(
                        f"Image with name {info.name} can't be uploaded. Link {info.link} can't be accessed"
                    )
                    continue
            for value_list, attr in zip(values_lists, attributes):
                if value_list == "infos":
                    info_values_by_dataset[info.dataset_id][value_list].append(info)
                else:
                    info_values_by_dataset[info.dataset_id][value_list].append(getattr(info, attr))

        for dataset_id, values in info_values_by_dataset.items():
            dataset_name = None
            if dataset_id in dataset_mapping:
                # return new dataset_id and name
                new_ds_info = dataset_mapping.get(dataset_id)
                dataset_id, dataset_name = new_ds_info.id, new_ds_info.name
                if dataset_id is None:
                    raise KeyError(f"Dataset ID {dataset_id} not found in mapping")

            ds_progress = progress_cb
            if log_progress and progress_cb is None:
                ds_progress = tqdm_sly(
                    desc="Uploading images to {!r}".format(dataset_name),
                    total=len(values["names"]),
                )

            # ------------------------------------ Determine Upload Method ----------------------------------- #

            none_link_indices = [i for i, link in enumerate(values["links"]) if link is None]

            if len(none_link_indices) == len(values["links"]):
                new_file_infos = api.image.upload_hashes(
                    dataset_id,
                    names=values["names"],
                    hashes=values["hashes"],
                    metas=values["metas"],
                    batch_size=200,
                    progress_cb=ds_progress,
                )
            elif not none_link_indices:
                new_file_infos = api.image.upload_links(
                    dataset_id,
                    names=values["names"],
                    links=values["links"],
                    metas=values["metas"],
                    batch_size=200,
                    progress_cb=ds_progress,
                )
            else:
                if not all(
                    none_link_indices[i] - none_link_indices[i - 1] == 1
                    for i in range(1, len(none_link_indices))
                ):
                    raise ValueError(
                        "Internal upload_bin Error. Images with links and without links are not in continuous blocks"
                    )
                i = none_link_indices[0]  # first image without link
                j = none_link_indices[-1]  # last image without link

                new_file_infos = api.image.upload_hashes(
                    dataset_id,
                    names=values["names"][i : j + 1],
                    hashes=values["hashes"][i : j + 1],
                    metas=values["metas"][i : j + 1],
                    batch_size=200,
                    progress_cb=ds_progress,
                )
                new_file_infos_link = api.image.upload_links(
                    dataset_id,
                    names=values["names"][j + 1 :],
                    links=values["links"][j + 1 :],
                    metas=values["metas"][j + 1 :],
                    batch_size=200,
                    progress_cb=ds_progress,
                )
                new_file_infos.extend(new_file_infos_link)
            # ----------------------------------------------- - ---------------------------------------------- #

            image_tags_list = []  # to append tags to images in bulk
            alpha_figures = []
            other_figures = []
            all_figure_tags = defaultdict(list)  # figure_id: List of (tagId, value)
            old_alpha_figure_ids = []
            old_other_figure_ids = []
            # (new image id, source object id) per created figure, in the same order as
            # the figures, so bound figures can be grouped again once they have new ids.
            # The object id is null for a figure that is not bound.
            alpha_binding_keys = []
            other_binding_keys = []
            tags_list = []  # to append tags to figures in bulk
            if ds_progress is not None:
                ds_fig_progress = tqdm_sly(
                    desc="Processing figures for images in {!r}".format(dataset_name),
                    total=len(new_file_infos),
                )
            for old_file_info, new_file_info in zip(values["infos"], new_file_infos):
                for tag in old_file_info.tags:
                    new_tag_id = old_new_tags_mapping[tag.get("tagId")]
                    image_tags_list.append(
                        {
                            "tagId": new_tag_id,
                            "entityId": new_file_info.id,
                            "value": tag.get("value"),
                        }
                    )
                image_figures = figures.get(old_file_info.id, [])
                if len(image_figures) > 0:
                    alpha_figure_jsons = []
                    other_figure_jsons = []
                    for figure in image_figures:
                        figure_json = figure._asdict()
                        binding_key = (new_file_info.id, figure_json.get("object_id"))
                        if figure.geometry_type == alpha_mask_name:
                            alpha_figure_jsons.append(figure_json)
                            old_alpha_figure_ids.append(figure_json["id"])
                            alpha_binding_keys.append(binding_key)
                        else:
                            other_figure_jsons.append(figure_json)
                            other_binding_keys.append(binding_key)

                    def create_figure_json(figure, geometry):
                        return {
                            "meta": figure["meta"] if figure["meta"] is not None else {},
                            "entityId": new_file_info.id,
                            "classId": old_new_classes_mapping[figure["class_id"]],
                            "geometry": geometry,
                            "geometryType": figure["geometry_type"],
                        }

                    new_figure_jsons = [
                        create_figure_json(figure, figure["geometry"])
                        for figure in other_figure_jsons
                    ]
                    new_alpha_figure_jsons = [
                        create_figure_json(figure, None) for figure in alpha_figure_jsons
                    ]
                    other_figures.extend(new_figure_jsons)
                    alpha_figures.extend(new_alpha_figure_jsons)
                    # Keep old ids in the same order as the figures they belong to,
                    # so tags can be matched by id rather than by position below.
                    old_other_figure_ids.extend(f["id"] for f in other_figure_jsons)

                    def process_figures(figure_jsons, figure_tags):
                        for figure in figure_jsons:
                            figure_tags[figure.get("id")].extend(
                                (tag.get("tagId"), tag.get("value", None)) for tag in figure["tags"]
                            )

                    process_figures(other_figure_jsons, all_figure_tags)
                    process_figures(alpha_figure_jsons, all_figure_tags)
                if ds_progress is not None:
                    ds_fig_progress.update(1)
            all_figure_ids = api.image.figure.create_bulk(
                other_figures,
                dataset_id=new_file_info.dataset_id,
            )
            new_alpha_figure_ids = api.image.figure.create_bulk(
                alpha_figures, dataset_id=new_file_info.dataset_id
            )
            all_figure_ids.extend(new_alpha_figure_ids)
            ordered_alpha_geometries = list(map(alpha_geometries.get, old_alpha_figure_ids))
            api.image.figure.upload_geometries_batch(new_alpha_figure_ids, ordered_alpha_geometries)
            # all_figure_ids is "every other figure, then every alpha figure", and the
            # keys are kept in that order too.
            new_ids_by_binding = defaultdict(list)
            for new_fig_id, (new_image_id, src_object_id) in zip(
                all_figure_ids, other_binding_keys + alpha_binding_keys
            ):
                if src_object_id is not None:
                    new_ids_by_binding[(new_image_id, src_object_id)].append(new_fig_id)
            binding_groups.extend(ids for ids in new_ids_by_binding.values() if len(ids) > 1)
            # add_tag_batch's endpoint (image-tags.bulk.add-to-image) requires unique
            # image ids per call, which can't represent the same tag+value applied to
            # one image more than once (allowed when allowDuplicateTags is enabled -
            # restored above). add_to_entities_json posts a plain list of
            # {tagId, entityId, value} dicts instead, so repeats are just more entries.
            api.image.tag.add_to_entities_json(
                new_project_info.id,
                image_tags_list,
                batch_size=300,
                log_progress=True if ds_progress is not None else False,
            )
            # all_figure_ids is ordered "every other figure, then every alpha figure",
            # while all_figure_tags was filled per image (that image's other figures,
            # then its alpha ones). Pairing them positionally shifted every tag after
            # the first alpha mask onto the wrong figure, so match by old figure id.
            old_figure_ids = old_other_figure_ids + old_alpha_figure_ids
            for new_of_id, old_fig_id in zip(all_figure_ids, old_figure_ids):
                for tag_id, tag_value in all_figure_tags.get(old_fig_id, []):
                    new_tag_id = old_new_tags_mapping[tag_id]
                    tags_list.append(
                        {"tagId": new_tag_id, "figureId": new_of_id, "value": tag_value}
                    )

            api.image.tag.add_to_objects(
                new_project_info.id,
                tags_list,
                batch_size=300,
                log_progress=True if ds_progress is not None else False,
            )
        _bind_restored_figures(api, binding_groups)
        return new_project_info

    @staticmethod
    def upload(
        dir: str,
        api: Api,
        workspace_id: int,
        project_name: Optional[str] = None,
        log_progress: bool = True,
        progress_cb: Optional[Union[tqdm, Callable]] = None,
    ) -> Tuple[int, str]:
        """
        Uploads project to Supervisely from the given directory.

        If you have a metadata.json files in the project directory for images, you will be able to upload images with added custom sort parameter.
        To do this, use context manager :func:`api.image.add_custom_sort` with the desired key name from the metadata.json file which will be used for sorting.
        More about project struture: https://developer.supervisely.com/getting-started/supervisely-annotation-format/project-structure#project-structure-example
        Refer to the example section for usage details.

        :param dir: Path to project directory.
        :type dir: str
        :param api: Supervisely API address and token.
        :type api: :class:`~supervisely.api.api.Api`
        :param workspace_id: Workspace ID, where project will be uploaded.
        :type workspace_id: int
        :param project_name: Name of the project in Supervisely. Can be changed if project with the same name is already exists.
        :type project_name: str, optional
        :param log_progress: Show uploading progress bar.
        :type log_progress: bool
        :param progress_cb: Function for tracking download progress.
        :type progress_cb: tqdm or callable, optional
        :returns: Project ID and name. It is recommended to check that returned project name coincides with provided project name.
        :rtype: int, str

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

                # Upload Project
                project_directory = "/home/admin/work/supervisely/source/project"
                project_id, project_name = sly.Project.upload(
                    project_directory,
                    api,
                    workspace_id=45,
                    project_name="My Project"
                )

                # Upload project with added custom sort order
                # This context manager processes every image and adds a custom sort order
                # if `meta` is present in the image info file or image meta file.
                # Otherwise, it will be uploaded without a custom sort order.
                with api.image.add_custom_sort(key="key_name"):
                    project_id, project_name = sly.Project.upload(
                        project_directory,
                        api,
                        workspace_id=45,
                        project_name="My Project"
                    )
        """
        return upload_project(
            dir=dir,
            api=api,
            workspace_id=workspace_id,
            project_name=project_name,
            log_progress=log_progress,
            progress_cb=progress_cb,
        )

    @staticmethod
    async def download_async(
        api: Api,
        project_id: int,
        dest_dir: str,
        dataset_ids: Optional[List[int]] = None,
        log_progress: bool = True,
        semaphore: asyncio.Semaphore = None,
        progress_cb: Optional[Union[tqdm, Callable]] = None,
        only_image_tags: Optional[bool] = False,
        save_image_info: Optional[bool] = False,
        save_images: bool = True,
        save_image_meta: bool = False,
        images_ids: Optional[List[int]] = None,
        resume_download: Optional[bool] = False,
        **kwargs,
    ) -> None:
        """
        Download project from Supervisely to the given directory in asynchronous mode.

        :param api: Supervisely API address and token.
        :type api: :class:`~supervisely.api.api.Api`
        :param project_id: Supervisely downloadable project ID.
        :type project_id: int
        :param dest_dir: Destination directory.
        :type dest_dir: str
        :param dataset_ids: Filter datasets by IDs.
        :type dataset_ids: List[int], optional
        :param log_progress: Show uploading progress bar.
        :type log_progress: bool
        :param semaphore: Semaphore to limit the number of concurrent downloads of items.
        :type semaphore: asyncio.Semaphore, optional
        :param progress_cb: Function for tracking download progress.
        :type progress_cb: tqdm or callable, optional
        :param only_image_tags: Download project with only images tags (without objects tags).
        :type only_image_tags: bool, optional
        :param save_image_info: Download images infos or not.
        :type save_image_info: bool, optional
        :param save_images: Download images or not.
        :type save_images: bool, optional
        :param save_image_meta: Download images metadata in JSON format or not.
        :type save_image_meta: bool, optional
        :param images_ids: Filter images by IDs.
        :type images_ids: List[int], optional
        :param resume_download: Resume download enables to download only missing files avoiding erase of existing files.
        :type resume_download: bool, optional
        :param skip_create_readme: Skip creating README.md file. Default is False.
        :type skip_create_readme: bool, optional
        :returns: None
        :rtype: NoneType

        :Usage Example:

            .. code-block:: python

                import os
                from dotenv import load_dotenv

                import supervisely as sly
                from supervisely._utils import run_coroutine

                # Load secrets and create API object from .env file (recommended)
                # Learn more here: https://developer.supervisely.com/getting-started/basics-of-authentication
                if sly.is_development():
                    load_dotenv(os.path.expanduser("~/supervisely.env"))

                api = sly.Api.from_env()

                project_id = 8888
                save_directory = "/path/to/save/projects"

                coroutine = sly.Project.download_async(api, project_id, save_directory)
                run_coroutine(coroutine)
        """
        if kwargs.pop("cache", None) is not None:
            logger.warning(
                "Cache is not supported in async mode and will be ignored. "
                "Use resume_download parameter instead to optimize download process."
            )

        await _download_project_async(
            api=api,
            project_id=project_id,
            dest_dir=dest_dir,
            dataset_ids=dataset_ids,
            log_progress=log_progress,
            semaphore=semaphore,
            only_image_tags=only_image_tags,
            save_image_info=save_image_info,
            save_images=save_images,
            progress_cb=progress_cb,
            save_image_meta=save_image_meta,
            images_ids=images_ids,
            resume_download=resume_download,
            **kwargs,
        )

    def to_coco(
        self,
        dest_dir: Optional[str] = None,
        copy_images: bool = False,
        with_captions: bool = False,
        log_progress: bool = True,
        progress_cb: Optional[Callable] = None,
    ) -> None:
        """
        Convert Supervisely project to COCO format.

        :param dest_dir: Destination directory.
        :type dest_dir: str, optional
        :param copy_images: Copy images to the destination directory.
        :type copy_images: bool
        :param with_captions: Return captions for images.
        :type with_captions: bool
        :param log_progress: Show uploading progress bar.
        :type log_progress: bool
        :param progress_cb: Function for tracking conversion progress (for all items in the project).
        :type progress_cb: callable, optional
        :returns: None
        :rtype: NoneType

        :Usage Example:

            .. code-block:: python

                import supervisely as sly

                # Local folder with Project
                project_directory = "/home/admin/work/supervisely/source/project"

                # Convert Project to COCO format
                sly.Project(project_directory).to_coco(log_progress=True)

                # or

                from supervisely.convert import to_coco
                to_coco(project_directory, dest_dir="./coco_project")
        """
        from supervisely.convert import project_to_coco

        project_to_coco(
            project=self,
            dest_dir=dest_dir,
            copy_images=copy_images,
            with_captions=with_captions,
            log_progress=log_progress,
            progress_cb=progress_cb,
        )

    def to_yolo(
        self,
        dest_dir: Optional[str] = None,
        task_type: Literal["detect", "segment", "pose"] = "detect",
        log_progress: bool = True,
        progress_cb: Optional[Callable] = None,
        val_datasets: Optional[List[str]] = None,
        disabled_keypoints: Union[str, Dict[str, str]] = "include",
    ) -> None:
        """
        Convert Supervisely project to YOLO format.

        :param dest_dir: Destination directory.
        :type dest_dir: str, optional
        :param task_type: Task type for YOLO format. Possible values: 'detection', 'segmentation', 'pose'.
        :type task_type: str, optional
        :param log_progress: Show uploading progress bar.
        :type log_progress: bool
        :param progress_cb: Function for tracking conversion progress (for all items in the project).
        :type progress_cb: callable, optional
        :param val_datasets:    List of dataset names for validation.
                            Full dataset names are required (e.g., 'ds0/nested_ds1/ds3').
                            If specified, datasets from the list will be marked as val, others as train.
                            If not specified, the function will determine the validation datasets automatically.
        :type val_datasets: List[str], optional
        :param disabled_keypoints: How disabled graph nodes are exported, for the "pose" task
                            type. Either "include" (labelled but not visible, trained) or
                            "ignore" (not labelled, skipped), or a dict mapping a class name
                            to one of them. Classes missing from the dict use "include".
                            Ignored for other task types.
        :type disabled_keypoints: str or dict, optional
        :returns: None
        :rtype: NoneType

        :Usage Example:

            .. code-block:: python

                import supervisely as sly

                # Local folder with Project
                project_directory = "/home/admin/work/supervisely/source/project"

                # Convert Project to YOLO format
                sly.Project(project_directory).to_yolo(log_progress=True)

                # or

                from supervisely.convert import to_yolo
                to_yolo(project_directory, dest_dir="./yolo_project")
        """

        from supervisely.convert import project_to_yolo

        return project_to_yolo(
            project=self,
            dest_dir=dest_dir,
            task_type=task_type,
            log_progress=log_progress,
            progress_cb=progress_cb,
            val_datasets=val_datasets,
            disabled_keypoints=disabled_keypoints,
        )

    def to_pascal_voc(
        self,
        dest_dir: Optional[str] = None,
        train_val_split_coef: float = 0.8,
        log_progress: bool = True,
        progress_cb: Optional[Union[tqdm, Callable]] = None,
    ) -> None:
        """
        Convert Supervisely project to Pascal VOC format.

        :param dest_dir: Destination directory.
        :type dest_dir: str, optional
        :param train_val_split_coef: Coefficient for splitting images into train and validation sets.
        :type train_val_split_coef: float, optional
        :param log_progress: Show uploading progress bar.
        :type log_progress: bool
        :param progress_cb: Function for tracking conversion progress (for all items in the project).
        :type progress_cb: callable, optional
        :returns: None
        :rtype: NoneType

        :Usage Example:

            .. code-block:: python

                import supervisely as sly

                # Local folder with Project
                project_directory = "/home/admin/work/supervisely/source/project"

                # Convert Project to YOLO format
                sly.Project(project_directory).to_pascal_voc(log_progress=True)

                # or

                from supervisely.convert import to_pascal_voc
                to_pascal_voc(project_directory, dest_dir="./pascal_voc_project")
        """
        from supervisely.convert import project_to_pascal_voc

        project_to_pascal_voc(
            project=self,
            dest_dir=dest_dir,
            train_val_split_coef=train_val_split_coef,
            log_progress=log_progress,
            progress_cb=progress_cb,
        )


def read_single_project(
    dir: str,
    project_class: Optional[
        Union[
            Project,
            sly.VideoProject,
            sly.VolumeProject,
            sly.PointcloudProject,
            sly.PointcloudEpisodeProject,
        ]
    ] = Project,
) -> Union[
    Project,
    sly.VideoProject,
    sly.VolumeProject,
    sly.PointcloudProject,
    sly.PointcloudEpisodeProject,
]:
    """
    Read project from given directory or tries to find project directory in subdirectories.

    :param dir: Path to directory, which contains project folder or have project folder in any subdirectory.
    :type dir: str
    :param project_class: Project class of arbitrary modality
    :type project_class: Union[:class:`~supervisely.project.project.Project`, :class:`~supervisely.project.video_project.VideoProject`, :class:`~supervisely.project.volume_project.VolumeProject`, :class:`~supervisely.project.pointcloud_project.PointcloudProject`, :class:`~supervisely.project.pointcloud_episode_project.PointcloudEpisodeProject`], optional

    :returns: Project class object of arbitrary modality
    :rtype: Union[:class:`~supervisely.project.project.Project`, :class:`~supervisely.project.video_project.VideoProject`, :class:`~supervisely.project.volume_project.VolumeProject`, :class:`~supervisely.project.pointcloud_project.PointcloudProject`, :class:`~supervisely.project.pointcloud_episode_project.PointcloudEpisodeProject`]
    :raises RuntimeError: if the given directory and it's subdirectories contains more than one valid project folder.
    :raises FileNotFoundError: if the given directory or any of it's subdirectories doesn't contain valid project folder.

    :Usage Example:

        .. code-block:: python

            import supervisely as sly

            proj_dir = "/home/admin/work/supervisely/source/project" # Project directory or directory with project subdirectory.
            project = sly.read_single_project(proj_dir)
    """
    project_dirs = [project_dir for project_dir in find_project_dirs(dir, project_class)]
    if len(project_dirs) > 1:
        raise RuntimeError(
            f"The given directory {dir} and it's subdirectories contains more than one valid project folder. "
            f"The following project folders were found: {project_dirs}. "
            "Ensure that you have only one project in the given directory and it's subdirectories."
        )
    elif len(project_dirs) == 0:
        raise FileNotFoundError(
            f"The given directory {dir} or any of it's subdirectories doesn't contain valid project folder."
        )
    return project_class(project_dirs[0], OpenMode.READ)


def find_project_dirs(dir: str, project_class: Optional[Project] = Project) -> Generator[str]:
    """Yields directories, that contain valid project folder in the given directory or in any of it's subdirectories.
    :param dir: Path to directory, which contains project folder or have project folder in any subdirectory.
    :type dir: str
    :param project_class: :class:`~supervisely.project.project.Project` object
    :type project_class: :class:`~suprevisely.project.project.Project`
    :returns: Generator of paths to directories, that contain meta.json file.
    :rtype: Generator[str]

    :Usage Example:

        .. code-block:: python

            import supervisely as sly
            # Local folder (or any of it's subdirectories) which contains sly.Project files.
            input_directory = "/home/admin/work/supervisely/source"
            for project_dir in sly.find_project_dirs(input_directory):
            project_fs = sly.Project(meta_json_dir, sly.OpenMode.READ)
            # Do something with project_fs
    """
    paths = list_dir_recursively(dir)
    for path in paths:
        if get_file_name_with_ext(path) == "meta.json":
            parent_dir = os.path.dirname(path)
            # A trailing separator makes Project() fail to determine the project name, so it
            # cannot be left on the path. That happens when dir is the project dir itself:
            # os.path.join(dir, "") appends one, and dir may already carry one of its own.
            project_dir = os.path.join(dir, parent_dir) if parent_dir else os.path.normpath(dir)
            try:
                project_class(project_dir, OpenMode.READ)
                yield project_dir
            except Exception:
                pass


def _download_project(
    api: sly.Api,
    project_id: int,
    dest_dir: str,
    dataset_ids: Optional[List[int]] = None,
    log_progress: bool = True,
    batch_size: Optional[int] = 50,
    only_image_tags: Optional[bool] = False,
    save_image_info: Optional[bool] = False,
    save_images: Optional[bool] = True,
    progress_cb: Optional[Callable] = None,
    save_image_meta: Optional[bool] = False,
    images_ids: Optional[List[int]] = None,
    resume_download: Optional[bool] = False,
    **kwargs,
):
    download_blob_files = kwargs.pop("download_blob_files", False)
    skip_create_readme = kwargs.pop("skip_create_readme", False)

    dataset_ids = set(dataset_ids) if (dataset_ids is not None) else None
    project_fs = None

    meta = ProjectMeta.from_json(api.project.get_meta(project_id, with_settings=True))
    if os.path.exists(dest_dir) and resume_download:
        dump_json_file(meta.to_json(), os.path.join(dest_dir, "meta.json"))
        try:
            project_fs = Project(dest_dir, OpenMode.READ)
        except RuntimeError as e:
            if "Project is empty" in str(e):
                clean_dir(dest_dir)
                project_fs = None
            else:
                raise
    if project_fs is None:
        project_fs = Project(dest_dir, OpenMode.CREATE)
    project_fs.set_meta(meta)

    if progress_cb is not None:
        log_progress = False

    id_to_tagmeta = None
    if only_image_tags is True:
        id_to_tagmeta = meta.tag_metas.get_id_mapping()

    existing_datasets = {dataset.path: dataset for dataset in project_fs.datasets}
    for parents, dataset in api.dataset.tree(project_id):
        blob_files_to_download = {}
        dataset_path = Dataset._get_dataset_path(dataset.name, parents)
        dataset_id = dataset.id
        if dataset_ids is not None and dataset_id not in dataset_ids:
            continue

        if dataset_path in existing_datasets:
            dataset_fs = existing_datasets[dataset_path]
        else:
            dataset_fs = project_fs.create_dataset(dataset.name, dataset_path)

        all_images = api.image.get_list(dataset_id, force_metadata_for_links=False)
        images = [image for image in all_images if images_ids is None or image.id in images_ids]
        ds_total = len(images)

        ds_progress = progress_cb
        if log_progress is True:
            ds_progress = tqdm_sly(
                desc="Downloading images from {!r}".format(dataset.name),
                total=ds_total,
            )

        anns_progress = None
        if log_progress or progress_cb is not None:
            anns_progress = tqdm_sly(
                desc="Downloading annotations from {!r}".format(dataset.name),
                total=ds_total,
                leave=False,
            )

        with ApiContext(
            api,
            project_id=project_id,
            dataset_id=dataset_id,
            project_meta=meta,
        ):
            for batch in batched(images, batch_size):
                batch: List[ImageInfo]
                image_ids = [image_info.id for image_info in batch]
                image_names = [image_info.name for image_info in batch]

                existing_image_infos: Dict[str, ImageInfo] = {}
                for image_name in image_names:
                    try:
                        image_info = dataset_fs.get_item_info(image_name)
                    except:
                        image_info = None
                    existing_image_infos[image_name] = image_info

                indexes_to_download = []
                for i, image_info in enumerate(batch):
                    existing_image_info = existing_image_infos[image_info.name]
                    if (
                        existing_image_info is None
                        or existing_image_info.updated_at != image_info.updated_at
                    ):
                        indexes_to_download.append(i)

                # Collect images that was added to the project as offsets from archive in Team Files
                indexes_with_offsets = []
                for idx in indexes_to_download:
                    image_info: ImageInfo = batch[idx]
                    if image_info.related_data_id is not None:
                        blob_files_to_download[image_info.related_data_id] = image_info.download_id
                        indexes_with_offsets.append(idx)

                # Download images in numpy format
                batch_imgs_bytes = [None] * len(image_ids)
                if save_images and indexes_to_download:

                    # For a lot of small files that stored in blob file. Downloads blob files to optimize download process.
                    if download_blob_files and len(indexes_with_offsets) > 0:
                        bytes_indexes_to_download = indexes_to_download.copy()
                        for blob_file_id, download_id in blob_files_to_download.items():
                            if blob_file_id not in project_fs.blob_files:
                                api.image.download_blob_file(
                                    project_id=project_id,
                                    download_id=download_id,
                                    path=os.path.join(project_fs.blob_dir, f"{blob_file_id}.tar"),
                                    log_progress=(
                                        True if log_progress or progress_cb is not None else False
                                    ),
                                )
                                project_fs.add_blob_file(blob_file_id)

                            # Process blob image offsets
                            offsets_file_name = f"{blob_file_id}{OFFSETS_PKL_SUFFIX}"
                            offsets_file_path = os.path.join(
                                dataset_fs.directory, offsets_file_name
                            )

                            # Initialize counter for total image offsets for this blob file
                            total_offsets_count = 0
                            current_batch = []

                            # Get offsets from image infos
                            for idx in indexes_with_offsets:
                                image_info = batch[idx]
                                if image_info.related_data_id == blob_file_id:
                                    blob_image_info = BlobImageInfo(
                                        name=image_info.name,
                                        offset_start=image_info.offset_start,
                                        offset_end=image_info.offset_end,
                                    )
                                    current_batch.append(blob_image_info)
                                    bytes_indexes_to_download.remove(idx)

                                    # When batch size is reached, dump to file
                                    if len(current_batch) >= OFFSETS_PKL_BATCH_SIZE:
                                        BlobImageInfo.dump_to_pickle(
                                            current_batch, offsets_file_path
                                        )
                                        total_offsets_count += len(current_batch)
                                        current_batch = []
                            # Dump any remaining items in the last batch
                            if len(current_batch) > 0:
                                BlobImageInfo.dump_to_pickle(current_batch, offsets_file_path)
                                total_offsets_count += len(current_batch)

                            if total_offsets_count > 0:
                                logger.debug(
                                    f"Saved {total_offsets_count} image offsets for {blob_file_id} to {offsets_file_path} in {(total_offsets_count + OFFSETS_PKL_BATCH_SIZE - 1) // OFFSETS_PKL_BATCH_SIZE} batches"
                                )
                                ds_progress(total_offsets_count)

                            image_ids_to_download = [
                                image_ids[i] for i in bytes_indexes_to_download
                            ]
                            for index, img in zip(
                                bytes_indexes_to_download,
                                api.image.download_bytes(
                                    dataset_id,
                                    image_ids_to_download,
                                    progress_cb=ds_progress,
                                ),
                            ):
                                batch_imgs_bytes[index] = img
                    # If you want to download images in classic way
                    else:
                        image_ids_to_download = [image_ids[i] for i in indexes_to_download]
                        for index, img in zip(
                            indexes_to_download,
                            api.image.download_bytes(
                                dataset_id,
                                image_ids_to_download,
                                progress_cb=ds_progress,
                            ),
                        ):
                            batch_imgs_bytes[index] = img

                if ds_progress is not None:
                    ds_progress(len(batch) - len(indexes_to_download))

                # download annotations in json format
                ann_jsons = [None] * len(image_ids)
                if only_image_tags is False:
                    if indexes_to_download:
                        for index, ann_info in zip(
                            indexes_to_download,
                            api.annotation.download_batch(
                                dataset_id,
                                [image_ids[i] for i in indexes_to_download],
                                progress_cb=anns_progress,
                            ),
                        ):
                            ann_jsons[index] = ann_info.annotation
                else:
                    if indexes_to_download:
                        for index in indexes_to_download:
                            image_info = batch[index]
                            tags = TagCollection.from_api_response(
                                image_info.tags,
                                meta.tag_metas,
                                id_to_tagmeta,
                            )
                            tmp_ann = Annotation(
                                img_size=(image_info.height, image_info.width), img_tags=tags
                            )
                            ann_jsons[index] = tmp_ann.to_json()
                            if anns_progress is not None:
                                anns_progress(len(indexes_to_download))
                if anns_progress is not None:
                    anns_progress(len(batch) - len(indexes_to_download))

                for img_info, name, img_bytes, ann in zip(
                    batch, image_names, batch_imgs_bytes, ann_jsons
                ):
                    dataset_fs: Dataset
                    # to fix already downloaded images that doesn't have info files
                    dataset_fs.delete_item(name)
                    dataset_fs.add_item_raw_bytes(
                        item_name=name,
                        item_raw_bytes=img_bytes if save_images is True else None,
                        ann=dataset_fs.get_ann(name, meta) if ann is None else ann,
                        img_info=img_info if save_image_info is True else None,
                    )

        if save_image_meta:
            meta_dir = dataset_fs.meta_dir
            for image_info in images:
                if image_info.meta:
                    sly.fs.mkdir(meta_dir)
                    sly.json.dump_json_file(
                        image_info.meta, dataset_fs.get_item_meta_path(image_info.name)
                    )

        # delete redundant items
        items_names_set = set([img.name for img in all_images])
        for item_name in dataset_fs.get_items_names():
            if item_name not in items_names_set:
                dataset_fs.delete_item(item_name)
    if not skip_create_readme:
        try:
            if download_blob_files:
                project_info = api.project.get_info_by_id(project_id)
                create_blob_readme(project_fs=project_fs, project_info=project_info, api=api)
            else:
                create_readme(dest_dir, project_id, api)
        except Exception as e:
            logger.info(f"There was an error while creating README: {e}")


def upload_project(
    dir: str,
    api: Api,
    workspace_id: int,
    project_name: Optional[str] = None,
    log_progress: bool = True,
    progress_cb: Optional[Union[tqdm, Callable]] = None,
    project_id: Optional[int] = None,
) -> Tuple[int, str]:
    project_fs = read_single_project(dir)

    if not project_id:
        if project_name is None:
            project_name = project_fs.name

        if api.project.exists(workspace_id, project_name):
            project_name = api.project.get_free_name(workspace_id, project_name)

        project = api.project.create(workspace_id, project_name, change_name_if_conflict=True)
    else:
        project = api.project.get_info_by_id(project_id)
    updated_meta = api.project.update_meta(project.id, project_fs.meta.to_json())

    if progress_cb is not None:
        log_progress = False

    # image_id_dct, anns_paths_dct = {}, {}
    dataset_map = {}

    total_blob_size = 0
    upload_blob_progress = None
    src_paths = []
    dst_paths = []
    for blob_file in project_fs.blob_files:
        if log_progress:
            total_blob_size += os.path.getsize(os.path.join(project_fs.blob_dir, blob_file))
        src_paths.append(os.path.join(project_fs.blob_dir, blob_file))
        dst_paths.append(os.path.join(f"/{TF_BLOB_DIR}", blob_file))
    if log_progress and len(src_paths) > 0:
        upload_blob_progress = tqdm_sly(
            desc="Uploading blob files", total=total_blob_size, unit="B", unit_scale=True
        )
    if len(src_paths) > 0:
        blob_file_infos = api.file.upload_bulk(
            team_id=project.team_id,
            src_paths=src_paths,
            dst_paths=dst_paths,
            progress_cb=upload_blob_progress,
        )
    else:
        blob_file_infos = []

    for ds_fs in project_fs.datasets:
        logger.debug(f"Processing dataset: {ds_fs.name}")
        if len(ds_fs.parents) > 0:
            parent = f"{os.path.sep}".join(ds_fs.parents)
            parent_id = dataset_map.get(parent)

        else:
            parent = ""
            parent_id = None
        dataset = api.dataset.create(project.id, ds_fs.short_name, parent_id=parent_id)
        dataset_map[os.path.join(parent, dataset.name)] = dataset.id
        ds_fs: Dataset

        with ApiContext(
            api,
            project_id=project.id,
            dataset_id=dataset.id,
            project_meta=updated_meta,
        ):
            names, img_paths, img_infos, ann_paths = [], [], [], []
            for item_name in ds_fs:
                img_path, ann_path = ds_fs.get_item_paths(item_name)
                img_info_path = ds_fs.get_img_info_path(item_name)

                names.append(item_name)
                img_paths.append(img_path)
                ann_paths.append(ann_path)

                if os.path.isfile(img_info_path):
                    img_infos.append(ds_fs.get_image_info(item_name=item_name))
                else:
                    img_infos.append(None)

            # img_paths = list(filter(lambda x: os.path.isfile(x), img_paths))
            source_img_paths_len = len(img_paths)
            valid_indices = []
            valid_paths = []
            offset_indices = []
            for i, path in enumerate(img_paths):
                if os.path.isfile(path):
                    valid_indices.append(i)
                    valid_paths.append(path)
                elif len(project_fs.blob_files) > 0:
                    offset_indices.append(i)
                else:
                    if img_infos[i] is not None:
                        logger.debug(f"Image will be uploaded by image_info: {names[i]}")
                    else:
                        logger.warning(
                            f"Image and image info file not found, image will be skipped: {names[i]}"
                        )
            img_paths = valid_paths
            ann_paths = list(filter(lambda x: os.path.isfile(x), ann_paths))
            # Create a mapping from name to index position for quick lookups
            offset_name_to_idx = {names[i]: i for i in offset_indices}
            metas = [{} for _ in names]

            img_infos_count = sum(1 for item in img_infos if item is not None)

            if len(img_paths) == 0 and img_infos_count == 0 and len(offset_indices) == 0:
                # Dataset is empty
                continue

            # Resolve from the dataset itself: dir may be an ancestor of the project dir, and
            # ds_fs.name is relative to the project, so joining them missed the meta dir and
            # silently dropped every image meta.
            meta_dir = ds_fs.meta_dir
            if os.path.isdir(meta_dir):
                metas = []
                for name in names:
                    meta_path = os.path.join(meta_dir, name + ".json")
                    if os.path.isfile(meta_path):
                        metas.append(sly.json.load_json_file(meta_path))
                    else:
                        metas.append({})

            ds_progress = progress_cb
            if log_progress is True:
                ds_progress = tqdm_sly(
                    desc="Uploading images to {!r}".format(dataset.name),
                    total=len(names),
                )

            if img_infos_count != 0:
                merged_metas = []
                for img_info, meta in zip(img_infos, metas):
                    if img_info is None:
                        merged_metas.append(meta)
                        continue
                    merged_meta = {**(img_info.meta or {}), **meta}
                    merged_metas.append(merged_meta)
                metas = merged_metas

            if len(img_paths) != 0 or len(offset_indices) != 0:

                uploaded_img_infos = [None] * source_img_paths_len
                uploaded_img_infos_paths = api.image.upload_paths(
                    dataset_id=dataset.id,
                    names=[name for i, name in enumerate(names) if i in valid_indices],
                    paths=img_paths,
                    progress_cb=ds_progress,
                    metas=[metas[i] for i in valid_indices],
                )
                for i, img_info in zip(valid_indices, uploaded_img_infos_paths):
                    uploaded_img_infos[i] = img_info
                for blob_offsets in ds_fs.blob_offsets:
                    blob_file = None
                    for blob_file_info in blob_file_infos:
                        if Path(blob_file_info.name).stem == removesuffix(
                            Path(blob_offsets).name, OFFSETS_PKL_SUFFIX
                        ):
                            blob_file = blob_file_info
                            break

                    if blob_file is None:
                        raise ValueError(
                            f"Cannot find blob file for offsets: {blob_offsets}. "
                            f"Check the Team File directory '{TF_BLOB_DIR}', corresponding blob file should be uploaded."
                        )
                    uploaded_img_infos_offsets = api.image.upload_by_offsets_generator(
                        dataset=dataset,
                        team_file_id=blob_file.id,
                        offsets_file_path=blob_offsets,
                        progress_cb=ds_progress,
                        metas={names[i]: metas[i] for i in offset_indices},
                    )
                    for img_info_batch in uploaded_img_infos_offsets:
                        for img_info in img_info_batch:
                            idx = offset_name_to_idx.get(img_info.name)
                            if idx is not None:
                                uploaded_img_infos[idx] = img_info
            elif img_infos_count != 0:
                if img_infos_count != len(names):
                    raise ValueError(
                        f"Cannot upload Project: image info files count ({img_infos_count}) doesn't match with images count ({len(names)}) that are going to be uploaded. "
                        "Check the directory structure, all annotation files should have corresponding image info files."
                    )
                uploaded_img_infos = api.image.upload_ids(
                    dataset_id=dataset.id,
                    names=names,
                    ids=[img_info.id for img_info in img_infos],
                    progress_cb=ds_progress,
                    metas=metas,
                )
            else:
                raise ValueError(
                    "Cannot upload Project: img_paths is empty and img_infos_paths is empty"
                )
            # image_id_dct[ds_fs.name] =
            image_ids = [img_info.id for img_info in uploaded_img_infos]
            # anns_paths_dct[ds_fs.name] = ann_paths

            anns_progress = None
            if log_progress or progress_cb is not None:
                anns_progress = tqdm_sly(
                    desc="Uploading annotations to {!r}".format(dataset.name),
                    total=len(image_ids),
                    leave=False,
                )
            api.annotation.upload_paths(image_ids, ann_paths, anns_progress)

    return project.id, project.name


def download_project(
    api: Api,
    project_id: int,
    dest_dir: str,
    dataset_ids: Optional[List[int]] = None,
    log_progress: bool = True,
    batch_size: Optional[int] = 50,
    cache: Optional[FileCache] = None,
    progress_cb: Optional[Union[tqdm, Callable]] = None,
    only_image_tags: Optional[bool] = False,
    save_image_info: Optional[bool] = False,
    save_images: bool = True,
    save_image_meta: bool = False,
    images_ids: Optional[List[int]] = None,
    resume_download: Optional[bool] = False,
    **kwargs,
) -> None:
    """
    Download image project to the local directory.

    :param api: Supervisely API address and token.
    :type api: :class:`~supervisely.api.api.Api`
    :param project_id: Project ID to download
    :type project_id: int
    :param dest_dir: Destination path to local directory.
    :type dest_dir: str
    :param dataset_ids: Specified list of Dataset IDs which will be downloaded.
    :type dataset_ids: list(int), optional
    :param log_progress: Show downloading logs in the output. By default, it is True.
    :type log_progress: bool, optional
    :param batch_size: Size of a downloading batch.
    :type batch_size: int, optional
    :param cache: Cache of downloading files.
    :type cache: :class:`~supervisely.io.fs_cache.FileCache`, optional
    :param progress_cb: Function for tracking download progress.
    :type progress_cb: tqdm or callable, optional
    :param only_image_tags: Specify if downloading images only with image tags. Alternatively, full annotations will be downloaded.
    :type only_image_tags: bool, optional
    :param save_image_info: Include image info in the download.
    :type save_image_info, bool, optional
    :param save_images: Include images in the download.
    :type save_images, bool, optional
    :param save_image_meta: Include images metadata in JSON format in the download.
    :type save_imgge_meta: bool, optional
    :param images_ids: Specified list of Image IDs which will be downloaded.
    :type images_ids: list(int), optional
    :param resume_download: Resume download enables to download only missing files avoiding erase of existing files.
    :type resume_download: bool, optional
    :param download_blob_files: Default is False. It will download images in classic way.
                                If True, it will download blob files, if they are present in the project, to optimize download process.
    :type download_blob_files: bool, optional
    :param skip_create_readme: Skip creating README.md file. Default is False.
    :type skip_create_readme: bool, optional
    :returns: None.
    :rtype: NoneType

    :Usage Example:

        .. code-block:: python

            import os
            from tqdm import tqdm
            from dotenv import load_dotenv

            import supervisely as sly

            # Load secrets and create API object from .env file (recommended)
            # Learn more here: https://developer.supervisely.com/getting-started/basics-of-authentication
            if sly.is_development():
                load_dotenv(os.path.expanduser("~/supervisely.env"))

            api = sly.Api.from_env()

            dest_dir = 'your/local/dest/dir'

            # Download image project
            project_id = 17732
            project_info = api.project.get_info_by_id(project_id)
            num_images = project_info.items_count

            p = tqdm(desc="Downloading image project", total=num_images)
            sly.download(
                api,
                project_id,
                dest_dir,
                progress_cb=p,
            )
    """
    if cache is None:
        _download_project(
            api,
            project_id,
            dest_dir,
            dataset_ids,
            log_progress,
            batch_size,
            only_image_tags=only_image_tags,
            save_image_info=save_image_info,
            save_images=save_images,
            progress_cb=progress_cb,
            save_image_meta=save_image_meta,
            images_ids=images_ids,
            resume_download=resume_download,
            **kwargs,
        )
    else:
        _download_project_optimized(
            api,
            project_id,
            dest_dir,
            dataset_ids,
            cache,
            progress_cb,
            only_image_tags=only_image_tags,
            save_image_info=save_image_info,
            save_images=save_images,
            log_progress=log_progress,
            images_ids=images_ids,
            **kwargs,
        )


def _download_project_optimized(
    api: Api,
    project_id,
    project_dir,
    datasets_whitelist=None,
    cache=None,
    progress_cb=None,
    only_image_tags=False,
    save_image_info=False,
    save_images=True,
    log_progress=True,
    images_ids: List[int] = None,
    **kwargs,
):

    skip_create_readme = kwargs.pop("skip_create_readme", False)

    project_info = api.project.get_info_by_id(project_id)
    project_id = project_info.id
    logger.info("Annotations are not cached (always download latest version from server)")
    project_fs = Project(project_dir, OpenMode.CREATE)
    meta = ProjectMeta.from_json(api.project.get_meta(project_id, with_settings=True))
    project_fs.set_meta(meta)

    if progress_cb is not None:
        log_progress = False

    for parents, dataset in api.dataset.tree(project_id):
        dataset_path = Dataset._get_dataset_path(dataset.name, parents)
        need_download = True

        if datasets_whitelist is not None and dataset.id not in datasets_whitelist:
            need_download = False

        if need_download is True:
            ds_progress = progress_cb
            if log_progress:
                ds_total = dataset.images_count
                if images_ids is not None:
                    ds_total = len(
                        api.image.get_list(
                            dataset.id,
                            filters=[{"field": "id", "operator": "in", "value": images_ids}],
                        )
                    )
                ds_progress = tqdm_sly(
                    desc="Downloading images from {!r}".format(dataset.name),
                    total=ds_total,
                )
            dataset_fs = project_fs.create_dataset(dataset.name, dataset_path)
            _download_dataset(
                api,
                dataset_fs,
                dataset.id,
                cache=cache,
                progress_cb=ds_progress,
                project_meta=meta,
                only_image_tags=only_image_tags,
                save_image_info=save_image_info,
                save_images=save_images,
                images_ids=images_ids,
            )
    if not skip_create_readme:
        try:
            create_readme(project_dir, project_id, api)
        except Exception as e:
            logger.info(f"There was an error while creating README: {e}")


def _split_images_by_cache(images, cache):
    images_to_download = []
    images_in_cache = []
    images_cache_paths = []
    for image in images:
        _, effective_ext = os.path.splitext(image.name)
        if len(effective_ext) == 0:
            # Fallback for the old format where we were cutting off extensions from image names.
            effective_ext = image.ext
        cache_path = cache.check_storage_object(image.hash, effective_ext)
        if cache_path is None:
            images_to_download.append(image)
        else:
            images_in_cache.append(image)
            images_cache_paths.append(cache_path)
    return images_to_download, images_in_cache, images_cache_paths


def _maybe_append_image_extension(name, ext):
    name_split = os.path.splitext(name)
    if name_split[1] == "":
        normalized_ext = ("." + ext).replace("..", ".")
        result = name + normalized_ext
        sly_image.validate_ext(result)
    else:
        result = name
    return result


def _download_dataset(
    api: Api,
    dataset: Dataset,
    dataset_id: int,
    cache=None,
    progress_cb=None,
    project_meta: ProjectMeta = None,
    only_image_tags=False,
    save_image_info=False,
    save_images=True,
    images_ids: List[int] = None,
):
    image_filters = None
    if images_ids is not None:
        image_filters = [{"field": "id", "operator": "in", "value": images_ids}]
    images = api.image.get_list(dataset_id, filters=image_filters)
    images_to_download = images
    if only_image_tags is True:
        if project_meta is None:
            raise ValueError("Project Meta is not defined")
        # pylint: disable=possibly-used-before-assignment
        id_to_tagmeta = project_meta.tag_metas.get_id_mapping()

    anns_progress = None
    if progress_cb is not None:
        anns_progress = tqdm_sly(
            desc="Downloading annotations from {!r}".format(dataset.name),
            total=len(images),
            leave=False,
        )
    # copy images from cache to task folder and download corresponding annotations
    if cache:
        (
            images_to_download,
            images_in_cache,
            images_cache_paths,
        ) = _split_images_by_cache(images, cache)
        if len(images_to_download) + len(images_in_cache) != len(images):
            raise RuntimeError("Error with images cache during download. Please contact support.")
        logger.info(
            f"Download dataset: {dataset.name}",
            extra={
                "total": len(images),
                "in cache": len(images_in_cache),
                "to download": len(images_to_download),
            },
        )
        if len(images_in_cache) > 0:
            img_cache_ids = [img_info.id for img_info in images_in_cache]

            if only_image_tags is False:
                with ApiContext(
                    api,
                    dataset_id=dataset_id,
                    project_meta=project_meta,
                ):
                    ann_info_list = api.annotation.download_batch(
                        dataset_id, img_cache_ids, anns_progress
                    )
                    img_name_to_ann = {ann.image_id: ann.annotation for ann in ann_info_list}
            else:
                img_name_to_ann = {}
                for image_info in images_in_cache:
                    # pylint: disable=possibly-used-before-assignment
                    tags = TagCollection.from_api_response(
                        image_info.tags,
                        project_meta.tag_metas,
                        id_to_tagmeta,
                    )
                    tmp_ann = Annotation(
                        img_size=(image_info.height, image_info.width), img_tags=tags
                    )
                    img_name_to_ann[image_info.id] = tmp_ann.to_json()
                if progress_cb is not None:
                    progress_cb(len(images_in_cache))

            for batch in batched(list(zip(images_in_cache, images_cache_paths)), batch_size=50):
                for img_info, img_cache_path in batch:
                    item_name = _maybe_append_image_extension(img_info.name, img_info.ext)
                    img_info_to_add = None
                    if save_image_info is True:
                        img_info_to_add = img_info
                    dataset.add_item_file(
                        item_name,
                        item_path=img_cache_path if save_images is True else None,
                        ann=img_name_to_ann[img_info.id],
                        _validate_item=False,
                        _use_hardlink=True,
                        item_info=img_info_to_add,
                    )
                if progress_cb is not None:
                    progress_cb(len(batch))

    # download images from server
    if len(images_to_download) > 0:
        # prepare lists for api methods
        img_ids = []
        img_paths = []
        for img_info in images_to_download:
            img_ids.append(img_info.id)
            img_paths.append(
                os.path.join(
                    dataset.item_dir,
                    _maybe_append_image_extension(img_info.name, img_info.ext),
                )
            )

        # download annotations
        if only_image_tags is False:
            ann_info_list = api.annotation.download_batch(dataset_id, img_ids, anns_progress)
            img_name_to_ann = {ann.image_id: ann.annotation for ann in ann_info_list}
        else:
            img_name_to_ann = {}
            for image_info in images_to_download:
                tags = TagCollection.from_api_response(
                    image_info.tags, project_meta.tag_metas, id_to_tagmeta
                )
                tmp_ann = Annotation(img_size=(image_info.height, image_info.width), img_tags=tags)
                img_name_to_ann[image_info.id] = tmp_ann.to_json()
            if progress_cb is not None:
                progress_cb(len(images_to_download))

        # download images and write to dataset
        for img_info_batch in batched(images_to_download):
            if save_images:
                images_ids_batch = [image_info.id for image_info in img_info_batch]
                images_nps = api.image.download_nps(
                    dataset_id, images_ids_batch, progress_cb=progress_cb
                )
            else:
                images_nps = [None] * len(img_info_batch)
            for index, image_np in enumerate(images_nps):
                img_info = img_info_batch[index]
                image_name = _maybe_append_image_extension(img_info.name, img_info.ext)

                dataset.add_item_np(
                    item_name=image_name,
                    img=image_np if save_images is True else None,
                    ann=img_name_to_ann[img_info.id],
                    img_info=img_info if save_image_info is True else None,
                )
        if cache is not None and save_images is True:
            img_hashes = [img_info.hash for img_info in images_to_download]
            cache.write_objects(img_paths, img_hashes)


def create_readme(
    project_dir: str,
    project_id: int,
    api: sly.Api,
) -> str:
    """Creates a README.md file using the template, adds general information
    about the project and creates a dataset structure section.

    :param project_dir: Path to the project directory.
    :type project_dir: str
    :param project_id: Project ID.
    :type project_id: int
    :param api: Supervisely API address and token.
    :type api: :class:`~supervisely.api.api.Api`
    :returns: Path to the created README.md file.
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

            project_id = 123
            project_dir = "/path/to/project"

            readme_path = sly.create_readme(project_dir, project_id, api)
            print(f"README.md file was created at {readme_path}")
    """
    current_path = os.path.dirname(os.path.abspath(__file__))
    template_path = os.path.join(current_path, "readme_template.md")
    with open(template_path, "r") as file:
        template = file.read()

    project_info = api.project.get_info_by_id(project_id)

    sly.fs.mkdir(project_dir)
    readme_path = os.path.join(project_dir, "README.md")

    template = template.replace("{{general_info}}", _project_info_md(project_info))

    template = template.replace(
        "{{dataset_structure_info}}", _dataset_structure_md(project_info, api)
    )

    template = template.replace(
        "{{dataset_description_info}}", _dataset_descriptions_md(project_info, api)
    )

    with open(readme_path, "w") as f:
        f.write(template)
    return readme_path


def _dataset_blob_structure_md(
    project_fs: Project,
    project_info: sly.ProjectInfo,
    entity_limit: Optional[int] = 2,
) -> str:
    """
    Creates a markdown string with the dataset structure of the project.
    Supports only images and videos projects.

    :project_fs: Project file system.
    :type project_fs: :class:`~supervisely.project.project.Project`
    :param project_info: Project information.
    :type project_info: :class:`~supervisely.api.project_api.ProjectInfo`
    :param entity_limit: The maximum number of entities to display in the README.
    :type entity_limit: int, optional
    :returns: Markdown string with the dataset structure of the project.
    :rtype: str
    """
    supported_project_types = [sly.ProjectType.IMAGES.value]
    if project_info.type not in supported_project_types:
        return ""

    entity_icons = {
        "images": " 🏞️ ",
        "blob_files": " 📦 ",
        "pkl_files": " 📄 ",
        "annotations": " 📝 ",
    }
    dataset_icon = " 📂 "
    folder_icon = " 📁 "

    result_md = f"🗂️ {project_info.name}<br>"

    # Add project-level blob files
    if os.path.exists(project_fs.blob_dir) and project_fs.blob_files:
        result_md += "┣" + folder_icon + f"{Project.blob_dir_name}<br>"
        blob_files = [entry.name for entry in os.scandir(project_fs.blob_dir) if entry.is_file()]

        for idx, blob_file in enumerate(blob_files):
            if idx == entity_limit and len(blob_files) > entity_limit:
                result_md += "┃ ┗ ... " + str(len(blob_files) - entity_limit) + " more<br>"
                break
            symbol = "┗" if idx == len(blob_files) - 1 or idx == entity_limit - 1 else "┣"
            result_md += "┃ " + symbol + entity_icons["blob_files"] + blob_file + "<br>"

    # Build a dataset hierarchy tree
    dataset_tree = {}
    root_datasets = []

    # First pass: create nodes for all datasets
    for dataset in project_fs.datasets:
        dataset_tree[dataset.directory] = {
            "dataset": dataset,
            "children": [],
            "parent_dir": os.path.dirname(dataset.directory) if dataset.parents else None,
        }

    # Second pass: build parent-child relationships
    for dir_path, node in dataset_tree.items():
        parent_dir = node["parent_dir"]
        if parent_dir in dataset_tree:
            dataset_tree[parent_dir]["children"].append(dir_path)
        else:
            root_datasets.append(dir_path)

    # Function to recursively render the dataset tree
    def render_tree(dir_path, prefix=""):
        nonlocal result_md
        node = dataset_tree[dir_path]
        dataset = node["dataset"]
        children = node["children"]

        # Create dataset display with proper path
        dataset_path = Dataset._get_dataset_path(dataset.name, dataset.parents)
        result_md += prefix + "┣" + dataset_icon + f"[{dataset.name}]({dataset_path})<br>"

        # Set indentation for dataset content
        content_prefix = prefix + "┃ "

        # Add pkl files at the dataset level
        offset_files = [
            entry.name
            for entry in os.scandir(dataset.directory)
            if entry.is_file() and entry.name.endswith(".pkl")
        ]

        if offset_files:
            for idx, pkl_file in enumerate(offset_files):
                last_file = idx == len(offset_files) - 1
                has_more_content = (
                    os.path.exists(dataset.img_dir) or os.path.exists(dataset.ann_dir) or children
                )
                symbol = "┗" if last_file and not has_more_content else "┣"
                result_md += content_prefix + symbol + entity_icons["pkl_files"] + pkl_file + "<br>"

        # Add img directory
        if os.path.exists(dataset.img_dir):
            has_ann_dir = os.path.exists(dataset.ann_dir)
            has_more_content = has_ann_dir or children
            symbol = "┣" if has_more_content else "┗"
            result_md += content_prefix + symbol + folder_icon + "img<br>"

            # Add image files
            entities = [entry.name for entry in os.scandir(dataset.img_dir) if entry.is_file()]
            entities = sorted(entities)
            selected_entities = entities[: min(len(entities), entity_limit)]

            img_prefix = content_prefix + "┃ "
            for idx, entity in enumerate(selected_entities):
                last_img = idx == len(selected_entities) - 1
                symbol = "┗" if last_img and len(entities) <= entity_limit else "┣"
                result_md += img_prefix + symbol + entity_icons["images"] + entity + "<br>"

            if len(entities) > entity_limit:
                result_md += img_prefix + "┗ ... " + str(len(entities) - entity_limit) + " more<br>"

        # Add ann directory
        if os.path.exists(dataset.ann_dir):
            has_more_content = bool(children)
            symbol = "┣"
            result_md += content_prefix + "┣" + folder_icon + "ann<br>"

            anns = [entry.name for entry in os.scandir(dataset.ann_dir) if entry.is_file()]
            anns = sorted(anns)

            # Try to match annotations with displayed images
            possible_anns = [f"{entity}.json" for entity in selected_entities]
            matched_anns = [pa for pa in possible_anns if pa in anns]

            # Add additional annotations if we haven't reached the limit
            if len(matched_anns) < min(entity_limit, len(anns)):
                for ann in anns:
                    if ann not in matched_anns and len(matched_anns) < entity_limit:
                        matched_anns.append(ann)

            ann_prefix = content_prefix + "┃ "
            for idx, ann in enumerate(matched_anns):
                last_ann = idx == len(matched_anns) - 1
                symbol = "┗" if last_ann and len(anns) <= entity_limit else "┣"
                result_md += ann_prefix + symbol + entity_icons["annotations"] + ann + "<br>"

            if len(anns) > entity_limit:
                result_md += ann_prefix + "┗ ... " + str(len(anns) - entity_limit) + " more<br>"

            if not has_more_content:
                result_md += content_prefix + "...<br>"
        # Recursively render child datasets
        for idx, child_dir in enumerate(children):
            render_tree(child_dir, content_prefix)

    # Start rendering from root datasets
    for root_dir in sorted(root_datasets):
        render_tree(root_dir)

    return result_md


def create_blob_readme(
    project_fs: Project,
    project_info: ProjectInfo,
    api: Api,
) -> str:
    """Creates a README.md file using the template, adds general information
    about the project and creates a dataset structure section.

    :param project_fs: Project file system.
    :type project_fs: :class:`~supervisely.project.project.Project`
    :param project_info: Project information.
    :type project_info: :class:`~supervisely.api.project_api.ProjectInfo`
    :returns: Path to the created README.md file.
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

            project_id = 123
            project_dir = "/path/to/project"

            readme_path = sly.create_readme(project_dir, project_id, api)

            print(f"README.md file was created at {readme_path}")
    """
    current_path = os.path.dirname(os.path.abspath(__file__))
    template_path = os.path.join(current_path, "readme_template.md")
    with open(template_path, "r") as file:
        template = file.read()

    readme_path = os.path.join(project_fs.directory, "README.md")

    template = template.replace("{{general_info}}", _project_info_md(project_info))

    template = template.replace(
        "{{dataset_structure_info}}", _dataset_blob_structure_md(project_fs, project_info)
    )
    template = template.replace(
        "{{dataset_description_info}}", _dataset_descriptions_md(project_info, api)
    )
    with open(readme_path, "w") as f:
        f.write(template)
    return readme_path


def _project_info_md(project_info: sly.ProjectInfo) -> str:
    """Creates a markdown string with general information about the project
    using the fields of the ProjectInfo NamedTuple.

    :param project_info: Project information.
    :type project_info: :class:`~supervisely.api.project_api.ProjectInfo`
    :returns: Markdown string with general information about the project.
    :rtype: str
    """
    result_md = ""
    # Iterating over fields of a NamedTuple.
    for field in project_info._fields:
        value = getattr(project_info, field)
        if not value or not isinstance(value, (str, int)):
            # To avoid useless information in the README.
            continue
        result_md += f"\n**{snake_to_human(field)}:** {value}<br>"

    return result_md


def _dataset_structure_md(
    project_info: ProjectInfo, api: Api, entity_limit: Optional[int] = 4
) -> str:
    """Creates a markdown string with the dataset structure of the project.
    Supports only images and videos projects.

    :param project_info: Project information.
    :type project_info: :class:`~supervisely.api.project_api.ProjectInfo`
    :param api: Supervisely API address and token.
    :type api: :class:`~supervisely.api.api.Api`
    :param entity_limit: The maximum number of entities to display in the README.
                        This is the limit for top level datasets and items in the dataset at the same time.
    :type entity_limit: int, optional
    :returns: Markdown string with the dataset structure of the project.
    :rtype: str
    """
    # TODO: Add support for other project types.
    supported_project_types = [sly.ProjectType.IMAGES.value, sly.ProjectType.VIDEOS.value]
    if project_info.type not in supported_project_types:
        return ""

    list_functions = {
        "images": api.image.get_list,
        "videos": api.video.get_list,
    }
    entity_icons = {
        "images": " 🏞️ ",
        "videos": " 🎥 ",
        "blob_files": " 📦 ",
        "pkl_files": " 📄 ",
        "annotations": " 📝 ",
    }
    dataset_icon = " 📂 "
    list_function = list_functions[project_info.type]
    entity_icon = entity_icons[project_info.type]

    result_md = f"🗂️ {project_info.name}<br>"

    # Build a dataset hierarchy tree
    dataset_tree = {}
    root_datasets = []

    for parents, dataset_info in api.dataset.tree(project_info.id):
        level = len(parents)
        parent_id = dataset_info.parent_id

        if level == 0:  # Root dataset
            root_datasets.append(dataset_info)

        dataset_tree[dataset_info.id] = {
            "info": dataset_info,
            "path": Dataset._get_dataset_path(dataset_info.name, parents),
            "level": level,
            "parents": parents,
            "children": [],
        }

    # Connect parents with children
    for ds_id, ds_data in dataset_tree.items():
        parent_id = ds_data["info"].parent_id
        if parent_id in dataset_tree:
            dataset_tree[parent_id]["children"].append(ds_id)

    # Display only top entity_limit root datasets
    if len(root_datasets) > entity_limit:
        root_datasets = root_datasets[:entity_limit]
        result_md += f"(Showing only {entity_limit} top-level datasets)<br>"

    # Function to render a dataset and its children up to a certain depth
    def render_dataset(ds_id, current_depth=0, max_depth=2):
        if current_depth > max_depth:
            return

        ds_data = dataset_tree[ds_id]
        ds_info = ds_data["info"]
        basic_indent = "┃ " * current_depth

        # Render the dataset
        result_md.append(
            basic_indent + "┣ " + dataset_icon + f"[{ds_info.name}]({ds_data['path']})" + "<br>"
        )

        # Render items in the dataset
        entity_infos = list_function(ds_info.id)
        for idx, entity_info in enumerate(entity_infos):
            if idx == entity_limit:
                result_md.append(
                    basic_indent + "┃ ┗ ... " + str(len(entity_infos) - entity_limit) + " more<br>"
                )
                break
            symbol = "┗" if idx == len(entity_infos) - 1 else "┣"
            result_md.append(basic_indent + "┃ " + symbol + entity_icon + entity_info.name + "<br>")

        # Render children (limited to entity_limit)
        children = ds_data["children"]
        if len(children) > entity_limit:
            children = children[:entity_limit]
            result_md.append(basic_indent + f"┃ (Showing only {entity_limit} child datasets)<br>")

        for child_id in children:
            render_dataset(child_id, current_depth + 1, max_depth)

    # Render each root dataset
    result_md = [result_md]  # Convert to list for appending in the recursive function
    for root_ds in root_datasets:
        render_dataset(root_ds.id)

    return "".join(result_md)


def _dataset_descriptions_md(project_info: ProjectInfo, api: Api) -> str:
    """
    Creates a markdown string with dictionary of descriptions and custom data of datasets.

    :param project_info: Project information.
    :type project_info: :class:`~supervisely.api.project_api.ProjectInfo`
    :param api: Supervisely API address and token.
    :type api: :class:`~supervisely.api.api.Api`
    :returns: Markdown string with dictionary of descriptions and custom data of datasets.
    :rtype: str
    """

    data_found = False
    result_md = "All datasets in the project can have their own descriptions and custom data. You can add or edit the description and custom data of a dataset in the datasets list page. In this section, you can find this information for each dataset by dataset name (e.g. `ds1/ds2/ds3`, where `ds1` and `ds2` are parent datasets for `ds3` dataset).<br>"
    result_md += "\n\n```json\n{\n"
    for parents, dataset_info in api.dataset.tree(project_info.id):
        dataset_info = api.dataset.get_info_by_id(dataset_info.id)
        full_ds_name = "/".join(parents + [dataset_info.name])
        if dataset_info.description or dataset_info.custom_data:
            data_found = True
            result_md += f'  "{full_ds_name}": {{\n'
            if dataset_info.description:
                result_md += f'    "description": "{dataset_info.description}",\n'
            if dataset_info.custom_data:
                formated_custom_data = json.dumps(dataset_info.custom_data, indent=4)
                formated_custom_data = formated_custom_data.replace("\n", "\n    ")
                result_md += f'    "custom_data": {formated_custom_data}\n'
            result_md += "  },\n"
    result_md += "}\n```"
    if not data_found:
        result_md = "_No dataset descriptions or custom data found in the project._"
    return result_md


def _is_small_image(image_info: ImageInfo, switch_size: int) -> bool:
    """
    Whether an image should be downloaded in a bulk request instead of one by one.

    :param image_info: Image to check.
    :type image_info: :class:`ImageInfo<supervisely.api.image_api.ImageInfo>`
    :param switch_size: Size threshold in bytes.
    :type switch_size: int
    :returns: True if the image is smaller than the threshold.
    :rtype: bool
    """
    # None means the size is unknown; a string can still arrive from an img_info.json that
    # was written before ImageInfo started normalizing it
    try:
        return int(image_info.size) < switch_size
    except TypeError:
        return False
    except ValueError:
        logger.debug(
            f"Image {image_info.id} has an unusable size {image_info.size!r}, "
            "downloading it one by one"
        )
        return False


async def _download_project_async(
    api: Api,
    project_id: int,
    dest_dir: str,
    dataset_ids: Optional[List[int]] = None,
    log_progress: bool = True,
    semaphore: asyncio.Semaphore = None,
    only_image_tags: Optional[bool] = False,
    save_image_info: Optional[bool] = False,
    save_images: Optional[bool] = True,
    progress_cb: Optional[Union[tqdm, Callable]] = None,
    save_image_meta: Optional[bool] = False,
    images_ids: Optional[List[int]] = None,
    resume_download: Optional[bool] = False,
    **kwargs,
):
    """
    Download image project to the local directory asynchronously.
    Uses queue and semaphore to control the number of parallel downloads.
    Every image goes through size check to decide if it should be downloaded in bulk or one by one.
    Checked images are split into two lists: small and large. Small images are downloaded in bulk, large images are downloaded one by one.
    As soon as the task is created, it is put into the queue. Workers take tasks from the queue and execute them.

    :param api: Supervisely API address and token.
    :type api: :class:`~supervisely.api.api.Api`
    :param project_id: Project ID to download.
    :type project_id: int
    :param dest_dir: Destination directory.
    :type dest_dir: str
    :param dataset_ids: Filter datasets by IDs.
    :type dataset_ids: List[int], optional
    :param log_progress: Show uploading progress bar.
    :type log_progress: bool
    :param semaphore: Semaphore to limit the number of concurrent downloads of items.
    :type semaphore: asyncio.Semaphore, optional
    :param only_image_tags: Download project with only images tags (without objects tags).
    :type only_image_tags: bool, optional
    :param save_image_info: Download images infos or not.
    :type save_image_info: bool, optional
    :param save_images: Download images or not.
    :type save_images: bool, optional
    :param progress_cb: Function for tracking download progress.
    :type progress_cb: tqdm or callable, optional
    :param save_image_meta: Download images metadata in JSON format or not.
    :type save_image_meta: bool, optional
    :param images_ids: Filter images by IDs.
    :type images_ids: List[int], optional
    :param resume_download: Resume download enables to download only missing files avoiding erase of existing files.
    :type resume_download: bool, optional
    :returns: None
    :rtype: NoneType
    """
    # to switch between single and bulk download
    switch_size = kwargs.get("switch_size", 512 * 1024)
    # batch size for bulk download
    batch_size = kwargs.get("batch_size", 72)
    # control whether to download blob files
    download_blob_files = kwargs.get("download_blob_files", False)
    # control whether to create README file
    skip_create_readme = kwargs.get("skip_create_readme", False)

    if semaphore is None:
        semaphore = api.get_default_semaphore()

    dataset_ids = set(dataset_ids) if (dataset_ids is not None) else None
    project_fs = None
    meta = ProjectMeta.from_json(api.project.get_meta(project_id, with_settings=True))
    if os.path.exists(dest_dir) and resume_download:
        dump_json_file(meta.to_json(), os.path.join(dest_dir, "meta.json"))
        try:
            project_fs = Project(dest_dir, OpenMode.READ)
        except RuntimeError as e:
            if "Project is empty" in str(e):
                clean_dir(dest_dir)
                project_fs = None
            else:
                raise
    if project_fs is None:
        project_fs = Project(dest_dir, OpenMode.CREATE)
    project_fs.set_meta(meta)

    if progress_cb is not None:
        log_progress = False

    id_to_tagmeta = None
    if only_image_tags is True:
        id_to_tagmeta = meta.tag_metas.get_id_mapping()

    existing_datasets = {dataset.path: dataset for dataset in project_fs.datasets}
    for parents, dataset in api.dataset.tree(project_id):
        dataset_path = Dataset._get_dataset_path(dataset.name, parents)
        dataset_id = dataset.id
        if dataset_ids is not None and dataset_id not in dataset_ids:
            continue

        if dataset_path in existing_datasets:
            dataset_fs = existing_datasets[dataset_path]
        else:
            dataset_fs = project_fs.create_dataset(dataset.name, dataset_path)

        force_metadata_for_links = False
        if save_images is False and only_image_tags is True:
            force_metadata_for_links = True
        all_images = api.image.get_list_generator_async(
            dataset_id, force_metadata_for_links=force_metadata_for_links, dataset_info=dataset
        )
        small_images = []
        large_images = []
        dataset_images = []
        blob_files_to_download = {}
        blob_images = []

        sly.logger.info("Calculating images to download...", extra={"dataset": dataset.name})
        async for image_batch in all_images:
            for image in image_batch:
                if images_ids is None or image.id in images_ids:
                    dataset_images.append(image)
                    # Check for images with blob offsets

                    if download_blob_files and image.related_data_id is not None:
                        blob_files_to_download[image.related_data_id] = image.download_id
                        blob_images.append(image)
                    elif _is_small_image(image, switch_size):
                        small_images.append(image)
                    else:
                        large_images.append(image)

        ds_progress = progress_cb
        if log_progress is True:
            ds_progress = tqdm_sly(
                desc="Downloading images from {!r}".format(dataset.name),
                total=len(small_images) + len(large_images) + len(blob_images),
                leave=False,
            )

        with ApiContext(
            api,
            project_id=project_id,
            dataset_id=dataset_id,
            project_meta=meta,
        ):

            async def check_items(check_list: List[sly.ImageInfo]):
                to_download = []
                for image in check_list:
                    try:
                        existing = dataset_fs.get_item_info(image.name)
                    except:
                        to_download.append(image)
                    else:
                        if existing.updated_at != image.updated_at:
                            to_download.append(image)
                        elif ds_progress is not None:
                            ds_progress(1)
                return to_download

            async def run_tasks_with_semaphore_control(task_list: list):
                """
                Execute tasks with semaphore control - keep at most as many in flight as the
                semaphore has permits.
                task_list - list of coroutines or callables that create tasks

                A failing task is logged and the rest keep going: one unreadable image must
                not abandon the remaining items of the dataset.
                """
                random.shuffle(task_list)
                completed_count = 0

                async def guarded(task):
                    nonlocal completed_count
                    try:
                        await (task() if callable(task) else task)
                    except Exception as e:
                        logger.error(f"Task error: {e}")
                    completed_count += 1

                await run_bounded(
                    [partial(guarded, task) for task in task_list],
                    limit=get_semaphore_limit(semaphore),
                )

                logger.debug(
                    f"{completed_count} tasks have been completed for dataset ID: {dataset.id}, Name: {dataset.name}"
                )
                return completed_count

            # Download blob files if required
            if download_blob_files and len(blob_files_to_download) > 0:
                blob_paths = []
                download_ids = []
                # Process each blob file
                for blob_file_id, download_id in blob_files_to_download.items():
                    if blob_file_id not in project_fs.blob_files:
                        # Download the blob file
                        blob_paths.append(os.path.join(project_fs.blob_dir, f"{blob_file_id}.tar"))
                        download_ids.append(download_id)
                await api.image.download_blob_files_async(
                    project_id=project_id,
                    download_ids=download_ids,
                    paths=blob_paths,
                    semaphore=semaphore,
                    log_progress=(True if log_progress or progress_cb is not None else False),
                )
                for blob_file_id, download_id in blob_files_to_download.items():
                    project_fs.add_blob_file(blob_file_id)

                    # Process blob image offsets
                    offsets_file_name = f"{blob_file_id}{OFFSETS_PKL_SUFFIX}"
                    offsets_file_path = os.path.join(dataset_fs.directory, offsets_file_name)

                    total_offsets_count = 0  # for logging
                    current_batch = []
                    for img in blob_images:
                        if img.related_data_id == blob_file_id:
                            blob_image_info = BlobImageInfo(
                                name=img.name,
                                offset_start=img.offset_start,
                                offset_end=img.offset_end,
                            )
                            current_batch.append(blob_image_info)
                        if len(current_batch) >= OFFSETS_PKL_BATCH_SIZE:
                            BlobImageInfo.dump_to_pickle(current_batch, offsets_file_path)
                            total_offsets_count += len(current_batch)
                            current_batch = []
                    if len(current_batch) > 0:
                        BlobImageInfo.dump_to_pickle(current_batch, offsets_file_path)
                        total_offsets_count += len(current_batch)
                    if total_offsets_count > 0:
                        logger.debug(
                            f"Saved {total_offsets_count} image offsets for {blob_file_id} to {offsets_file_path} in {(total_offsets_count + OFFSETS_PKL_BATCH_SIZE - 1) // OFFSETS_PKL_BATCH_SIZE} batches"
                        )
                    offset_tasks = []
                    # Download annotations for images with offsets
                    for offsets_batch in batched(blob_images, batch_size=batch_size):
                        offset_task = _download_project_items_batch_async(
                            api=api,
                            dataset_id=dataset_id,
                            img_infos=offsets_batch,
                            meta=meta,
                            dataset_fs=dataset_fs,
                            id_to_tagmeta=id_to_tagmeta,
                            semaphore=semaphore,
                            save_images=False,
                            save_image_info=save_image_info,
                            only_image_tags=only_image_tags,
                            progress_cb=ds_progress,
                        )
                        offset_tasks.append(offset_task)
                    await run_tasks_with_semaphore_control(offset_tasks)

            tasks = []
            if resume_download is True:
                sly.logger.info("Checking existing images...", extra={"dataset": dataset.name})
                # Check which images need to be downloaded
                small_images = await check_items(small_images)
                large_images = await check_items(large_images)

            # If only one small image, treat it as a large image for efficiency
            if len(small_images) == 1:
                large_images.append(small_images.pop())

            async def download_batch_with_fallback(images_batch):
                """Try batch download, fall back to individual downloads on error."""
                try:
                    await _download_project_items_batch_async(
                        api=api,
                        dataset_id=dataset_id,
                        img_infos=images_batch,
                        meta=meta,
                        dataset_fs=dataset_fs,
                        id_to_tagmeta=id_to_tagmeta,
                        semaphore=semaphore,
                        save_images=save_images,
                        save_image_info=save_image_info,
                        only_image_tags=only_image_tags,
                        progress_cb=ds_progress,
                    )
                except Exception as e:
                    sly.logger.warning(
                        f"Batch download failed, falling back to individual downloads: {repr(e)}",
                        extra={"dataset": dataset.name, "batch_size": len(images_batch)},
                    )
                    # Fall back to downloading each image individually
                    for image in images_batch:
                        await _download_project_item_async(
                            api=api,
                            img_info=image,
                            meta=meta,
                            dataset_fs=dataset_fs,
                            id_to_tagmeta=id_to_tagmeta,
                            semaphore=semaphore,
                            save_images=save_images,
                            save_image_info=save_image_info,
                            only_image_tags=only_image_tags,
                            progress_cb=ds_progress,
                        )

            # Create batch download tasks
            sly.logger.debug(
                f"Downloading {len(small_images)} small images in batch number {len(small_images) // batch_size}...",
                extra={"dataset": dataset.name},
            )
            for images_batch in batched(small_images, batch_size=batch_size):
                task = download_batch_with_fallback(images_batch)
                tasks.append(task)

            # Create individual download tasks for large images
            sly.logger.debug(
                f"Downloading {len(large_images)} large images one by one...",
                extra={"dataset": dataset.name},
            )
            for image in large_images:
                task = _download_project_item_async(
                    api=api,
                    img_info=image,
                    meta=meta,
                    dataset_fs=dataset_fs,
                    id_to_tagmeta=id_to_tagmeta,
                    semaphore=semaphore,
                    save_images=save_images,
                    save_image_info=save_image_info,
                    only_image_tags=only_image_tags,
                    progress_cb=ds_progress,
                )
                tasks.append(task)

            await run_tasks_with_semaphore_control(tasks)

        if save_image_meta:
            meta_dir = dataset_fs.meta_dir
            for image_info in dataset_images:
                if image_info.meta:
                    sly.fs.mkdir(meta_dir)
                    sly.json.dump_json_file(
                        image_info.meta, dataset_fs.get_item_meta_path(image_info.name)
                    )

        # delete redundant items
        items_names_set = set([img.name for img in dataset_images])
        for item_name in dataset_fs.get_items_names():
            if item_name not in items_names_set:
                dataset_fs.delete_item(item_name)
    if not skip_create_readme:
        try:
            if download_blob_files:
                project_info = api.project.get_info_by_id(project_id)
                create_blob_readme(project_fs=project_fs, project_info=project_info, api=api)
            else:
                create_readme(dest_dir, project_id, api)
        except Exception as e:
            logger.info(f"There was an error while creating README: {e}")


def _set_ann_json_size(ann_json: dict, height: Optional[int], width: Optional[int]) -> None:
    """Patch image size directly in the raw annotation JSON received from the server.

    Re-serializing through ``Annotation.from_json(...).to_json()`` would drop
    server-only fields which the SDK does not know about (e.g. ``objectId``).
    """
    ann_json[AnnotationJsonFields.IMG_SIZE] = {
        AnnotationJsonFields.IMG_SIZE_HEIGHT: height,
        AnnotationJsonFields.IMG_SIZE_WIDTH: width,
    }


async def _download_project_item_async(
    api: sly.Api,
    img_info: sly.ImageInfo,
    meta: ProjectMeta,
    dataset_fs: Dataset,
    id_to_tagmeta: Dict[int, sly.TagMeta],
    semaphore: asyncio.Semaphore,
    save_images: bool,
    save_image_info: bool,
    only_image_tags: bool,
    progress_cb: Optional[Callable],
) -> None:
    """
    Download image and annotation from Supervisely API and save it to the local filesystem.
    Uses parameters from the parent function _download_project_async.
    Optimized version - uses streaming only for large images (>5MB) to avoid performance degradation.
    """

    # Prepare annotation first (small data)
    if only_image_tags is False:
        ann_info = await api.annotation.download_async(
            img_info.id,
            semaphore=semaphore,
            force_metadata_for_links=not save_images,
        )
        ann_json = ann_info.annotation
        try:
            tmp_ann = Annotation.from_json(ann_json, meta)
        except Exception:
            logger.error(f"Error while deserializing annotation for image with ID: {img_info.id}")
            raise
        if None in tmp_ann.img_size:
            tmp_ann = tmp_ann.clone(img_size=(img_info.height, img_info.width))
            _set_ann_json_size(ann_json, img_info.height, img_info.width)
    else:
        tags = TagCollection.from_api_response(
            img_info.tags,
            meta.tag_metas,
            id_to_tagmeta,
        )
        tmp_ann = Annotation(img_size=(img_info.height, img_info.width), img_tags=tags)
        ann_json = tmp_ann.to_json()

    # Handle image download - choose method based on estimated size
    if save_images:
        # Estimate size threshold: 5MB for streaming to avoid performance degradation
        size_threshold_for_streaming = 5 * 1024 * 1024  # 5MB
        estimated_size = getattr(img_info, "size", 0) or (
            img_info.height * img_info.width * 3 if img_info.height and img_info.width else 0
        )

        if estimated_size > size_threshold_for_streaming:
            # Use streaming for large images only
            sly.logger.trace(
                f"Downloading large image in streaming mode: {estimated_size / 1024 / 1024:.1f}MB"
            )

            # Clean up existing item first
            dataset_fs.delete_item(img_info.name)

            final_path = dataset_fs.generate_item_path(img_info.name)
            temp_path = final_path + ".tmp"
            await api.image.download_path_async(
                img_info.id, temp_path, semaphore=semaphore, check_hash=True
            )

            # Get dimensions if needed
            if None in [img_info.height, img_info.width]:
                # Use PIL directly on the file - it will only read the minimal header needed
                with PILImage.open(temp_path) as image:
                    width, height = image.size
                img_info = img_info._replace(height=height, width=width)

            # Update annotation with correct dimensions if needed
            if None in tmp_ann.img_size:
                tmp_ann = tmp_ann.clone(img_size=(img_info.height, img_info.width))
                _set_ann_json_size(ann_json, img_info.height, img_info.width)

            # os.rename is atomic and will overwrite the destination if it exists
            os.rename(temp_path, final_path)

            # For streaming, we save directly to filesystem, so use add_item_raw_bytes_async with None
            await dataset_fs.add_item_raw_bytes_async(
                item_name=img_info.name,
                item_raw_bytes=None,  # Image already saved to disk
                ann=ann_json,
                img_info=img_info if save_image_info is True else None,
            )
        else:
            sly.logger.trace(f"Downloading large image: {estimated_size / 1024 / 1024:.1f}MB")
            # Use fast in-memory download for small images
            img_bytes = await api.image.download_bytes_single_async(
                img_info.id, semaphore=semaphore, check_hash=True
            )

            if None in [img_info.height, img_info.width]:
                width, height = sly.image.get_size_from_bytes(img_bytes)
                img_info = img_info._replace(height=height, width=width)

            # Update annotation with correct dimensions if needed
            if None in tmp_ann.img_size:
                tmp_ann = tmp_ann.clone(img_size=(img_info.height, img_info.width))
                _set_ann_json_size(ann_json, img_info.height, img_info.width)

            # Clean up existing item first, then save new one
            dataset_fs.delete_item(img_info.name)
            await dataset_fs.add_item_raw_bytes_async(
                item_name=img_info.name,
                item_raw_bytes=img_bytes,
                ann=ann_json,
                img_info=img_info if save_image_info is True else None,
            )
    else:
        dataset_fs.delete_item(img_info.name)
        await dataset_fs.add_item_raw_bytes_async(
            item_name=img_info.name,
            item_raw_bytes=None,
            ann=ann_json,
            img_info=img_info if save_image_info is True else None,
        )

    if progress_cb is not None:
        progress_cb(1)
    logger.debug(f"Single project item has been downloaded. Semaphore state: {semaphore._value}")


async def _download_project_items_batch_async(
    api: sly.Api,
    dataset_id: int,
    img_infos: List[sly.ImageInfo],
    meta: ProjectMeta,
    dataset_fs: Dataset,
    id_to_tagmeta: Dict[int, sly.TagMeta],
    semaphore: asyncio.Semaphore,
    save_images: bool,
    save_image_info: bool,
    only_image_tags: bool,
    progress_cb: Optional[Callable],
):
    """
    Download images and annotations from Supervisely API and save them to the local filesystem.
    Uses parameters from the parent function _download_project_async.
    It is used for batch download of images and annotations with the bulk download API methods.

    IMPORTANT: The total size of all images in a batch must not exceed 130MB, and the size of each image must not exceed 1.28MB.
    """
    img_ids = [img_info.id for img_info in img_infos]
    img_ids_to_info = {img_info.id: img_info for img_info in img_infos}

    sly.logger.trace(f"Downloading {len(img_infos)} images in batch mode.")
    # Download annotations first
    if only_image_tags is False:
        ann_infos = await api.annotation.download_bulk_async(
            dataset_id,
            img_ids,
            semaphore=semaphore,
            force_metadata_for_links=not save_images,
        )
        id_to_annotation = {}
        for img_info, ann_info in zip(img_infos, ann_infos):
            ann_json = ann_info.annotation
            try:
                tmp_ann = Annotation.from_json(ann_json, meta)
            except Exception:
                logger.error(
                    f"Error while deserializing annotation for image with ID: {img_info.id}"
                )
                raise
            if None in tmp_ann.img_size:
                _set_ann_json_size(ann_json, img_info.height, img_info.width)
            id_to_annotation[img_info.id] = ann_json
    else:
        id_to_annotation = {}
        for img_info in img_infos:
            tags = TagCollection.from_api_response(
                img_info.tags,
                meta.tag_metas,
                id_to_tagmeta,
            )
            tmp_ann = Annotation(img_size=(img_info.height, img_info.width), img_tags=tags)
            id_to_annotation[img_info.id] = tmp_ann.to_json()

    if save_images:
        async for img_id, img_bytes in api.image.download_bytes_generator_async(
            dataset_id=dataset_id, img_ids=img_ids, semaphore=semaphore, check_hash=True
        ):
            img_info = img_ids_to_info.get(img_id)
            if img_info is None:
                continue

            if None in [img_info.height, img_info.width]:
                width, height = sly.image.get_size_from_bytes(img_bytes)
                img_info = img_info._replace(height=height, width=width)

                # Update annotation if needed - use pop to get and remove at the same time
                ann_json = id_to_annotation.pop(img_id, None)
                if ann_json is not None:
                    try:
                        tmp_ann = Annotation.from_json(ann_json, meta)
                        if None in tmp_ann.img_size:
                            _set_ann_json_size(ann_json, img_info.height, img_info.width)
                    except Exception:
                        pass
            else:
                ann_json = id_to_annotation.pop(img_id, None)

            dataset_fs.delete_item(img_info.name)
            await dataset_fs.add_item_raw_bytes_async(
                item_name=img_info.name,
                item_raw_bytes=img_bytes,
                ann=ann_json,
                img_info=img_info if save_image_info is True else None,
            )

            if progress_cb is not None:
                progress_cb(1)
    else:
        for img_info in img_infos:
            dataset_fs.delete_item(img_info.name)
            ann_json = id_to_annotation.pop(img_info.id, None)
            await dataset_fs.add_item_raw_bytes_async(
                item_name=img_info.name,
                item_raw_bytes=None,
                ann=ann_json,
                img_info=img_info if save_image_info is True else None,
            )
            if progress_cb is not None:
                progress_cb(1)

    # Clear dictionaries and force GC for large batches only
    batch_size = len(img_infos)
    id_to_annotation.clear()
    img_ids_to_info.clear()

    if batch_size > 50:  # Only for large batches
        gc.collect()

    logger.debug(f"Batch of project items has been downloaded. Semaphore state: {semaphore._value}")


DatasetDict = Project.DatasetDict
