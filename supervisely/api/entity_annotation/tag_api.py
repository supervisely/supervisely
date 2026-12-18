# coding: utf-8

import json
from typing import Any, Dict, Iterable, List, Optional, Union

import requests

from supervisely import logger
from supervisely._utils import batched, take_with_default
from supervisely.annotation.tag_meta import (
    TagMeta,
    TagValueType,
    validate_frame_range_length_limits,
)
from supervisely.api.module_api import ApiField, ModuleApi
from supervisely.collection.key_indexed_collection import KeyIndexedCollection
from supervisely.imaging.color import color2hex
from supervisely.project.project_meta import ProjectMeta
from supervisely.project.project_settings import LabelingInterface
from supervisely.task.progress import tqdm_sly
from supervisely.video_annotation.key_id_map import KeyIdMap


_PAYLOAD_DUPLICATES_MESSAGE = "Some tags have duplicates in payload"


def _is_payload_duplicates_error(error: requests.exceptions.HTTPError) -> bool:
    """Whether annotation-objects.tags.bulk.add refused the payload for repeated tags."""
    response = error.response
    if response is None or response.status_code != 400:
        return False
    try:
        details = response.json().get("details") or {}
    except (ValueError, AttributeError):
        return False
    return isinstance(details, dict) and details.get("message") == _PAYLOAD_DUPLICATES_MESSAGE


def _indices_without_exact_copies(tags_json: List[Dict]) -> List[int]:
    """
    Indices of the object tags to keep, without the exact copies of an earlier one.

    A copy is a tag without a frame range on the same object, with the same tag meta,
    value, custom data and finished flags, compared as sent: custom data keys become
    strings on the wire, so {1: "a"} and {"1": "a"} are the same. Frame range tags, and
    tags whose wire form cannot be built here, are never dropped.
    """
    seen = set()
    kept = []
    for i, tag in enumerate(tags_json):
        if tag.get(ApiField.FRAME_RANGE) is None:
            parts = [
                tag.get(ApiField.OBJECT_ID),
                tag.get(ApiField.TAG_ID),
                tag.get(ApiField.VALUE),
                tag.get(ApiField.CUSTOM_DATA) or {},
                tag.get(ApiField.IS_FINISHED),
                tag.get(ApiField.NON_FINAL_VALUE),
            ]
            try:
                # Keys that mix int and str cannot be sorted until they are in their wire form.
                identity = json.dumps(json.loads(json.dumps(parts)), sort_keys=True)
            except (TypeError, ValueError):
                # A value plain json cannot send (requests may send it with simplejson)
                # cannot be compared as sent, so it is kept.
                kept.append(i)
                continue
            if identity in seen:
                continue
            seen.add(identity)
        kept.append(i)
    return kept


class TagCustomDataUpdateStrategy:
    """Strategies accepted by the tag custom data update methods."""

    MERGE = "merge"
    """Deep-merge the given object into the stored one. Server default."""
    REPLACE = "replace"
    """Overwrite the stored object wholesale. Required to remove a key."""


class TagApi(ModuleApi):
    """Base API module for working with tag metas and appending tags to entities/objects."""

    _entity_id_field = None
    """"""
    _method_bulk_add = None
    """"""

    @staticmethod
    def info_sequence():
        """
        NamedTuple TagInfo information about Tag.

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

                info_sequence = api.video.tag.info_sequence()
        """

        return [
            ApiField.ID,
            ApiField.PROJECT_ID,
            ApiField.NAME,
            ApiField.SETTINGS,
            ApiField.COLOR,
            ApiField.CREATED_AT,
            ApiField.UPDATED_AT,
        ]

    @staticmethod
    def info_tuple_name():
        """
        Get string name of NamedTuple for class.

        :returns: NamedTuple name.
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

                tuple_name = api.video.tag.info_tuple_name()
                print(tuple_name) # TagInfo
        """

        return "TagInfo"

    def get_list(self, project_id: int, filters=None):
        """
        Get list of tags for a given project ID.

        :param project_id: Project ID in Supervisely.
        :type project_id: int
        :param filters: List of parameters to sort output tags. See: https://api.docs.supervisely.com/#tag/Advanced/paths/~1tags.list/get
        :type filters: List[Dict[str, str]], optional
        :returns: List of the tags from the project with given id.
        :rtype: list
        """

        return self.get_list_all_pages(
            "tags.list", {ApiField.PROJECT_ID: project_id, "filter": filters or []}
        )

    def get_name_to_id_map(self, project_id: int, refresh: bool = False):
        """
        Get dictionary with mapping tag name to tag ID for a given project ID.

        :param project_id: Project ID in Supervisely.
        :type project_id: int
        :param refresh: Read the project's tags again even if a map is cached.
        :type refresh: bool
        :returns: Dictionary with mapping tag name to tag id for a given project ID.
        :rtype: dict

        Inside an open :class:`ApiContext` the map is cached, and a tag meta added meanwhile
        is not in it - pass ``refresh=True`` to read it again.
        """
        from supervisely.api.api import API_CONTEXT_MARKER

        context = getattr(self._api, "optimization_context", None) or {}
        in_context = bool(context.get(API_CONTEXT_MARKER))
        cache = context.setdefault("tag_name_to_id", {}) if in_context else {}
        if project_id in cache and not refresh:
            return cache[project_id]

        tags_info = self.get_list(project_id)
        mapping = {tag_info.name: tag_info.id for tag_info in tags_info}
        if in_context:
            # project tags do not change while a bulk operation runs, and re-reading them
            # per item was over a third of the time of an annotation upload
            cache[project_id] = mapping
        return mapping

    def _name_to_id_map_covering(self, project_id: int, names: Iterable[str]) -> Dict[str, int]:
        """The name->id map, read again if a cached one lacks any of ``names``.

        Inside an ApiContext the map is cached, and a name added to the meta meanwhile is
        not in it; one re-read answers that instead of a KeyError.
        """
        from supervisely.api.api import API_CONTEXT_MARKER

        mapping = self.get_name_to_id_map(project_id)
        context = getattr(self._api, "optimization_context", None) or {}
        # Outside a context the map was just read, and reading it again would find the same.
        if context.get(API_CONTEXT_MARKER) and any(name not in mapping for name in names):
            mapping = self.get_name_to_id_map(project_id, refresh=True)
        return mapping

    @staticmethod
    def _frame_range_length_settings(
        min_length: Optional[int],
        max_length: Optional[int],
    ) -> Dict:
        """
        Build the frame range length part of a tag meta ``settings`` payload.

        The server has no separate on/off switch for these limits: a limit is active
        only while its value is non-zero, so an explicit 0 is what disables it. A None
        limit is left out of the payload entirely - on create the server defaults it to
        0 (no limit), on update it keeps the stored value.
        """
        validate_frame_range_length_limits(min_length, max_length)

        settings = {}
        if min_length is not None:
            settings[ApiField.FRAME_RANGE_MIN_LENGTH] = min_length
        if max_length is not None:
            settings[ApiField.FRAME_RANGE_MAX_LENGTH] = max_length
        return settings

    def create_bulk(
        self, project_id: int, tag_metas: Union[TagMeta, List[TagMeta]]
    ) -> List[Dict]:
        """
        Create tag metas (tag definitions) in a project.

        Tag names must be unique within the project. ``TagMeta.applicable_classes``
        holds class names, while the endpoint expects class IDs, so the names are
        resolved against the project's classes - one extra request, and only when at
        least one tag meta restricts its classes.

        :param project_id: Project ID in Supervisely.
        :type project_id: int
        :param tag_metas: Tag metas to create. A single TagMeta is also accepted.
        :type tag_metas: TagMeta or List[TagMeta]
        :raises ValueError: If a TagMeta references a class that the project does not have.
        :returns: List of created tag metas, each with "id" and "title"
        :rtype: List[dict]

        :Usage Example:

            .. code-block:: python

                import supervisely as sly

                api = sly.Api.from_env()

                created = api.video.tag.create_bulk(
                    project_id=123,
                    tag_metas=[
                        sly.TagMeta(
                            "running",
                            sly.TagValueType.NONE,
                            target_type=sly.TagTargetType.FRAME_BASED,
                            frame_range_min_length=5,
                            frame_range_max_length=30,
                        ),
                        sly.TagMeta(
                            "standing",
                            sly.TagValueType.NONE,
                            target_type=sly.TagTargetType.FRAME_BASED,
                        ),
                    ],
                )
        """
        if isinstance(tag_metas, TagMeta):
            tag_metas = [tag_metas]

        class_name_to_id = None
        if any(tag_meta.applicable_classes for tag_meta in tag_metas):
            class_name_to_id = self._api.object_class._name_to_id_map_covering(
                project_id,
                [name for tag_meta in tag_metas for name in (tag_meta.applicable_classes or [])],
            )

        payload = {
            ApiField.PROJECT_ID: project_id,
            ApiField.TAGS: [
                self._tag_meta_json(tag_meta, class_name_to_id) for tag_meta in tag_metas
            ],
        }
        response = self._api.post("tags.bulk.add", payload)
        # A name deleted and created again gets a new id, which a cached map would not see.
        context = getattr(self._api, "optimization_context", None) or {}
        context.get("tag_name_to_id", {}).pop(project_id, None)
        return response.json()

    def create(self, project_id: int, tag_meta: TagMeta) -> Dict:
        """
        Create a single tag meta (tag definition) in a project.

        :param project_id: Project ID in Supervisely.
        :type project_id: int
        :param tag_meta: Tag meta to create. Its name must be unique within the project.
        :type tag_meta: TagMeta
        :raises ValueError: If the TagMeta references a class that the project does not have.
        :returns: Created tag meta with "id" and "title"
        :rtype: dict

        :Usage Example:

            .. code-block:: python

                import supervisely as sly

                api = sly.Api.from_env()

                # frame range tag that must cover between 5 and 30 frames
                tag = api.video.tag.create(
                    project_id=123,
                    tag_meta=sly.TagMeta(
                        "running",
                        sly.TagValueType.NONE,
                        target_type=sly.TagTargetType.FRAME_BASED,
                        frame_range_min_length=5,
                        frame_range_max_length=30,
                    ),
                )
        """
        return self.create_bulk(project_id, [tag_meta])[0]

    def _tag_meta_json(
        self, tag_meta: TagMeta, class_name_to_id: Optional[Dict[str, int]] = None
    ) -> Dict:
        """
        Build a single tag meta item for the "tags.bulk.add" payload.

        The nested shape this endpoint takes differs from the flat one that
        TagMeta.to_json produces for projects.meta.update: keys are camelCase, most of
        them live under "settings", and "classes" holds IDs instead of names.
        """
        settings = {
            ApiField.TYPE: tag_meta.value_type,
            ApiField.APPLICABLE_TYPE: tag_meta.applicable_to,
            ApiField.TARGET_TYPE: tag_meta.target_type,
        }
        if tag_meta.value_type == TagValueType.ONEOF_STRING:
            settings[ApiField.VALUES] = tag_meta.possible_values
        if tag_meta.applicable_classes:
            settings[ApiField.CLASSES] = self._resolve_class_ids(
                tag_meta, class_name_to_id or {}
            )
        # A limit of 0 means "no limit", which is also the server-side default, so it is
        # left out - same as TagMeta.to_json does for the flat shape.
        settings.update(
            self._frame_range_length_settings(
                tag_meta.frame_range_min_length or None,
                tag_meta.frame_range_max_length or None,
            )
        )
        if tag_meta.is_default:
            settings[ApiField.IS_DEFAULT] = True
        if tag_meta.default_value is not None:
            settings[ApiField.DEFAULT_VALUE] = tag_meta.default_value

        tag_json = {
            ApiField.TITLE: tag_meta.name,
            ApiField.COLOR: color2hex(tag_meta.color),
            ApiField.SETTINGS: settings,
        }
        if tag_meta.hotkey:
            tag_json[ApiField.HOTKEY] = tag_meta.hotkey
        return tag_json

    @staticmethod
    def _resolve_class_ids(tag_meta: TagMeta, class_name_to_id: Dict[str, int]) -> List[int]:
        """"""
        missing = [name for name in tag_meta.applicable_classes if name not in class_name_to_id]
        if missing:
            raise ValueError(
                "Tag {!r} is restricted to classes that the project does not have: {}".format(
                    tag_meta.name, ", ".join(missing)
                )
            )
        return [class_name_to_id[name] for name in tag_meta.applicable_classes]

    def update_meta(
        self,
        id: int,
        project_id: Optional[int] = None,
        name: Optional[str] = None,
        color: Optional[Union[str, List[int]]] = None,
        hotkey: Optional[str] = None,
        applicable_to: Optional[str] = None,
        applicable_classes: Optional[List[str]] = None,
        target_type: Optional[str] = None,
        frame_range_min_length: Optional[int] = None,
        frame_range_max_length: Optional[int] = None,
    ) -> Dict:
        """
        Update an existing tag meta (tag definition) on the server.

        This is a partial update: only the arguments you pass are changed. Pass 0 to
        drop a frame range length limit - there is no separate on/off switch on the
        server side, a limit is active only while its value is non-zero.

        The endpoint requires "title" and "color" in every request, so pass either both
        of them or ``project_id``, which lets the current values be read from the server.

        .. note::

            Against instances that predate the fix for supervisely/issues#6077, this
            endpoint reset ``applicableType`` and erased the class list whenever a
            partial ``settings`` body omitted them - so even an edit that only touched a
            frame range limit wiped both, and the class list could not be edited on its
            own. On such instances pass ``applicable_to`` explicitly, or use
            :func:`~supervisely.api.project_api.ProjectApi.update_meta` instead.

        :param id: Tag meta ID in Supervisely.
        :type id: int
        :param project_id: Project the tag belongs to. Only needed to look up the current
                           name and color when they are not passed explicitly.
        :type project_id: int, optional
        :param name: New tag name.
        :type name: str, optional
        :param color: New color as a HEX string ("#FF7800") or an [R, G, B] list.
        :type color: str or List[int], optional
        :param hotkey: New single-character hotkey.
        :type hotkey: str, optional
        :param applicable_to: TagApplicableTo: ALL, IMAGES_ONLY, OBJECTS_ONLY.
        :type applicable_to: str, optional
        :param applicable_classes: Names of the classes the tag is restricted to, as on
                                   TagMeta. Only meaningful for OBJECTS_ONLY. Resolved to
                                   the IDs this endpoint expects, so project_id is
                                   required alongside. An empty list clears the
                                   restriction.
        :type applicable_classes: List[str], optional
        :param target_type: TagTargetType: ALL, FRAME_BASED, GLOBAL. Videos and point cloud episodes only.
        :type target_type: str, optional
        :param frame_range_min_length: Minimum length (in frames, inclusive) of a finished
            frame range tag. 0 removes the limit, None keeps the stored value.
        :type frame_range_min_length: int, optional
        :param frame_range_max_length: Maximum length (in frames, inclusive) of a finished
            frame range tag. 0 removes the limit, None keeps the stored value.
        :type frame_range_max_length: int, optional
        :raises ValueError: If nothing to update is given, the current name and color can
            neither be derived nor looked up, or the frame range limits are negative or
            min is greater than max.
        :returns: Updated tag meta with "id" and "title"
        :rtype: dict

        :Usage Example:

            .. code-block:: python

                import supervisely as sly

                api = sly.Api.from_env()

                # tighten the limits
                api.video.tag.update_meta(
                    id=456, project_id=123, frame_range_min_length=10, frame_range_max_length=20
                )

                # drop the upper limit, keep the lower one
                api.video.tag.update_meta(id=456, project_id=123, frame_range_max_length=0)
        """
        settings = {}
        if applicable_to is not None:
            settings[ApiField.APPLICABLE_TYPE] = applicable_to
        if applicable_classes is not None:
            if project_id is None:
                raise ValueError(
                    "project_id is required to resolve applicable_classes names to class IDs"
                )
            class_name_to_id = self._api.object_class._name_to_id_map_covering(
                project_id, applicable_classes
            )
            missing = [name for name in applicable_classes if name not in class_name_to_id]
            if missing:
                raise ValueError(
                    "Project {} has no such classes: {}".format(project_id, ", ".join(missing))
                )
            settings[ApiField.CLASSES] = [class_name_to_id[name] for name in applicable_classes]
        if target_type is not None:
            settings[ApiField.TARGET_TYPE] = target_type
        settings.update(
            self._frame_range_length_settings(frame_range_min_length, frame_range_max_length)
        )

        if not settings and name is None and color is None and hotkey is None:
            raise ValueError(
                f"To update the tag with ID: {id}, you must specify at least one parameter to "
                "update; all are currently None"
            )

        if name is None or color is None:
            if project_id is None:
                raise ValueError(
                    f"To update the tag with ID: {id}, pass either both name and color, or "
                    "project_id so that the current values can be read from the server"
                )
            stored = next((tag for tag in self.get_list(project_id) if tag.id == id), None)
            if stored is None:
                raise ValueError(f"Tag with ID: {id} is not found in project {project_id}")
            name = take_with_default(name, stored.name)
            color = take_with_default(color, stored.color)

        payload = {
            ApiField.ID: id,
            ApiField.TITLE: name,
            ApiField.COLOR: color2hex(color),
        }
        if hotkey is not None:
            payload[ApiField.HOTKEY] = hotkey
        if settings:
            payload[ApiField.SETTINGS] = settings

        response = self._api.post("advanced.tags.editInfo", payload)
        return response.json()

    def _tags_to_json(self, tags: KeyIndexedCollection, tag_name_id_map=None, project_id=None):
        """"""
        if tag_name_id_map is None and project_id is None:
            raise RuntimeError("Impossible to get ids for project tags")
        if tag_name_id_map is None:
            tag_name_id_map = self._name_to_id_map_covering(project_id, [tag.name for tag in tags])
        tags_json = []
        tags_keys = []
        for tag in tags:
            tag_json = tag.to_json()
            tag_json[ApiField.TAG_ID] = tag_name_id_map[tag.name]
            tags_json.append(tag_json)
            tags_keys.append(tag.key())
        return tags_json, tags_keys

    def append_to_entity(
        self,
        entity_id: int,
        project_id: int,
        tags: KeyIndexedCollection,
        key_id_map: KeyIdMap = None,
    ):
        """
        Add tags to entity in project with given ID.

        :param entity_id: ID of the entity in Supervisely to add a tag to
        :type entity_id: int
        :param project_id: Project ID in Supervisely.
        :type project_id: int
        :param tags: Collection of tags
        :type tags: :class:`~supervisely.collection.key_indexed_collection.KeyIndexedCollection`
        :param key_id_map: KeyIdMap object. See class :class:`~supervisely.video_annotation.key_id_map.KeyIdMap`.
        :type key_id_map: :class:`~supervisely.video_annotation.key_id_map.KeyIdMap`, optional
        :returns: List of tags IDs
        :rtype: list
        """

        if len(tags) == 0:
            return []
        tags_json, tags_keys = self._tags_to_json(tags, project_id=project_id)
        ids = self._append_json(entity_id, tags_json)
        KeyIdMap.add_tags_to(key_id_map, tags_keys, ids)
        return ids

    def _append_json(self, entity_id, tags_json):
        """"""
        if self._method_bulk_add is None:
            raise RuntimeError("self._method_bulk_add is not defined in child class")
        if self._entity_id_field is None:
            raise RuntimeError("self._entity_id_field is not defined in child class")

        if len(tags_json) == 0:
            return []
        response = self._api.post(
            self._method_bulk_add, {self._entity_id_field: entity_id, ApiField.TAGS: tags_json}
        )
        ids = [obj[ApiField.ID] for obj in response.json()]
        return ids

    def _update_custom_data(
        self,
        method: str,
        tag_id: int,
        custom_data: Dict,
        update_strategy: Optional[str] = None,
    ) -> Dict:
        """"""
        if not isinstance(custom_data, dict):
            raise TypeError(
                f"custom_data must be a dict, not {type(custom_data).__name__}"
            )
        allowed = (
            TagCustomDataUpdateStrategy.MERGE,
            TagCustomDataUpdateStrategy.REPLACE,
        )
        if update_strategy is not None and update_strategy not in allowed:
            raise ValueError(
                f"update_strategy must be one of {allowed}, not {update_strategy!r}"
            )
        body = {ApiField.ID: tag_id, ApiField.CUSTOM_DATA: custom_data}
        if update_strategy is not None:
            body[ApiField.UPDATE_STRATEGY] = update_strategy
        response = self._api.post(method, body)
        return response.json().get(ApiField.CUSTOM_DATA, {})

    def update_custom_data(
        self,
        tag_id: int,
        custom_data: Dict,
        update_strategy: Optional[str] = None,
    ) -> Dict:
        """
        Update custom data of an entity tag assignment - an image, video, volume or
        point cloud tag.

        :param tag_id: ID of the tag assignment, not of the project tag meta.
        :type tag_id: int
        :param custom_data: Arbitrary JSON. Nested objects and arrays are allowed; keys are
            never renamed or stripped.
        :type custom_data: dict
        :param update_strategy: :class:`TagCustomDataUpdateStrategy` value. ``merge``
            (the server default) deep-merges into the stored object; ``replace`` overwrites it
            wholesale and is what removes a key. ``None`` leaves the choice to the server.
        :type update_strategy: str, optional
        :returns: The stored custom data after the update
        :rtype: dict

        :Usage Example:

            .. code-block:: python

                import supervisely as sly
                from supervisely.api.entity_annotation.tag_api import (
                    TagCustomDataUpdateStrategy,
                )

                api = sly.Api.from_env()

                stored = api.image.tag.update_custom_data(
                    tag_id=1024,
                    custom_data={"confidence": 0.92, "source": "model_v3"},
                    update_strategy=TagCustomDataUpdateStrategy.REPLACE,
                )
                print(stored)
                # Output: {'confidence': 0.92, 'source': 'model_v3'}
        """
        return self._update_custom_data(
            "image-tags.custom-data.update", tag_id, custom_data, update_strategy
        )

    def update_figure_custom_data(
        self,
        tag_id: int,
        custom_data: Dict,
        update_strategy: Optional[str] = None,
    ) -> Dict:
        """
        Update custom data of a figure (object) tag assignment.

        :param tag_id: ID of the figure tag assignment.
        :type tag_id: int
        :param custom_data: Arbitrary JSON. See :func:`update_custom_data`.
        :type custom_data: dict
        :param update_strategy: :class:`TagCustomDataUpdateStrategy` value, or None.
        :type update_strategy: str, optional
        :returns: The stored custom data after the update
        :rtype: dict

        :Usage Example:

            .. code-block:: python

                stored = api.image.tag.update_figure_custom_data(
                    tag_id=5077,
                    custom_data={"occluded": True, "verified_by": "qa_team"},
                )
        """
        return self._update_custom_data(
            "object-tags.custom-data.update", tag_id, custom_data, update_strategy
        )

    def update_annotation_object_custom_data(
        self,
        tag_id: int,
        custom_data: Dict,
        update_strategy: Optional[str] = None,
    ) -> Dict:
        """
        Update custom data of an annotation object tag assignment.

        :param tag_id: ID of the annotation object tag assignment.
        :type tag_id: int
        :param custom_data: Arbitrary JSON. See :func:`update_custom_data`.
        :type custom_data: dict
        :param update_strategy: :class:`TagCustomDataUpdateStrategy` value, or None.
        :type update_strategy: str, optional
        :returns: The stored custom data after the update
        :rtype: dict

        :Usage Example:

            .. code-block:: python

                stored = api.video.tag.update_annotation_object_custom_data(
                    tag_id=311,
                    custom_data={"track_quality": "good", "frames_checked": [0, 120]},
                )
        """
        return self._update_custom_data(
            "annotation-objects.tags.custom-data.update",
            tag_id,
            custom_data,
            update_strategy,
        )

    def append_to_objects(
        self,
        entity_id: int,
        project_id: int,
        objects: KeyIndexedCollection,
        key_id_map: KeyIdMap,
        is_video_multi_view: bool = False,
    ):
        """
        Add Tags to Annotation Objects for a specific entity (image etc.).

        If the server refuses the tags because an object holds the same tag without a frame
        range more than once, the exact copies (same tag, value, custom data and finished
        flags) are dropped with a warning and the rest is sent again. Each dropped tag's key is left out of
        ``key_id_map``, and only the IDs of the tags created are returned.

        :param entity_id: ID of the entity in Supervisely to add a tag to its objects
        :type entity_id: int
        :param project_id: Project ID in Supervisely. Uses to get tag name to tag ID mapping.
        :type project_id: int
        :param objects: Collection of annotation objects.
        :type objects: :class:`~supervisely.collection.key_indexed_collection.KeyIndexedCollection`
        :param key_id_map: KeyIdMap object.
        :type key_id_map: :class:`~supervisely.video_annotation.key_id_map.KeyIdMap`
        :param is_video_multi_view: If True, indicates that the entity is a multi-view video.
        :type is_video_multi_view: bool
        :returns: List of tags IDs
        :rtype: list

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

                img_id = 19373170
                img_info = api.
        """

        tag_name_id_map = self._name_to_id_map_covering(
            project_id, [tag.name for object in objects for tag in object.tags]
        )

        tags_to_add = []
        tags_keys = []
        for object in objects:
            obj_id = key_id_map.get_object_id(object.key())
            if obj_id is None:
                raise RuntimeError(
                    "Can not add tags to object: OBJECT_ID not found for key {}".format(
                        object.key()
                    )
                )
            tags_json, cur_tags_keys = self._tags_to_json(
                object.tags, tag_name_id_map=tag_name_id_map
            )
            for tag in tags_json:
                tag[ApiField.OBJECT_ID] = obj_id
                tags_to_add.append(tag)
            tags_keys.extend(cur_tags_keys)

        if len(tags_keys) != len(tags_to_add):
            raise RuntimeError("SDK error: len(tags_keys) != len(tags_to_add)")
        if len(tags_keys) == 0:
            return
        try:
            ids = self.append_to_objects_json(
                entity_id, tags_to_add, project_id, is_video_multi_view
            )
        except requests.exceptions.HTTPError as e:
            if not _is_payload_duplicates_error(e):
                raise
            # An object can hold the same tag twice, and the server then refuses the whole
            # payload. Exact copies carry nothing the kept one does not, so they are
            # dropped; any other repeat is still refused.
            kept = _indices_without_exact_copies(tags_to_add)
            if len(kept) == len(tags_to_add):
                raise
            kept_set = set(kept)
            dropped = [
                {ApiField.OBJECT_ID: tag[ApiField.OBJECT_ID], ApiField.TAG_ID: tag[ApiField.TAG_ID]}
                for i, tag in enumerate(tags_to_add)
                if i not in kept_set
            ]
            logger.warning(
                f"The server refused repeated object tags of entity {entity_id}; "
                f"sending them again without {len(dropped)} exact copies",
                extra={"dropped": dropped},
            )
            tags_to_add = [tags_to_add[i] for i in kept]
            # A dropped tag's key stays unmapped: KeyIdMap holds one key per id.
            tags_keys = [tags_keys[i] for i in kept]
            ids = self.append_to_objects_json(
                entity_id, tags_to_add, project_id, is_video_multi_view
            )
        KeyIdMap.add_tags_to(key_id_map, tags_keys, ids)
        return ids

    def append_to_objects_json(
        self,
        entity_id: int,
        tags_json: List[Dict],
        project_id: Optional[int] = None,
        is_video_multi_view: bool = False,
    ) -> List[int]:
        """
        Add Tags to Annotation Objects for specific entity (image etc.).

        :param entity_id: ID of the entity in Supervisely to add a tag to its objects
        :type entity_id: int
        :param tags_json: Collection of tags in JSON format
        :type tags_json: dict
        :param project_id: Project ID in Supervisely. Uses to get tag name to tag ID mapping.
                           Not required if `multi_view` is True.
        :type project_id: int, optional
        :param is_video_multi_view: If True, indicates that the entity is a multi-view video.
        :type is_video_multi_view: bool
        :returns: List of tags IDs
        :rtype: list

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

                tags_list = [
                    {"tagId": 25926, "objectId": 652959, "value": None},
                    {"tagId": 25927, "objectId": 652959, "value": "v1"},
                    {"tagId": 25927, "objectId": 652958, "value": "v2"},
                ]
                response = api.video.tag.append_to_objects_json(12345, tags_list)

                print(response)
                # Output:
                #    [
                #        80421101,
                #        80421102,
                #        80421103
                #    ]
        """
        project_meta = self._api.optimization_context.get("project_meta")

        if isinstance(project_meta, ProjectMeta):
            if project_meta.labeling_interface == LabelingInterface.MULTIVIEW:
                is_video_multi_view = True

        if len(tags_json) == 0:
            return []
        if project_id is not None and not is_video_multi_view:
            json_data = {ApiField.PROJECT_ID: project_id, ApiField.TAGS: tags_json}
        else:
            json_data = {ApiField.ENTITY_ID: entity_id, ApiField.TAGS: tags_json}
        response = self._api.post("annotation-objects.tags.bulk.add", json_data)
        ids = [obj[ApiField.ID] for obj in response.json()]
        return ids

    def add_to_objects(
        self,
        project_id: int,
        tags_list: List[dict],
        batch_size: int = 100,
        log_progress: bool = False,
        progress: Optional[tqdm_sly] = None,
        is_video_multi_view: bool = False,
        entity_id: Optional[int] = None,
    ) -> List[Dict[str, Union[str, int, None]]]:
        """
        Add tags to existing figures/objects.

        - **Images projects**: tags are added to existing *figures* (labels).
          Example element of ``tags_list``: ``{"tagId": 12345, "figureId": 54321, "value": "tag_value"}``.
        - **Video / pointcloud / volume / pointcloud episodes projects**: tags are added to existing *objects*.
          ``frameRange`` is optional and is supported only for video and pointcloud episodes projects.
          Example element of ``tags_list``: ``{"tagId": 12345, "objectId": 54321, "value": "tag_value"}``,
          or ``{"tagId": 12345, "objectId": 54321, "value": "tag_value", "frameRange": [1, 10]}``.

        All objects must belong to entities of the same project.

        :param project_id: Project ID in Supervisely.
        :type project_id: int
        :param tags_list: List of tag object infos as dictionaries.
        :type tags_list: List[dict]
        :param batch_size: Number of tags to add in one request.
        :type batch_size: int
        :param log_progress: If True, will display a progress bar.
        :type log_progress: bool
        :param progress: Progress bar object to display progress.
        :type progress: Optional[tqdm_sly]
        :param is_video_multi_view: If True, indicates that the entity is a multi-view video.
        :type is_video_multi_view: bool
        :param entity_id: ID of the entity in Supervisely to add a tag to its objects.
                          Required if `is_video_multi_view` is True.
        :type entity_id: Optional[int]
        :returns: List of tags infos as dictionaries.
        :rtype: List[Dict[str, Union[str, int, None]]]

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

                tags_list = [
                    {
                        "tagId": 25926,
                        "figureId": 652959,
                        "value": None,  # optional for tag with type 'None'
                        "frameRange": [1, 10],  # optional (only for video / pointcloud episodes)
                    },
                    {
                        "tagId": 25927,
                        "figureId": 652959,
                        "value": "v1"
                    },
                    {
                        "tagId": 25927,
                        "figureId": 652958,
                        "value": "v2",
                    }
                ]
                response = api.image.tag.add_to_figures(12345, tag_list)

                print(response)
                # Output:
                #    [
                #        {
                #            "id": 80421101,
                #            "tagId": 25926,
                #            "figureId": 652959,
                #            "value": None
                #        },
                #        {
                #            "id": 80421102,
                #            "tagId": 25927,
                #            "figureId": 652959,
                #            "value": "v1"
                #        },
                #        {
                #            "id": 80421103,
                #            "tagId": 25927,
                #            "figureId": 652958,
                #            "value": "v2"
                #        }
                #    ]
        """

        if progress is not None:
            log_progress = False

        project_meta = self._api.optimization_context.get("project_meta")

        if isinstance(project_meta, ProjectMeta):
            if project_meta.labeling_interface == LabelingInterface.MULTIVIEW:
                is_video_multi_view = True

        result = []

        if len(tags_list) == 0:
            return result
        if log_progress:
            progress = tqdm_sly(
                desc="Adding tags to figures",
                total=len(tags_list),
            )
        for batch in batched(tags_list, batch_size):
            if is_video_multi_view:
                if entity_id is None:
                    raise ValueError("entity_id must be provided when is_video_multi_view is True")
                data = {ApiField.ENTITY_ID: entity_id, ApiField.TAGS: batch}
            else:
                data = {ApiField.PROJECT_ID: project_id, ApiField.TAGS: batch}
            if type(self) is TagApi:
                response = self._api.post("figures.tags.bulk.add", data)
            else:
                response = self._api.post("annotation-objects.tags.bulk.add", data)
            result.extend(response.json())
            if progress is not None:
                progress.update(len(batch))
        return result

    def add_to_entities_json(
        self,
        project_id: int,
        tags_list: List[Dict[str, Union[str, int, None]]],
        batch_size: int = 100,
        log_progress: bool = False,
    ) -> List[int]:
        """
        Bulk add tags to entities (images, videos, pointclouds, volumes) in a project.
        Not supported for pointcloud episodes projects.
        All entities must belong to the same project.
        The `frameRange` field in a tag object within the tags list is optional and is supported only for video projects.

        The `tags_list` example:
            [{"tagId": 12345, "entityId": 54321, "value": "tag_value"}, ...].
        or with frameRange:
            [{"tagId": 12345, "entityId": 54321, "value": "tag_value", "frameRange": [1, 10]}, ...].

        :param project_id: Project ID in Supervisely.
        :type project_id: int
        :param tags_list: List of tag object infos as dictionaries
                          (e.g. {"tagId": 12345, "entityId": 54321, "value": "tag_value"}).
        :param batch_size: Number of tags to add in one request.
        :type batch_size: int
        :param log_progress: If True, will display a progress bar.
        :type log_progress: bool
        :returns: List of tags IDs.
        :rtype: List[int]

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

                tags_list = [
                    {
                        "tagId": 25926,
                        "entityId": 652959,
                        "value": None,  # optional for tag with type 'None'
                        "frameRange": [1, 10],  # optional (only for video)
                    },
                    {
                        "tagId": 25927,
                        "entityId": 652959,
                        "value": "v1"
                    },
                    {
                        "tagId": 25927,
                        "entityId": 652958,
                        "value": "v2"
                    }
                ]
                api.image.tag.add_to_entities_json(project_id=12345, tags_list=tags_list)
        """

        result = []

        if len(tags_list) == 0:
            return result

        if log_progress:
            ds_progress = tqdm_sly(desc="Adding tags to entities", total=len(tags_list))

        for batch in batched(tags_list, batch_size):
            data = {ApiField.PROJECT_ID: project_id, ApiField.TAGS: batch}
            response = self._api.post("tags.entities.bulk.add", data)
            result.extend([obj[ApiField.ID] for obj in response.json()])
            if log_progress:
                ds_progress.update(len(batch))

        return result

    def add_tags_collection_to_objects(
        self,
        project_id: int,
        tags_map: Dict[int, Any],
        batch_size: int = 100,
        log_progress: bool = False,
        is_video_multi_view: bool = False,
        entity_id: Optional[int] = None,
    ) -> List[Dict[str, Union[str, int, None]]]:
        """
        Add a :class:`~supervisely.annotation.tag_collection.TagCollection` to each figure/object.

        - **Images projects**: mapping is ``{figure_id: TagCollection, ...}``
        - **Video / pointcloud / volume / pointcloud episodes projects**: mapping is ``{object_id: TagCollection, ...}``

        All objects must belong to entities of the same project.

        :param project_id: Project ID in Supervisely.
        :type project_id: int
        :param tags_map: Dictionary with mapping figure/object ID to tags collection.
        :type tags_map: Dict[int, Any]
        :param batch_size: Number of tags to add in one request.
        :type batch_size: int
        :param log_progress: If True, will display a progress bar.
        :type log_progress: bool
        :param is_video_multi_view: If True, indicates that the entity is a multi-view video.
        :type is_video_multi_view: bool
        :param entity_id: ID of the entity in Supervisely to add a tag to its objects.
                          Required if `is_video_multi_view` is True.
        :type entity_id: Optional[int]
        :returns: List of tags infos as dictionaries.
        :rtype: List[Dict[str, Union[str, int, None]]]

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

                project_id = 12345

                tag_meta = sly.TagMeta("tag_name", sly.TagValueType.ANY_STRING)
                meta = sly.ProjectMeta(tag_metas=[tag_meta])
                meta = sly.ProjectMeta.from_json(api.project.update_meta(project_id, meta))
                tag_meta = meta.get_tag_meta("tag_name")

                # for images project:
                tag_map = {
                    652959: sly.TagCollection([sly.Tag(tag_meta, value="v1"), sly.Tag(tag_meta, value="v2"), ...]),
                    652958: sly.TagCollection([sly.Tag(tag_meta, value="v3"), sly.Tag(tag_meta, value="v4"), ...]),
                    ...
                }
                api.image.tag.add_tags_to_objects(project_id, tag_map)

                # for videos projects (frameRange is optional):
                tag_map = {
                    652959: sly.VideoTagCollection([sly.VideoTag(tag_meta, value="v1", frameRange=[1, 10]), ...]),
                    652958: sly.VideoTagCollection([sly.VideoTag(tag_meta, value="v2", frameRange=[4, 12]), ...]),
                    ...
                }
                api.video.tag.add_to_objects_json_batch(project_id, tag_map)
        """

        OBJ_ID_FIELD = ApiField.FIGURE_ID if type(self) is TagApi else ApiField.OBJECT_ID
        tag_name_id_map = self._name_to_id_map_covering(
            project_id, [tag.name for tags in tags_map.values() for tag in tags]
        )

        data = []
        for obj_id, tags in tags_map.items():
            for tag in tags:
                tag_id = tag_name_id_map.get(tag.name)
                if tag_id is None:
                    raise ValueError(f"Tag {tag.name} not found in project {project_id}")

                tag_json = tag.to_json()
                tag_json[ApiField.TAG_ID] = tag_id
                tag_json[OBJ_ID_FIELD] = obj_id
                data.append(tag_json)

        return self.add_to_objects(
            project_id,
            data,
            batch_size,
            log_progress,
            is_video_multi_view=is_video_multi_view,
            entity_id=entity_id,
        )
