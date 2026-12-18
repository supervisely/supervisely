import os
from collections import defaultdict
from typing import Dict, List, Literal, Optional, Tuple, Union

import supervisely as sly
from supervisely._utils import rand_str
from supervisely.api.api import Api
from supervisely.app import DataJson, StateJson, get_data_dir
from supervisely.app.widgets import (
    Container,
    Field,
    NotificationBox,
    RadioTabs,
    SelectString,
    SelectTagMeta,
    Text,
    Widget,
)
from supervisely.app.widgets.random_splits_table.random_splits_table import (
    RandomSplitsTable,
)
from supervisely.app.widgets.select_collection.select_collection import SelectCollection
from supervisely.app.widgets.train_val_splits.split_method import SplitMethod
from supervisely.app.widgets.select_dataset_tree.select_dataset_tree import (
    SelectDatasetTree,
)
from supervisely.io.fs import remove_dir
from supervisely.project import get_project_class
from supervisely.project.pointcloud_episode_project import PointcloudEpisodeProject
from supervisely.project.pointcloud_project import PointcloudProject
from supervisely.project.project import ItemInfo, Project
from supervisely.project.project_type import ProjectType
from supervisely.project.video_project import VideoProject
from supervisely.project.volume_project import VolumeProject


class TrainValSplits(Widget):
    """Widget for creating train/val splits: random, by tags, or by datasets; outputs to a new project."""

    def __init__(
        self,
        project_id: Optional[int] = None,
        project_fs: Optional[
            Union[Project, VideoProject, VolumeProject, PointcloudProject, PointcloudEpisodeProject]
        ] = None,
        random_splits: Optional[bool] = True,
        tags_splits: Optional[bool] = True,
        datasets_splits: Optional[bool] = True,
        widget_id: Optional[int] = None,
        collections_splits: Optional[bool] = False,
    ):
        """:param project_id: Project ID (or use project_fs).
        :type project_id: int, optional
        :param project_fs: Local project instance instead of project_id.
        :type project_fs: Union[Project, VideoProject, ...], optional
        :param random_splits: If True, enable random split tab.
        :type random_splits: bool, optional
        :param tags_splits: If True, enable tag-based split tab.
        :type tags_splits: bool, optional
        :param datasets_splits: If True, enable dataset split tab.
        :type datasets_splits: bool, optional
        :param widget_id: Unique widget identifier.
        :type widget_id: int, optional
        :param collections_splits: If True, enable collections split tab.
        :type collections_splits: bool, optional
        """
        self._project_id = project_id
        self._project_fs = project_fs

        self._project_info = None
        self._project_type = None
        self._project_class = None
        self._api = None
        if project_id is not None:
            self._api = Api()
            self._project_info = self._api.project.get_info_by_id(
                self._project_id, raise_error=True
            )

        self._update_project_type()

        self._random_splits_table: RandomSplitsTable = None
        self._train_tag_select: SelectTagMeta = None
        self._val_tag_select: SelectTagMeta = None
        self._untagged_select: SelectString = None
        self._train_ds_select: Union[SelectDatasetTree, SelectString] = None
        self._val_ds_select: Union[SelectDatasetTree, SelectString] = None
        self._train_collections_select: SelectCollection = None
        self._val_collections_select: SelectCollection = None
        self._split_methods = []

        contents = []
        tabs_descriptions = []
        if random_splits:
            self._split_methods.append(SplitMethod.RANDOM)
            tabs_descriptions.append("Shuffle data and split with defined probability")
            contents.append(self._get_random_content())
        if tags_splits:
            self._split_methods.append(SplitMethod.TAGS)
            tabs_descriptions.append(
                f"{self._items_name().capitalize()} should have assigned train or val tag"
            )
            contents.append(self._get_tags_content())
        if datasets_splits:
            self._split_methods.append(SplitMethod.DATASETS)
            tabs_descriptions.append("Select one or several datasets for every split")
            contents.append(self._get_datasets_content())
        if collections_splits:
            self._split_methods.append(SplitMethod.COLLECTIONS)
            tabs_descriptions.append("Select one or several collections for every split")
            contents.append(self._get_collections_content())
        if not self._split_methods:
            raise ValueError(
                "Any of split methods [random_splits, tags_splits, datasets_splits] must be specified in TrainValSplits."
            )

        self._content = RadioTabs(
            titles=self._split_methods,
            descriptions=tabs_descriptions,
            contents=contents,
        )
        # Tabs are rendered once, so a tab built without a project can not be filled in later
        if tags_splits and self._train_tag_select is None:
            self._content.disable_tab(SplitMethod.TAGS)
        if datasets_splits and self._train_ds_select is None:
            self._content.disable_tab(SplitMethod.DATASETS)

        super().__init__(widget_id=widget_id, file_path=__file__)

    def _update_project_type(self):
        """Sets project type and class from project_fs or project_id, both may be set after init."""
        if self._project_id is not None and self._api is None:
            self._api = Api()
        if self._project_fs is not None:
            self._project_type = self._project_fs.type
        elif self._project_id is not None:
            if self._project_info is None or self._project_info.id != self._project_id:
                self._project_info = self._api.project.get_info_by_id(
                    self._project_id, raise_error=True
                )
            self._project_type = self._project_info.type
        if self._project_type is not None:
            self._project_class = get_project_class(self._project_type)

    def _items_name(self) -> str:
        """Name of project items for UI texts, e.g. "images"; "items" while the type is unknown."""
        return self._project_type or "items"

    @staticmethod
    def _or_placeholder(select: Optional[Widget]) -> Widget:
        """The selector, or a notice in its place when it was built before a project was known."""
        if select is None:
            return Text("Not available: the widget was created without a project", status="info")
        return select

    def _is_shown(self, widget: Widget) -> bool:
        """Whether the widget is inside the tabs this widget renders, not only built and kept aside."""
        stack, seen = [self._content], set()
        while stack:
            current = stack.pop()
            if current is widget:
                return True
            if id(current) in seen:
                continue
            seen.add(id(current))
            items = getattr(current, "_items", None)
            if isinstance(items, (list, tuple)):
                for item in items:
                    if isinstance(getattr(item, "content", None), Widget):
                        stack.append(item.content)
            children = getattr(current, "_widgets", None)
            if isinstance(children, (list, tuple)):
                stack.extend(w for w in children if isinstance(w, Widget))
            content = getattr(current, "_content", None)
            if isinstance(content, Widget):
                stack.append(content)
        return False

    def _check_tag_selects(self):
        if self._train_tag_select is None or self._val_tag_select is None:
            raise ValueError(
                "Tags split is not available: tag selectors were built before a project was set."
            )
        if not (self._is_shown(self._train_tag_select) and self._is_shown(self._val_tag_select)):
            raise ValueError(
                "Tags split is not available: the tag selectors are not shown in the widget's tabs."
            )

    def _check_dataset_selects(self):
        if self._train_ds_select is None or self._val_ds_select is None:
            raise ValueError(
                "Datasets split is not available: dataset selectors were built before a project was set."
            )
        if not (self._is_shown(self._train_ds_select) and self._is_shown(self._val_ds_select)):
            raise ValueError(
                "Datasets split is not available: the dataset selectors are not shown in the widget's tabs."
            )

    def _get_random_content(self):
        items_count = 0
        if self._project_id is not None:
            items_count = self._project_info.items_count
        elif self._project_fs is not None:
            items_count = self._project_fs.total_items
        self._random_splits_table = RandomSplitsTable(items_count)

        return Container(widgets=[self._random_splits_table], direction="vertical", gap=5)

    def _get_tags_content(self):
        self._update_project_type()
        items_name = self._items_name()
        notification_box = NotificationBox(
            title="Notice: How to make equal splits",
            description="Choose the same tag for train/validation to make splits equal. Can be used for debug and for tiny projects",
            box_type="info",
        )
        if self._project_id is not None:
            self._train_tag_select = SelectTagMeta(project_id=self._project_id, show_label=False)
            self._val_tag_select = SelectTagMeta(project_id=self._project_id, show_label=False)
        elif self._project_fs is not None:
            self._train_tag_select = SelectTagMeta(
                project_meta=self._project_fs.meta, show_label=False
            )
            self._val_tag_select = SelectTagMeta(
                project_meta=self._project_fs.meta, show_label=False
            )
        self._untagged_select = SelectString(
            values=["train", "val", "ignore"],
            labels=[
                f"add untagged {items_name} to train set",
                f"add untagged {items_name} to val set",
                f"ignore untagged {items_name}",
            ],
            placeholder="Select action",
        )
        train_field = Field(
            self._or_placeholder(self._train_tag_select),
            title="Train tag",
            description=f"all {items_name} with this tag are considered as training set",
        )
        val_field = Field(
            self._or_placeholder(self._val_tag_select),
            title="Validation tag",
            description=f"all {items_name} with this tag are considered as validation set",
        )
        without_tags_field = Field(
            self._untagged_select,
            title=f"{items_name.capitalize()} without selected tags",
            description=f"Choose what to do with untagged {items_name}",
        )
        return Container(
            widgets=[
                notification_box,
                train_field,
                val_field,
                without_tags_field,
            ],
            direction="vertical",
            gap=5,
        )

    def _get_datasets_content(self):
        self._update_project_type()
        items_name = self._items_name()
        notification_box = NotificationBox(
            title="Notice: How to make equal splits",
            description="Choose the same dataset(s) for train/validation to make splits equal. Can be used for debug and for tiny projects",
            box_type="info",
        )
        if self._project_id is not None:
            self._train_ds_select = SelectDatasetTree(
                multiselect=True,
                flat=True,
                select_all_datasets=False,
                allowed_project_types=[self._project_type],
                always_open=False,
                compact=True,
                team_is_selectable=False,
                workspace_is_selectable=False,
                append_to_body=True,
            )

            self._val_ds_select = SelectDatasetTree(
                multiselect=True,
                flat=True,
                select_all_datasets=False,
                allowed_project_types=[self._project_type],
                always_open=False,
                compact=True,
                team_is_selectable=False,
                workspace_is_selectable=False,
                append_to_body=True,
            )

            # old implementation
            # self._train_ds_select = SelectDataset(
            #     project_id=self._project_id, multiselect=True, compact=True, show_label=False
            # )
            # self._val_ds_select = SelectDataset(
            #     project_id=self._project_id, multiselect=True, compact=True, show_label=False
            # )
        elif self._project_fs is not None:
            ds_names = [ds.name for ds in self._project_fs.datasets]
            self._train_ds_select = SelectString(ds_names, multiple=True)
            self._val_ds_select = SelectString(ds_names, multiple=True)
        train_field = Field(
            self._or_placeholder(self._train_ds_select),
            title="Train dataset(s)",
            description=f"all {items_name} in selected dataset(s) are considered as training set",
        )
        val_field = Field(
            self._or_placeholder(self._val_ds_select),
            title="Validation dataset(s)",
            description=f"all {items_name} in selected dataset(s) are considered as validation set",
        )
        return Container(
            widgets=[notification_box, train_field, val_field], direction="vertical", gap=5
        )

    def _get_collections_content(self):
        notification_box = NotificationBox(
            title="Notice: How to make equal splits",
            description="Choose the same collection(s) for train/validation to make splits equal. Can be used for debug and for tiny projects",
            box_type="info",
        )

        self._train_collections_select = SelectCollection(multiselect=True, compact=True)
        self._val_collections_select = SelectCollection(multiselect=True, compact=True)
        if self._project_id is not None:
            self._train_collections_select.set_project_id(self._project_id)
            self._val_collections_select.set_project_id(self._project_id)
        train_field = Field(
            self._train_collections_select,
            title="Train collection(s)",
            description="all images in selected collection(s) are considered as training set",
        )
        val_field = Field(
            self._val_collections_select,
            title="Validation collection(s)",
            description="all images in selected collection(s) are considered as validation set",
        )
        return Container(
            widgets=[notification_box, train_field, val_field], direction="vertical", gap=5
        )

    def get_json_data(self):
        return {}

    def get_json_state(self):
        return {}

    def get_splits(self) -> Tuple[List[ItemInfo], List[ItemInfo]]:
        if self._project_id is None and self._project_fs is None:
            raise ValueError("Both project_id and project_fs are None.")
        self._update_project_type()
        split_method = self._content.get_active_tab()
        if split_method == SplitMethod.TAGS:
            self._check_tag_selects()
            if self.get_train_tag() is None and self.get_val_tag() is None:
                raise ValueError("Tags split: select a train tag or a validation tag.")
        if split_method == SplitMethod.DATASETS:
            self._check_dataset_selects()
        tmp_project_dir = None
        train_set, val_set = [], []
        try:
            if self._project_fs is None:
                tmp_project_dir = os.path.join(get_data_dir(), rand_str(15))
                self._project_class.download(self._api, self._project_id, tmp_project_dir)

            project_dir = (
                tmp_project_dir if tmp_project_dir is not None else self._project_fs.directory
            )

            if split_method == SplitMethod.RANDOM:
                splits_counts = self._random_splits_table.get_splits_counts()
                train_count = splits_counts["train"]
                val_count = splits_counts["val"]
                project = self._project_class(project_dir, sly.OpenMode.READ)
                n_images = project.total_items
                if train_count + val_count > 0:
                    val_part = val_count / (val_count + train_count)
                    new_val_count = round(val_part * n_images)
                    new_train_count = n_images - new_val_count
                else:
                    # the table was built before the project was known, so it holds no counts:
                    # count from its train percent as the table's slider does in the browser
                    # (random_splits_table/template.html): at least 1 train item, and at least
                    # 1 val item when there are 2 or more items
                    new_train_count = int(n_images * self.get_train_split_percent() / 100)
                    if n_images > 0:
                        new_train_count = max(1, min(new_train_count, n_images - 1))
                    new_val_count = n_images - new_train_count

                train_set, val_set = self._project_class.get_train_val_splits_by_count(
                    project_dir, new_train_count, new_val_count
                )

            elif split_method == SplitMethod.TAGS:
                train_tag_name = self._train_tag_select.get_selected_name()
                val_tag_name = self._val_tag_select.get_selected_name()
                add_untagged_to = self._untagged_select.get_value()
                train_set, val_set = self._project_class.get_train_val_splits_by_tag(
                    project_dir, train_tag_name, val_tag_name, add_untagged_to
                )

            elif split_method == SplitMethod.DATASETS:
                if self._project_id is not None:
                    self._train_ds_select: SelectDatasetTree
                    self._val_ds_select: SelectDatasetTree
                    train_ds_ids = self._train_ds_select.get_selected_ids()
                    val_ds_ids = self._val_ds_select.get_selected_ids()
                    train_ds_names, val_ds_names = [], []
                    for parents, ds_info in self._api.dataset.tree(self._project_id):
                        # Nested datasets are keyed in the downloaded local project (see
                        # Dataset.__init__ in project.py) by their full name, i.e. parents
                        # joined with the dataset's own (short) name. The API dataset tree
                        # only gives us the short name, so it has to be combined with the
                        # parents path here, or get_train_val_splits_by_dataset() below
                        # won't be able to find nested datasets by name.
                        full_ds_name = os.path.join(*parents, ds_info.name)
                        if ds_info.id in train_ds_ids:
                            train_ds_names.append(full_ds_name)
                        if ds_info.id in val_ds_ids:
                            val_ds_names.append(full_ds_name)
                elif self._project_fs is not None:
                    self._train_ds_select: SelectString
                    self._val_ds_select: SelectString
                    train_ds_names = self._train_ds_select.get_value()
                    val_ds_names = self._val_ds_select.get_value()

                train_set, val_set = self._project_class.get_train_val_splits_by_dataset(
                    project_dir, train_ds_names, val_ds_names
                )
            elif split_method == SplitMethod.COLLECTIONS:
                if self._project_id is None:
                    raise ValueError(
                        "You can not use collections_splits parameter without project_id parameter."
                    )
                train_collections = self._train_collections_select.get_selected_ids()
                val_collections = self._val_collections_select.get_selected_ids()

                train_set, val_set = self._project_class.get_train_val_splits_by_collections(
                    project_dir,
                    train_collections,
                    val_collections,
                    self._project_id,
                    self._api,
                )
        finally:
            if tmp_project_dir is not None:
                remove_dir(tmp_project_dir)
        return train_set, val_set

    def set_split_method(self, split_method: Literal["random", "tags", "datasets", "collections"]):
        self._content.set_active_tab(SplitMethod.parse(split_method))
        StateJson().send_changes()
        DataJson().send_changes()

    def get_split_method(self) -> str:
        """Returns the active split method, one of the :class:`SplitMethod` constants."""
        return self._content.get_active_tab()

    def set_random_splits(
        self, split: Literal["train", "training", "val", "validation"], percent: int
    ):
        self._content.set_active_tab(SplitMethod.RANDOM)
        if split == "train" or split == "training":
            self._random_splits_table.set_train_split_percent(percent)
        elif split == "val" or split == "validation":
            self._random_splits_table.set_val_split_percent(percent)
        else:
            raise ValueError("Split value must be 'train', 'training', 'val' or 'validation'")

    def get_train_split_percent(self) -> int:
        return self._random_splits_table.get_train_split_percent()

    def get_val_split_percent(self) -> int:
        return 100 - self._random_splits_table.get_train_split_percent()

    def set_tags_splits(
        self, train_tag: str, val_tag: str, untagged_action: Literal["train", "val", "ignore"]
    ):
        self._check_tag_selects()
        self._content.set_active_tab(SplitMethod.TAGS)
        self._train_tag_select.set_name(train_tag)
        self._val_tag_select.set_name(val_tag)
        self._untagged_select.set_value(untagged_action)

    def get_train_tag(self) -> str:
        self._check_tag_selects()
        return self._train_tag_select.get_selected_name()

    def get_val_tag(self) -> str:
        self._check_tag_selects()
        return self._val_tag_select.get_selected_name()

    def set_datasets_splits(self, train_datasets: List[int], val_datasets: List[int]):
        self._check_dataset_selects()
        self._content.set_active_tab(SplitMethod.DATASETS)
        self._train_ds_select.set_dataset_ids(train_datasets)
        self._val_ds_select.set_dataset_ids(val_datasets)

    def get_train_dataset_ids(self) -> List[int]:
        self._check_dataset_selects()
        return self._train_ds_select.get_selected_ids()

    def get_val_dataset_ids(self) -> List[int]:
        self._check_dataset_selects()
        return self._val_ds_select.get_selected_ids()

    def set_project_id_for_collections(self, project_id: int):
        if not isinstance(project_id, int):
            raise ValueError("Project ID must be an integer.")
        self._project_id = project_id
        self._project_type = None
        if self._api is None:
            self._api = Api()
        self._project_info = self._api.project.get_info_by_id(self._project_id, raise_error=True)
        self._project_type = self._project_info.type
        self._project_class = get_project_class(self._project_type)
        if not self._train_collections_select or not self._val_collections_select:
            raise ValueError("Collections select widgets are not initialized.")
        self._train_collections_select.set_project_id(project_id)
        self._val_collections_select.set_project_id(project_id)

    def get_train_collections_ids(self) -> List[int]:
        return self._train_collections_select.get_selected_ids() or []

    def get_val_collections_ids(self) -> List[int]:
        return self._val_collections_select.get_selected_ids() or []

    def set_collections_splits(self, train_collections: List[int], val_collections: List[int]):
        self._content.set_active_tab(SplitMethod.COLLECTIONS)
        self.set_collections_splits_by_ids("train", train_collections)
        self.set_collections_splits_by_ids("val", val_collections)

    def set_collections_splits_by_ids(
        self, split: Literal["train", "val"], collection_ids: List[int]
    ):
        if split == "train":
            self._train_collections_select.set_collections(collection_ids)
        elif split == "val":
            self._val_collections_select.set_collections(collection_ids)
        else:
            raise ValueError("Split value must be 'train' or 'val'")

    def get_untagged_action(self) -> str:
        return self._untagged_select.get_value()

    def disable(self):
        self._content.disable()
        if self._random_splits_table is not None:
            self._random_splits_table.disable()
        if self._train_tag_select is not None:
            self._train_tag_select.disable()
        if self._val_tag_select is not None:
            self._val_tag_select.disable()
        if self._untagged_select is not None:
            self._untagged_select.disable()
        if self._train_ds_select is not None:
            self._train_ds_select.disable()
        if self._val_ds_select is not None:
            self._val_ds_select.disable()
        self._disabled = True
        if self._train_collections_select is not None:
            self._train_collections_select.disable()
        if self._val_collections_select is not None:
            self._val_collections_select.disable()
        DataJson()[self.widget_id]["disabled"] = self._disabled
        DataJson().send_changes()

    def enable(self):
        self._content.enable()
        if self._random_splits_table is not None:
            self._random_splits_table.enable()
        if self._train_tag_select is not None:
            self._train_tag_select.enable()
        if self._val_tag_select is not None:
            self._val_tag_select.enable()
        if self._untagged_select is not None:
            self._untagged_select.enable()
        if self._train_ds_select is not None:
            self._train_ds_select.enable()
        if self._val_ds_select is not None:
            self._val_ds_select.enable()
        self._disabled = False
        if self._train_collections_select is not None:
            self._train_collections_select.enable()
        if self._val_collections_select is not None:
            self._val_collections_select.enable()
        DataJson()[self.widget_id]["disabled"] = self._disabled
        DataJson().send_changes()
