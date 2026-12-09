import flet as ft
from flet_app.url_utils import launch_url
import os
import json
import asyncio
import time
import shutil
from pathlib import Path
from flet_app.settings import settings
from flet_app.ui.dataset_manager import gpu_frame_extract as gpu_extract
import multiprocessing
from concurrent.futures import ThreadPoolExecutor, as_completed

from flet_app.ui._styles import create_dropdown, create_styled_button, create_textfield, BTN_STYLE2
import flet_app.ui.dataset_manager.dataset_utils as dataset_utils
from flet_app.ui.dataset_manager.dataset_utils import (
    get_dataset_folders,
    get_videos_and_thumbnails,
    load_dataset_captions
)
from flet_app.ui.dataset_manager.dataset_thumb_layout import create_thumbnail_container, set_thumbnail_selection_state
from flet_app.ui.dataset_manager.dataset_actions import (
    on_change_fps_click, on_rename_files_click, on_bucket_or_model_change,
    on_add_captions_click_with_model, stop_captioning, on_delete_captions_click,
    perform_delete_captions,
    apply_affix_from_textfield, find_and_replace_in_captions, on_caption_to_json_click, on_caption_to_txt_click,
    on_fill_empty_txt_click
)
from flet_app.ui.dataset_manager.dataset_controls import build_expansion_tile
from flet_app.ui.dataset_manager.data_config_panel import create_data_config_panel
from flet_app.ui.dataset_manager.dataset_video_utils import (
    run_vace_processing,
    run_trim_processing,
    run_time_remap_processing
)
from flet_app.ui.flet_hotkeys import is_d_key_pressed_global # Import global D key state

# ======================================================================================
# Global State (Keep track of UI controls and running processes)
# ======================================================================================

# NOTE: Most state is now per-page to support multiple browser tabs with independent states.
# See _initialize_page_state() function below.
# Fallback globals are kept for non-page code paths (deprecated, prefer page state)

# Fallback global state (deprecated - use page-scoped state instead)
selected_dataset = {"value": None}
DATASETS_TYPE = {"value": None}
selected_thumbnails_set = set()
last_clicked_thumbnail_index = -1
video_files_list = {"value": []}
pending_uploads_count = {"value": 0}

# References to UI controls (these are global refs to controls, not state)
thumbnails_grid_ref = ft.Ref[ft.GridView]()
refresh_button_ref = ft.Ref[ft.IconButton]()
thumbnails_refresh_in_progress = False
thumbnails_pending_refresh = False
thumbnails_pending_force_refresh = False
processed_progress_bar = ft.ProgressBar(visible=False)
processed_output_field = ft.TextField(
    label="Processed Output", text_size=10, multiline=True, read_only=True,
    visible=False, min_lines=6, max_lines=15, expand=True)

# ABC Action Container (A, Duplicate, Delete)
abc_action_container = None

# Dataset config change callback (called when dataset selection changes)
_dataset_config_change_callback = None


# Global controls (defined here but created in _create_global_controls)
bucket_size_textfield: ft.TextField = None
rename_textfield: ft.TextField = None
model_name_dropdown: ft.Dropdown = None
trigger_word_textfield: ft.TextField = None

# Global sorting state for datasets
dataset_sort_mode = {"value": "newest"}  # "newest", "oldest", "name_asc", "name_desc", "shortest", "longest"
dataset_sort_controls_container: ft.Container | None = None

# References to controls created in dataset_tab_layout that need external access
dataset_dropdown_control_ref = ft.Ref[ft.Dropdown]()
dataset_dropdown_disabled_by_refresh = False

# --- Type-to-search on the dataset dropdown ---
# Same trick as the Model Type dropdown: the client blanks the field's text
# only via a value change, so on focus stash the selection and set value=None,
# and on blur restore it if no new pick was made. The first keystroke after
# opening then starts a fresh search instead of appending to the label.
_dataset_pre_focus_value = {"v": None}


def on_dataset_field_focus(e):
    """Blank the field when it gains focus so typing replaces it."""
    ctl = e.control
    if ctl.value is not None:
        _dataset_pre_focus_value["v"] = ctl.value
    ctl.value = None


def on_dataset_field_blur(e):
    """Restore the previous selection when focus is lost without a pick.

    Deferred a beat: picking a menu item fires blur just before its select
    event, so restoring immediately would overwrite the pick. If the value
    is still None after the delay, nothing was picked and we restore.
    """
    ctl = e.control
    if ctl.value is None:
        pg = e.page or ctl.page
        if pg is not None:
            pg.run_task(_dataset_restore_after_blur, ctl, _dataset_pre_focus_value["v"])


async def _dataset_restore_after_blur(ctl: ft.Dropdown, prev):
    await asyncio.sleep(0.15)
    if ctl.value is None:
        ctl.value = prev
        ctl.update()
dataset_add_captions_button_ref = ft.Ref[ft.Button]()
dataset_delete_captions_button_ref = ft.Ref[ft.Button]()
caption_model_dropdown_ref = ft.Ref[ft.Dropdown]()
captions_checkbox_ref = ft.Ref[ft.Checkbox]() # 8-bit for LLaVA
hf_checkbox_ref = ft.Ref[ft.Checkbox]() # HF backend for Qwen
cap_command_textfield_ref = ft.Ref[ft.TextField]()
custom_model_path_textfield_ref = ft.Ref[ft.TextField]() # Custom model path
max_tokens_textfield_ref = ft.Ref[ft.TextField]()
change_fps_textfield_ref = ft.Ref[ft.TextField]() # Ref for the Change FPS textfield
change_fps_checkbox_ref = ft.Ref[ft.Checkbox]() # Ref for the Change FPS "Don't care about time" checkbox
joy_prompt_dropdown_ref = ft.Ref[ft.Dropdown]()

affix_text_field_ref = ft.Ref[ft.TextField]()
find_text_field_ref = ft.Ref[ft.TextField]()
replace_text_field_ref = ft.Ref[ft.TextField]()
vace_start_frame_textfield_ref = ft.Ref[ft.TextField]()  # VACE: frames to keep at start
vace_end_frame_textfield_ref = ft.Ref[ft.TextField]()  # VACE: frames to keep at end
fill_rgb_textfield_ref = ft.Ref[ft.TextField]()  # VACE: fill RGB color
rand_min_textfield_ref = ft.Ref[ft.TextField]()  # VACE: random min
rand_max_textfield_ref = ft.Ref[ft.TextField]()  # VACE: random max
trim_frames_textfield_ref = ft.Ref[ft.TextField]()  # Trim to max frames
time_remap_speed_textfield_ref = ft.Ref[ft.TextField]()  # Time Remap speed multiplier
pyscenedetect_threshold_textfield_ref = ft.Ref[ft.TextField]()  # PySceneDetect threshold
pyscenedetect_minlen_textfield_ref = ft.Ref[ft.TextField]()  # PySceneDetect min scene length
pyscenedetect_combos_checkbox_ref = ft.Ref[ft.Checkbox]()  # PySceneDetect combos checkbox
tframe_every_textfield_ref = ft.Ref[ft.TextField]()  # Split to tframes: interval
max_tframes_textfield_ref = ft.Ref[ft.TextField]()  # Split to tframes: max images
tframe_prefix_textfield_ref = ft.Ref[ft.TextField]()  # Split to tframes: caption prefix

# ======================================================================================
# Page State Initialization (Per-tab independent state)
# ======================================================================================

def _initialize_page_state(page: ft.Page):
    """Initialize all page-scoped state for a browser tab instance.

    Each browser tab gets its own independent state:
    - selected_dataset: which dataset is currently selected
    - DATASETS_TYPE: image or video type
    - selected_thumbnails_set: set of selected items
    - last_clicked_thumbnail_index: for range selection
    - video_files_list: list of video files for current dataset
    - pending_uploads_count: number of uploads pending
    """
    if not hasattr(page, '_state_initialized'):
        page.selected_dataset = None
        page.DATASETS_TYPE = None
        page.selected_thumbnails_set = set()
        page.last_clicked_thumbnail_index = -1
        page.video_files_list = []
        page.pending_uploads_count = 0
        page.is_in_dataset_tab = False
        page._state_initialized = True

# Accessor helpers for page-scoped state (for backward compatibility)
def get_selected_dataset(page=None):
    """Get the currently selected dataset for this page/tab"""
    if page:
        _initialize_page_state(page)
        return page.selected_dataset
    return None

def set_selected_dataset(page, value):
    """Set the selected dataset for this page/tab"""
    if page:
        _initialize_page_state(page)
        page.selected_dataset = value

def get_datasets_type(page=None):
    """Get the dataset type (image or video) for this page/tab"""
    if page:
        _initialize_page_state(page)
        return page.DATASETS_TYPE
    return None

def set_datasets_type(page, value):
    """Set the dataset type for this page/tab"""
    if page:
        _initialize_page_state(page)
        page.DATASETS_TYPE = value

def get_selected_thumbnails_set(page=None):
    """Get the set of selected thumbnails for this page/tab"""
    if page:
        _initialize_page_state(page)
        return page.selected_thumbnails_set
    return set()

def get_video_files_list(page=None):
    """Get the list of video files for this page/tab"""
    if page:
        _initialize_page_state(page)
        return page.video_files_list
    return []

# ======================================================================================
# GUI Update/Utility Functions (Functions that update the UI state)
# ======================================================================================

def set_bottom_app_bar_height():
    global bottom_app_bar_ref
    if bottom_app_bar_ref is not None and bottom_app_bar_ref.page:
        if processed_output_field.visible:
            bottom_app_bar_ref.height = 240
        else:
            bottom_app_bar_ref.height = 0
        bottom_app_bar_ref.update()

def _resolve_page_context(page_ctx: ft.Page | None, grid_control: ft.GridView | None) -> ft.Page | None:
    """Best effort page lookup so we can update UI state even when callers pass None."""
    if page_ctx:
        return page_ctx
    if grid_control and grid_control.page:
        return grid_control.page
    if refresh_button_ref.current and refresh_button_ref.current.page:
        return refresh_button_ref.current.page
    if dataset_dropdown_control_ref.current and dataset_dropdown_control_ref.current.page:
        return dataset_dropdown_control_ref.current.page
    return None


def _set_refresh_ui_state(is_running: bool, page_ctx: ft.Page | None, grid_control: ft.GridView | None):
    """Toggle refresh button/dropdown state while thumbnails rebuild."""
    global dataset_dropdown_disabled_by_refresh

    refresh_btn = refresh_button_ref.current
    if refresh_btn:
        refresh_btn.disabled = is_running
        refresh_btn.icon = ft.Icons.HOURGLASS_TOP if is_running else ft.Icons.REFRESH
        refresh_btn.tooltip = "Refreshing thumbnails..." if is_running else "Update dataset list and refresh thumbnails"
        if refresh_btn.page:
            refresh_btn.update()

    dropdown = dataset_dropdown_control_ref.current
    if dropdown:
        if is_running:
            if not dropdown.disabled:
                dataset_dropdown_disabled_by_refresh = True
            dropdown.disabled = True
        elif dataset_dropdown_disabled_by_refresh:
            dropdown.disabled = False
            dataset_dropdown_disabled_by_refresh = False
        if dropdown.page:
            dropdown.update()


def _build_thumbnails_loading_indicator(message: str = "Refreshing thumbnails...") -> ft.Container:
    return ft.Container(
        content=ft.Row(
            [
                ft.ProgressRing(width=18, height=18, stroke_width=2),
                ft.Text(message, size=11, color=ft.Colors.GREY_600),
            ],
            alignment=ft.MainAxisAlignment.CENTER,
            spacing=10,
        ),
        padding=10,
    )


def _on_thumbnail_checkbox_change(video_path: str, is_checked: bool, thumbnail_index: int, page_ctx=None):
    import flet_app.ui.flet_hotkeys as ui_fh # Re-import to get a mutable reference to the module itself

    # Ensure page is initialized
    if page_ctx:
        _initialize_page_state(page_ctx)

    # Get mutable references to page-scoped state
    if not page_ctx:
        return

    selected_thumbnails_set = page_ctx.selected_thumbnails_set

    # Support range-select when Shift is held (web-safe) or legacy 'D' hotkey is used.
    is_range = False
    try:
        is_range = bool(getattr(ui_fh, 'is_shift_key_pressed_global', False)) or bool(ui_fh.is_d_key_pressed_global)
    except Exception:
        is_range = bool(ui.flet_hotkeys.is_d_key_pressed_global)

    if is_range and page_ctx.last_clicked_thumbnail_index != -1:
        start_index = min(page_ctx.last_clicked_thumbnail_index, thumbnail_index)
        end_index = max(page_ctx.last_clicked_thumbnail_index, thumbnail_index)

        for i in range(start_index, end_index + 1):
            if i < len(thumbnails_grid_ref.current.controls):
                control = thumbnails_grid_ref.current.controls[i]
                if isinstance(control, ft.Container) and isinstance(control.content, ft.Stack) and len(control.content.controls) > 1:
                    set_thumbnail_selection_state(control, is_checked)

                    if is_checked:
                        selected_thumbnails_set.add(control.data)
                    else:
                        selected_thumbnails_set.discard(control.data)
        # Reset hotkey flags after consuming a range selection
        try:
            ui_fh.is_d_key_pressed_global = False
            if hasattr(ui_fh, 'is_shift_key_pressed_global'):
                ui_fh.is_shift_key_pressed_global = False
        except Exception:
            pass

    else:
        if is_checked:
            selected_thumbnails_set.add(video_path)
        else:
            selected_thumbnails_set.discard(video_path)

    page_ctx.last_clicked_thumbnail_index = thumbnail_index

    # Update ABC container visibility based on selection
    try:
        update_abc_container_visibility(page_ctx)
    except Exception:
        # If page is not available or update fails, continue without error
        pass

def cleanup_old_temp_thumbnails(thumb_dir: str, max_age_seconds: int = 3600):
    current_time = time.time()
    if not os.path.exists(thumb_dir):
        return

    for filename in os.listdir(thumb_dir):
        if filename.endswith('.tmp_'):
            try:
                file_path = os.path.join(thumb_dir, filename)
                file_mtime = os.path.getmtime(file_path)
                if current_time - file_mtime > max_age_seconds:
                    os.remove(file_path)
            except Exception as e:
                print(f"Error cleaning up old temp thumbnail {filename}: {e}")

def handle_dataset_sort_change(e):
    """Keep the dataset thumbnails sorted when the dropdown changes"""
    try:
        dataset_sort_mode["value"] = e.control.value
        if thumbnails_grid_ref and thumbnails_grid_ref.current and e.page:
            e.page.run_task(update_thumbnails, page_ctx=e.page, grid_control=thumbnails_grid_ref.current)
    except Exception as ex:
        print(f"Error in sort change: {ex}")

# ======================================================================================
# ABC Action Container Functions (A, Duplicate, Delete)
# ======================================================================================

def create_abc_action_container(show_config_button=None):
    """Create the A/B/C action container with duplicate and delete functionality
    Args:
        show_config_button: Optional button to show the hidden data config panel (placed outside the buttons column)
    """
    global abc_action_container

    def _find_available_name(base_path: str, name: str, ext: str) -> tuple[str, str]:
        """Find an available filename by incrementing suffix if needed.
        Returns tuple of (new_filename, new_basename_without_ext)
        """
        new_name = f"{name}{ext}"
        new_path = os.path.join(base_path, new_name)

        # If filename doesn't exist, use it as-is
        if not os.path.exists(new_path):
            return new_name, name

        # File exists, try incremental suffixes
        for i in range(1, 100):
            new_name = f"{name}_{i:02d}{ext}"
            new_path = os.path.join(base_path, new_name)
            if not os.path.exists(new_path):
                new_basename = f"{name}_{i:02d}"
                return new_name, new_basename

        # Fallback (should rarely happen)
        return f"{name}_{time.time():.0f}{ext}", f"{name}_{time.time():.0f}"

    def on_duplicate_click(e):
        """Handle duplicate button click"""
        try:
            # Use page-scoped state
            page_selected_set = getattr(e.page, 'selected_thumbnails_set', set()) if e.page else set()
            page_selected_dataset = getattr(e.page, 'selected_dataset', None) if e.page else None

            if not page_selected_set or not page_selected_dataset:
                return

            # Get selected items
            selected_items = list(page_selected_set)
            if selected_items:
                current_dataset = page_selected_dataset
                if current_dataset:
                    from .dataset_utils import _get_dataset_base_dir
                    base_dir, _ = _get_dataset_base_dir(current_dataset)
                    dataset_path = os.path.join(base_dir, current_dataset)

                    duplicated_count = 0
                    duplicated_paths = []  # Track new duplicated paths

                    for item_path in selected_items:
                        try:
                            item_name = os.path.basename(item_path)
                            name, ext = os.path.splitext(item_name)

                            # Find available name for the main file
                            new_name, new_basename = _find_available_name(dataset_path, name, ext)
                            new_path = os.path.join(dataset_path, new_name)

                            # Copy the file
                            shutil.copy2(item_path, new_path)
                            duplicated_count += 1
                            # Normalize path to match how get_videos_and_thumbnails returns paths
                            duplicated_paths.append(os.path.normpath(new_path))  # Add to selection

                            # Also copy .txt file if it exists
                            txt_path = os.path.splitext(item_path)[0] + '.txt'
                            if os.path.exists(txt_path):
                                txt_new_name = f"{new_basename}.txt"
                                txt_new_path = os.path.join(dataset_path, txt_new_name)
                                shutil.copy2(txt_path, txt_new_path)

                            # Also copy control file if it exists (in control/ subdirectory)
                            item_dir = os.path.dirname(item_path)
                            control_dir = os.path.join(item_dir, "control")
                            control_file_path = os.path.join(control_dir, item_name)
                            if os.path.exists(control_file_path):
                                new_control_dir = os.path.join(dataset_path, "control")
                                os.makedirs(new_control_dir, exist_ok=True)
                                new_control_path = os.path.join(new_control_dir, new_name)
                                shutil.copy2(control_file_path, new_control_path)
                                # Also copy control .txt if it exists
                                control_txt_path = os.path.splitext(control_file_path)[0] + '.txt'
                                if os.path.exists(control_txt_path):
                                    new_control_txt_path = os.path.join(new_control_dir, f"{new_basename}.txt")
                                    shutil.copy2(control_txt_path, new_control_txt_path)

                            # Also copy the thumbnail if it exists (avoids regenerating)
                            thumbnail_name = f"{name}.jpg"
                            thumbnail_path = os.path.join(settings.THUMBNAILS_BASE_DIR, current_dataset, thumbnail_name)
                            if os.path.exists(thumbnail_path):
                                # Use the same suffix logic for thumbnails
                                thumbnail_new_name = f"{new_basename}.jpg"
                                thumbnail_new_path = os.path.join(settings.THUMBNAILS_BASE_DIR, current_dataset, thumbnail_new_name)
                                shutil.copy2(thumbnail_path, thumbnail_new_path)

                        except Exception as copy_error:
                            print(f"Error duplicating {item_path}: {copy_error}")

                    # Show success message
                    if duplicated_count > 0:
                        e.page.show_dialog(ft.SnackBar(
                            ft.Text(f"Duplicated {duplicated_count} item(s)"),
                            open=True
                        ))
                    else:
                        e.page.show_dialog(ft.SnackBar(
                            ft.Text("No items duplicated"),
                            open=True
                        ))

                    # Replace selection with duplicated items (keeps icons visible)
                    page_selected_set.clear()
                    if e.page:
                        e.page.last_clicked_thumbnail_index = -1
                    # Add duplicated paths to selection
                    for dup_path in duplicated_paths:
                        page_selected_set.add(dup_path)

                    # Refresh thumbnails using run_task (same pattern as refresh button)
                    # but with force_refresh=False to avoid regenerating all thumbnails
                    # Use the global thumbnails_grid_ref (same as refresh button does)
                    if thumbnails_grid_ref and thumbnails_grid_ref.current:
                        e.page.run_task(
                            update_thumbnails,
                            e.page,
                            thumbnails_grid_ref.current,
                            False,  # force_refresh=False - don't regenerate existing thumbnails
                        )
        except Exception as ex:
            print(f"Error in duplicate click: {ex}")
            if e.page:
                e.page.show_dialog(ft.SnackBar(
                    ft.Text(f"Error: {str(ex)}"),
                    open=True
                ))
                e.page.update()

    def on_delete_click(e):
        """Handle delete button click"""
        try:
            # Use page-scoped state
            page_selected_set = getattr(e.page, 'selected_thumbnails_set', set()) if e.page else set()
            page_selected_dataset = getattr(e.page, 'selected_dataset', None) if e.page else None

            if not page_selected_set or not page_selected_dataset:
                return

            # Get selected items
            selected_items = list(page_selected_set)
            if selected_items:
                current_dataset = page_selected_dataset
                if current_dataset:
                    from .dataset_utils import _get_dataset_base_dir
                    base_dir, _ = _get_dataset_base_dir(current_dataset)
                    dataset_path = os.path.join(base_dir, current_dataset)

                    deleted_count = 0

                    for item_path in selected_items:
                        try:
                            # Delete the main file
                            if os.path.exists(item_path):
                                os.remove(item_path)
                                deleted_count += 1

                            # Also delete .txt file if it exists
                            txt_path = os.path.splitext(item_path)[0] + '.txt'
                            if os.path.exists(txt_path):
                                os.remove(txt_path)

                            # Also delete control file if it exists (in control/ subdirectory)
                            item_dir = os.path.dirname(item_path)
                            item_name = os.path.basename(item_path)
                            control_dir = os.path.join(item_dir, "control")
                            control_file_path = os.path.join(control_dir, item_name)
                            if os.path.exists(control_file_path):
                                os.remove(control_file_path)
                                # Also delete control .txt if it exists
                                control_txt_path = os.path.splitext(control_file_path)[0] + '.txt'
                                if os.path.exists(control_txt_path):
                                    os.remove(control_txt_path)

                            # Delete the associated thumbnail
                            # current_dataset already set above
                            if current_dataset:
                                # Get thumbnail path using correct thumbnail directory
                                thumbnail_name = f"{os.path.splitext(item_name)[0]}.jpg"
                                thumbnail_path = os.path.join(settings.THUMBNAILS_BASE_DIR, current_dataset, thumbnail_name)

                                if os.path.exists(thumbnail_path):
                                    os.remove(thumbnail_path)
                                    print(f"Deleted thumbnail: {thumbnail_path}")

                        except Exception as delete_error:
                            print(f"Error deleting {item_path}: {delete_error}")

                    # Show success message
                    if deleted_count > 0:
                        e.page.show_dialog(ft.SnackBar(
                            ft.Text(f"Deleted {deleted_count} item(s)"),
                            open=True
                        ))
                    else:
                        e.page.show_dialog(ft.SnackBar(
                            ft.Text("No items deleted"),
                            open=True
                        ))

                    # Clear selections and refresh thumbnails
                    page_selected_set.clear()
                    if e.page:
                        e.page.last_clicked_thumbnail_index = -1

                    # Refresh thumbnails using run_task (same pattern as refresh button)
                    # Use force_refresh=False since we're deleting, not adding new files
                    # Use the global thumbnails_grid_ref (same as refresh button does)
                    if thumbnails_grid_ref and thumbnails_grid_ref.current:
                        e.page.run_task(
                            update_thumbnails,
                            e.page,
                            thumbnails_grid_ref.current,
                            False,  # force_refresh=False - no need to regenerate existing thumbnails
                        )
        except Exception as ex:
            print(f"Error in delete click: {ex}")
            if e.page:
                e.page.show_dialog(ft.SnackBar(
                    ft.Text(f"Error: {str(ex)}"),
                    open=True
                ))
                e.page.update()

    def on_download_click(e):
        """Handle download button click"""
        try:
            # Use page-scoped state
            page_selected_set = getattr(e.page, 'selected_thumbnails_set', set()) if e.page else set()
            page_selected_dataset = getattr(e.page, 'selected_dataset', None) if e.page else None

            if not page_selected_set or not page_selected_dataset:
                return

            # Get selected items
            selected_items = list(page_selected_set)
            if selected_items:
                current_dataset = page_selected_dataset
                if current_dataset:
                    from .dataset_utils import _get_dataset_base_dir
                    import zipfile
                    import tempfile
                    from flet_app.project_root import get_project_root

                    base_dir, _ = _get_dataset_base_dir(current_dataset)
                    dataset_path = os.path.join(base_dir, current_dataset)

                    # Get workspace path for temporary zip file
                    project_root = get_project_root()
                    workspace_path = os.path.join(project_root, "workspace")
                    os.makedirs(workspace_path, exist_ok=True)

                    # Create temporary zip file
                    import uuid
                    zip_filename = f"selected_items_{uuid.uuid4().hex[:8]}.zip"
                    zip_path = os.path.join(workspace_path, zip_filename)

                    items_count = 0

                    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
                        for item_path in selected_items:
                            try:
                                if os.path.exists(item_path):
                                    # Add main file to zip
                                    arcname = os.path.basename(item_path)
                                    zipf.write(item_path, arcname)
                                    items_count += 1

                                    # Also add .txt file if it exists
                                    txt_path = os.path.splitext(item_path)[0] + '.txt'
                                    if os.path.exists(txt_path):
                                        txt_arcname = os.path.basename(txt_path)
                                        zipf.write(txt_path, txt_arcname)

                            except Exception as zip_error:
                                print(f"Error adding {item_path} to zip: {zip_error}")

                    # Show success message
                    if items_count > 0:
                        # Copy zip to static output directory
                        from flet_app.settings import settings
                        project_location = settings.get("project_location")
                        if project_location:
                            output_dir = Path(project_location) / "workspace" / "output"
                            output_dir.mkdir(parents=True, exist_ok=True)

                            # Copy to output directory with timestamp
                            import shutil
                            import datetime
                            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                            static_zip_name = f"download_{timestamp}.zip"
                            static_zip_path = output_dir / static_zip_name
                            shutil.copy2(zip_path, static_zip_path)

                            # Generate URL accessible through Flet's static file serving
                            download_url = f"http://localhost:8550/output/{static_zip_name}"

                            # Show download link
                            e.page.show_dialog(ft.SnackBar(
                                content=ft.Row([
                                    ft.Text(f"Created zip with {items_count} item(s)"),
                                    ft.Button(
                                        "Download",
                                        icon=ft.Icons.DOWNLOAD,
                                        on_click=lambda _: launch_url(download_url),
                                        style=ft.ButtonStyle(
                                            bgcolor=ft.Colors.BLUE_600,
                                            color=ft.Colors.WHITE
                                        )
                                    )
                                ], spacing=10),
                            ))
                    else:
                        e.page.show_dialog(ft.SnackBar(
                            ft.Text("No items to download"),
                            open=True
                        ))

                    # Clean up zip file after 5 minutes (background task)
                    import threading
                    def cleanup_zip():
                        import time
                        time.sleep(300)  # 5 minutes
                        try:
                            if os.path.exists(zip_path):
                                os.remove(zip_path)
                                print(f"Cleaned up temporary zip file: {zip_path}")
                        except Exception:
                            pass

                    threading.Thread(target=cleanup_zip, daemon=True).start()

        except Exception as ex:
            print(f"Error in download click: {ex}")
            if e.page:
                e.page.show_dialog(ft.SnackBar(
                    ft.Text(f"Error: {str(ex)}"),
                    open=True
                ))
                e.page.update()

    # Create button icons column with visibility control
    abc_buttons_column = ft.Column([
        ft.IconButton(
            icon=ft.Icons.DOWNLOAD,
            on_click=on_download_click,
            icon_color=ft.Colors.GREEN_600,
            tooltip="Download selected items",
            icon_size=20
        ),
        ft.IconButton(
            icon=ft.Icons.CONTENT_COPY,
            on_click=on_duplicate_click,
            icon_color=ft.Colors.BLUE_600,
            tooltip="Duplicate selected items",
            icon_size=20
        ),
        ft.IconButton(
            icon=ft.Icons.DELETE,
            on_click=on_delete_click,
            icon_color=ft.Colors.RED_600,
            tooltip="Delete selected items",
            icon_size=20
        ),
    ], spacing=8, visible=False)  # Buttons hidden initially, panel always visible

    # Create the content for the action container
    # If show_config_button is provided, include it outside the buttons column
    if show_config_button:
        container_content = ft.Column([
            abc_buttons_column,  # Hidden when nothing is selected
            ft.Container(expand=True),  # Spacer to push cog icon to bottom
            show_config_button,  # At bottom
        ], spacing=5, expand=True)
    else:
        container_content = abc_buttons_column

    abc_action_container = ft.Container(
        content=container_content,
        padding=ft.Padding.all(5),
        width=50,  # Fixed width to prevent layout jumping
        bgcolor=ft.Colors.with_opacity(0.9, ft.Colors.SURFACE),
        border_radius=8,
        border=ft.Border.all(1, ft.Colors.with_opacity(0.3, ft.Colors.OUTLINE)),
    )

    return abc_action_container

def create_sort_controls_container():
    global dataset_sort_controls_container
    # Always recreate to avoid page session conflicts
    sort_dropdown = create_dropdown(
        label=None,
        value=dataset_sort_mode["value"],
        options={
            "newest": "Newest",
            "oldest": "Oldest",
            "name_asc": "A-Z",
            "name_desc": "Z-A",
            "shortest": "Shortest",
            "longest": "Longest",
        },
        width=170,
        on_change=handle_dataset_sort_change,
        scale=0.8,
    )

    dataset_sort_controls_container = ft.Container(
        content=sort_dropdown,
        padding=ft.Padding.only(left=0, right=0),
        border=None,
        bgcolor=ft.Colors.TRANSPARENT,
        top=0,
        right=0,
        visible=False,
        scale=0.8,
    )

    return dataset_sort_controls_container

def update_abc_container_visibility(page=None):
    """Update ABC container visibility based on selection state and tab state"""
    global abc_action_container
    if abc_action_container:
        # Get page if not provided
        if page is None and abc_action_container.page:
            page = abc_action_container.page

        # Initialize page state if needed
        if page:
            _initialize_page_state(page)

        # Get the is_in_dataset_tab flag and selections from page, with safe defaults
        is_in_dataset_tab_flag = getattr(page, 'is_in_dataset_tab', False) if page else False
        selected_thumbnails_set = getattr(page, 'selected_thumbnails_set', set()) if page else set()

        # Buttons visible only if we are in dataset tab AND have selections
        # Panel stays visible to prevent layout jumping
        # Only control the buttons column (first child), not the entire content (which includes cog icon)
        if isinstance(abc_action_container.content, ft.Column) and len(abc_action_container.content.controls) > 0:
            # First control is the buttons column, second is the cog icon (always visible)
            abc_action_container.content.controls[0].visible = is_in_dataset_tab_flag and len(selected_thumbnails_set) > 0
        else:
            # Fallback for old behavior when content was directly the buttons column
            abc_action_container.content.visible = is_in_dataset_tab_flag and len(selected_thumbnails_set) > 0

        if abc_action_container.page:
            abc_action_container.update()


def update_sort_controls_visibility(page=None):
    global dataset_sort_controls_container
    if dataset_sort_controls_container:
        # Get page if not provided
        if page is None and dataset_sort_controls_container.page:
            page = dataset_sort_controls_container.page

        # Initialize page state if we have a page
        if page:
            _initialize_page_state(page)

        # Get the is_in_dataset_tab flag from page, with safe default to False
        is_in_dataset_tab_flag = getattr(page, 'is_in_dataset_tab', False) if page else False

        dataset_sort_controls_container.visible = is_in_dataset_tab_flag
        if dataset_sort_controls_container.page:
            dataset_sort_controls_container.update()

def on_main_tab_change(e):
    """Handle main tab switching - manage dataset selections and container visibility"""
    try:
        # Ensure page state is initialized
        _initialize_page_state(e.page)

        # Check which tab we're switching to
        new_tab_index = e.control.selected_index

        if new_tab_index == 1:  # Switching to Datasets tab
            # Set that we're in dataset tab
            e.page.is_in_dataset_tab = True
        else:  # Switching away from dataset tab
            # Set that we're not in dataset tab
            e.page.is_in_dataset_tab = False

        # Update visibility based on current tab state
        # This will show/hide the ABC container appropriately
        update_abc_container_visibility(e.page)
        update_sort_controls_visibility(e.page)

    except Exception as ex:
        print(f"Error handling tab change: {ex}")

async def on_dataset_dropdown_change(
    ev: ft.ControlEvent,
    thumbnails_grid_control: ft.GridView,
    dataset_delete_captions_button_control: ft.Button,
    bucket_size_textfield_control: ft.TextField,
    trigger_word_textfield_control: ft.TextField
):
    if processed_output_field.page:
        processed_output_field.visible = False
        set_bottom_app_bar_height()
    if processed_progress_bar.page:
        processed_progress_bar.visible = False

    # Clear selections when dataset changes
    # Use page-scoped state if available
    if ev.page:
        _initialize_page_state(ev.page)
        ev.page.selected_thumbnails_set.clear()
        ev.page.last_clicked_thumbnail_index = -1
        ev.page.selected_dataset = ev.control.value

        base_dir, dataset_type = dataset_utils._get_dataset_base_dir(ev.page.selected_dataset)
        ev.page.DATASETS_TYPE = dataset_type
        bucket_val, model_val, trigger_word_val = dataset_utils.load_dataset_config(ev.page.selected_dataset)
    else:
        # Fallback if page not available
        selected_thumbnails_set.clear()
        last_clicked_thumbnail_index = -1
        selected_dataset["value"] = ev.control.value
        base_dir, dataset_type = dataset_utils._get_dataset_base_dir(selected_dataset["value"])
        DATASETS_TYPE["value"] = dataset_type
        bucket_val, model_val, trigger_word_val = dataset_utils.load_dataset_config(selected_dataset["value"])

    # Always update the global dictionary to keep it in sync
    selected_dataset["value"] = ev.control.value
    DATASETS_TYPE["value"] = dataset_type if 'dataset_type' in locals() else (ev.page.DATASETS_TYPE if ev.page else None)
    # Preprocess panel removed; these controls may not be mounted. Guard updates.
    if bucket_size_textfield_control is not None:
        try:
            bucket_size_textfield_control.value = bucket_val
            if bucket_size_textfield_control.page:
                bucket_size_textfield_control.update()
        except Exception:
            pass
    if trigger_word_textfield_control is not None:
        try:
            trigger_word_textfield_control.value = trigger_word_val or ''
            if trigger_word_textfield_control.page:
                trigger_word_textfield_control.update()
        except Exception:
            pass

    # Call dataset config change handler to load TOML values for the new dataset
    global _dataset_config_change_callback
    if _dataset_config_change_callback and ev.page:
        try:
            _dataset_config_change_callback(ev.page.selected_dataset)
        except Exception as ex:
            print(f"Error calling dataset config change callback: {ex}")

    await update_thumbnails(page_ctx=ev.page, grid_control=thumbnails_grid_control)

    if dataset_delete_captions_button_control:
        pass

    if ev.page:
        ev.page.update()

async def update_thumbnails(page_ctx: ft.Page | None, grid_control: ft.GridView | None, force_refresh: bool = False):
    global selected_thumbnails_set, last_clicked_thumbnail_index
    global thumbnails_refresh_in_progress, thumbnails_pending_refresh, thumbnails_pending_force_refresh
    
    if not grid_control:
        return

    page_ctx = _resolve_page_context(page_ctx, grid_control)

    if thumbnails_refresh_in_progress:
        thumbnails_pending_refresh = True
        thumbnails_pending_force_refresh = thumbnails_pending_force_refresh or force_refresh
        return

    thumbnails_refresh_in_progress = True
    _set_refresh_ui_state(True, page_ctx, grid_control)

    try:
        # Get current selection from page state if available, otherwise fall back to global
        if page_ctx:
            _initialize_page_state(page_ctx)
            current_selection = page_ctx.selected_dataset
            datasets_type = page_ctx.DATASETS_TYPE
        else:
            current_selection = selected_dataset.get("value")
            datasets_type = DATASETS_TYPE["value"]

        grid_control.controls.clear()
        grid_control.controls.append(_build_thumbnails_loading_indicator())
        if grid_control.page:
            grid_control.update()

        if not current_selection:
            grid_control.controls.clear()
            folders = get_dataset_folders()
            folders_exist = folders is not None and len(folders) > 0
            grid_control.controls.append(ft.Text("Select a dataset to view media." if folders_exist else "No datasets found."))
        else:
            thumbnail_paths_map, video_info = get_videos_and_thumbnails(current_selection, datasets_type, force_refresh)
            dataset_captions = load_dataset_captions(current_selection)

            grid_control.controls.clear()

            if not thumbnail_paths_map:
                grid_control.controls.append(ft.Text(f"No media found in dataset '{current_selection}'."))
            else:
                # Apply sorting based on current sort mode
                sort_mode = dataset_sort_mode.get("value", "newest")

                # Helper: get frame count from info.json (video_info dict)
                def _get_frame_count(video_path: str) -> int:
                    basename = os.path.basename(video_path)
                    meta = video_info.get(basename) if isinstance(video_info, dict) else None
                    if meta and isinstance(meta, dict):
                        return int(meta.get('frames', 0))
                    return 0

                if sort_mode == "name_desc":
                    sorted_thumbnail_items = sorted(
                        thumbnail_paths_map.items(),
                        key=lambda item: item[0].lower(),
                        reverse=True,
                    )
                elif sort_mode == "name_asc":
                    sorted_thumbnail_items = sorted(
                        thumbnail_paths_map.items(),
                        key=lambda item: item[0].lower(),
                    )
                elif sort_mode == "oldest":
                    # Sort by modification time (oldest first)
                    sorted_thumbnail_items = sorted(
                        thumbnail_paths_map.items(),
                        key=lambda item: os.path.getmtime(item[0]) if os.path.exists(item[0]) else 0,
                    )
                elif sort_mode == "shortest":
                    # Sort by frame count (fewest frames first)
                    sorted_thumbnail_items = sorted(
                        thumbnail_paths_map.items(),
                        key=lambda item: _get_frame_count(item[0]),
                    )
                elif sort_mode == "longest":
                    # Sort by frame count (most frames first)
                    sorted_thumbnail_items = sorted(
                        thumbnail_paths_map.items(),
                        key=lambda item: _get_frame_count(item[0]),
                        reverse=True,
                    )
                else:  # newest (default)
                    # Sort by modification time (newest first)
                    sorted_thumbnail_items = sorted(
                        thumbnail_paths_map.items(),
                        key=lambda item: os.path.getmtime(item[0]) if os.path.exists(item[0]) else 0,
                        reverse=True,
                    )

                # Keep video_files_list in the same order as the visible thumbnails
                video_files_list_data = [video_path for video_path, _ in sorted_thumbnail_items]
                if page_ctx:
                    page_ctx.video_files_list = video_files_list_data
                else:
                    video_files_list["value"] = video_files_list_data

                for i, (video_path, thumb_path) in enumerate(sorted_thumbnail_items):
                    has_caption = any(
                        entry.get("media_path") == os.path.basename(video_path) and entry.get("caption", "").strip()
                        for entry in dataset_captions
                    )

                    grid_control.controls.append(
                        create_thumbnail_container(
                            page_ctx=page_ctx,
                            video_path=video_path,
                            thumb_path=thumb_path,
                            video_info=video_info,
                            has_caption=has_caption,
                            video_files_list=video_files_list_data,
                            update_thumbnails_callback=update_thumbnails,
                            grid_control=grid_control,
                            on_checkbox_change_callback=_on_thumbnail_checkbox_change,
                            thumbnail_index=i,
                            is_selected_initially=(video_path in (page_ctx.selected_thumbnails_set if page_ctx else selected_thumbnails_set)),
                            dataset_type=datasets_type
                        )
                    )

        if grid_control and grid_control.page:
            grid_control.update()

        try:
            update_abc_container_visibility(page_ctx)
        except Exception:
            pass

        if force_refresh and current_selection:
            base_dir = settings.DATASETS_DIR
            dataset_folder_path = os.path.abspath(os.path.join(base_dir, current_selection))
            cleanup_old_temp_thumbnails(dataset_folder_path)

            thumb_dir = os.path.join(settings.THUMBNAILS_BASE_DIR, current_selection)
            if os.path.exists(thumb_dir):
                cleanup_old_temp_thumbnails(thumb_dir)
    finally:
        thumbnails_refresh_in_progress = False
        _set_refresh_ui_state(False, page_ctx, grid_control)

    pending_refresh = thumbnails_pending_refresh
    pending_force = thumbnails_pending_force_refresh
    thumbnails_pending_refresh = False
    thumbnails_pending_force_refresh = False

    if pending_refresh and thumbnails_grid_ref and thumbnails_grid_ref.current:
        rerun_page = _resolve_page_context(page_ctx, thumbnails_grid_ref.current)
        rerun_grid = thumbnails_grid_ref.current
        if rerun_page and rerun_grid:
            rerun_page.run_task(update_thumbnails, rerun_page, rerun_grid, pending_force)

def update_dataset_dropdown(
    p_page: ft.Page | None,
    current_dataset_dropdown: ft.Dropdown,
    current_thumbnails_grid: ft.GridView,
    delete_button: ft.Button
):
    # Clear selections when updating dataset list
    if p_page:
        _initialize_page_state(p_page)
        p_page.selected_thumbnails_set.clear()
        p_page.last_clicked_thumbnail_index = -1
        p_page.selected_dataset = None
    else:
        global selected_thumbnails_set, last_clicked_thumbnail_index
        selected_thumbnails_set.clear()
        last_clicked_thumbnail_index = -1
        selected_dataset["value"] = None

    folders = get_dataset_folders()
    # Sort dataset names A-Z by their display name
    folders = dict(sorted(folders.items(), key=lambda item: item[1].lower())) if folders else {}
    current_dataset_dropdown.options = [ft.dropdown.Option(key=name, text=display_name) for name, display_name in folders.items()] if folders else []
    current_dataset_dropdown.value = None

    bucket_val, model_val, trigger_word_val = dataset_utils.load_dataset_config(None)
    if bucket_size_textfield: bucket_size_textfield.value = bucket_val
    if model_name_dropdown: model_name_dropdown.value = model_val
    if trigger_word_textfield: trigger_word_textfield.value = trigger_word_val or ''

    if bucket_size_textfield: bucket_size_textfield.update()
    if model_name_dropdown: model_name_dropdown.update()
    p_page.run_task(update_thumbnails, page_ctx=p_page, grid_control=current_thumbnails_grid)

    if delete_button:
        pass

    if current_dataset_dropdown.page:
        current_dataset_dropdown.update()

    if p_page:
        p_page.show_dialog(ft.SnackBar(ft.Text("Dataset list updated! Select a dataset.")))

def reload_current_dataset(
    p_page: ft.Page | None,
    current_dataset_dropdown: ft.Dropdown,
    current_thumbnails_grid: ft.GridView,
    add_button: ft.Button,
    delete_button: ft.Button
):
    if processed_output_field.page:
        processed_output_field.visible = False
        set_bottom_app_bar_height()
    if processed_progress_bar.page:
        processed_progress_bar.visible = False

    # Clear selections when reloading datasets
    if p_page:
        _initialize_page_state(p_page)
        p_page.selected_thumbnails_set.clear()
        p_page.last_clicked_thumbnail_index = -1
        prev_selected_name = p_page.selected_dataset
    else:
        global selected_thumbnails_set, last_clicked_thumbnail_index
        selected_thumbnails_set.clear()
        last_clicked_thumbnail_index = -1
        prev_selected_name = selected_dataset.get("value")

    folders = get_dataset_folders()
    # Sort dataset names A-Z by their display name
    folders = dict(sorted(folders.items(), key=lambda item: item[1].lower())) if folders else {}
    current_dataset_dropdown.options = [ft.dropdown.Option(key=name, text=display_name) for name, display_name in folders.items()] if folders else []
    current_dataset_dropdown.disabled = len(folders) == 0

    if prev_selected_name and prev_selected_name in folders:
        current_dataset_dropdown.value = prev_selected_name
        if p_page:
            p_page.selected_dataset = prev_selected_name
        else:
            selected_dataset["value"] = prev_selected_name
        bucket_val, model_val, trigger_word_val = dataset_utils.load_dataset_config(prev_selected_name)
        if bucket_size_textfield: bucket_size_textfield.value = bucket_val
        if model_name_dropdown: model_name_dropdown.value = model_val if model_val in settings.train_models else settings.train_def_model
        if trigger_word_textfield: trigger_word_textfield.value = trigger_word_val or ''
        p_page.run_task(update_thumbnails, page_ctx=p_page, grid_control=current_thumbnails_grid, force_refresh=True)
        snack_bar_text = f"Dataset '{prev_selected_name}' reloaded."
    else:
        current_dataset_dropdown.value = None
        if p_page:
            p_page.selected_dataset = None
        else:
            selected_dataset["value"] = None
        bucket_val, model_val, trigger_word_val = dataset_utils.load_dataset_config(None)
        if bucket_size_textfield: bucket_size_textfield.value = bucket_val
        if model_name_dropdown: model_name_dropdown.value = model_val
        if trigger_word_textfield: trigger_word_textfield.value = trigger_word_val or ''
        p_page.run_task(update_thumbnails, page_ctx=p_page, grid_control=current_thumbnails_grid, force_refresh=True)
        snack_bar_text = "Dataset list reloaded. Select a dataset."

    if delete_button:
        pass

    if add_button:
         pass

    if p_page:
        p_page.show_dialog(ft.SnackBar(ft.Text(snack_bar_text)))
        p_page.update()

# ======================================================================================
# GUI Control Creation Functions (Build individual controls or groups)
# ======================================================================================

def _create_global_controls():
    global bucket_size_textfield, rename_textfield, model_name_dropdown, trigger_word_textfield

    # Always recreate controls to avoid page session conflicts
    bucket_size_textfield = create_textfield(
        label="Bucket Size (e.g., [W, H, F] or WxHxF)",
        value=settings.DEFAULT_BUCKET_SIZE_STR,
        expand=True
    )

    rename_textfield = create_textfield(
        label="Rename all files",
        value="",
        hint_text="Name of videos + _num will be added",
        expand=True,
    )

    trigger_word_textfield = create_textfield(
        "Trigger WORD", "", col=9, expand=True, hint_text="e.g. 'CAKEIFY' , leave empty for none"
    )

    bucket_size_textfield.on_change = lambda e: e.page.run_task(on_bucket_or_model_change, e, selected_dataset, bucket_size_textfield, None, trigger_word_textfield)
    trigger_word_textfield.on_change = lambda e: e.page.run_task(on_bucket_or_model_change, e, selected_dataset, bucket_size_textfield, None, trigger_word_textfield)

def _build_dataset_creation_section(dataset_name_textfield: ft.TextField, add_dataset_button: ft.Button):
    """Build the section for creating new datasets"""
    return ft.Column([
        ft.Container(height=5),  # Reduced spacing
        ft.ResponsiveRow([
            ft.Container(content=dataset_name_textfield, expand=True, col=7),
            ft.Container(content=add_dataset_button, expand=True, col=5),
        ], spacing=5),
        ft.Container(height=3),
        ft.Divider(),
    ], spacing=0)

def _build_dataset_selection_section(dataset_dropdown_control: ft.Dropdown, update_button_control: ft.IconButton):
    return ft.Column([
        ft.Container(height=10),
        ft.Row([
            ft.Container(content=dataset_dropdown_control, expand=True, width=160),
            ft.Container(content=update_button_control, alignment=ft.Alignment.CENTER_RIGHT, width=40),
        ], expand=True),
        ft.Container(height=3),
        ft.Divider(),
    ], spacing=0)

def _build_captioning_section(
    caption_model_dropdown: ft.Dropdown,
    captions_checkbox_container: ft.Container,
    custom_model_path_textfield: ft.TextField,
    cap_command_textfield: ft.TextField,
    max_tokens_textfield: ft.TextField,
    dataset_add_captions_button_control: ft.Button,
    dataset_delete_captions_button_control: ft.Button,
    joy_prompt_container: ft.Container,):
    return build_expansion_tile(
        title="1. Captions",
        controls=[
            ft.ResponsiveRow([captions_checkbox_container, caption_model_dropdown]),
            ft.ResponsiveRow([custom_model_path_textfield]),
            ft.ResponsiveRow([max_tokens_textfield, joy_prompt_container]),
            ft.ResponsiveRow([cap_command_textfield]),
            ft.Row([
                ft.Container(content=dataset_add_captions_button_control, expand=True),
                ft.Container(content=dataset_delete_captions_button_control, expand=True)
            ], alignment=ft.MainAxisAlignment.SPACE_BETWEEN),
        ],
        initially_expanded=True,
    )

# Preprocess panel removed per request

def _build_latent_test_section(update_thumbnails_func):
    find_replace=ft.Column([
        create_textfield(label="Find",value="",expand=True, ref=find_text_field_ref),
        create_textfield(label="Replace", value="", expand=True, ref=replace_text_field_ref),
        create_styled_button("Find and Replace", on_click=lambda e: e.page.run_task(find_and_replace_in_captions,
            e, selected_dataset, DATASETS_TYPE, find_text_field_ref, replace_text_field_ref, update_thumbnails_func, thumbnails_grid_ref
        ), 
        button_style=ft.ButtonStyle(
            text_style=ft.TextStyle(size=10),  # Smaller font
            shape=ft.RoundedRectangleBorder(radius=3)
        ),
        height=30  # Smaller height
        )
    ])
    prefix_suffix_replace=ft.Column([
        create_textfield(label="Text",value="",expand=True, ref=affix_text_field_ref),
        ft.ResponsiveRow([
            create_styled_button("Add prefix",col=6, on_click=lambda e: e.page.run_task(apply_affix_from_textfield,
                e, "prefix", selected_dataset, DATASETS_TYPE, update_thumbnails_func, thumbnails_grid_ref, affix_text_field_ref
            ),
            button_style=ft.ButtonStyle(
                text_style=ft.TextStyle(size=10),  # Smaller font
                shape=ft.RoundedRectangleBorder(radius=3)
            ),
            height=30  # Smaller height
            ),
            create_styled_button("Add suffix",col=6, on_click=lambda e: e.page.run_task(apply_affix_from_textfield,
                e, "suffix", selected_dataset, DATASETS_TYPE, update_thumbnails_func, thumbnails_grid_ref, affix_text_field_ref
            ),
            button_style=ft.ButtonStyle(
                text_style=ft.TextStyle(size=10),  # Smaller font
                shape=ft.RoundedRectangleBorder(radius=3)
            ),
            height=30  # Smaller height
            )
        ])
    ])
    return build_expansion_tile(
        title="2. Edit captions",
        controls=[
            find_replace,
            ft.Divider(thickness=1,height=3),
            prefix_suffix_replace
        ],
        initially_expanded=False,
    )

def _build_batch_section(change_fps_section: ft.ResponsiveRow, rename_textfield: ft.TextField, rename_files_button: ft.Button,
                         caption_to_txt_button: ft.Button, caption_to_json_button: ft.Button,
                         fill_empty_txt_button: ft.Button):
    # Create slicing controls in same style as change FPS
    slice_seconds_textfield = create_textfield(
        "seconds",
        "60",
        expand=True,
        hint_text="60 or 5.5 (seconds)",
        col=4
    )

    # Add re-encoding checkbox
    reencode_checkbox = ft.Checkbox(
        label="Re-encode",
        value=False,
        tooltip="Enable re-encoding for better compatibility (slower but more reliable)",
        label_style=ft.TextStyle(size=12)
    )

    slice_to_button = create_styled_button(
        "Slice to:",
        tooltip="Slice selected videos into chunks. Use integers for time-based splitting (e.g., '60') or floats for frame-based splitting (e.g., '5.5')",
        expand=True,
        col=8,
        on_click=lambda e: _on_slice_to_click(e, slice_seconds_textfield, reencode_checkbox),
        button_style=ft.ButtonStyle(
            text_style=ft.TextStyle(size=10),  # Smaller font
            shape=ft.RoundedRectangleBorder(radius=3)
        ),
        height=30  # Smaller height
    )

    # Create slice section following the same pattern as change_fps_section
    slice_section = ft.ResponsiveRow([
        ft.Container(content=slice_seconds_textfield, col=5),
        ft.Container(content=slice_to_button, col=7),
        ft.Container(content=reencode_checkbox, col=12),
    ], spacing=5)

    # Create blend section with s_frames input
    s_frames_textfield = create_textfield(
        "s_frames",
        "8",
        expand=True,
        hint_text="Number of frames",
        col=4
    )

    blend_button = create_styled_button(
        "Blend",
        tooltip="Blend selected videos",
        expand=True,
        col=8,
        on_click=lambda e: _on_blend_click(e, s_frames_textfield),
        button_style=ft.ButtonStyle(
            text_style=ft.TextStyle(size=10),
            shape=ft.RoundedRectangleBorder(radius=3)
        ),
        height=30
    )

    blend_section = ft.ResponsiveRow([
        ft.Container(content=s_frames_textfield, col=5),
        ft.Container(content=blend_button, col=7),
    ], spacing=5)

    return build_expansion_tile(
        title="3. Edit files",
        controls=[
            change_fps_section,
            ft.Divider(thickness=1),
            slice_section,
            ft.Divider(thickness=1),
            blend_section,
            ft.Divider(thickness=1),
            rename_textfield,
            rename_files_button,
            ft.Divider(thickness=1),
            ft.ResponsiveRow([
                ft.Container(content=caption_to_txt_button, expand=True,col=6, alignment=ft.Alignment.CENTER),
                ft.Container(content=caption_to_json_button, expand=True,col=6, alignment=ft.Alignment.CENTER)
            ]),
            fill_empty_txt_button,
        ],
        initially_expanded=False,
    )

def _build_misc_section():
    # Create frame count textfield, Cap button, and Get Frame button
    frame_count_tf = create_textfield(
        label="Frame count",
        value="3",
        hint_text="Number of frames to extract",
        text_style=ft.TextStyle(size=11),
        keyboard_type=ft.KeyboardType.NUMBER,
    )

    cap_button = create_styled_button(
        "Cap",
        tooltip="Copy video captions to matching frames in frames_export folder",
        expand=True,
        col=4,
        width=None,
        on_click=lambda e: _on_cap_click(e),
        button_style=ft.ButtonStyle(
            text_style=ft.TextStyle(size=10),
            shape=ft.RoundedRectangleBorder(radius=3),
            padding=ft.Padding.symmetric(horizontal=4)
        ),
        height=30
    )

    get_frame_button = create_styled_button(
        "Get Frame",
        tooltip="Extract frames from selected videos (saves as PNG to frames_export folder)",
        expand=True,
        col=4,
        width=None,
        on_click=lambda e: _on_get_frame_click(e, frame_count_tf, get_frame_button),
        button_style=ft.ButtonStyle(
            text_style=ft.TextStyle(size=10),
            shape=ft.RoundedRectangleBorder(radius=3),
            padding=ft.Padding.symmetric(horizontal=4)
        ),
        height=30
    )

    get_frame_section = ft.ResponsiveRow([
        ft.Container(content=cap_button, col=4),
        ft.Container(content=get_frame_button, col=4),
        ft.Container(content=frame_count_tf, col=4),
    ], spacing=5)

    # Create VACE temporal inpainting controls
    vace_start_frame_textfield = create_textfield(
        "Start",
        "16",
        hint_text="Frames to keep at start",
        expand=True,
        col=3,
        ref=vace_start_frame_textfield_ref,
    )
    vace_end_frame_textfield = create_textfield(
        "End",
        "16",
        hint_text="Frames to keep at end",
        expand=True,
        col=3,
        ref=vace_end_frame_textfield_ref,
    )
    create_vace_button = create_styled_button(
        "Create VACE",
        tooltip="Create temporal inpainting control files in control/ folder (black out middle frames)",
        expand=True,
        on_click=_on_create_vace_click,
        button_style=ft.ButtonStyle(
            text_style=ft.TextStyle(size=10),
            shape=ft.RoundedRectangleBorder(radius=3)
        ),
        col=6,
        height=30
    )
    vace_control_section = ft.ResponsiveRow([
        vace_start_frame_textfield,
        vace_end_frame_textfield,
        create_vace_button,
    ], spacing=5)

    # Random min/max input fields row
    rand_min_textfield = create_textfield(
        "rand_min",
        "0",
        hint_text="Random minimum",
        expand=True,
        col=3,
        ref=rand_min_textfield_ref,
    )
    rand_max_textfield = create_textfield(
        "rand_max",
        "0",
        hint_text="Random maximum",
        expand=True,
        col=3,
        ref=rand_max_textfield_ref,
    )
    fill_rgb_textfield = create_textfield(
        "fill_RGB",
        "0,191,0",
        hint_text="Fill RGB color",
        expand=True,
        col=6,
        ref=fill_rgb_textfield_ref,
    )
    rand_inputs_section = ft.ResponsiveRow([
        rand_min_textfield,
        rand_max_textfield,
        fill_rgb_textfield,
    ], spacing=5)

    # Trim to max controls row
    trim_to_max_button = create_styled_button(
        "Trim to max:",
        tooltip="Trim video to maximum frame count",
        expand=True,
        on_click=_on_trim_to_max_click,
        button_style=ft.ButtonStyle(
            text_style=ft.TextStyle(size=10),
            shape=ft.RoundedRectangleBorder(radius=3)
        ),
        col=6,
        height=30
    )
    trim_frames_textfield = create_textfield(
        "frames",
        "121",
        hint_text="Max frames to keep",
        expand=True,
        col=6,
        ref=trim_frames_textfield_ref,
    )
    trim_controls_section = ft.ResponsiveRow([
        trim_to_max_button,
        trim_frames_textfield,
    ], spacing=5)

    # Time Remap controls row
    time_remap_button = create_styled_button(
        "Time Remap:",
        tooltip="Speed up or slow down videos (changes FPS, preserves frame content)",
        expand=True,
        on_click=_on_time_remap_click,
        button_style=ft.ButtonStyle(
            text_style=ft.TextStyle(size=10),
            shape=ft.RoundedRectangleBorder(radius=3)
        ),
        col=6,
        height=30
    )
    time_remap_speed_textfield = create_textfield(
        "speed",
        "1.2",
        hint_text="Speed multiplier (e.g. 0.5=slow, 2.0=fast)",
        expand=True,
        col=6,
        ref=time_remap_speed_textfield_ref,
    )
    time_remap_controls_section = ft.ResponsiveRow([
        time_remap_button,
        time_remap_speed_textfield,
    ], spacing=5)

    # Run PySceneDetect controls row
    pyscenedetect_button = create_styled_button(
        "Run PySceneDetect",
        tooltip="Split selected videos by detected scenes with gradual combinations",
        expand=True,
        on_click=_on_pyscenedetect_click,
        button_style=ft.ButtonStyle(
            text_style=ft.TextStyle(size=10),
            shape=ft.RoundedRectangleBorder(radius=3)
        ),
        col=6,
        height=30
    )
    pyscenedetect_threshold_textfield = create_textfield(
        "threshold",
        "27.0",
        hint_text="Threshold (lower=sensitive)",
        expand=True,
        col=6,
        ref=pyscenedetect_threshold_textfield_ref,
    )
    pyscenedetect_controls_section = ft.ResponsiveRow([
        pyscenedetect_button,
        pyscenedetect_threshold_textfield,
    ], spacing=5)

    # PySceneDetect second row: min_scene_len and Combos checkbox
    pyscenedetect_minlen_textfield = create_textfield(
        "min_scene_len",
        "0.6",
        hint_text="Min scene length (seconds)",
        expand=True,
        col=6,
        ref=pyscenedetect_minlen_textfield_ref,
    )
    pyscenedetect_combos_checkbox = ft.Checkbox(
        label="Combos",
        value=False,
        tooltip="Create AB,ABCD combos",
        label_style=ft.TextStyle(size=12),
        col=6,
        ref=pyscenedetect_combos_checkbox_ref,
    )
    pyscenedetect_options_row = ft.ResponsiveRow([
        pyscenedetect_minlen_textfield,
        pyscenedetect_combos_checkbox,
    ], spacing=5)

    return build_expansion_tile(
        title="4. Misc",
        controls=[
            get_frame_section,
            ft.Divider(thickness=1),
            vace_control_section,
            rand_inputs_section,
            ft.Divider(thickness=1),
            trim_controls_section,
            time_remap_controls_section,
            ft.Divider(thickness=1),
            pyscenedetect_controls_section,
            pyscenedetect_options_row,
        ],
        initially_expanded=False,
    )

def _build_misc_video_section():
    """Build the '5. Misc video' section with video control tools"""
    # Create "Create 1st frame control" button
    create_first_frame_button = create_styled_button(
        "Create 1st frame control",
        tooltip="Create frozen videos using first frame in control/ folder",
        expand=True,
        on_click=_on_create_first_frame_control_click,
        button_style=ft.ButtonStyle(
            text_style=ft.TextStyle(size=10),
            shape=ft.RoundedRectangleBorder(radius=3)
        ),
        height=30
    )

    # Create "Split to tframes" button with "tframe every:" input
    tframe_every_textfield = create_textfield(
        "tframe every:",
        "1.0",
        hint_text="Interval (e.g. 1.0)",
        expand=True,
        col=6,
        ref=tframe_every_textfield_ref,
    )
    split_to_tframes_button = create_styled_button(
        "Split to tframes",
        tooltip="Split videos to tframes",
        expand=True,
        on_click=_on_split_to_tframes_click,
        button_style=ft.ButtonStyle(
            text_style=ft.TextStyle(size=10),
            shape=ft.RoundedRectangleBorder(radius=3)
        ),
        height=30
    )
    max_tframes_textfield = create_textfield(
        "max_tframes:",
        "5",
        hint_text="Max images to extract",
        expand=True,
        col=6,
        ref=max_tframes_textfield_ref,
    )
    tframe_prefix_textfield = create_textfield(
        "tframe_prefix:",
        "Timestamp timeX , ",
        hint_text="Prefix for caption txt files (timeX = timestamp)",
        expand=True,
        col=12,
        ref=tframe_prefix_textfield_ref,
    )
    split_to_tframes_inputs_row = ft.ResponsiveRow([
        ft.Container(content=tframe_every_textfield, col=6),
        ft.Container(content=max_tframes_textfield, col=6),
    ], spacing=5)
    split_to_tframes_prefix_row = ft.ResponsiveRow([
        ft.Container(content=tframe_prefix_textfield, col=12),
    ], spacing=5)
    split_to_tframes_button_row = ft.ResponsiveRow([
        ft.Container(content=split_to_tframes_button, col=12),
    ], spacing=5)

    return build_expansion_tile(
        title="5. Misc video",
        controls=[
            create_first_frame_button,
            ft.Divider(thickness=1),
            split_to_tframes_inputs_row,
            split_to_tframes_prefix_row,
            split_to_tframes_button_row,
        ],
        initially_expanded=False,
    )

def _build_bottom_status_bar():
    global bottom_app_bar_ref
    bottom_app_bar = ft.BottomAppBar(
        bgcolor=ft.Colors.BLUE_GREY_900,
        height=0,
        content=ft.Row([
            ft.Container(
                content=ft.Column([
                    processed_progress_bar,
                    processed_output_field,
                ], expand=True),
                expand=True,
            ),
        ], expand=True),
    )
    bottom_app_bar_ref = bottom_app_bar
    return bottom_app_bar

# ======================================================================================
# Event Handlers
# ======================================================================================

def _on_slice_to_click(e: ft.ControlEvent, seconds_textfield: ft.TextField, reencode_checkbox: ft.Checkbox):
    """Handle Slice to button click"""
    # Debug: Show that the function is being called
    print("Slice to button clicked!")

    try:
        # Support both integer and float values (e.g., "5" or "5.5")
        time_value = float(seconds_textfield.value or "60")
        reencode_enabled = reencode_checkbox.value
        print(f"Time value: {time_value}, Re-encode: {reencode_enabled}")

        # Show immediate feedback - indicate if it's frame-based
        if time_value.is_integer():
            mode_text = "re-encoding" if reencode_enabled else "smart stream copy"
            feedback_text = f"Processing chunking for {int(time_value)} seconds ({mode_text})..."
        else:
            mode_text = "re-encoding" if reencode_enabled else "smart stream copy"
            feedback_text = f"Processing chunking for {time_value} seconds (frame-based) ({mode_text})..."

        e.page.show_dialog(ft.SnackBar(ft.Text(feedback_text)))
        e.page.update()

        # Create thumbnail update callback
        def thumbnail_update_callback():
            """Update thumbnails after chunking"""
            try:
                from .unified_popup_dialog import update_thumbnails_callback_factory
                thumbnail_func = update_thumbnails_callback_factory(e.page)
                thumbnail_func()
            except Exception:
                # Fallback: direct update
                e.page.run_task(update_thumbnails, page_ctx=e.page, grid_control=thumbnails_grid_ref.current, force_refresh=True)

        # Import and call the chunking function
        from flet_app.ui_popups import video_editor

        def run_chunking():
            video_editor.split_selected_videos_into_chunks(e.page, time_value, thumbnail_update_callback, reencode_enabled)

        e.page.run_thread(run_chunking)

    except ValueError:
        e.page.show_dialog(ft.SnackBar(ft.Text("Please enter a valid number of seconds.")))
        e.page.update()
    except Exception as ex:
        print(f"Error in slice click: {ex}")
        e.page.show_dialog(ft.SnackBar(ft.Text(f"Error: {str(ex)}")))
        e.page.update()

def _on_blend_click(e: ft.ControlEvent, s_frames_textfield: ft.TextField):
    """Handle Blend button click"""
    print("Blend button clicked!")

    try:
        s_frames = int(s_frames_textfield.value or "8")
        print(f"s_frames value: {s_frames}")

        # Get selected items
        _initialize_page_state(e.page)
        if not e.page.selected_thumbnails_set or len(e.page.selected_thumbnails_set) != 2:
            e.page.show_dialog(ft.SnackBar(
                ft.Text("Please select exactly 1 image and 1 video"),
                open=True
            ))
            e.page.update()
            return

        selected_items = list(e.page.selected_thumbnails_set)

        # Determine which is image and which is video
        image_path = None
        video_path = None

        for item_path in selected_items:
            ext = os.path.splitext(item_path)[1].lower()
            if ext in ['.jpg', '.jpeg', '.png', '.bmp', '.webp']:
                image_path = item_path
            elif ext in ['.mp4', '.avi', '.mov', '.mkv', '.webm']:
                video_path = item_path

        if not image_path or not video_path:
            e.page.show_dialog(ft.SnackBar(
                ft.Text("Please select exactly 1 image and 1 video"),
                open=True
            ))
            e.page.update()
            return

        # Show feedback to the user
        e.page.show_dialog(ft.SnackBar(
            ft.Text(f"Blend processing with {s_frames} frames..."),
            open=True
        ))
        e.page.update()

        # Run the blend operation in a background thread
        def run_blend():
            _perform_blend_operation(e.page, image_path, video_path, s_frames)

        e.page.run_thread(run_blend)

    except ValueError:
        e.page.show_dialog(ft.SnackBar(
            ft.Text("Please enter a valid number for s_frames."),
            open=True
        ))
        e.page.update()
    except Exception as ex:
        print(f"Error in blend click: {ex}")
        e.page.show_dialog(ft.SnackBar(
            ft.Text(f"Error: {str(ex)}"),
            open=True
        ))
        e.page.update()

def _perform_blend_operation(page: ft.Page, image_path: str, video_path: str, s_frames: int):
    """Perform the actual blend operation using FFmpeg for web-compatible encoding"""
    import cv2
    import numpy as np
    from pathlib import Path
    import tempfile
    import subprocess
    from flet_app.ui_popups import video_player_utils as vpu

    temp_frames_dir = None
    try:
        # Get video metadata
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            page.show_dialog(ft.SnackBar(ft.Text("Failed to open video")))
            page.update()
            return

        video_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        video_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)

        print(f"Video dimensions: {video_width}x{video_height}, FPS: {fps}")

        # Load and resize image to match video dimensions
        img = cv2.imread(image_path)
        if img is None:
            page.show_dialog(ft.SnackBar(ft.Text("Failed to load image")))
            page.update()
            cap.release()
            return

        img_height, img_width = img.shape[:2]
        print(f"Image dimensions: {img_width}x{img_height}")

        # Scale and crop image to match video dimensions (same logic as Crop button)
        scale_w = video_width / img_width
        scale_h = video_height / img_height
        scale = max(scale_w, scale_h)

        new_width = int(img_width * scale)
        new_height = int(img_height * scale)
        img_resized = cv2.resize(img, (new_width, new_height), interpolation=cv2.INTER_LANCZOS4)

        start_x = (new_width - video_width) // 2
        start_y = (new_height - video_height) // 2
        img_cropped = img_resized[start_y:start_y + video_height, start_x:start_x + video_width]

        print(f"Resized and cropped image to: {img_cropped.shape[1]}x{img_cropped.shape[0]}")

        half_frames = s_frames // 2

        # Create temporary directory for frames
        temp_frames_dir = tempfile.mkdtemp(prefix="blend_frames_")
        print(f"Temporary frames directory: {temp_frames_dir}")

        # Save pure image frames
        for i in range(half_frames):
            frame_path = os.path.join(temp_frames_dir, f"frame_{i:06d}.png")
            cv2.imwrite(frame_path, img_cropped)

        # Save blended frames
        for i in range(half_frames):
            ret, frame = cap.read()
            if not ret:
                frame = np.zeros((video_height, video_width, 3), dtype=np.uint8)

            alpha = 1.0 - (i / half_frames) * 0.75
            blended = cv2.addWeighted(img_cropped, alpha, frame, 1 - alpha, 0)

            frame_path = os.path.join(temp_frames_dir, f"frame_{half_frames + i:06d}.png")
            cv2.imwrite(frame_path, blended)

        # Save remaining video frames
        frame_idx = s_frames
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_path = os.path.join(temp_frames_dir, f"frame_{frame_idx:06d}.png")
            cv2.imwrite(frame_path, frame)
            frame_idx += 1

        cap.release()

        total_frames = frame_idx
        print(f"Total frames: {total_frames} ({half_frames} pure image + {half_frames} blended + {total_frames - s_frames} rest)")

        # Create output path with both image and video names
        image_name = Path(image_path).stem
        video_name = Path(video_path).stem
        video_ext = Path(video_path).suffix
        video_dir = Path(video_path).parent
        output_path = video_dir / f"{image_name}_{video_name}_blend{video_ext}"
        temp_video_path = video_dir / f"{image_name}_{video_name}_blend_temp{video_ext}"
        temp_audio_path = video_dir / f"{image_name}_{video_name}_blend_audio.aac"

        # Use FFmpeg to create video from frames with proper H.264 encoding
        ffmpeg_exe = vpu._get_ffmpeg_exe_path()
        codec_flags = vpu._get_video_codec_and_flags()

        # Step 1: Extract audio from original video
        print("Extracting audio from original video...")
        audio_extracted = False
        audio_command = [
            ffmpeg_exe, "-y",
            "-i", video_path,
            "-q:a", "9",  # Extract audio with good quality
            "-map", "a:0",  # Map only audio stream
            str(temp_audio_path)
        ]
        print(f"Running audio extraction: {' '.join(audio_command)}")
        audio_result = subprocess.run(audio_command, capture_output=True, text=True)
        if audio_result.returncode == 0 and os.path.exists(temp_audio_path):
            print("Audio extracted successfully")
            audio_extracted = True
        else:
            print(f"Audio extraction skipped (video may not have audio): {audio_result.stderr}")

        # Step 2: Create video from frames (without audio)
        print("Encoding video from frames...")
        command = [
            ffmpeg_exe, "-y",
            "-framerate", str(fps),
            "-i", os.path.join(temp_frames_dir, "frame_%06d.png"),
            *codec_flags,
            "-pix_fmt", "yuv420p",  # Web-compatible pixel format
            str(temp_video_path)
        ]

        print(f"Running FFmpeg command: {' '.join(command)}")
        result = subprocess.run(command, capture_output=True, text=True)

        if result.returncode != 0:
            print(f"FFmpeg error: {result.stderr}")
            page.show_dialog(ft.SnackBar(ft.Text(f"FFmpeg encoding failed")))
            page.update()
            # Clean up temp files
            if os.path.exists(temp_video_path):
                os.remove(temp_video_path)
            if os.path.exists(temp_audio_path):
                os.remove(temp_audio_path)
            return

        # Step 3: Merge audio with video if audio was extracted
        if audio_extracted and os.path.exists(temp_audio_path):
            print("Merging audio with video...")
            merge_command = [
                ffmpeg_exe, "-y",
                "-i", str(temp_video_path),
                "-i", str(temp_audio_path),
                "-c:v", "copy",  # Copy video stream as-is
                "-c:a", "aac",   # Re-encode audio to AAC
                "-map", "0:v:0",  # Map video from first input
                "-map", "1:a:0",  # Map audio from second input
                "-shortest",     # End at shortest stream
                str(output_path)
            ]
            print(f"Running merge command: {' '.join(merge_command)}")
            merge_result = subprocess.run(merge_command, capture_output=True, text=True)

            if merge_result.returncode == 0:
                print(f"Blend video created with audio: {output_path}")
                # Clean up temp files
                if os.path.exists(temp_video_path):
                    os.remove(temp_video_path)
                if os.path.exists(temp_audio_path):
                    os.remove(temp_audio_path)
            else:
                print(f"Merge error: {merge_result.stderr}")
                # Fallback: use video without audio
                if os.path.exists(temp_video_path):
                    shutil.move(str(temp_video_path), str(output_path))
                if os.path.exists(temp_audio_path):
                    os.remove(temp_audio_path)
        else:
            # No audio or extraction failed, just use the video
            if os.path.exists(temp_video_path):
                shutil.move(str(temp_video_path), str(output_path))

        print(f"Blend video created: {output_path}")

        # Show success message and refresh thumbnails
        page.show_dialog(ft.SnackBar(
            ft.Text(f"Blend video created: {output_path.name}"),
            open=True
        ))
        page.update()

        # Refresh thumbnails
        if thumbnails_grid_ref and thumbnails_grid_ref.current:
            page.run_task(update_thumbnails, page_ctx=page, grid_control=thumbnails_grid_ref.current, force_refresh=True)

    except Exception as ex:
        print(f"Error in blend operation: {ex}")
        import traceback
        traceback.print_exc()
        page.show_dialog(ft.SnackBar(
            ft.Text(f"Blend error: {str(ex)}"),
            open=True
        ))
        page.update()
    finally:
        # Clean up temporary frames
        if temp_frames_dir and os.path.exists(temp_frames_dir):
            try:
                shutil.rmtree(temp_frames_dir)
                print(f"Cleaned up temporary frames directory")
            except Exception as e:
                print(f"Error cleaning up temp directory: {e}")

def _on_get_frame_click(e: ft.ControlEvent, frame_count_tf: ft.TextField, button: ft.Button):
    """Handle Get Frame button click - extracts frames from videos based on count"""
    import threading

    # If extraction is running (button says "Stop"), cancel it
    if button.content == "Stop":
        print("Stopping frame extraction...")
        gpu_extract.cancel_extraction()
        button.content = "Get Frame"
        button.tooltip = "Extract frames from selected videos (saves as PNG to frames_export folder)"
        button.update()
        e.page.show_dialog(ft.SnackBar(ft.Text("Frame extraction stopped")))
        e.page.update()
        return

    print("Get Frame button clicked!")

    def run_extraction():
        try:
            from pathlib import Path

            # Reset cancellation flag for new extraction
            gpu_extract.reset_cancel_flag()

            # Get and validate frame count
            try:
                num_frames = int(frame_count_tf.value or "3")
                if num_frames < 1:
                    num_frames = 1
            except ValueError:
                num_frames = 3

            # Initialize page state and get selected videos
            _initialize_page_state(e.page)

            # Get selected videos directly from page state
            selected_set = e.page.selected_thumbnails_set if hasattr(e.page, 'selected_thumbnails_set') else set()
            print(f"Selected set: {selected_set}")
            print(f"Page video files list: {e.page.video_files_list if hasattr(e.page, 'video_files_list') else 'not found'}")

            # If no videos selected, use all videos from page
            if not selected_set:
                selected_videos = e.page.video_files_list if hasattr(e.page, 'video_files_list') else []
                print(f"No videos selected, processing all {len(selected_videos)} videos")
            else:
                # Use the selected paths directly
                selected_videos = list(selected_set)
                print(f"Processing {len(selected_videos)} selected videos")

            if not selected_videos:
                e.page.show_dialog(ft.SnackBar(
                    ft.Text("No videos found to process"),
                    open=True
                ))
                e.page.update()
                return

            # Create frames_export folder in the directory of the first video
            video_dir = Path(selected_videos[0]).parent
            frames_export_dir = video_dir / "frames_export"
            frames_export_dir.mkdir(exist_ok=True)
            print(f"Created frames export folder: {frames_export_dir}")

            # Initialize counters
            total_frames_extracted = 0
            total_processed = 0

            # Process videos using GPU-accelerated FFmpeg extraction
            print(f"Starting GPU-accelerated frame extraction for {len(selected_videos)} videos")

            results = gpu_extract.extract_frames_parallel(
                selected_videos,
                num_frames,
                frames_export_dir,
                frame_count_tf=frame_count_tf
            )

            # Count successful extractions
            for video_path, (extracted, video_name, error) in results.items():
                if not error:
                    total_frames_extracted += extracted
                    total_processed += 1
                elif error == "Cancelled":
                    print(f"Cancelled: {video_name}")
                else:
                    print(f"Error processing {video_name}: {error}")

            # Final status
            was_cancelled = gpu_extract.is_cancelled()
            if was_cancelled:
                e.page.show_dialog(ft.SnackBar(
                    ft.Text(f"Extraction stopped - {total_frames_extracted} frames extracted"),
                    open=True
                ))
            elif total_processed > 0:
                e.page.show_dialog(ft.SnackBar(
                    ft.Text(f"Extracted {total_frames_extracted} frames from {total_processed} video(s) to frames_export/"),
                    open=True
                ))
            e.page.update()

        except Exception as ex:
            print(f"Error in get frame: {ex}")
            import traceback
            traceback.print_exc()
            e.page.show_dialog(ft.SnackBar(
                ft.Text(f"Error: {str(ex)}"),
                open=True
            ))
            e.page.update()
        finally:
            # Reset button state
            button.content = "Get Frame"
            button.tooltip = "Extract frames from selected videos (saves as PNG to frames_export folder)"
            button.update()

    # Start extraction in background thread
    button.content = "Stop"
    button.tooltip = "Click to stop frame extraction"
    button.update()

    thread = threading.Thread(target=run_extraction, daemon=True)
    thread.start()

def _on_create_first_frame_control_click(e: ft.ControlEvent):
    """Handle Create 1st frame control button click - creates frozen videos using first frame"""
    print("Create 1st frame control button clicked!")

    try:
        import subprocess
        import threading
        from pathlib import Path

        # Initialize page state and get selected videos
        _initialize_page_state(e.page)

        # Get selected videos directly from page state
        selected_set = e.page.selected_thumbnails_set if hasattr(e.page, 'selected_thumbnails_set') else set()

        # If no videos selected, use all videos from page
        if not selected_set:
            selected_videos = e.page.video_files_list if hasattr(e.page, 'video_files_list') else []
            print(f"No videos selected, processing all {len(selected_videos)} videos")
        else:
            # Use the selected paths directly
            selected_videos = list(selected_set)
            print(f"Processing {len(selected_videos)} selected videos")

        if not selected_videos:
            e.page.show_dialog(ft.SnackBar(
                ft.Text("No videos found to process"),
                open=True
            ))
            e.page.update()
            return

        print(f"Videos to process: {selected_videos[:3]}...")  # Debug: show first 3

        # Get video directory and create control subdirectory
        video_dir = Path(selected_videos[0]).parent
        control_dir = video_dir / "control"
        control_dir.mkdir(exist_ok=True)

        # Get FFmpeg path
        from flet_app.ui_popups import video_player_utils as vpu
        ffmpeg_exe = vpu._get_ffmpeg_exe_path()
        codec_flags = vpu._get_video_codec_and_flags()

        def process_video(video_path):
            """Process a single video to create frozen first frame version"""
            try:
                video_path = Path(video_path)
                video_name = video_path.stem
                video_ext = video_path.suffix
                output_path = control_dir / f"{video_name}{video_ext}"

                # Skip if output already exists
                if output_path.exists():
                    print(f"Skipping {video_name} - output already exists")
                    return {"status": "skipped", "video": video_name}

                # First, get video info using ffprobe
                probe_cmd = [
                    ffmpeg_exe.replace('ffmpeg', 'ffprobe'),
                    '-v', 'error',
                    '-select_streams', 'v:0',
                    '-show_entries', 'stream=r_frame_rate,width,height',
                    '-show_entries', 'format=duration',
                    '-of', 'json',
                    str(video_path)
                ]

                probe_result = subprocess.run(probe_cmd, capture_output=True, text=True)
                if probe_result.returncode != 0:
                    return {"status": "error", "video": video_name, "error": "Failed to probe video"}

                import json
                video_info = json.loads(probe_result.stdout)

                # Extract fps, width, height, and duration
                stream = video_info.get('streams', [{}])[0]
                fps_str = stream.get('r_frame_rate', '30/1')
                width = stream.get('width', 512)
                height = stream.get('height', 512)

                # Parse fps (e.g., "30/1" -> 30.0)
                if '/' in fps_str:
                    num, den = fps_str.split('/')
                    fps = float(num) / float(den)
                else:
                    fps = float(fps_str)

                duration = float(video_info.get('format', {}).get('duration', 1.0))

                # Extract first frame to temp file
                temp_frame = video_dir / f"{video_name}_first_frame.png"

                extract_cmd = [
                    ffmpeg_exe, '-y',
                    '-i', str(video_path),
                    '-vframes', '1',
                    '-q:v', '2',
                    str(temp_frame)
                ]

                extract_result = subprocess.run(extract_cmd, capture_output=True, text=True)
                if extract_result.returncode != 0:
                    return {"status": "error", "video": video_name, "error": "Failed to extract first frame"}

                # Create frozen video by looping the first frame for the original duration
                # Use loop filter to repeat the frame
                create_cmd = [
                    ffmpeg_exe, '-y',
                    '-loop', '1',
                    '-i', str(temp_frame),
                    '-t', str(duration),
                    '-framerate', str(fps),
                    *codec_flags,
                    '-pix_fmt', 'yuv420p',
                    str(output_path)
                ]

                print(f"Running FFmpeg command: {' '.join(create_cmd)}")
                create_result = subprocess.run(create_cmd, capture_output=True, text=True)
                if create_result.returncode != 0:
                    print(f"FFmpeg error: {create_result.stderr}")

                # Clean up temp frame
                try:
                    temp_frame.unlink()
                except:
                    pass

                if create_result.returncode != 0:
                    return {"status": "error", "video": video_name, "error": create_result.stderr[:200]}

                return {"status": "success", "video": video_name, "output": str(output_path)}

            except Exception as ex:
                return {"status": "error", "video": Path(video_path).name, "error": str(ex)}

        # Process all videos in a thread
        results = []
        total_videos = len(selected_videos)

        def run_processing():
            nonlocal results
            print(f"Starting processing of {total_videos} videos...")
            for i, video_path in enumerate(selected_videos):
                print(f"Processing video {i+1}/{total_videos}: {video_path}")
                result = process_video(video_path)
                print(f"Result: {result}")
                results.append(result)

                # Update progress
                progress = (i + 1) / total_videos
                e.page.show_dialog(ft.SnackBar(
                    ft.Text(f"Processing {i+1}/{total_videos}: {result.get('video', 'Unknown')} - {result.get('status', 'unknown')}"),
                    open=True
                ))
                e.page.update()

            # Final summary
            success_count = sum(1 for r in results if r['status'] == 'success')
            skipped_count = sum(1 for r in results if r['status'] == 'skipped')
            error_count = sum(1 for r in results if r['status'] == 'error')
            print(f"Processing complete: {success_count} success, {skipped_count} skipped, {error_count} errors")

            summary = f"Done! Created: {success_count}, Skipped: {skipped_count}, Errors: {error_count}"
            e.page.show_dialog(ft.SnackBar(ft.Text(summary)))
            e.page.update()

            # Refresh thumbnails
            if thumbnails_grid_ref and thumbnails_grid_ref.current:
                e.page.run_task(update_thumbnails, page_ctx=e.page, grid_control=thumbnails_grid_ref.current, force_refresh=True)

        thread = threading.Thread(target=run_processing, daemon=False)
        thread.start()

    except Exception as ex:
        print(f"Error in create first frame control: {ex}")
        import traceback
        traceback.print_exc()
        e.page.show_dialog(ft.SnackBar(
            ft.Text(f"Error: {str(ex)}"),
            open=True
        ))
        e.page.update()

def _on_split_to_tframes_click(e: ft.ControlEvent):
    """Handle Split to tframes button click - extracts frames as images at every t interval.

    tframe_every is in seconds (e.g. 1.0 = 1 second = 24th frame at 24fps, 0.5 = 12th frame).
    The 1st frame (t=0) is always saved. Frames are saved in the video's directory,
    named {video_name}_t_0.0.png, {video_name}_t_0.5.png, etc. based on the timestamp.
    """
    print("Split to tframes button clicked!")

    try:
        import subprocess
        import threading
        from pathlib import Path

        # Read the raw string to determine decimal precision for filenames (e.g. "0.5" -> 1 decimal)
        raw_value = ""
        try:
            raw_value = tframe_every_textfield_ref.current.value if tframe_every_textfield_ref and tframe_every_textfield_ref.current else ""
        except Exception:
            raw_value = ""
        raw_value = (raw_value or "").strip()

        try:
            tframe_every = float(raw_value) if raw_value else 1.0
        except ValueError:
            e.page.show_dialog(ft.SnackBar(ft.Text("Please enter a valid tframe number.")))
            e.page.update()
            return

        if tframe_every <= 0:
            e.page.show_dialog(ft.SnackBar(ft.Text("tframe must be a positive number")))
            e.page.update()
            return

        # Determine decimals for filename suffix (e.g. 0.5 -> 1 -> "_t_0.0", "_t_0.5", "_t_1.0")
        decimals = len(raw_value.split(".")[1]) if "." in raw_value else 1

        # Read max_tframes value (limits how many images to extract per video, for long videos)
        try:
            max_tframes = int(max_tframes_textfield_ref.current.value) if max_tframes_textfield_ref and max_tframes_textfield_ref.current.value else 5
            if max_tframes < 1:
                max_tframes = 1
        except (ValueError, AttributeError):
            max_tframes = 5
            print("Invalid max_tframes value, using default: 5")

        # Read caption prefix template (timeX is replaced with the frame timestamp, e.g. 00:00.50)
        try:
            tframe_prefix = tframe_prefix_textfield_ref.current.value if tframe_prefix_textfield_ref and tframe_prefix_textfield_ref.current.value else "Timestamp timeX , "
        except AttributeError:
            tframe_prefix = "Timestamp timeX , "

        print(f"Split to tframes parameters: tframe_every={tframe_every}, decimals={decimals}, max_tframes={max_tframes}, prefix='{tframe_prefix}'")

        # Initialize page state and get selected videos
        _initialize_page_state(e.page)

        # Get selected videos directly from page state
        selected_set = e.page.selected_thumbnails_set if hasattr(e.page, 'selected_thumbnails_set') else set()

        # If no videos selected, use all videos from page
        if not selected_set:
            selected_videos = e.page.video_files_list if hasattr(e.page, 'video_files_list') else []
            print(f"No videos selected, processing all {len(selected_videos)} videos")
        else:
            selected_videos = list(selected_set)
            print(f"Processing {len(selected_videos)} selected videos")

        if not selected_videos:
            e.page.show_dialog(ft.SnackBar(
                ft.Text("No videos found to process"),
                open=True
            ))
            e.page.update()
            return

        # Get FFmpeg path
        from flet_app.ui_popups import video_player_utils as vpu
        ffmpeg_exe = vpu._get_ffmpeg_exe_path()
        ffprobe_exe = ffmpeg_exe.replace('ffmpeg', 'ffprobe')

        def process_video(video_path):
            """Extract frames at every tframe_every seconds (always including t=0) for one video"""
            try:
                video_path = Path(video_path)
                video_name = video_path.stem

                # Probe video duration
                probe_cmd = [
                    ffprobe_exe,
                    '-v', 'error',
                    '-show_entries', 'format=duration',
                    '-of', 'json',
                    str(video_path)
                ]
                probe_result = subprocess.run(probe_cmd, capture_output=True, text=True)
                if probe_result.returncode != 0:
                    return {"status": "error", "video": video_name, "error": "Failed to probe video"}

                video_info = json.loads(probe_result.stdout)
                duration = float(video_info.get('format', {}).get('duration', 0.0))

                # Build list of timestamps: always include 0.0 (first frame), then every
                # tframe_every seconds, capped at max_tframes images (for long videos)
                timestamps = []
                t = 0.0
                while t < duration and len(timestamps) < max_tframes:
                    timestamps.append(round(t, 6))
                    t += tframe_every

                # Load video's caption file once (if it exists) so we can create matching txt files
                caption_path = video_path.with_suffix(".txt")
                caption_content = None
                if caption_path.exists():
                    try:
                        with open(caption_path, "r", encoding="utf-8") as f:
                            caption_content = f.read().strip()
                    except Exception as read_ex:
                        print(f"Error reading caption for {video_name}: {read_ex}")

                # Format timestamp as MM:SS.CC (e.g. 0.0 -> 00:00.00, 0.5 -> 00:00.50, 61.25 -> 01:01.25)
                def _format_timestamp(t_val: float) -> str:
                    minutes = int(t_val // 60)
                    seconds = int(t_val % 60)
                    centis = int(round((t_val - int(t_val)) * 100))
                    if centis == 100:  # handle floating point edge (e.g. 0.999 -> 99.9)
                        centis = 0
                        seconds += 1
                    if seconds == 60:
                        seconds = 0
                        minutes += 1
                    return f"{minutes:02d}:{seconds:02d}.{centis:02d}"

                extracted = 0
                errors = 0
                for t in timestamps:
                    # Filename suffix based on the timestamp, e.g. _t_0.0, _t_0.5, _t_1.0
                    output_path = video_path.parent / f"{video_name}_t_{t:.{decimals}f}.png"

                    extract_cmd = [
                        ffmpeg_exe, '-y',
                        '-ss', f"{t:.6f}",
                        '-i', str(video_path),
                        '-frames:v', '1',
                        '-q:v', '2',
                        str(output_path)
                    ]

                    extract_result = subprocess.run(extract_cmd, capture_output=True, text=True)
                    if extract_result.returncode == 0 and output_path.exists():
                        extracted += 1

                        # Create matching caption txt (image name + .txt) if video has a caption
                        if caption_content:
                            prefix = tframe_prefix.replace("timeX", _format_timestamp(t))
                            txt_output_path = output_path.with_suffix(".txt")
                            try:
                                with open(txt_output_path, "w", encoding="utf-8") as f:
                                    f.write(f"{prefix}{caption_content}")
                            except Exception as write_ex:
                                print(f"Error writing caption for {output_path.name}: {write_ex}")
                    else:
                        errors += 1
                        print(f"FFmpeg error extracting t={t} from {video_name}: {extract_result.stderr[:200]}")

                if extracted == 0:
                    return {"status": "error", "video": video_name, "error": "No frames extracted"}

                return {"status": "success", "video": video_name, "extracted": extracted, "errors": errors}

            except Exception as ex:
                return {"status": "error", "video": Path(video_path).name, "error": str(ex)}

        # Process all videos in a thread
        results = []
        total_videos = len(selected_videos)

        def run_processing():
            nonlocal results
            print(f"Starting Split to tframes on {total_videos} video(s)...")
            for i, video_path in enumerate(selected_videos):
                print(f"Processing video {i+1}/{total_videos}: {video_path}")
                result = process_video(video_path)
                print(f"Result: {result}")
                results.append(result)

                # Update progress
                e.page.show_dialog(ft.SnackBar(
                    ft.Text(f"Split to tframes {i+1}/{total_videos}: {result.get('video', 'Unknown')} - {result.get('status', 'unknown')}"),
                    open=True
                ))
                e.page.update()

            # Final summary
            success_count = sum(1 for r in results if r['status'] == 'success')
            total_extracted = sum(r.get('extracted', 0) for r in results if r['status'] == 'success')
            error_count = sum(1 for r in results if r['status'] == 'error')
            print(f"Split to tframes complete: {success_count} success, {error_count} errors, {total_extracted} frames")

            summary = f"Done! Videos: {success_count}, Frames extracted: {total_extracted}, Errors: {error_count}"
            e.page.show_dialog(ft.SnackBar(ft.Text(summary)))
            e.page.update()

            # Refresh thumbnails
            if thumbnails_grid_ref and thumbnails_grid_ref.current:
                e.page.run_task(update_thumbnails, page_ctx=e.page, grid_control=thumbnails_grid_ref.current, force_refresh=True)

        thread = threading.Thread(target=run_processing, daemon=False)
        thread.start()

    except Exception as ex:
        print(f"Error in split to tframes: {ex}")
        import traceback
        traceback.print_exc()
        e.page.show_dialog(ft.SnackBar(
            ft.Text(f"Error: {str(ex)}"),
            open=True
        ))
        e.page.update()

def _on_trim_to_max_click(e: ft.ControlEvent):
    """Handle Trim to max button click - trims videos longer than max frames by cutting off the end"""
    print("Trim to max button clicked!")

    try:
        from pathlib import Path

        # Initialize page state and get selected videos
        _initialize_page_state(e.page)

        # Get selected videos directly from page state
        selected_set = e.page.selected_thumbnails_set if hasattr(e.page, 'selected_thumbnails_set') else set()

        # If no videos selected, use all videos from page
        if not selected_set:
            selected_videos = e.page.video_files_list if hasattr(e.page, 'video_files_list') else []
            print(f"No videos selected, processing all {len(selected_videos)} videos")
        else:
            # Use selected paths directly
            selected_videos = list(selected_set)
            print(f"Processing {len(selected_videos)} selected videos")

        if not selected_videos:
            e.page.show_dialog(ft.SnackBar(
                ft.Text("No videos found to process"),
                open=True
            ))
            e.page.update()
            return

        # Get max frames value
        try:
            max_frames = int(trim_frames_textfield_ref.current.value) if trim_frames_textfield_ref and trim_frames_textfield_ref.current.value else 128
        except (ValueError, AttributeError):
            max_frames = 128
            print("Invalid max frames value, using default: 128")

        print(f"Trim to max parameters: max_frames={max_frames}")

        # Get FFmpeg path
        from flet_app.ui_popups import video_player_utils as vpu
        ffmpeg_exe = vpu._get_ffmpeg_exe_path()
        codec_flags = vpu._get_video_codec_and_flags()

        # Run trim processing using the utility module
        run_trim_processing(
            selected_videos=selected_videos,
            ffmpeg_exe=ffmpeg_exe,
            codec_flags=codec_flags,
            max_frames=max_frames,
            page_ctx=e.page,
            thumbnails_grid_ref=thumbnails_grid_ref
        )

    except Exception as ex:
        print(f"Error in trim to max: {ex}")
        import traceback
        traceback.print_exc()
        e.page.show_dialog(ft.SnackBar(
            ft.Text(f"Error: {str(ex)}"),
            open=True
        ))
        e.page.update()

def _on_time_remap_click(e: ft.ControlEvent):
    """Handle Time Remap button click - speeds up or slows down videos by changing FPS"""
    print("Time Remap button clicked!")

    try:
        from pathlib import Path

        # Initialize page state and get selected videos
        _initialize_page_state(e.page)

        # Get selected videos directly from page state
        selected_set = e.page.selected_thumbnails_set if hasattr(e.page, 'selected_thumbnails_set') else set()

        # If no videos selected, use all videos from page
        if not selected_set:
            selected_videos = e.page.video_files_list if hasattr(e.page, 'video_files_list') else []
            print(f"No videos selected, processing all {len(selected_videos)} videos")
        else:
            selected_videos = list(selected_set)
            print(f"Processing {len(selected_videos)} selected videos")

        if not selected_videos:
            e.page.show_dialog(ft.SnackBar(
                ft.Text("No videos found to process"),
                open=True
            ))
            e.page.update()
            return

        # Get speed multiplier value
        try:
            speed = float(time_remap_speed_textfield_ref.current.value) if time_remap_speed_textfield_ref and time_remap_speed_textfield_ref.current.value else 1.2
        except (ValueError, AttributeError):
            speed = 1.2
            print("Invalid speed value, using default: 1.2")

        if speed <= 0:
            e.page.show_dialog(ft.SnackBar(
                ft.Text("Speed must be a positive number"),
                open=True
            ))
            e.page.update()
            return

        print(f"Time Remap parameters: speed={speed}")

        # Get FFmpeg path
        from flet_app.ui_popups import video_player_utils as vpu
        ffmpeg_exe = vpu._get_ffmpeg_exe_path()
        codec_flags = vpu._get_video_codec_and_flags()

        # Run time remap processing using the utility module
        run_time_remap_processing(
            selected_videos=selected_videos,
            ffmpeg_exe=ffmpeg_exe,
            codec_flags=codec_flags,
            speed_multiplier=speed,
            page_ctx=e.page,
            thumbnails_grid_ref=thumbnails_grid_ref
        )

    except Exception as ex:
        print(f"Error in time remap: {ex}")
        import traceback
        traceback.print_exc()
        e.page.show_dialog(ft.SnackBar(
            ft.Text(f"Error: {str(ex)}"),
            open=True
        ))
        e.page.update()

def _on_pyscenedetect_click(e: ft.ControlEvent):
    """Handle Run PySceneDetect button click - splits videos by detected scenes"""
    print("Run PySceneDetect button clicked!")

    try:
        from pathlib import Path

        # Initialize page state and get selected videos
        _initialize_page_state(e.page)

        # Get selected videos directly from page state
        selected_set = e.page.selected_thumbnails_set if hasattr(e.page, 'selected_thumbnails_set') else set()

        # If no videos selected, use all videos from page
        if not selected_set:
            selected_videos = e.page.video_files_list if hasattr(e.page, 'video_files_list') else []
            print(f"No videos selected, processing all {len(selected_videos)} videos")
        else:
            # Use selected paths directly
            selected_videos = list(selected_set)
            print(f"Processing {len(selected_videos)} selected videos")

        if not selected_videos:
            e.page.show_dialog(ft.SnackBar(
                ft.Text("No videos found to process"),
                open=True
            ))
            e.page.update()
            return

        # Show processing feedback
        e.page.show_dialog(ft.SnackBar(
            ft.Text(f"Running PySceneDetect on {len(selected_videos)} video(s)..."),
            open=True
        ))
        e.page.update()

        # Read UI parameters
        threshold = float(pyscenedetect_threshold_textfield_ref.current.value or "27.0")
        min_scene_len_val = pyscenedetect_minlen_textfield_ref.current.value or "0.6"
        create_combos = pyscenedetect_combos_checkbox_ref.current.value

        # Import and run PySceneDetect processing using the utility module
        from flet_app.ui.dataset_manager import dataset_video_utils as dvu
        dvu.run_pyscenedetect_processing(
            selected_videos=selected_videos,
            threshold=threshold,
            min_scene_len=f"{min_scene_len_val}s",
            create_combos=create_combos,
            page_ctx=e.page,
            thumbnails_grid_ref=thumbnails_grid_ref
        )

    except Exception as ex:
        print(f"Error in PySceneDetect: {ex}")
        import traceback
        traceback.print_exc()
        e.page.show_dialog(ft.SnackBar(
            ft.Text(f"Error: {str(ex)}"),
            open=True
        ))
        e.page.update()

def _on_create_vace_click(e: ft.ControlEvent):
    """Handle Create VACE button click - creates temporal inpainting control files"""
    print("Create VACE button clicked!")

    try:
        import random
        from pathlib import Path

        # Initialize page state and get selected videos
        _initialize_page_state(e.page)

        # Get selected videos directly from page state
        selected_set = e.page.selected_thumbnails_set if hasattr(e.page, 'selected_thumbnails_set') else set()

        # If no videos selected, use all videos from page
        if not selected_set:
            selected_videos = e.page.video_files_list if hasattr(e.page, 'video_files_list') else []
            print(f"No videos selected, processing all {len(selected_videos)} videos")
        else:
            # Use selected paths directly
            selected_videos = list(selected_set)
            print(f"Processing {len(selected_videos)} selected videos")

        if not selected_videos:
            e.page.show_dialog(ft.SnackBar(
                ft.Text("No videos found to process"),
                open=True
            ))
            e.page.update()
            return

        # Get start and end frame values
        try:
            start_frames = int(vace_start_frame_textfield_ref.current.value) if vace_start_frame_textfield_ref and vace_start_frame_textfield_ref.current.value else 16
        except (ValueError, AttributeError):
            start_frames = 16
            print("Invalid start frames value, using default: 16")

        try:
            end_frames = int(vace_end_frame_textfield_ref.current.value) if vace_end_frame_textfield_ref and vace_end_frame_textfield_ref.current.value else 16
        except (ValueError, AttributeError):
            end_frames = 16
            print("Invalid end frames value, using default: 16")

        # Get fill RGB color value
        try:
            fill_rgb_value = fill_rgb_textfield_ref.current.value if fill_rgb_textfield_ref and fill_rgb_textfield_ref.current.value else "0,191,0"
            rgb_parts = [int(x.strip()) for x in fill_rgb_value.split(",")]
            if len(rgb_parts) != 3:
                raise ValueError(f"Expected 3 RGB values, got {len(rgb_parts)}")
            r, g, b = rgb_parts
            if not (0 <= r <= 255 and 0 <= g <= 255 and 0 <= b <= 255):
                raise ValueError("RGB values must be between 0 and 255")
            # Convert RGB to hex for FFmpeg (format: #RRGGBB)
            fill_color_hex = f"#{r:02x}{g:02x}{b:02x}"
        except (ValueError, AttributeError) as ex:
            r, g, b = 0, 191, 0
            fill_color_hex = "#00bf00"
            print(f"Invalid fill RGB value ({ex}), using default: 0,191,0")

        print(f"VACE parameters: start={start_frames}, end={end_frames}, fill_RGB=({r},{g},{b}) -> {fill_color_hex}")

        # Get rand_min and rand_max values for random offset
        try:
            rand_min_val = float(rand_min_textfield_ref.current.value) if rand_min_textfield_ref and rand_min_textfield_ref.current.value else 0
            rand_max_val = float(rand_max_textfield_ref.current.value) if rand_max_textfield_ref and rand_max_textfield_ref.current.value else 0
        except (ValueError, AttributeError):
            rand_min_val, rand_max_val = 0, 0
            print("Invalid rand_min/rand_max value, using defaults: 0, 0")

        # Apply random offsets if both are not zero
        if rand_min_val != 0 or rand_max_val != 0:
            rand_offset_start = random.randint(int(rand_min_val), int(rand_max_val))
            rand_offset_end = random.randint(int(rand_min_val), int(rand_max_val))
            start_frames = max(1, start_frames + rand_offset_start)
            end_frames = max(1, end_frames + rand_offset_end)
            print(f"Applied random offsets: start +{rand_offset_start}={start_frames}, end +{rand_offset_end}={end_frames}")
        else:
            print("Random offset skipped (both rand_min and rand_max are 0)")

        # Get video directory and create control subdirectory
        video_dir = Path(selected_videos[0]).parent
        control_dir = video_dir / "control"
        control_dir.mkdir(exist_ok=True)

        # Get FFmpeg path
        from flet_app.ui_popups import video_player_utils as vpu
        ffmpeg_exe = vpu._get_ffmpeg_exe_path()
        codec_flags = vpu._get_video_codec_and_flags()

        # Run VACE processing using the utility module
        run_vace_processing(
            selected_videos=selected_videos,
            control_dir=control_dir,
            ffmpeg_exe=ffmpeg_exe,
            codec_flags=codec_flags,
            start_frames=start_frames,
            end_frames=end_frames,
            fill_color_hex=fill_color_hex,
            page_ctx=e.page,
            thumbnails_grid_ref=thumbnails_grid_ref
        )

    except Exception as ex:
        print(f"Error in create VACE: {ex}")
        import traceback
        traceback.print_exc()
        e.page.show_dialog(ft.SnackBar(
            ft.Text(f"Error: {str(ex)}"),
            open=True
        ))
        e.page.update()

def _on_cap_click(e: ft.ControlEvent):
    """Handle Cap button click - copies video captions to matching frames in frames_export folder"""
    print("Cap button clicked!")

    try:
        import shutil
        from pathlib import Path
        import re

        # Initialize page state and get selected videos
        _initialize_page_state(e.page)

        # Get selected videos directly from page state
        selected_set = e.page.selected_thumbnails_set if hasattr(e.page, 'selected_thumbnails_set') else set()

        # If no videos selected, use all videos from page
        if not selected_set:
            selected_videos = e.page.video_files_list if hasattr(e.page, 'video_files_list') else []
            print(f"No videos selected, processing all {len(selected_videos)} videos")
        else:
            # Use the selected paths directly
            selected_videos = list(selected_set)
            print(f"Processing {len(selected_videos)} selected videos")

        if not selected_videos:
            e.page.show_dialog(ft.SnackBar(
                ft.Text("No videos found to process"),
                open=True
            ))
            e.page.update()
            return

        # Get frames_export folder
        video_dir = Path(selected_videos[0]).parent
        frames_export_dir = video_dir / "frames_export"

        if not frames_export_dir.exists():
            e.page.show_dialog(ft.SnackBar(
                ft.Text("frames_export folder not found. Run 'Get Frame' first."),
                open=True
            ))
            e.page.update()
            return

        # Get all frame files in frames_export
        frame_files = list(frames_export_dir.glob("*.png"))
        if not frame_files:
            e.page.show_dialog(ft.SnackBar(
                ft.Text("No frames found in frames_export folder"),
                open=True
            ))
            e.page.update()
            return

        # Pattern to match frame suffixes: _start, _end, _mid, _mid_1, _mid_2, etc.
        frame_pattern = re.compile(r"(.+)(_start|_end|_mid|_mid_\d+)\.png$")

        # Process each video
        total_copied = 0
        videos_processed = 0

        for video_path in selected_videos:
            try:
                video_name = Path(video_path).stem
                caption_path = Path(video_path).with_suffix(".txt")

                # Check if caption file exists for this video
                if not caption_path.exists():
                    print(f"No caption file found for: {video_name}")
                    continue

                # Read caption content
                with open(caption_path, "r", encoding="utf-8") as f:
                    caption_content = f.read()

                # Find matching frames for this video
                matched_frames = []
                for frame_file in frame_files:
                    frame_name = frame_file.stem
                    match = frame_pattern.match(frame_file.name)
                    if match:
                        base_name = match.group(1)
                        if base_name == video_name:
                            matched_frames.append(frame_file)

                # Copy caption for each matching frame
                for frame_file in matched_frames:
                    caption_copy_path = frame_file.with_suffix(".txt")
                    with open(caption_copy_path, "w", encoding="utf-8") as f:
                        f.write(caption_content)
                    print(f"Created caption: {caption_copy_path}")
                    total_copied += 1

                if matched_frames:
                    videos_processed += 1

            except Exception as ex:
                print(f"Error processing {Path(video_path).name}: {ex}")

        # Final status
        if total_copied > 0:
            e.page.show_dialog(ft.SnackBar(
                ft.Text(f"Copied captions for {total_copied} frame(s) from {videos_processed} video(s)"),
                open=True
            ))
            e.page.update()
        else:
            e.page.show_dialog(ft.SnackBar(
                ft.Text("No matching frames found or no captions to copy"),
                open=True
            ))
            e.page.update()

    except Exception as ex:
        print(f"Error in cap: {ex}")
        import traceback
        traceback.print_exc()
        e.page.show_dialog(ft.SnackBar(
            ft.Text(f"Error: {str(ex)}"),
            open=True
        ))
        e.page.update()

# ======================================================================================
# Main GUI Layout Builder (Assembles the sections)
# ======================================================================================

def dataset_tab_layout(page=None):
    p_page = page

    if bucket_size_textfield is None:
        _create_global_controls()

    # Create ABC action container (placeholder, will be recreated with show button later)
    abc_container_ref = None

    sort_controls_container_ref = create_sort_controls_container()

    # Initialize all page state for this tab
    if page:
        _initialize_page_state(page)
        page.is_in_dataset_tab = True

    folders = get_dataset_folders()
    # Sort dataset names A-Z by their display name
    folders = dict(sorted(folders.items(), key=lambda item: item[1].lower())) if folders else {}
    folder_names = list(folders.keys()) if folders else []

    dataset_dropdown_control = create_dropdown(
        "Select dataset",
        selected_dataset["value"],
        {name: name for name in folder_names},
        "Select your dataset",
        expand=True,
        # Type-to-filter: the dropdown textfield becomes editable and the menu
        # narrows to options matching what the user types (case-insensitive).
        editable=True,
        enable_filter=True,
        on_focus=on_dataset_field_focus,
        on_blur=on_dataset_field_blur,
    )
    dataset_dropdown_control_ref.current = dataset_dropdown_control

    thumbnails_grid_control = ft.GridView(
        ref=thumbnails_grid_ref,
        runs_count=5, max_extent=settings.THUMB_TARGET_W + 20,
        child_aspect_ratio=(settings.THUMB_TARGET_W + 10) / (settings.THUMB_TARGET_H + 80),
        spacing=7, run_spacing=7, controls=[], expand=True
    )

    dataset_dropdown_control.on_select = lambda ev: ev.page.run_task(
        on_dataset_dropdown_change,
        ev,
        thumbnails_grid_control,
        dataset_delete_captions_button_ref.current,
        bucket_size_textfield,
        trigger_word_textfield
    )

    update_button_control = ft.IconButton(
        ref=refresh_button_ref,
        icon=ft.Icons.REFRESH,
        tooltip="Update dataset list and refresh thumbnails",
        style=ft.ButtonStyle(padding=ft.Padding.symmetric(horizontal=8)),
        icon_size=20,
        disabled=thumbnails_refresh_in_progress,
        on_click=lambda e: e.page.run_task(update_thumbnails, e.page, thumbnails_grid_control, True)
    )

    # Dataset creation fields
    dataset_name_textfield = create_textfield(
        "Dataset name",
        "",
        hint_text="Enter new dataset name",
        expand=True,
    )
    
    add_dataset_button = create_styled_button(
        "Add",
        tooltip="Add new dataset",
        expand=True,
        button_style=ft.ButtonStyle(
            text_style=ft.TextStyle(size=10),  # Smaller font
            shape=ft.RoundedRectangleBorder(radius=3)
        ),
        height=30  # Smaller height
    )

    # Event handler for the add dataset button
    async def on_add_dataset_click(e: ft.ControlEvent):
        """Handle the Add Dataset button click"""
        dataset_name = dataset_name_textfield.value
        if not dataset_name or dataset_name.strip() == "":
            e.page.show_dialog(ft.SnackBar(ft.Text("Please enter a dataset name")))
            e.page.update()
            return
            
        # Create the new dataset directory
        dataset_path = os.path.join(settings.DATASETS_DIR, dataset_name.strip())
        
        try:
            if os.path.exists(dataset_path):
                e.page.show_dialog(ft.SnackBar(ft.Text(f"Dataset '{dataset_name}' already exists")))
                e.page.update()
                return
                
            os.makedirs(dataset_path, exist_ok=True)
            
            # Update the dataset dropdown to include the new dataset
            folders = get_dataset_folders()
            dataset_dropdown_control.options = [ft.dropdown.Option(key=name, text=display_name) for name, display_name in folders.items()] if folders else []
            dataset_dropdown_control.value = dataset_name
            selected_dataset["value"] = dataset_name
            await update_thumbnails(page_ctx=e.page, grid_control=thumbnails_grid_control)
            
            e.page.show_dialog(ft.SnackBar(ft.Text(f"Dataset '{dataset_name}' created successfully")))
            e.page.update()
            
        except Exception as ex:
            e.page.show_dialog(ft.SnackBar(ft.Text(f"Error creating dataset: {str(ex)}")))
            e.page.update()

    add_dataset_button.on_click = lambda e: e.page.run_task(on_add_dataset_click, e)

    caption_model_dropdown = create_dropdown(
        "Captioning Model",
        settings.captions_def_model,
        settings.captions,
        "Select a captioning model",
        expand=True,col=9,
    )
    caption_model_dropdown_ref.current = caption_model_dropdown
    # Persist model selection when changed
    def _on_model_change(ev: ft.ControlEvent):
        try:
            ev.page.run_task(on_bucket_or_model_change, ev, selected_dataset, bucket_size_textfield, caption_model_dropdown_ref.current, trigger_word_textfield)
        except Exception:
            pass
        # Toggle visibility of 8-bit vs HF checkbox and custom model path depending on model
        try:
            val = (caption_model_dropdown_ref.current.value or "").lower()
            is_llava = (val == "llava_next_7b")
            is_qwen = val.startswith("qwen3_vl")
            is_custom = (val == "custom")
            show_8bit = is_llava
            # Show HF for qwen3_vl models OR custom models
            show_hf = is_qwen or is_custom
            if captions_checkbox_ref.current:
                captions_checkbox_ref.current.visible = show_8bit
                if captions_checkbox_ref.current.page:
                    captions_checkbox_ref.current.update()
            if hf_checkbox_ref.current:
                hf_checkbox_ref.current.visible = show_hf
                if hf_checkbox_ref.current.page:
                    hf_checkbox_ref.current.update()
            if custom_model_path_textfield_ref.current:
                custom_model_path_textfield_ref.current.visible = is_custom
                if custom_model_path_textfield_ref.current.page:
                    custom_model_path_textfield_ref.current.update()
        except Exception:
            pass
    caption_model_dropdown.on_select = _on_model_change

    captions_checkbox = ft.Checkbox(
        label="8-bit", value=True, scale=1,
        visible=False,
        expand=True,
    )
    captions_checkbox_ref.current = captions_checkbox

    hf_checkbox = ft.Checkbox(
        label="HF", value=True, scale=1,
        visible=False,
        expand=True,
    )
    hf_checkbox_ref.current = hf_checkbox

    # Place both in same container; we toggle visibility based on model
    captions_checkbox_container = ft.Container(
        content=ft.Column([captions_checkbox, hf_checkbox], spacing=0),
        expand=True, col=3, scale=0.8,
        alignment=ft.Alignment.BOTTOM_CENTER,
        margin=ft.Margin.only(top=10)
    )

    # Set initial visibility based on current dropdown value (show 8-bit for LLaVA by default)
    try:
        _val0 = (caption_model_dropdown_ref.current.value or "").lower()
        _is_llava0 = (_val0 == "llava_next_7b")
        _is_qwen0 = _val0.startswith("qwen3_vl")
        _is_custom0 = (_val0 == "custom")
        if captions_checkbox_ref.current:
            captions_checkbox_ref.current.visible = _is_llava0
        if hf_checkbox_ref.current:
            hf_checkbox_ref.current.visible = _is_qwen0 or _is_custom0
    except Exception:
        _is_custom0 = False

    # Custom model path textfield (shown only when "custom" model is selected)
    custom_model_path_textfield = create_textfield(
        "Custom Model Path",
        "models/Qwen",
        expand=True,
        hint_text="Path relative to project root",
        col=12,
    )
    custom_model_path_textfield.visible = _is_custom0
    custom_model_path_textfield_ref.current = custom_model_path_textfield

    cap_command_textfield = create_textfield(
        "Command",
        "Shortly describe the content of this video  events and actions as they occur over time.",
        expand=True,
        hint_text="command for captioning",
        col=12,
        multiline=True,
        min_lines=4,
        max_lines=8,
    )
    cap_command_textfield_ref.current = cap_command_textfield

    max_tokens_textfield = create_textfield("Max Tokens", "100",
                                        expand=True,
                                        hint_text="max tokens",col=4,
    )
    max_tokens_textfield_ref.current = max_tokens_textfield

    # JoyCaption prompt presets dropdown (hidden unless JoyCaption model is selected)
    joy_prompt_options = {"__include_none__": True}
    _key_to_prompt: dict[str, str] = {}
    try:
        import json as _json
        from flet_app.project_root import get_project_root
        pfile = str(get_project_root() / "scripts" / "prompt-examples.json")
        pfile = os.path.normpath(pfile)
        if os.path.exists(pfile):
            with open(pfile, "r", encoding="utf-8") as f:
                data = _json.load(f)
            prompts: list[str] = []
            for item in data:
                if isinstance(item, str):
                    prompts.append(item)
                elif isinstance(item, dict) and "prompt" in item:
                    prompts.append(str(item.get("prompt", "")))
            for i, pr in enumerate(prompts):
                key = f"p{i}"
                joy_prompt_options[key] = pr
                _key_to_prompt[key] = pr
    except Exception:
        pass

    joy_prompt_dropdown = create_dropdown(
        "Prompt Preset",
        "",
        joy_prompt_options,
        hint_text="Choose a preset to fill the command",
        expand=True,
        col=12,
    )
    joy_prompt_dropdown_ref.current = joy_prompt_dropdown

    def _on_preset_change(e):
        try:
            key = joy_prompt_dropdown.value or ""
            if key and key in _key_to_prompt and cap_command_textfield_ref.current is not None:
                cap_command_textfield_ref.current.value = _key_to_prompt[key]
                if cap_command_textfield_ref.current.page:
                    cap_command_textfield_ref.current.update()
        except Exception:
            pass

    joy_prompt_dropdown.on_select = _on_preset_change

    # Always show preset selector (also used for video models)
    joy_prompt_container = ft.Container(
        content=joy_prompt_dropdown,
        visible=True,
        col=8,
    )

    dataset_delete_captions_button_control = create_styled_button(
        "Delete",
        ref=dataset_delete_captions_button_ref,
        tooltip="Delete the captions.json file",
        expand=True,
        button_style=ft.ButtonStyle(
            text_style=ft.TextStyle(size=10),  # Smaller font
            shape=ft.RoundedRectangleBorder(radius=3)
        ),
        height=30  # Smaller height
    )
    dataset_delete_captions_button_ref.current = dataset_delete_captions_button_control

    dataset_add_captions_button_control = create_styled_button(
        "Add Captions",
        ref=dataset_add_captions_button_ref,
        button_style=ft.ButtonStyle(
            text_style=ft.TextStyle(size=10),  # Smaller font
            shape=ft.RoundedRectangleBorder(radius=3)
        ),
          # Smaller height
        expand=True
    )
    dataset_add_captions_button_ref.current = dataset_add_captions_button_control

    # Preprocess button and panel removed

    change_fps_textfield = create_textfield("Change fps", "24",
                                    expand=True,
                                    hint_text="fps",col=4,
    )
    change_fps_textfield_ref.current = change_fps_textfield

    change_fps_dont_care_checkbox = ft.Checkbox(
        label="Don't care about time",
        value=False,
        tooltip="Ignore time-based changes",
        label_style=ft.TextStyle(size=12)
    )
    change_fps_checkbox_ref.current = change_fps_dont_care_checkbox

    change_fps_button = create_styled_button(
        "Change fps",
        tooltip="Change fps",
        expand=True,
        on_click=lambda e: e.page.run_task(on_change_fps_click,
            e, selected_dataset, DATASETS_TYPE, change_fps_textfield_ref, thumbnails_grid_ref, update_thumbnails, change_fps_checkbox_ref
        ),
        button_style=ft.ButtonStyle(
            text_style=ft.TextStyle(size=10),  # Smaller font
            shape=ft.RoundedRectangleBorder(radius=3)
        ),
        height=30  # Smaller height
    )
    change_fps_section = ft.ResponsiveRow([
        ft.Container(content=change_fps_dont_care_checkbox, col=12),
        ft.Container(content=change_fps_textfield, col=5),
        ft.Container(content=change_fps_button, col=7),
    ], spacing=5)

    rename_files_button = create_styled_button(
        "Rename files",
        tooltip="Rename files",
        expand=True,
        on_click=lambda e: e.page.run_task(on_rename_files_click,
            e, selected_dataset, DATASETS_TYPE, rename_textfield, thumbnails_grid_ref, update_thumbnails
        ),
        button_style=ft.ButtonStyle(
            text_style=ft.TextStyle(size=10),  # Smaller font
            shape=ft.RoundedRectangleBorder(radius=3)
        ),
        height=30  # Smaller height
    )

    caption_to_json_button = create_styled_button(
        "txt > json",
        tooltip="txt > json",
        expand=True,
        on_click=lambda e: e.page.run_task(on_caption_to_json_click,
            e, selected_dataset, DATASETS_TYPE, update_thumbnails, thumbnails_grid_ref
        ),
        button_style=ft.ButtonStyle(
            text_style=ft.TextStyle(size=10),  # Smaller font
            shape=ft.RoundedRectangleBorder(radius=3)
        ),
        height=30  # Smaller height
    )

    caption_to_txt_button = create_styled_button(
        "json > txt",
        tooltip="json > txt",
        expand=True,
        on_click=lambda e: e.page.run_task(on_caption_to_txt_click,
            e, selected_dataset, DATASETS_TYPE
        ),
        button_style=ft.ButtonStyle(
            text_style=ft.TextStyle(size=10),  # Smaller font
            shape=ft.RoundedRectangleBorder(radius=3)
        ),
        height=30  # Smaller height
    )

    fill_empty_txt_button = create_styled_button(
        "fill empty .txt",
        tooltip="Create empty .txt files for media without captions",
        expand=True,
        on_click=lambda e: e.page.run_task(on_fill_empty_txt_click,
            e, selected_dataset, DATASETS_TYPE, update_thumbnails, thumbnails_grid_ref
        ),
        button_style=ft.ButtonStyle(
            text_style=ft.TextStyle(size=10),  # Smaller font
            shape=ft.RoundedRectangleBorder(radius=3)
        ),
        height=30  # Smaller height
    )

    update_button_control.on_click = lambda e: reload_current_dataset(
        e.page,
        dataset_dropdown_control_ref.current,
        thumbnails_grid_control,
        dataset_add_captions_button_ref.current,
        dataset_delete_captions_button_ref.current
    )
    dataset_add_captions_button_control.on_click = lambda e: e.page.run_task(
        on_add_captions_click_with_model,
        e,
        caption_model_dropdown_ref.current,
        captions_checkbox_ref.current,
        hf_checkbox_ref.current,
        custom_model_path_textfield_ref.current,
        cap_command_textfield_ref.current,
        max_tokens_textfield_ref.current,
        dataset_add_captions_button_ref.current,
        dataset_delete_captions_button_ref.current,
        thumbnails_grid_control,
        selected_dataset,
        DATASETS_TYPE,
        processed_progress_bar,
        processed_output_field,
        set_bottom_app_bar_height,
        update_thumbnails
    )
    dataset_delete_captions_button_control.on_click = lambda e: on_delete_captions_click(
        e,
        thumbnails_grid_control,
        selected_dataset,
        processed_progress_bar,
        processed_output_field,
        set_bottom_app_bar_height,
        update_thumbnails
    )

    # No preprocess button handler (panel removed)

    change_fps_button.on_click = lambda e: e.page.run_task(on_change_fps_click,
        e, selected_dataset, DATASETS_TYPE, change_fps_textfield_ref, thumbnails_grid_ref, update_thumbnails, change_fps_checkbox_ref
    )
    rename_files_button.on_click = lambda e: e.page.run_task(on_rename_files_click,
        e, selected_dataset, DATASETS_TYPE, rename_textfield, thumbnails_grid_ref, update_thumbnails
    )

    dataset_selection_section = _build_dataset_selection_section(dataset_dropdown_control_ref.current, update_button_control)

    captioning_section = _build_captioning_section(
        caption_model_dropdown_ref.current,
        captions_checkbox_container,
        custom_model_path_textfield_ref.current,
        cap_command_textfield_ref.current,
        max_tokens_textfield_ref.current,
        dataset_add_captions_button_ref.current,
        dataset_delete_captions_button_ref.current,
        joy_prompt_container,
    )

    # Preprocessing section removed

    latent_test_section = _build_latent_test_section(update_thumbnails)

    batch_section = _build_batch_section(change_fps_section, rename_textfield, rename_files_button,caption_to_txt_button,
        caption_to_json_button, fill_empty_txt_button)

    misc_section = _build_misc_section()

    misc_video_section = _build_misc_video_section()

    # Build dataset creation section
    dataset_creation_section = _build_dataset_creation_section(dataset_name_textfield, add_dataset_button)

    lc_content = ft.Column([
        dataset_selection_section,
        dataset_creation_section,  # Add the new dataset creation section right after selection
        captioning_section,
        latent_test_section,
        batch_section,
        misc_section,
        misc_video_section
    ], spacing=3, width=200, alignment=ft.MainAxisAlignment.START)

    bottom_app_bar = _build_bottom_status_bar()

    # Create a file picker for proper file uploads (handles both desktop and web)
    async def on_files_picked(e: ft.FilePickerResultEvent):
        # Handle selected files
        if e.files is not None and len(e.files) > 0:
            # Get the currently selected dataset
            current_dataset_name = selected_dataset.get("value")
            if not current_dataset_name:
                if e.page:
                    e.page.show_dialog(ft.SnackBar(ft.Text("Please select a dataset first")))
                    e.page.update()
                return
            
            # Get the dataset path
            base_dir, _ = dataset_utils._get_dataset_base_dir(current_dataset_name)
            dataset_path = os.path.join(base_dir, current_dataset_name)
            
            # Create dataset directory if it doesn't exist
            os.makedirs(dataset_path, exist_ok=True)
            
            successful_uploads = 0
            import shutil
            from pathlib import Path
            
            temp_uploads_dir = Path(__file__).parent.parent.parent / "temp_uploads"
            
            pending_uploads_count["value"] = len(e.files)
            for file in e.files:
                try:
                    dest_filename = file.name
                    dest_path = os.path.join(dataset_path, dest_filename)

                    if file.path:  # Desktop mode: Direct copy
                        source_path = file.path
                        shutil.copy2(source_path, dest_path)
                        successful_uploads += 1
                    else:  # Web mode: Generate upload URL directly to the selected dataset
                        # For web mode, we generate the upload URL directly to the selected dataset
                        if current_dataset_name:
                            # Generate upload URL directly to the dataset directory
                            relative_upload_path = f"{current_dataset_name}/{file.name}"
                            upload_url = e.page.get_upload_url(relative_upload_path, expires=300)  # 5-min expiry
                            await file_picker.upload([ft.FilePickerUploadFile(file.name, upload_url=upload_url)])
                            
                            # In web mode, the file will be uploaded directly to the dataset folder
                            # via the upload URL, so no additional move operation is needed
                            print(f"Web upload URL generated for: {file.name} -> {relative_upload_path}")
                            
                            # The upload would happen in the background, and we can update the UI after
                            e.page.show_dialog(ft.SnackBar(ft.Text(f"Web upload initiated for {file.name}")))
                            e.page.update()
                        else:
                            print(f"Cannot upload web file {file.name}: no dataset selected")
                
                except Exception as ex:
                    print(f"Error processing {file.name}: {ex}")
                    if e.page:
                        e.page.show_dialog(ft.SnackBar(ft.Text(f"Error uploading {file.name}: {str(ex)}")))
                        e.page.update()

            # Update thumbnails after upload for desktop files
            await update_thumbnails(page_ctx=e.page, grid_control=thumbnails_grid_control, force_refresh=True)
            
            # Show success message for desktop files
            if e.page:
                e.page.show_dialog(ft.SnackBar(ft.Text(f"{successful_uploads} file(s) uploaded successfully")))
                e.page.update()

    async def on_file_uploaded(e: ft.FilePickerUploadEvent):
        global pending_uploads_count
        if e.file_name:
            pending_uploads_count["value"] -= 1
            if pending_uploads_count["value"] == 0:
                await update_thumbnails(page_ctx=e.page, grid_control=thumbnails_grid_ref.current, force_refresh=True)
                e.page.show_dialog(ft.SnackBar(ft.Text(f"All files uploaded successfully")))
                e.page.update()
            else:
                e.page.show_dialog(ft.SnackBar(ft.Text(f"{e.file_name} uploaded. {pending_uploads_count['value']} remaining.")))
                e.page.update()

    file_picker = ft.FilePicker(
        on_result=lambda e: e.page.run_task(on_files_picked, e),
        on_upload=lambda e: e.page.run_task(update_thumbnails, e.page, thumbnails_grid_ref.current, True)
    )
    # FilePicker is a Service in flet 1.x: auto-registers with the page on
    # construction; no overlay append needed.
    
    # Create upload button that triggers file picker
    async def open_file_picker_async(picker: ft.FilePicker):
        await picker.pick_files(
            allow_multiple=True,
            file_type=ft.FilePickerFileType.CUSTOM,
            allowed_extensions=settings.IMAGE_EXTENSIONS + settings.VIDEO_EXTENSIONS
        )

    upload_button = create_styled_button(
        "Upload Files",
        tooltip="Upload files to current dataset",
        button_style=ft.ButtonStyle(
            text_style=ft.TextStyle(size=10),
            shape=ft.RoundedRectangleBorder(radius=3),
            bgcolor=ft.Colors.with_opacity(0.3, ft.Colors.BLUE_200),  # Subtle lighter tint
            color=ft.Colors.WHITE,
        ),

        on_click=lambda e: e.page.run_task(open_file_picker_async, file_picker)
    )

    # Create the Data Configuration panel with upload button integrated
    data_config_panel, show_data_config_button, data_config_controls, on_dataset_config_change = create_data_config_panel(upload_button=upload_button)

    # Store the dataset config change callback globally for access in dropdown change handler
    global _dataset_config_change_callback
    _dataset_config_change_callback = on_dataset_config_change

    # Update abc_container_ref to include the show button (recreate with show button)
    # We need to recreate it to properly include the show button outside the buttons column
    abc_container_ref = create_abc_action_container(show_config_button=show_data_config_button)

    # Create a container for the thumbnails area with data config panel overlay
    # Using Stack to overlay the panel on top of the thumbnails grid
    rc_content = ft.Column([
        # Row with thumbnails grid on left and action buttons on right
        ft.Row([
            # Left column: thumbnails grid with data config panel overlay
            ft.Container(
                content=ft.Stack([
                    # Thumbnails grid (bottom layer)
                    thumbnails_grid_control,
                    # Data Configuration panel (overlay, positioned at bottom)
                    ft.Container(
                        content=data_config_panel,
                        left=0,
                        right=0,
                        bottom=0,
                        # Use alignment to center the panel horizontally at bottom
                        alignment=ft.Alignment.CENTER,
                    ),
                ], expand=True),
                expand=True,
                border=ft.Border.all(1, ft.Colors.with_opacity(0.2, ft.Colors.GREY_400)),
                border_radius=5,
                margin=ft.Margin.only(top=10),
            ),
            # Right column: action buttons (Download, Duplicate, Delete) + settings cog icon
            abc_container_ref,
        ], alignment=ft.MainAxisAlignment.START, spacing=10, expand=True),
        bottom_app_bar,
    ], alignment=ft.CrossAxisAlignment.STRETCH, expand=True, spacing=10)

    lc = ft.Container(
        content=lc_content,
        padding=ft.Padding.only(top=0, right=0, left=5),
    )
    rc = ft.Container(
        content=rc_content,
        padding=ft.Padding.only(top=5, left=0, right=0),
        expand=True
    )

    reload_current_dataset(
        p_page,
        dataset_dropdown_control_ref.current,
        thumbnails_grid_control,
        dataset_add_captions_button_ref.current,
        dataset_delete_captions_button_ref.current
    )

    # Load TOML values for the initially selected dataset
    if on_dataset_config_change and dataset_dropdown_control_ref.current:
        try:
            initial_dataset = dataset_dropdown_control_ref.current.value
            if initial_dataset:
                on_dataset_config_change(initial_dataset)
        except Exception as ex:
            print(f"Error loading initial dataset config: {ex}")

    main_container = ft.Row(
        controls=[
            lc,
            ft.VerticalDivider(color=ft.Colors.GREY_500, width=1),
            rc,
        ],
        alignment=ft.MainAxisAlignment.START,
        vertical_alignment=ft.CrossAxisAlignment.START,
        expand=True
    )

    # Expose the ABC container for external access
    main_container.abc_action_container = abc_container_ref

    return main_container, abc_container_ref, sort_controls_container_ref
