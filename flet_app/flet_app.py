import os
import sys
from pathlib import Path

# Silence huggingface `tokenizers` fork warnings (and avoid potential
# deadlocks) in spawned training/cache processes. Must be set before any
# tokenizer parallelism is used; inherited by all child processes.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# Allow running this file directly or as a module
if __package__ in (None, ""):
    repo_root = Path(__file__).resolve().parent.parent
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

# Standard library imports
import argparse
import json

# Flet imports
import flet as ft

from flet_app import compat  # noqa: F401  (0.28->1.x shims; patch before UI build)

# The light desktop client ships without the flet_video extension, so video
# controls would render as unknown controls. Use the full client.
os.environ.setdefault("FLET_DESKTOP_FLAVOR", "full")

# Local imports - UI components
from flet_app.ui.flet_hotkeys import global_hotkey_handler
from flet_app.ui.tab_training_view import get_training_tab_content
from flet_app.ui.dataset_manager.dataset_layout_tab import dataset_tab_layout, on_main_tab_change, update_sort_controls_visibility, _initialize_page_state
from flet_app.ui.tab_tools_view import get_models_tab_content
from flet_app.flet_app_top_menu import create_app_menu_bar
from flet_app.ui.utils.utils_top_menu import TopBarUtils
from flet_app.ui_popups.popup_dialog_base import PopupDialogBase
from flet_app.ui.theme_config import DPipeTheme

# Local imports - configuration
from flet_app.settings import settings

# =====================
# Helper/Data Functions
# =====================

def refresh_menu_bar(page, menu_bar_column):
    """Refreshes the application menu bar."""
    new_menu_bar = create_app_menu_bar(page)
    menu_bar_column.controls.clear()
    menu_bar_column.controls.append(new_menu_bar)
    menu_bar_column.update()
    # Re-apply filename label after rebuild
    try:
        current_path = getattr(page, 'y_name', None)
        if current_path:
            TopBarUtils.update_filename_display(page, os.path.basename(str(current_path).replace('\\', '/')))
        else:
            TopBarUtils.update_filename_display(page, "")
    except Exception:
        pass

# =====================
# GUI-Building Functions
# =====================

def build_menu_bar_column(page):
    """Creates the menu bar column control."""
    app_menu_bar = create_app_menu_bar(page)
    menu_bar_column = ft.Column(
        controls=[app_menu_bar],
        horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
        spacing=0
    )
    return menu_bar_column

def build_main_tabs(page):
    """Creates the main tab control with Training, Datasets, and Models tabs."""
    # Initialize all page state for this browser tab
    _initialize_page_state(page)

    training_tab_container = get_training_tab_content(page)

    # Create dataset tab content first to get the ABC container
    dataset_tab_content, abc_container, sort_controls_container = dataset_tab_layout(page)

    # Initialize the tab state since we start on Training tab (index 0)
    page.is_in_dataset_tab = False
    update_sort_controls_visibility(page)

    main_tabs = ft.Tabs(
        selected_index=0,
        animation_duration=100,
        on_change=on_main_tab_change,
        length=3,
        expand=True,
        content=ft.Column(
            expand=True,
            controls=[
                ft.TabBar(
                    tabs=[
                        ft.Tab(label="Training"),
                        ft.Tab(label="Datasets"),
                        ft.Tab(label="Models"),
                    ]
                ),
                ft.TabBarView(
                    expand=True,
                    controls=[
                        training_tab_container,
                        dataset_tab_content,
                        get_models_tab_content(page),
                    ]
                ),
            ]
        ),
    )
    
    # Create a container with the tabs and sort controls
    # Note: abc_container is now part of the dataset tab layout, not in the Stack
    tab_with_abc_container = ft.Stack(
        [
            main_tabs,
            sort_controls_container,
        ],
        expand=True
    )

    # Store reference to the ABC container so it can be controlled externally
    tab_with_abc_container.abc_container = abc_container

    return tab_with_abc_container, training_tab_container

def build_tabs_column(main_tabs):
    """Wraps the main tabs in a column that expands vertically and stretches horizontally."""
    # The main_tabs already contains the Stack with tabs and text
    return main_tabs

def build_base_dialog(page):
    """Creates the base popup dialog instance."""
    popup_content = ft.Text("This is a base dialog. Populate it with specific content and title.")
    return PopupDialogBase(page, content=popup_content, title="Info")

# =====================
# Main Application Entry
# =====================

def main(page: ft.Page):
    """Main entry point for the DPipe Trainer Flet application."""
    # =====================
    # Theme Setup (Browser Compatibility)
    # =====================
    DPipeTheme.apply_to_page(page, theme_mode="dark")

    # Store project location in settings.json
    try:
        # Get the project directory (one level higher than flet_app directory)
        current_file = Path(__file__)
        project_dir = current_file.parent.parent  # One directory higher than flet_app
        project_location = str(project_dir.resolve())

        # Path to settings.json
        settings_path = current_file.parent / "settings.json"

        # Read current settings
        if settings_path.exists():
            with open(settings_path, 'r') as f:
                settings = json.load(f)
        else:
            settings = {}

        # Update project_location
        settings['project_location'] = project_location

        # Save back to settings.json
        with open(settings_path, 'w') as f:
            json.dump(settings, f, indent=4)

    except Exception as e:
        print(f"Error saving project location: {e}")

    # Window setup
    page.title = "DPipe GUI Wizard"
    page.padding = 0
    if globals().get("_DESKTOP"):
        page.run_task(page.window.center)
    page.window.height = 950
    page.window.width = 900

    # Build GUI controls
    menu_bar_column = build_menu_bar_column(page)
    main_tabs, training_tab_container = build_main_tabs(page)
    tabs_column = build_tabs_column(main_tabs)

    # Expose for Save As handler
    page.training_tab_container = training_tab_container

    # Store reference to ABC container so other parts of the app can access it
    page.abc_container = main_tabs.abc_container

    # Attach menu bar refresh function
    page.refresh_menu_bar = lambda: refresh_menu_bar(page, menu_bar_column)

    # Add controls to page
    page.add(menu_bar_column)
    page.add(tabs_column)

    # Dialogs and overlays
    page.base_dialog = build_base_dialog(page)
    page.overlay.append(page.base_dialog)
    page.video_dialog_hotkey_handler = None
    page.video_dialog_open = False

    # Keyboard event handler
    page.on_keyboard_event = lambda e: global_hotkey_handler(page, e)

    # Window event handler - terminate training processes on window close
    def on_window_event(e):
        """Handle window events - terminate training processes when window is closing."""
        if e.type == ft.WindowEventType.CLOSE:
            # Terminate any running training processes
            try:
                # Try to get training_proc from training_tab_container
                training_proc = None
                if hasattr(page, 'training_tab_container'):
                    tab_container = page.training_tab_container
                    if hasattr(tab_container, 'training_proc'):
                        training_proc = tab_container.training_proc

                # Also check main_container (if it exists)
                if training_proc is None:
                    # Find main_container by looking for start_btn
                    main_tabs = page.controls[1] if len(page.controls) > 1 else None
                    if main_tabs and main_tabs.controls:
                        # Stack[0] is the ft.Tabs; its content Column = [TabBar, TabBarView]
                        tabs_control = main_tabs.controls[0]
                        tabs_content = getattr(tabs_control, "content", None)
                        if tabs_content and len(tabs_content.controls) > 1:
                            # TabBarView.controls[0] is the Training tab body
                            training_tab = tabs_content.controls[1].controls[0]
                            if training_tab and hasattr(training_tab, 'training_proc'):
                                training_proc = training_tab.training_proc

                if training_proc is not None:
                    try:
                        alive = (training_proc.poll() is None)
                    except Exception:
                        alive = False

                    if alive:
                        import signal
                        import os
                        import time as _t
                        # Terminate the process group
                        if os.name == 'posix':
                            try:
                                os.killpg(training_proc.pid, signal.SIGTERM)
                            except Exception:
                                training_proc.terminate()
                        else:
                            try:
                                training_proc.send_signal(getattr(signal, 'CTRL_BREAK_EVENT', signal.SIGTERM))
                            except Exception:
                                training_proc.terminate()

                        # Brief wait and force kill if still alive
                        try:
                            for _ in range(10):
                                if training_proc.poll() is not None:
                                    break
                                _t.sleep(0.1)
                            if training_proc.poll() is None:
                                if os.name == 'posix':
                                    try:
                                        os.killpg(training_proc.pid, signal.SIGKILL)
                                    except Exception:
                                        training_proc.kill()
                                else:
                                    training_proc.kill()
                        except Exception:
                            pass
            except Exception as e:
                print(f"Error terminating training process on window close: {e}")

    page.window.on_event = on_window_event
    page.update()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DPipe GUI Wizard - Flet Application")
    parser.add_argument("--port", type=int, default=int(os.getenv("PORT", "8550")),
                        help="Port to run the server on (default: 8550, or PORT env var)")
    parser.add_argument("--host", type=str, default=os.getenv("HOST", "0.0.0.0"),
                        help="Host to bind to (default: 0.0.0.0, or HOST env var)")
    parser.add_argument("--open-browser", action="store_true",
                        help="Open in web browser instead of desktop app")
    parser.add_argument("--desktop", action="store_true",
                        help="Open as desktop window (web server is the default)")
    args = parser.parse_args()

    host = args.host
    port = args.port
    open_browser = args.open_browser or os.getenv("OPEN_BROWSER", "0") == "1"

    view = ft.AppView.FLET_APP if args.desktop and not open_browser else ft.AppView.WEB_BROWSER
    _DESKTOP = view == ft.AppView.FLET_APP

    # Make the workspace_dir path absolute to avoid CWD issues
    try:
        project_root = Path(__file__).resolve().parent.parent
        workspace_path = str(project_root / "workspace")
    except Exception:
        # Fallback to relative path if resolution fails
        workspace_path = "workspace"

    local_url = f"http://localhost:{port}"
    bound_url = f"http://localhost:{port}"
    print("Flet server starting (DPipe GUI Wizard)...")
    print(f"- Local: {local_url}")
    print(f"- Bound: {bound_url}")
    print("- Output files: http://localhost:8550/output/")
    print("Press Ctrl+C to stop.")

    # Add static file serving for output directory
    def setup_static_files(page: ft.Page):
        """Setup static file serving for output directory."""
        try:
            # Get the output directory path using project_location from settings
            project_location = settings.get("project_location")
            if not project_location:
                raise ValueError("project_location not found in settings. Run flet_app.py first to set it.")
            output_dir = Path(project_location) / "workspace" / "output"
            if not output_dir.exists():
                output_dir.mkdir(parents=True, exist_ok=True)
                print(f"Created output directory: {output_dir}")

            # For now, we'll print info but not mount static files
            # We'll use direct file access instead
            print(f"Output directory available: {output_dir}")

        except Exception as e:
            print(f"Failed to setup static files: {e}")

    # Create a wrapper function that includes static file setup
    def app_wrapper(page: ft.Page):
        # Setup static files first
        setup_static_files(page)
        # Then run the main app
        main(page)

    # Set up upload directory for web file uploads - use workspace/datasets as base
    upload_path = Path(__file__).parent.parent / "workspace" / "datasets"
    upload_path.mkdir(parents=True, exist_ok=True)
    
    ft.run(main=app_wrapper, host=host, port=port, view=view, assets_dir=workspace_path, upload_dir=str(upload_path))

