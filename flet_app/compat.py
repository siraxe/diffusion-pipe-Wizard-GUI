"""flet 0.28 -> 1.x compatibility shims.

Imported first by the app entry point; patches must land before any UI build.
"""

import flet as ft
from flet.controls.base_control import BaseControl

# flet 1.x: `BaseControl.page` raises RuntimeError when the control is not
# attached to a page. flet 0.28 returned None, and the app uses the
# `if ctl.page:` truthiness idiom in ~900 places. Restore the old behavior.
# 0.28 also allowed `ctl.page = X` (PopupDialogBase does this in __init__),
# so keep an override slot the setter fills.
def _page_or_none(self):
    override = self.__dict__.get("_page_override")
    if override is not None:
        return override
    from flet.controls.page import Page

    parent = self
    while parent:
        if isinstance(parent, Page):
            return parent
        parent = parent.parent
    return None


def _page_set(self, value):
    self.__dict__["_page_override"] = value


BaseControl.page = property(_page_or_none, _page_set)

# flet 1.0 deprecations (border_color & friends on TextField/Dropdown) are
# still accepted until 1.3; keep them out of the app log.
import warnings

warnings.filterwarnings("ignore", message=r".*deprecated since version 1\.0\.0.*")

# ---------------------------------------------------------------------------
# Bottom popups (SnackBars)
# ---------------------------------------------------------------------------
# flet 1.x renders SnackBars as popups at the bottom of the page. The app
# shows one for nearly every action (file saved, errors, ...), which is noisy.
# Drop all of them globally. Set ENABLE_SNACKBARS = True to restore them.
ENABLE_SNACKBARS = False

if not ENABLE_SNACKBARS:
    from flet.controls.base_page import BasePage

    _original_show_dialog = BasePage.show_dialog

    def _show_dialog_without_snackbars(self, dialog):
        if isinstance(dialog, ft.SnackBar):
            return
        _original_show_dialog(self, dialog)

    BasePage.show_dialog = _show_dialog_without_snackbars