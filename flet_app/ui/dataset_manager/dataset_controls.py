# This file will contain helper functions for building Flet UI controls.

import flet as ft

# Constant for ExpansionTile border radius
EXPANSION_TILE_BORDER_RADIUS = 10
EXPANSION_TILE_HEADER_BG_COLOR = ft.CupertinoColors.with_opacity(0.08, ft.CupertinoColors.ACTIVE_BLUE)
EXPANSION_TILE_INSIDE_BG_COLOR = ft.Colors.TRANSPARENT
# Outline drawn around the header row (the dropdown button) while the tile is open
EXPANSION_TILE_OUTLINE_COLOR = ft.Colors.BLUE_GREY_500
EXPANSION_TILE_OUTLINE_WIDTH = 1
EXPANSION_TILE_ARROW_COLOR = ft.Colors.BLUE_GREY_400
EXPANSION_TILE_ARROW_EXPANDED_COLOR = ft.Colors.BLUE_400

def build_expansion_tile(
    title: str,
    controls: list[ft.Control],
    initially_expanded: bool = False,
):
    # The header is a bordered container holding the title and its own arrow, so the
    # outline can wrap just the dropdown button (not the expanded content below it).
    arrow = ft.Icon(
        ft.Icons.KEYBOARD_ARROW_UP if initially_expanded else ft.Icons.KEYBOARD_ARROW_DOWN,
        size=16,
        color=EXPANSION_TILE_ARROW_EXPANDED_COLOR if initially_expanded else EXPANSION_TILE_ARROW_COLOR,
    )
    header = ft.Container(
        content=ft.Row([
            ft.Text(title, size=12),
            arrow,
        ], alignment=ft.MainAxisAlignment.SPACE_BETWEEN),
        expand=True,
        padding=ft.Padding.symmetric(horizontal=8, vertical=6),
        border_radius=EXPANSION_TILE_BORDER_RADIUS,
        border=ft.Border.all(EXPANSION_TILE_OUTLINE_WIDTH, EXPANSION_TILE_OUTLINE_COLOR)
            if initially_expanded else None,
    )

    def _on_toggle(e: ft.ControlEvent):
        expanded_now = bool(e.data)
        arrow.icon = ft.Icons.KEYBOARD_ARROW_UP if expanded_now else ft.Icons.KEYBOARD_ARROW_DOWN
        arrow.color = EXPANSION_TILE_ARROW_EXPANDED_COLOR if expanded_now else EXPANSION_TILE_ARROW_COLOR
        header.border = ft.Border.all(EXPANSION_TILE_OUTLINE_WIDTH, EXPANSION_TILE_OUTLINE_COLOR) \
            if expanded_now else None
        e.control.update()

    return ft.ExpansionTile(
        title=header,
        bgcolor=EXPANSION_TILE_INSIDE_BG_COLOR,
        collapsed_bgcolor=EXPANSION_TILE_HEADER_BG_COLOR,
        tile_padding=ft.Padding.symmetric(horizontal=8, vertical=6),
        controls=[ft.Divider(height=1), ft.Column(controls, spacing=3) ,ft.Divider(height=1)], # Wrap controls in a Column
        expanded=initially_expanded,
        show_trailing_icon=False,
        collapsed_shape=ft.RoundedRectangleBorder(radius=EXPANSION_TILE_BORDER_RADIUS),
        shape=ft.RoundedRectangleBorder(radius=EXPANSION_TILE_BORDER_RADIUS),
        enable_feedback=False,
        on_change=_on_toggle,
    )