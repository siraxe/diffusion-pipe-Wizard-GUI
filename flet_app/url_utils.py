"""Flet 1.x helper: replacement for the removed `Page.launch_url` method."""

import asyncio

import flet as ft


def launch_url(url: str) -> None:
    """Open ``url`` with the platform default handler / in-app web view.

    Drop-in replacement for ``page.launch_url(url)`` removed in flet 1.0.
    Must be called from within a session/event context (e.g. an event
    handler), where ``ft.UrlLauncher()`` auto-registers with the current page.
    """
    coro = ft.UrlLauncher().launch_url(url)
    try:
        asyncio.get_running_loop().create_task(coro)
    except RuntimeError:  # no running loop (e.g. module import time)
        coro.close()