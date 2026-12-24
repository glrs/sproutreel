"""Sproutreel as a Mac app: it stays in the Dock while its page is open in the browser."""

from __future__ import annotations

import threading

import objc
from AppKit import (
    NSAlert,
    NSAlertSecondButtonReturn,
    NSApplication,
    NSApplicationActivationPolicyRegular,
    NSMenu,
    NSMenuItem,
    NSTerminateCancel,
    NSTerminateNow,
    NSWorkspace,
)
from Foundation import (
    NSURL,
    NSActivityUserInitiatedAllowingIdleSystemSleep,
    NSObject,
    NSProcessInfo,
)
from PyObjCTools import AppHelper

from sproutreel.gui.server import GuiServer, gui_server


class AppDelegate(NSObject):
    def initWithServer_(self, server: GuiServer) -> AppDelegate:
        self = objc.super(AppDelegate, self).init()
        self.server = server
        self.running = None  # the context that cleans up behind the server
        self.asked = False  # the page has already asked whether to quit
        return self

    def applicationDidFinishLaunching_(self, notification) -> None:
        self.showPage_(None)

    def applicationShouldHandleReopen_hasVisibleWindows_(self, app, visible) -> bool:
        """The Dock icon was clicked, or the app was opened again."""
        self.showPage_(None)
        return False

    def showPage_(self, sender) -> None:
        NSWorkspace.sharedWorkspace().openURL_(NSURL.URLWithString_(self.server.url))

    def applicationShouldTerminate_(self, app) -> int:
        job = self.server.session.job
        if self.asked or job is None or job.kind != "render":
            return NSTerminateNow
        alert = NSAlert.alloc().init()
        alert.setMessageText_("Quit Sproutreel?")
        alert.setInformativeText_("A video is being made. It will be lost if you quit now.")
        alert.addButtonWithTitle_("Keep going")
        alert.addButtonWithTitle_("Quit")
        app.activateIgnoringOtherApps_(True)
        quit_now = alert.runModal() == NSAlertSecondButtonReturn
        return NSTerminateNow if quit_now else NSTerminateCancel

    def applicationWillTerminate_(self, notification) -> None:
        # macOS ends the process after this, so nothing after the event loop would run.
        self.server.shutdown()
        self.running.__exit__(None, None, None)

    @objc.python_method
    def quit(self) -> None:
        self.asked = True
        AppHelper.callAfter(NSApplication.sharedApplication().terminate_, None)


def _menu() -> NSMenu:
    entries = NSMenu.alloc().init()
    entries.addItemWithTitle_action_keyEquivalent_("Show in Browser", "showPage:", "o")
    entries.addItem_(NSMenuItem.separatorItem())
    entries.addItemWithTitle_action_keyEquivalent_("Quit Sproutreel", "terminate:", "q")
    first = NSMenuItem.alloc().init()
    first.setSubmenu_(entries)
    bar = NSMenu.alloc().init()
    bar.addItem_(first)
    return bar


def run_app() -> None:
    app = NSApplication.sharedApplication()
    app.setActivationPolicy_(NSApplicationActivationPolicyRegular)
    app.setMainMenu_(_menu())
    # Without a window, macOS would slow the app down while it measures or makes a video.
    activity = NSProcessInfo.processInfo().beginActivityWithOptions_reason_(
        NSActivityUserInitiatedAllowingIdleSystemSleep, "Working for the page in the browser"
    )
    running = gui_server([])
    server = running.__enter__()
    delegate = AppDelegate.alloc().initWithServer_(server)
    delegate.running = running
    server.quit = delegate.quit
    app.setDelegate_(delegate)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    AppHelper.runEventLoop(installInterrupt=True)
    del activity, delegate  # macOS keeps neither alive by itself
