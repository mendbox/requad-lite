# SPDX-License-Identifier: GPL-3.0-or-later
"""Report a bug / What's new buttons: open this add-on's page on mendboxstudio.com. Copy this file into other add-ons and change SLUG."""
import platform
import urllib.parse

import bpy

SLUG = "requad"
BASE = "https://mendboxstudio.com/addons/"


def _addon_version():
    import os
    import re
    try:
        with open(os.path.join(os.path.dirname(__file__), "blender_manifest.toml"), encoding="utf-8") as f:
            return re.search(r'^version\s*=\s*"([^"]+)"', f.read(), re.M).group(1)
    except (OSError, AttributeError):
        return ""


def url(tab):
    q = {}
    if tab == "issues":  # no personal data: only versions and the system name
        q.update(v=_addon_version(), blender=bpy.app.version_string,
                 os="%s %s" % ({"Darwin": "macOS"}.get(platform.system(), platform.system()), platform.machine()))
    return BASE + SLUG + ("?" + urllib.parse.urlencode(q) if q else "") + "#" + tab


def draw(layout):
    row = layout.row(align=True)
    row.operator("wm.url_open", text="Report a bug", icon="URL").url = url("issues")
    row.operator("wm.url_open", text="What's new", icon="INFO").url = url("changelog")


def below(panel_draw):
    """Decorator for a panel's draw: the buttons go under it, also when it returns early."""
    def wrapped(self, context):
        panel_draw(self, context)
        draw(self.layout)
    return wrapped
