# SPDX-License-Identifier: GPL-3.0-or-later
"""Names and limits in one place. The product name and id come from blender_manifest.toml; nothing else spells
them out, so a rename is an edit of the manifest.

job.py and vendor.py (shared with AssetBake, see SHARED.json) read HERE, ADDON_ID, ADDON_NAME, VERSION and TMP_ENV
from this module."""
import os
import re
import tomllib

HERE = os.path.dirname(os.path.abspath(__file__))


def _manifest():
    try:
        with open(os.path.join(HERE, "blender_manifest.toml"), "rb") as fh:
            return tomllib.load(fh)
    except (OSError, tomllib.TOMLDecodeError):
        return {}


_M = _manifest()
ADDON_ID = _M.get("id", "requad_lite")
STORE_NAME = _M.get("name", "ReQuad Lite - Quad Remesher for AI Meshes (Free)")   # the long keyword name of the store listing (manifest); never shown in the UI
ADDON_NAME = "ReQuad Lite"               # the short product name: sidebar tab, panel titles, messages
VERSION = _M.get("version", "?")
_KEY = re.sub(r"[^a-z0-9_]", "_", ADDON_ID.lower())

TAB = ADDON_NAME                    # sidebar tab
ACTION = "Remesh to Quads"          # the one button; also the name of the undo step
SETTINGS = _KEY                     # bpy.types.Scene.<SETTINGS>
OPERATOR = _KEY                     # operators are bpy.ops.<OPERATOR>.*
RESULT_PROPERTY = _KEY              # custom property on every result object (JSON: numbers, source)
CLASS_PREFIX = _KEY.upper()         # Blender class names: <CLASS_PREFIX>_OT_..., <CLASS_PREFIX>_PT_...
RESULT_SUFFIXES = dict(quads="_quads", tris="_tris")       # "_tris": the triangle mesh given when quads fail
TMP_ENV = _KEY.upper() + "_TMP"     # environment variable: folder for job folders (tests)

from .pipeline import QUAD_MAX_SOURCE_TRIS          # noqa: E402  (the worker's limit: one number for both)

# The target counts FACES (quads and the triangles on thin parts together).
MIN_FACES = 5000                    # below this the quad edge is longer than most walls are thick: no clean quads
MAX_FACES = 5000                    # Lite: one fixed face count (the full version: 5,000 to 50,000)
DEFAULT_FACES = 5000
REFUSE_TRIS = QUAD_MAX_SOURCE_TRIS  # sources above this are refused before anything starts (2 million)
WARN_TRIS = 1000000                 # above this the panel says how long and how much memory

# Lite (set by tools/build_lite.py; the worker enforces the same in pipeline/run.py: lite_clamp)
LITE_FACES = 5000
FULL_URL = "https://mendbox.gumroad.com/l/requad"
LITE_LINE = ("Lite makes 5,000-face results. The full version lets you set 5,000 to 50,000 faces and switch the "
             "triangle fallback and inner-layer cleanup.")
