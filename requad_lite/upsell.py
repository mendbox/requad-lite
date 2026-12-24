# SPDX-License-Identifier: GPL-3.0-or-later
"""Locked buttons for the features of the full version. A click opens a popup with the offer. Nothing pops up
by itself and nothing is sent anywhere. Made from quadfix/tools/lite_upsell.py."""
import datetime

from bpy.props import StringProperty
from bpy.types import Operator

STORE_URL = "https://superhivemarket.com/products/requad"
COUPON = "RQLITE50"   # before a release: create it on Superhive (ReQuad only, no use limit, expires February 2)
OFFER_ENDS = datetime.date(2027, 2, 1)            # the offer hides itself from this day on


def offer_open(today=None):
    return (today or datetime.date.today()) < OFFER_ENDS


def popup_lines(feature, today=None):
    lines = [f"{feature} is in the full version."] if feature else ["Get the full version of ReQuad."]
    if offer_open(today):
        lines.append("50% off on Superhive through January 31, 2027.")
        lines.append(f"Coupon code: {COUPON}")
    lines.append("If you like the full version, please leave")
    lines.append("an honest review on Superhive.")
    return lines


class QRLITE_OT_copy_coupon(Operator):
    bl_idname = "requad_lite.copy_coupon"
    bl_label = "Copy Coupon Code"
    bl_description = "Copy the coupon code to the clipboard"
    bl_options = {"INTERNAL"}

    def execute(self, context):
        context.window_manager.clipboard = COUPON
        self.report({"INFO"}, f"Copied {COUPON}")
        return {"FINISHED"}


class QRLITE_OT_full_only(Operator):
    bl_idname = "requad_lite.full_only"
    bl_label = "Full Version Feature"
    bl_description = "This feature is in the full version of ReQuad"
    bl_options = {"INTERNAL"}

    feature: StringProperty(options={"HIDDEN", "SKIP_SAVE"})

    def invoke(self, context, event):
        return context.window_manager.invoke_popup(self, width=400)

    def draw(self, context):
        col = self.layout.column(align=True)
        for line in popup_lines(self.feature):
            if line.startswith("If you like"):
                col.separator()
            col.label(text=line)
        col.separator()
        if offer_open():
            col.operator(QRLITE_OT_copy_coupon.bl_idname, icon="COPYDOWN")
        col.operator("wm.url_open", text="Get ReQuad on Superhive", icon="URL").url = STORE_URL

    def execute(self, context):
        return {"FINISHED"}


def draw_locked(layout, title, icon, features):
    box = layout.box()
    box.label(text=title, icon=icon)
    col = box.column(align=True)
    for f in features:                            # depress = blue: it must look clickable, but not like the others
        col.operator(QRLITE_OT_full_only.bl_idname, text=f, icon="LOCKED", depress=True).feature = f


def draw_full(layout):
    text = "Full version: 50% off" if offer_open() else "Get the full version"
    layout.operator(QRLITE_OT_full_only.bl_idname, text=text, icon="URL", depress=True).feature = ""


classes = (QRLITE_OT_copy_coupon, QRLITE_OT_full_only)
