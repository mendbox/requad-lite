# ReQuad Lite - Quad Remesher for AI Meshes (free Blender add-on for Meshy, Tripo, Hunyuan3D, TRELLIS models)

[![Blender 4.2+](https://img.shields.io/badge/Blender-4.2%2B-orange)](https://github.com/mendbox/requad-lite/releases/latest)
[![License: GPL-3.0-or-later](https://img.shields.io/badge/license-GPL--3.0--or--later-blue)](LICENSE)
[![Latest release](https://img.shields.io/github/v/release/mendbox/requad-lite)](https://github.com/mendbox/requad-lite/releases/latest)

![ReQuad: AI-generated mesh to a clean quad mesh in Blender](docs/media/requad-cover.jpg)

ReQuad Lite is a free, open-source Blender add-on that turns a dense AI-generated mesh (Meshy, Tripo, Hunyuan3D, Rodin, TRELLIS) into a clean quad mesh with one button. It builds 5,000 faces: quads where the model is thick enough, triangles on thin parts, in one welded mesh. The remesh runs in a background Blender process, so the viewport stays usable, and your original is never changed. For Blender 4.2 LTS, 4.5 LTS and 5.x.

**Works on Windows, macOS and Linux.**

[Download the latest release](https://github.com/mendbox/requad-lite/releases/latest)

**Get the full ReQuad: any face count from 5,000 to 50,000, and switches for the triangle fallback and inner-layer cleanup → [Gumroad](https://mendbox.gumroad.com/l/requad)**

## What Lite does

### One click

![Blender quad remesh in one click: Remesh to Quads turns a dense AI model into a clean quad mesh](docs/media/requad-oneclick.webp)
*Select the model, press Remesh to Quads. A new object named after the source with "_quads" added appears next to the original. (The animations show the full version's panel; Lite has the same button with the face count fixed at 5,000.)*

### Thin parts stay clean

![Blender quad remesher keeps thin parts as triangles so the mesh stays closed](docs/media/requad-thin.webp)
*Where a wall is thinner than about one quad edge, a quad mesh would tear. ReQuad keeps those parts as triangles and builds quads everywhere else.*

### Shape stays true

![Blender remesh result measured against the source: shape deviation report](docs/media/requad-quality.webp)
*Every result is measured against the source. The Result box shows faces, quad share, shape deviation and time.*

### Blender keeps working

![Blender background remesh with progress bar and Cancel button](docs/media/requad-background.webp)
*The remesh runs in a second Blender in the background. Progress bar and Cancel in the panel; one Cmd/Ctrl+Z removes the result.*

### Honest fallback

![Blender remesh fallback: a triangle mesh with the same face count and the reason in plain words](docs/media/requad-fallback.webp)
*When a model cannot take clean quads (mostly thin sheets), you get a triangle mesh with the same face count and the reason in plain words.*

## Lite vs Full

| Feature | Lite (free) | Full (paid) |
|---|:---:|:---:|
| One-click Remesh to Quads, background job, Cancel, undo | yes | yes |
| Quads on thick parts, triangles on thin parts, one welded mesh | yes | yes |
| Shape check and report | yes | yes |
| Face count | 5,000 | 5,000 to 50,000 |
| Triangle fallback when quads fail | always on | on or off |
| Skip hidden inner layers of AI meshes | always on | on or off |
| Windows, macOS (Apple Silicon and Intel), Linux | yes | yes |

![Blender quad remesher face count from 5,000 to 50,000 faces (full version)](docs/media/requad-faces.webp)
*The full version: pick the face count from 5,000 to 50,000.*

## Install (Blender 4.2 and newer)

1. Download `requad_lite-1.0.0.zip` from [Releases](https://github.com/mendbox/requad-lite/releases/latest). **Do not unzip it.** Safari on macOS unzips downloads automatically: turn off "Open safe files after downloading" in Safari settings, or use another browser.
2. **Edit > Preferences > Get Extensions**, arrow menu at the top right, **Install from Disk**, pick the zip.
3. Select your mesh in Object Mode, press `N`, open the **ReQuad Lite** tab, press **Remesh to Quads**.

Lite and the full ReQuad can be installed at the same time: they have their own tabs and settings.

## Platforms

Works on Windows, macOS and Linux. The compiled quad remesher inside (our binding of Instant Meshes, see `requad_lite/vendor/THIRD_PARTY.md`) ships for macOS Apple Silicon, macOS Intel (Blender 4.2 to 4.5), Windows x86-64 and Linux x86-64. Tested headless on Blender 4.2, 4.5 and 5.2 on macOS, Windows and Linux. Offline: no internet, no other software, no graphics card needed.

## What it does NOT do

- No UVs and no materials: the result is a plain mesh.
- Sharp edges are not preserved; it is not for hard-surface or CAD shapes.
- One active mesh object at a time. Sources over 2 million triangles are refused.

## License

GPL-3.0-or-later. Third-party licences of the compiled remesher: `requad_lite/vendor/licenses/`.

## Support

support@mendboxstudio.com. Update notices and new add-ons by email: https://mendboxstudio.com/updates

---

**Want any face count up to 50,000? Get the full ReQuad → [Gumroad](https://mendbox.gumroad.com/l/requad)**
