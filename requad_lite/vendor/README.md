# Bundled compiled module: im_remesh 0.1.2

`<platform>/<python tag>/im_remesh/` is the unpacked wheel of `im_remesh`, Mendbox Studio's own Python binding of
the Instant Meshes remeshing core (serial build, no TBB, same result on every platform). It is used only by the
background worker, for the Quad-dominant mode.

- Our binding: GPL-3.0-or-later (the extension's `LICENSE`).
- Third-party code inside the binary and its licences: `THIRD_PARTY.md`, texts in `licenses/`.
- Corresponding Source (GPL-3.0 section 6(d)): https://github.com/mendbox/im-remesh , tag `v0.1.2-win` (the same
  code as `v0.1.2` plus the Windows build script `ci/build_windows.ps1`; Linux and macOS scripts are in `ci/` too).
  Source tarball of the code: release https://github.com/mendbox/im-remesh/releases/tag/v0.1.2 , file
  `im-remesh-0.1.2-source.tar.gz` (sha256 bdf2dea7b4eb7c87cf87ec198fc9c586afb2708b523b350a26f217c66f53642d);
  Windows wheels: release https://github.com/mendbox/im-remesh/releases/tag/v0.1.2-win . It holds our files, the third-party
  sources at the commits listed in `THIRD_PARTY.md` and the one patch applied to them. Questions:
  support@mendboxstudio.com.

Builds in this folder, each for Python 3.11 (`cp311`) and for Python 3.12 and newer (`abi3`):

- `macos_arm64`: macOS, Apple Silicon.
- `macos_x64`: macOS, Intel (cross-built on Apple Silicon; same result as the other builds under Rosetta; run natively on an Intel Mac in Blender 4.2.23 and 4.5.14). macOS (Apple Silicon and Intel), Windows (x86-64) and Linux (x86-64). Intel Mac: Blender 4.2–4.5 (Blender 5.x has no Intel Mac build).
- `linux_x64`: Linux x86-64 (manylinux_2_28).
- `windows_x64`: Windows x86-64 (MSVC 19.44, the C runtime linked statically: the module needs only
  `python3x.dll` and `KERNEL32.dll`). Built with `ci/build_windows.ps1` of the source repository.
