# Building VRC Atlas Reanimator

## 1. Prerequisites

- Windows 10/11 (primary target; the app also runs on macOS/Linux since PySide6 is cross-platform)
- Python 3.11 or newer, on PATH

## 2. Set up the environment

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## 3. Run from source (for development)

```
python -m atlas_animator.main
```

## 4. Run the automated tests

```
pytest tests/
```

## 5. Build a standalone VRCAtlasReanimator.exe

Quick option: double-click `build_exe.bat` in this folder. It creates the
venv if needed, installs dependencies, and runs PyInstaller for you. Make
sure `VRCAtlasReanimator.exe` is fully closed first.

Manual option:

```
pyinstaller VRCAtlasReanimator.spec
```

Output goes to `dist/VRCAtlasReanimator.exe` -- a single self-contained file
(~65 MB, bundles Python + PySide6/Qt + numpy + Pillow). Nothing else needs
to ship alongside it; it's portable, just copy the one file. The tradeoff
is a slightly slower cold start each launch, since PyInstaller unpacks
itself to a temp directory every time -- confirmed acceptable in practice
(a second or two).

If you'd rather have a faster-starting folder build instead, split the
spec's `EXE(...)` call into `EXE(..., exclude_binaries=True)` followed by a
`COLLECT(exe, a.binaries, a.zipfiles, a.datas, name='VRCAtlasReanimator')` step;
output then goes to `dist/VRCAtlasReanimator/VRCAtlasReanimator.exe` and you ship the
whole `dist/VRCAtlasReanimator/` folder.

### Troubleshooting

- **`PermissionError: [WinError 5] Access is denied: 'dist\VRCAtlasReanimator.exe'`**:
  the previous build of the exe is still running (Windows locks a running
  executable's file). Close VRCAtlasReanimator.exe completely -- check the
  taskbar/Task Manager, not just the window -- then rebuild.
- **"Failed to execute script" / blank window on launch**: run the built
  exe from a terminal (`dist\VRCAtlasReanimator\VRCAtlasReanimator.exe`) instead of
  double-clicking, so you can see the traceback. This is almost always a
  PySide6 plugin path issue; PyInstaller's PySide6 hook normally handles it
  automatically, but if not, add `--collect-all PySide6` to the build.
- **Antivirus flags the exe, or Windows SmartScreen blocks it on
  launch ("Windows protected your PC")**: expected for any unsigned exe --
  a common PyInstaller false positive on the antivirus side, and just
  Windows being cautious about an executable with no publisher signature
  on the SmartScreen side. A paid code-signing certificate resolves both
  for distribution; short of that, the only fix is telling users to click
  "More info" > "Run anyway" the first time (already noted in README.md).
- **App works from source but not from the built exe**: check that
  `numpy`/`Pillow` wheels were installed as platform wheels (not pure
  source builds without compiled extensions) in the venv used to build --
  PyInstaller bundles whatever's importable in that environment.

## 6. Application icon and version info

Already wired up: `assets/icon.ico` is the app icon (regenerate/tweak it
with `assets/make_icon.py`, a small Pillow script), and `version_info.txt`
supplies the Windows version resource (company/product/file version --
shown in File Explorer's Properties > Details tab). Both are referenced
from `VRCAtlasReanimator.spec`'s `EXE(...)` call; rebuild after changing
either.
