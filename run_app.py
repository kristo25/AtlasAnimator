"""Entry point used for both PyInstaller and direct launches.

atlas_animator/main.py lives inside the atlas_animator *package* and its
modules use relative imports internally (e.g. ``from .ui.main_window import
MainWindow``). Python only resolves those when the package has been
imported normally -- running main.py directly as a script (which is what
PyInstaller's Analysis(['atlas_animator/main.py']) effectively did) executes
it with no parent package context, so every relative import inside it fails
with "attempted relative import with no known parent package".

This tiny wrapper sits outside the package and imports it properly instead,
which gives Python the package context it needs. Both PyInstaller and
`python run_app.py` should point here rather than at atlas_animator/main.py
directly. (`python -m atlas_animator.main` also works correctly on its own,
since `-m` imports the module as part of its package too -- this wrapper
exists specifically because PyInstaller needs a plain script path.)
"""
import sys

from atlas_animator.main import main

if __name__ == "__main__":
    sys.exit(main())
