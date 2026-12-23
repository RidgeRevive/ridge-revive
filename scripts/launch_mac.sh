#!/bin/bash
# Run from the local checkout, including on Macs with hidden Qt plugins.
set -eu
cd "$(dirname "$0")/.."
python_bin="${VIRTUAL_ENV:-$PWD/.venv}/bin/python"
if [ ! -x "$python_bin" ]; then
    echo "Activate the RidgeRevive virtual environment first." >&2
    exit 1
fi
plugins=$("$python_bin" -c 'from PySide6.QtCore import QLibraryInfo;print(QLibraryInfo.path(QLibraryInfo.PluginsPath))')
work=$(mktemp -d)
trap 'rm -f "$work/platforms/libqcocoa.dylib" "$work/imageformats/libqjpeg.dylib"; rmdir "$work/platforms" "$work/imageformats" "$work"' EXIT
mkdir "$work/platforms" "$work/imageformats"
cat "$plugins/platforms/libqcocoa.dylib" > "$work/platforms/libqcocoa.dylib"
if [ -f "$plugins/imageformats/libqjpeg.dylib" ]; then
    cat "$plugins/imageformats/libqjpeg.dylib" > "$work/imageformats/libqjpeg.dylib"
fi
QT_PLUGIN_PATH="$work" "$python_bin" -m src.app
