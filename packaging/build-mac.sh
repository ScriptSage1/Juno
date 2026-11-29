#!/bin/bash
# Build Juno for macOS: a universal Juno.app (Apple Silicon and Intel), ad-hoc signed, as .dmg and .zip.
#
#   packaging/build-mac.sh build              build this Mac's CPU into $OUT/dist-<arch>/Juno (run it on an arm64 Mac and
#                                             on an Intel Mac: the Python wheels Juno needs are not universal)
#   packaging/build-mac.sh assemble [VERSION] join every $OUT/dist-<arch> into Juno.app, sign it, make the .dmg and .zip
#
# JUNO_VERSION (for example 1.2.3, from a v1.2.3 tag) is written into juno/__init__.py for the build, then put back.
# Output folder: $JUNO_BUILD_DIR, by default <repository>/build/mac (ignored by git).
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${JUNO_BUILD_DIR:-$REPO/build/mac}"
PYTHON="${PYTHON:-python3}"
PYINSTALLER=pyinstaller==6.22.3  # the version build.cmd pins

version_in_source() { sed -n "s/^__version__ = '\(.*\)'/\1/p" "$REPO/juno/__init__.py"; }

stamp_version() {
  [ -n "${JUNO_VERSION:-}" ] || return 0
  cp "$REPO/juno/__init__.py" "$OUT/__init__.py.orig"
  trap 'cp "$OUT/__init__.py.orig" "$REPO/juno/__init__.py"' EXIT
  sed -i '' "s/^__version__ = .*/__version__ = '$JUNO_VERSION'/" "$REPO/juno/__init__.py"
}

build() {
  local arch; arch="$(uname -m)"
  mkdir -p "$OUT"
  stamp_version
  if [ ! -x "$OUT/venv-$arch/bin/python" ]; then "$PYTHON" -m venv "$OUT/venv-$arch"; fi
  "$OUT/venv-$arch/bin/python" -m pip install --disable-pip-version-check -q -r "$REPO/requirements.txt" "$PYINSTALLER"
  rm -rf "$OUT/dist-$arch"
  "$OUT/venv-$arch/bin/python" -m PyInstaller --noconfirm --clean --log-level WARN \
    --distpath "$OUT/dist-$arch" --workpath "$OUT/work-$arch" "$REPO/packaging/juno.spec"
  "$OUT/venv-$arch/bin/python" "$REPO/packaging/bundle_models.py" "$OUT/dist-$arch/Juno" "$OUT/cache"
  echo "Built $OUT/dist-$arch/Juno"
}

make_icon() {  # Juno.icns from the 256 px logo (the larger sizes are scaled up)
  local set="$OUT/Juno.iconset" src="$REPO/juno/assets/juno.png"
  rm -rf "$set"; mkdir -p "$set"
  for size in 16 32 128 256 512; do
    sips -z $size $size "$src" --out "$set/icon_${size}x${size}.png" >/dev/null
    sips -z $((size * 2)) $((size * 2)) "$src" --out "$set/icon_${size}x${size}@2x.png" >/dev/null
  done
  iconutil -c icns "$set" -o "$1"
}

assemble() {
  local version="${1:-${JUNO_VERSION:-$(version_in_source)}}"
  local app="$OUT/Juno.app" res="$OUT/Juno.app/Contents/Resources" first=1 found=0
  rm -rf "$app"
  mkdir -p "$app/Contents/MacOS" "$res"

  # Each CPU keeps its own build (Resources/<arch>/Juno); the search model is the same file in both, so it is kept once.
  for arch in arm64 x86_64; do
    [ -d "$OUT/dist-$arch/Juno" ] || continue
    found=$((found + 1))
    mkdir -p "$res/$arch"
    ditto "$OUT/dist-$arch/Juno" "$res/$arch/Juno"
    if [ $first = 1 ]; then mv "$res/$arch/Juno/models" "$res/models"; first=0; else rm -rf "$res/$arch/Juno/models"; fi
    ln -s ../../models "$res/$arch/Juno/models"
  done
  [ $found -gt 0 ] || { echo "No $OUT/dist-<arch> folder: run '$0 build' first" >&2; exit 1; }
  [ $found -eq 2 ] || echo "Warning: only one CPU was built, so this Juno.app runs on that kind of Mac only" >&2

  cp "$REPO/THIRD-PARTY-NOTICES.md" "$res/"
  make_icon "$res/Juno.icns"

  cat > "$app/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key><string>Juno</string>
  <key>CFBundleDisplayName</key><string>Juno</string>
  <key>CFBundleIdentifier</key><string>com.juno.desktop</string>
  <key>CFBundleExecutable</key><string>Juno</string>
  <key>CFBundleIconFile</key><string>Juno</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>$version</string>
  <key>CFBundleVersion</key><string>$version</string>
  <key>LSMinimumSystemVersion</key><string>12.0</string>
  <key>LSUIElement</key><true/>
  <key>NSHighResolutionCapable</key><true/>
  <key>NSHumanReadableCopyright</key><string>Juno contributors</string>
</dict>
</plist>
PLIST

  # The program PyInstaller built is not the bundle's main executable: this launcher starts the build for the CPU the
  # Mac has, so one app runs natively on both. It tells Juno where the app is, for start at sign-in.
  cat > "$app/Contents/MacOS/Juno" <<'LAUNCHER'
#!/bin/bash
here="$(cd "$(dirname "$0")/.." && pwd)"
if [ "$(sysctl -n hw.optional.arm64 2>/dev/null)" = 1 ]; then order="arm64 x86_64"; else order="x86_64 arm64"; fi
for arch in $order; do
  if [ -x "$here/Resources/$arch/Juno/Juno" ]; then
    export JUNO_APP_LAUNCHER="$here/MacOS/Juno"
    exec "$here/Resources/$arch/Juno/Juno" "$@"
  fi
done
echo "Juno: no build for this Mac inside the app" >&2
exit 1
LAUNCHER
  chmod +x "$app/Contents/MacOS/Juno"

  # Ad-hoc signature: Apple Silicon refuses to run code that has none. It is not a developer identity, so Gatekeeper
  # still asks once on a downloaded copy (see the README).
  codesign --force --deep -s - "$app"
  codesign --verify --deep --strict "$app"

  local name="Juno-$version-macos-universal" stage="$OUT/dmg-stage"
  rm -rf "$stage" "$OUT/$name.dmg" "$OUT/$name.zip"
  mkdir -p "$stage"
  ditto "$app" "$stage/Juno.app"
  ln -s /Applications "$stage/Applications"
  hdiutil create -quiet -volname Juno -srcfolder "$stage" -ov -format UDZO "$OUT/$name.dmg"
  ditto -c -k --keepParent "$app" "$OUT/$name.zip"
  rm -rf "$stage"

  # A folder to hand to a teammate: double-click the .command to install, or to update after dropping a newer zip in.
  local kit="$OUT/Juno-Mac"
  rm -rf "$kit"
  mkdir -p "$kit"
  ln "$OUT/$name.zip" "$kit/$name.zip" 2>/dev/null || cp "$OUT/$name.zip" "$kit/$name.zip"
  cp "$REPO/install.sh" "$kit/install.sh"
  cat > "$kit/Install or Update Juno.command" <<'CMD'
#!/bin/bash
# Installs Juno from the newest Juno-*-macos-universal.zip next to this file. To update, put the new zip here and run it again.
cd "$(dirname "$0")"
zip="$(ls -t Juno-*-macos-universal.zip 2>/dev/null | head -n 1)"
if [ -z "$zip" ]; then echo "No Juno-*-macos-universal.zip next to this file."; read -r -p "Press Return to close." _; exit 1; fi
xattr -cr . 2>/dev/null
bash ./install.sh "$zip"
read -r -p "Done. Press Return to close." _
CMD
  chmod +x "$kit/Install or Update Juno.command" "$kit/install.sh"
  echo "Built $OUT/$name.dmg, $OUT/$name.zip and the folder $kit"
}

case "${1:-}" in
  build) build ;;
  assemble) shift; assemble "$@" ;;
  *) sed -n '2,9p' "$0"; exit 2 ;;
esac
