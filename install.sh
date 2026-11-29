#!/bin/bash
# Install or update Juno on a Mac. Run it again to update:
#
#   curl -fsSL https://raw.githubusercontent.com/ScriptSage1/Juno/main/install.sh | bash
#
# A file downloaded with curl is not marked as quarantined, so Gatekeeper does not block the unsigned app.
#
# To install from a file you already have (a .zip or .dmg), pass its path or a download URL:
#
#   bash install.sh ~/Downloads/Juno-1.2.3-macos-universal.dmg
#
#   JUNO_VERSION=1.2.3   install that release instead of the latest
#   JUNO_DIR=~/Apps      install there instead of /Applications (or ~/Applications when /Applications is not writable)
set -euo pipefail

REPO=ScriptSage1/Juno
[ "$(uname -s)" = Darwin ] || { echo "Juno's installer is for macOS." >&2; exit 1; }

src="${1:-}"
if [ -z "$src" ]; then
  if [ -n "${JUNO_VERSION:-}" ]; then
    api="https://api.github.com/repos/$REPO/releases/tags/v${JUNO_VERSION#v}"
  else
    api="https://api.github.com/repos/$REPO/releases/latest"
  fi
  auth=()
  [ -z "${GITHUB_TOKEN:-}" ] || auth=(-H "Authorization: Bearer $GITHUB_TOKEN")

  echo "Looking for the Juno release..."
  release="$(curl -fsSL ${auth[@]+"${auth[@]}"} "$api")" || { echo "Could not read $api" >&2; exit 1; }
  url="$(printf '%s' "$release" | grep -o '"browser_download_url": *"[^"]*macos-universal\.zip"' | head -n 1 | sed 's/.*: *"\(.*\)"/\1/')"
  [ -n "$url" ] || { echo "That release has no Mac download." >&2; exit 1; }
  version="$(basename "$url" | sed 's/^Juno-\(.*\)-macos-universal\.zip$/\1/')"
else
  version="$(basename "$src" | sed -n 's/^Juno-\(.*\)-macos-universal\..*$/\1/p')"
  version="${version:-local}"
fi

if [ -n "${JUNO_DIR:-}" ]; then dir="$JUNO_DIR"
elif [ -w /Applications ]; then dir=/Applications
else dir="$HOME/Applications"; fi
mkdir -p "$dir"
dest="$dir/Juno.app"

if [ -d "$dest" ]; then
  have="$(defaults read "$dest/Contents/Info" CFBundleShortVersionString 2>/dev/null || echo unknown)"
  echo "Installed: Juno $have. Latest: Juno $version."
fi

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
case "$src" in
  http://*|https://*) echo "Downloading Juno $version..."; curl -fL --progress-bar -o "$tmp/$(basename "$src")" "$src"; src="$tmp/$(basename "$src")" ;;
  "") echo "Downloading Juno $version (a few hundred MB)..."; curl -fL --progress-bar -o "$tmp/Juno.zip" "$url"; src="$tmp/Juno.zip" ;;
  *) [ -f "$src" ] || { echo "No such file: $src" >&2; exit 1; } ;;
esac
case "$src" in
  *.dmg)
    mnt="$tmp/mnt"; mkdir -p "$mnt"
    hdiutil attach "$src" -nobrowse -readonly -mountpoint "$mnt" >/dev/null
    app="$(find "$mnt" -maxdepth 2 -name Juno.app | head -n 1)"
    [ -n "$app" ] || { hdiutil detach "$mnt" >/dev/null; echo "The disk image does not hold Juno.app." >&2; exit 1; }
    ditto "$app" "$tmp/Juno.app"
    hdiutil detach "$mnt" >/dev/null ;;
  *) ditto -x -k "$src" "$tmp" ;;
esac
[ -d "$tmp/Juno.app" ] || { echo "The download does not hold Juno.app." >&2; exit 1; }

if pgrep -f "$dest/Contents/Resources/" >/dev/null 2>&1; then
  echo "Closing the running Juno..."
  pkill -f "$dest/Contents/Resources/" || true
  sleep 2
fi

rm -rf "$dest"
mv "$tmp/Juno.app" "$dest"
xattr -cr "$dest"
codesign --verify --deep "$dest" 2>/dev/null || codesign --force --deep -s - "$dest"

echo "Installed Juno $version in $dir."
open "$dest"
