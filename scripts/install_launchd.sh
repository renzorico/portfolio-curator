#!/bin/zsh
# Install (or reinstall) the weekly LaunchAgent: Mondays 09:00 local time.
set -euo pipefail
ROOT="${0:A:h:h}"
LABEL="com.renzorico.portfolio-curator"
TARGET="$HOME/Library/LaunchAgents/$LABEL.plist"
TOOL_PATH="$(dirname "$(command -v gh)"):$(dirname "$(command -v node)"):$(dirname "$(command -v uvx)"):/usr/bin:/bin:/usr/sbin:/sbin"

mkdir -p "$ROOT/logs"
sed -e "s#__ROOT__#$ROOT#g" -e "s#__PATH__#$TOOL_PATH#g" \
  "$ROOT/launchd/$LABEL.plist.template" > "$TARGET"
plutil -lint "$TARGET"
launchctl bootout "gui/$(id -u)/$LABEL" 2>/dev/null || true
launchctl bootstrap "gui/$(id -u)" "$TARGET"
echo "installed $TARGET"
echo "run now:  launchctl kickstart -k gui/$(id -u)/$LABEL"
echo "remove:   launchctl bootout gui/$(id -u)/$LABEL && rm $TARGET"
