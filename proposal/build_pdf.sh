#!/bin/sh
# Rebuilds the pipeline diagram and the proposal PDF from proposal.html.
# Usage: sh proposal/build_pdf.sh   (set CHROME=/path/to/chrome if it is not found)
set -e
cd "$(dirname "$0")"
(cd ../docs && python3 make_diagram.py)

if [ -z "$CHROME" ]; then
  for c in "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" \
           google-chrome chromium chromium-browser; do
    if command -v "$c" >/dev/null 2>&1 || [ -x "$c" ]; then CHROME="$c"; break; fi
  done
fi
[ -n "$CHROME" ] || { echo "Chrome not found, set CHROME=/path/to/chrome" >&2; exit 1; }

"$CHROME" --headless --disable-gpu --no-pdf-header-footer \
  --print-to-pdf=AIE3005_project_proposal.pdf proposal.html
