#!/bin/bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XPL_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
python -m pip install -e "${XPL_ROOT}"
python -m pip install "https://github.com/org2AI/worldterminal-sdk/releases/download/v0.2.0/worldterminal_sdk-0.2.0-py3-none-any.whl#sha256=2344169eee3cfcffb0f24cf7e0d60517b555cdd00cbc114879463d02318a3934"
python -c 'from worldterminal_sdk import Client; print("WorldTerminal SDK ready")'
