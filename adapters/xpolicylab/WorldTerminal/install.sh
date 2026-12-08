#!/bin/bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XPL_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
python -m pip install -e "${XPL_ROOT}"
python -m pip install "https://github.com/org2AI/worldterminal-sdk/releases/download/v0.2.1/worldterminal_sdk-0.2.1-py3-none-any.whl#sha256=72a7872e19bd02c4f2cb2935bf586e456173558b00bedab4368fc270bb889566"
python -c 'from worldterminal_sdk import Client; print("WorldTerminal SDK ready")'
