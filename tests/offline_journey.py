"""Run the normal Streamlit flow while denying non-loopback network connections."""
import os
from pathlib import Path
import runpy
import socket
import sys
from unittest.mock import patch

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
os.environ["STREAMLIT_BROWSER_GATHER_USAGE_STATS"]="false"
original=socket.socket.connect
def local_only(sock,address):
    if isinstance(address,tuple) and address[0] not in ("127.0.0.1","::1","localhost"):
        raise OSError("External connection unavailable during the offline release test")
    return original(sock,address)
with patch.object(socket.socket,"connect",local_only):
    runpy.run_path(str(root/"tests/check_journey.py"),run_name="__main__")
print("PASS: four-screen workflow, exports, all providers and languages with external Python connections blocked.")

