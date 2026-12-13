"""Use the real Streamlit entry point with external Python network calls disabled."""
import ipaddress
import os
import runpy
import sys

def deny_external(event,args):
    if event not in ("socket.connect","socket.getaddrinfo"):return
    target=args[1] if event=="socket.connect" else args[0]
    host=target[0] if isinstance(target,tuple) else target
    if host in (None,"localhost"):return
    try:local=ipaddress.ip_address(host).is_loopback
    except (ValueError,TypeError):local=False
    if not local:raise OSError("Offline acceptance test disabled external network")

sys.addaudithook(deny_external)
sys.path.insert(0,os.getcwd())
sys.argv=["streamlit",*sys.argv[1:]]
runpy.run_module("streamlit",run_name="__main__")

