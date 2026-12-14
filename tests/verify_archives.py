"""Check final archive parity, extract the actual portable build, then boot it."""
from hashlib import file_digest,sha256
import json
from pathlib import Path
import os
import socket
import subprocess
import sys
import tempfile
import time
from urllib.request import build_opener, ProxyHandler
from http.client import HTTPException
from random import SystemRandom
from zipfile import ZipFile

def main(source,windows):
    for p in (source,windows):
        with p.open("rb") as f:
            print(p.name,p.stat().st_size,"bytes",file_digest(f,"sha256").hexdigest(),flush=True)
    with ZipFile(source) as s, ZipFile(windows) as w:
        manifest=json.loads(s.read("reports/release_manifest.json"))
        assert manifest["version"]=="3.2.0"
        assert set(s.namelist())==set(manifest["files"])|{"reports/release_manifest.json"}
        for name in s.namelist():
            data=s.read(name)
            assert w.read(name)==data,name
            if name in manifest["files"]:
                assert sha256(data).hexdigest()==manifest["files"][name],name
        runtime=[n for n in w.namelist() if n.startswith("runtime/")]
        assert len(runtime)==manifest["runtime_entries"]
        for name,digest in manifest["windows_only"].items():assert sha256(w.read(name)).hexdigest()==digest
        print("Shared release files:",len(s.namelist()),"runtime entries:",len(runtime),"all shared file contents matched.",flush=True)
        with tempfile.TemporaryDirectory(prefix="aq3-",dir=windows.parent/"tmp" if (windows.parent/"tmp").is_dir() else None) as temp:
            stage=Path(temp)
            w.extractall(stage)
            exe=stage/"runtime/python.exe"
            flags=getattr(subprocess,"CREATE_NO_WINDOW",0)
            def run(args):
                r=subprocess.run([str(exe),"-B","-X","utf8",*args],cwd=stage,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,creationflags=flags,timeout=480)
                if r.returncode: print(r.stdout.decode("utf8","replace")[-3500:])
                r.check_returncode()
                return r.stdout.decode("utf8","replace")
            print(run(["health_check.py"]).strip(),flush=True)
            print(run(["-m","unittest","discover","-s","tests"])[-140:].strip(),flush=True)
            # Use a free non-ephemeral port so a Windows client cannot self-connect
            # to its own dynamic source port while the server is still starting.
            for port in SystemRandom().sample(range(19000,30000),100):
                with socket.socket() as sock:
                    try:sock.bind(("127.0.0.1",port))
                    except OSError:continue
                    break
            else:raise RuntimeError("No available local verification port")
            local_http=build_opener(ProxyHandler({}))
            with (stage/"server.log").open("wb") as log:
                proc=subprocess.Popen([str(exe),"-B","tests/serve_offline.py","run","app.py","--server.address","127.0.0.1","--server.port",str(port),"--server.headless","true"],cwd=stage,stdout=log,stderr=log,creationflags=flags)
                try:
                    for _ in range(90):
                        if proc.poll() is not None:raise RuntimeError("Packaged server exited early")
                        try:
                            with local_http.open(f"http://127.0.0.1:{port}/_stcore/health",timeout=2) as response:
                                if response.read().strip()==b"ok":break
                        except (HTTPException,OSError):pass
                        time.sleep(1)
                    else:raise RuntimeError("Packaged server health response timed out")
                    if os.environ.get("AQUACAST_BROWSER_CHECK")=="1":
                        env=dict(os.environ,AQUACAST_URL=f"http://127.0.0.1:{port}",AQUACAST_OFFLINE="1")
                        with subprocess.Popen(["node",str(stage/"tests/browser.cjs")],cwd=stage,env=env,creationflags=flags,stdout=subprocess.PIPE,stderr=subprocess.STDOUT) as driver:
                            for line in driver.stdout:print(line.decode("utf8","replace").rstrip(),flush=True)
                            if driver.wait()!=0:raise RuntimeError("Offline Chrome acceptance failed; see browser output above.")
                        print("PASS all four screens from extracted Windows build with Python and browser external requests blocked.",flush=True)
                    print("PASS fresh extraction: bundled Python, regression suite, actual models and localhost HTTP health.",flush=True)
                finally:
                    proc.terminate()
                    proc.wait(timeout=20)
if __name__=="__main__":
    main(*(Path(p).resolve() for p in sys.argv[1:3]))

