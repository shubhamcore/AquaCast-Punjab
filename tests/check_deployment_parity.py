"""Compare the release's runtime inputs with a specified Git checkout and commit."""
import json
from pathlib import Path
import subprocess
import sys

def check(repository,revision):
    root=Path(__file__).resolve().parents[1]
    files=[root/"app.py",root/"requirements.txt",root/".streamlit/config.toml"]
    for folder in ("src","pages","models","data"):
        files.extend(p for p in (root/folder).rglob("*") if p.is_file() and "__pycache__" not in p.parts and p.suffix!=".pyc")
    files.extend(root/"reports"/n for n in ("station_evaluation.json","station_sources.json","adaptive.json","external_validation.json","seasonal_intervals.json","external_pairs.csv","external_source.json","replay_attribution.json"))
    head=subprocess.check_output(["git","-C",str(repository),"rev-parse",revision],text=True).strip()
    for p in files:
        name=p.relative_to(root).as_posix()
        expected=subprocess.check_output(["git","-C",str(repository),"show",head+":"+name])
        actual=p.read_bytes()
        if p.suffix in (".py",".toml",".txt",".json"):
            expected=expected.replace(b"\r\n",b"\n")
            actual=actual.replace(b"\r\n",b"\n")
        if actual!=expected:raise ValueError("Deployment differs: "+name)
    report=dict(commit=head,checked_files=len(files),mismatches=[],text_line_endings_normalized=["py","toml","txt","json"])
    (root/"reports/deployment_parity.json").write_text(json.dumps(report,indent=2))
    print("Matched",len(files),"runtime inputs with commit",head)

if __name__=="__main__":check(Path(sys.argv[1]),sys.argv[2] if len(sys.argv)>2 else "HEAD")

