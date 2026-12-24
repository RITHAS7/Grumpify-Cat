"""Run from the Grumpify-Cat repository root in WSL/Linux. No app changes."""
import argparse
import http.client
import io
import json
import os
from pathlib import Path
import socket
import statistics
import subprocess
import sys
import time
import uuid

ROOT = Path.cwd()


def serve(fd):
    sys.path.insert(0, str(ROOT))
    import torch
    import uvicorn
    from app.main import app
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

    @app.middleware("http")
    async def benchmark_headers(request, call_next):
        response = await call_next(request)
        if request.url.path == "/health":
            tr = request.app.state.translator
            response.headers["X-Blocks"] = str(len(tr.G_AB.residual_blocks))
            response.headers["X-Torch"] = str(torch.__version__)
            response.headers["X-Build"] = "CUDA" if torch.version.cuda else "CPU"
        return response

    uvicorn.run(app, fd=fd, workers=1, access_log=False, log_level="warning")


def snapshot(pid):
    status = Path(f"/proc/{pid}/status").read_text().splitlines()
    fields = {line.split(":")[0]: int(line.split()[1]) for line in status
              if line.startswith(("VmRSS:", "VmHWM:"))}
    ticks = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    return dict(rss_MiB=round(fields["VmRSS"]/1024, 2), peak_MiB=round(fields["VmHWM"]/1024, 2),
                cpu_s=(int(ticks[11])+int(ticks[12]))/os.sysconf("SC_CLK_TCK"))


def request(port, data=None, timeout=180):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        if data is None:
            conn.request("GET", "/health")
        else:
            direction, image = data
            boundary = uuid.uuid4().hex
            body = (f'--{boundary}\r\nContent-Disposition: form-data; name="direction"\r\n\r\n{direction}\r\n'
                    f'--{boundary}\r\nContent-Disposition: form-data; name="image"; filename="crop.png"\r\n'
                    'Content-Type: image/png\r\n\r\n').encode() + image + f'\r\n--{boundary}--\r\n'.encode()
            conn.request("POST", "/translate", body,
                         {"Content-Type": "multipart/form-data; boundary="+boundary})
        res = conn.getresponse()
        payload = res.read()
        if res.status != 200:
            raise RuntimeError(f"HTTP {res.status}: {payload[:300]!r}")
        return res.headers, payload
    finally:
        conn.close()


def run(args, proc, port, started):
    from PIL import Image
    while True:
        if proc.poll() is not None:
            raise RuntimeError(f"Uvicorn exited with {proc.returncode}. Check the startup messages above.")
        if time.monotonic()-started > 180:
            raise TimeoutError("Server startup exceeded 180 seconds")
        try:
            headers, body = request(port, timeout=2)
            break
        except (ConnectionError, TimeoutError, http.client.RemoteDisconnected):
            time.sleep(.1)
    info = json.loads(body)
    if info.get("device") != "cpu" or headers.get("X-Blocks") != "9":
        raise RuntimeError(f"Expected CPU and nine blocks, got {info}, blocks={headers.get('X-Blocks')}")
    report = dict(health=info, blocks=9, torch=headers["X-Torch"], build=headers["X-Build"],
                  startup_s=round(time.monotonic()-started,3), startup=snapshot(proc.pid), requests=[])
    print("Startup", report, flush=True)
    if report["build"] == "CUDA":
        print("CUDA build running on CPU. Repeat with a CPU-only wheel before deciding on Render.")
    for direction in ("A2B", "B2A"):
        with Image.open(ROOT / "frontend/examples" / (direction+"-original.png")) as im:
            crop = im.convert("RGB")
        for side, count in [(256, args.runs+1),(1024,1)]:
            buf = io.BytesIO()
            crop.resize((side, side)).save(buf, "PNG")
            for i in range(count):
                phase = "large" if side==1024 else ("warm" if i else "first")
                before = snapshot(proc.pid)
                start = time.monotonic()
                h, out = request(port, (direction, buf.getvalue()))
                dt = time.monotonic()-start
                row = snapshot(proc.pid)
                row.update(direction=direction, phase=phase, side=side, wall_s=round(dt,3),
                           cpu_s=round(row["cpu_s"]-before["cpu_s"],3))
                with Image.open(io.BytesIO(out)) as generated:
                    generated.load()
                    if generated.format != "PNG" or generated.size != (256,256) or h.get_content_type() != "image/png":
                        raise ValueError("Unexpected response format or size")
                    if all(lo==hi for lo,hi in generated.convert("RGB").getextrema()):
                        raise ValueError("Constant output image")
                report["requests"].append(row)
                print(row, flush=True)
    warm = [r for r in report["requests"] if r["phase"]=="warm"]
    peak = max(r["peak_MiB"] for r in report["requests"])
    cpu = statistics.median(r["cpu_s"] for r in warm)
    report["summary"] = dict(server_peak_MiB=peak, warm_median_wall_s=statistics.median(r["wall_s"] for r in warm),
                              warm_median_cpu_s=cpu, rough_seconds_at_0_1_cpu=round(cpu*10,2))
    args.output.write_text(json.dumps(report, indent=2)+"\n")
    print("Summary:", report["summary"])
    print("Saved", args.output)
    print("Peak is process RSS, not total container memory. CPU quota estimate is approximate.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=int, default=5, help="Warm requests per direction")
    p.add_argument("--output", type=Path, default=Path("render_benchmark.json"))
    args = p.parse_args()
    if not sys.platform.startswith("linux") or args.runs < 1:
        p.error("Use WSL/Linux and at least one warm request.")
    if args.output.suffix.lower() != ".json":
        p.error("Choose a .json output file.")
    for f in ("app/main.py", "artifacts/grumpifycat_256.pth", "frontend/examples/A2B-original.png",
              "frontend/examples/B2A-original.png"):
        if not Path(f).is_file():
            p.error("Run from the repository root. Missing "+f)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", MALLOC_ARENA_MAX="2")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0))
        port = sock.getsockname()[1]
        fd = sock.fileno()
        started = time.monotonic()
        proc = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--server", str(fd)],
                                env=env, pass_fds=(fd,))
    try:
        run(args, proc, port, started)
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


if __name__ == "__main__":
    if sys.argv[1:2] == ["--server"]:
        serve(int(sys.argv[2]))
    else:
        main()
