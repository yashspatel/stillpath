"""Check a clean install as a user would: no test tools, only the installed command.

Makes a clip, stabilizes it in every mode, then starts the web interface and loads the page.
"""
import re
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    command = shutil.which("video-stabilizer", path=sysconfig.get_path("scripts"))
    assert command, "the video-stabilizer command was not installed"
    with tempfile.TemporaryDirectory() as folder:
        clip = Path(folder) / "demo clip.mp4"
        subprocess.run([sys.executable, str(ROOT / "benchmarks" / "demo.py"), str(clip), "2"],
                       check=True)
        for mode in ("fast", "balanced", "quality"):
            out = clip.with_name(f"{mode}.mp4")
            subprocess.run([command, str(clip), "-m", mode, "-o", str(out)], check=True)
            assert out.stat().st_size > 10_000

        server = subprocess.Popen([command, "--no-browser"], stdout=subprocess.PIPE, text=True)
        try:
            url = re.search(r"http://\S+", server.stdout.readline())[0]
            server.stdout.readline()
            for _ in range(50):
                try:
                    page = urllib.request.urlopen(url, timeout=5).read()
                    break
                except OSError:
                    import time
                    time.sleep(0.2)
            else:
                raise AssertionError("the web interface did not start")
            assert b"Video Stabilizer" in page
            for file in re.findall(rb'(?:href|src)="([\w.]+)"', page):
                urllib.request.urlopen(f"{url}/{file.decode()}", timeout=5).read()
        finally:
            server.terminate()
            server.wait(20)
    print("clean install works")


if __name__ == "__main__":
    main()
