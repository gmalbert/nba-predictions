"""Fetch the pinned WebAssembly runtime needed for interactive page calculations."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
from html.parser import HTMLParser
import importlib.metadata
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
from urllib.error import URLError
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parent.parent / "public/runtime"
VERSION = "0.29.4"
PLOTLY = "6.9.0"
PACKAGES = ["pandas", "scipy", "tzdata", "jinja2", "narwhals", "packaging", "pyarrow", "protobuf",
            "pillow", "altair", "click", "requests", "typing-extensions", "starlette", "anyio", "sniffio", "h11"]
WHEELS = {
    "plotly": PLOTLY,
    "streamlit": "1.61.1",
    "toml": "0.10.2",
    "blinker": "1.9.0",
    "pydeck": "0.9.1",
    "tenacity": "9.1.2",
    "itsdangerous": "2.2.0",
    "uvicorn": "0.35.0",
    "python_multipart": "0.0.20",
    "websockets": "15.0.1",
}
CDNS = [f"https://{host}/pyodide/v{VERSION}/full/" for host in ("cdn.jsdelivr.net", "fastly.jsdelivr.net")]


def fetch(name, checksum=None):
    path = ROOT / name
    if path.exists():
        if checksum is None or hashlib.sha256(path.read_bytes()).hexdigest() == checksum:
            return
    for base in CDNS:
        try:
            with urlopen(base + name, timeout=30) as response:
                content = response.read()
            break
        except URLError as exc:
            error = exc
    else:
        raise RuntimeError(f"Unable to download {name}") from error
    if checksum is not None and hashlib.sha256(content).hexdigest() != checksum:
        raise ValueError(f"Checksum mismatch for {name}")
    if len(content) > 25 * 1024 * 1024:
        raise ValueError(f"Cloudflare Pages cannot serve {name}")
    path.write_bytes(content)


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    fetch("pyodide-lock.json")
    lock = json.loads((ROOT / "pyodide-lock.json").read_text(encoding="utf-8"))
    packages = lock["packages"]
    selected = set()

    def add(name):
        name = name.lower().replace("_", "-")
        if name in selected:
            return
        selected.add(name)
        for dependency in packages[name]["depends"]:
            add(dependency)

    for name in PACKAGES:
        add(name)
    bootstrap = [(name, None) for name in ("pyodide.js", "pyodide.asm.js", "pyodide.asm.wasm", "python_stdlib.zip")]
    wheels = [(packages[name]["file_name"], packages[name]["sha256"]) for name in sorted(selected)]
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(lambda args: fetch(*args), bootstrap + wheels))
    def wheel_path(name, version):
        return next(ROOT.glob(f"{name}-{version}-*-none-any.whl"), None)

    missing = [f"{name}=={version}" for name, version in WHEELS.items() if not wheel_path(name, version)]
    if missing:
        subprocess.run([sys.executable, "-m", "pip", "download", "--no-deps", "--only-binary=:all:", "--platform", "any",
                        "--dest", str(ROOT), *missing], check=True)
    files = [wheel_path(name, version).name for name, version in WHEELS.items()]
    (ROOT / "packages.json").write_text(json.dumps({
        "packages": PACKAGES, "wheels": files,
    }), encoding="utf-8")
    export_native_client()


class StreamlitEntry(HTMLParser):
    def __init__(self):
        super().__init__()
        self.manifest = {"styles": [], "preload": []}

    def handle_starttag(self, tag, attributes):
        values = dict(attributes)
        if tag == "script" and values.get("type") == "module":
            self.manifest["entry"] = self.asset(values["src"])
        if tag == "link" and values.get("rel") in {"stylesheet", "modulepreload"}:
            key = "styles" if values["rel"] == "stylesheet" else "preload"
            self.manifest[key].append(self.asset(values["href"]))

    @staticmethod
    def asset(path):
        return "/native-client/" + path.removeprefix("./")


def export_site_entry(target, entry_url):
    entry = target / entry_url.removeprefix("/native-client/")
    # Keep the pinned frontend's menu, focus handling, and native print callback.
    # Filter its menu before rendering and omit the Streamlit version footer.
    menu_props = re.compile(
        r"(children:[\w$]+\([\w$]+,\{)sections:([\w$]+),closeMenu:([\w$]+),"
        r"metricsMgr:([\w$]+),streamlitVersion:[\w$]+"
    )
    source, replacements = menu_props.subn(
        r'\1sections:[\2.flat().filter(item => item.key === "print")],closeMenu:\3,metricsMgr:\4',
        entry.read_text(encoding="utf-8"),
    )
    if replacements != 1:
        raise RuntimeError("Unable to locate the menu in the pinned Streamlit frontend.")

    # Connect the sidebar picker to the same theme context as the native menu.
    # This also updates controls, charts, and data grids rendered outside our CSS.
    theme_context = "E=(0,K.useMemo)(()=>ax(C,w,T,c),[C,w,T,c]),"
    if source.count(theme_context) != 1:
        raise RuntimeError("Unable to locate the theme controls in the pinned Streamlit frontend.")
    theme_effect = """
        bbThemeEffect=(0,K.useEffect)(() => {
          const syncTheme = () => {
            const mode = document.documentElement.dataset.bbTheme === 'dark' ? 'Dark' : 'Light'
            const theme = ix(mode, w)
            if (theme && theme.name !== C.name) T(theme)
          }
          document.addEventListener('betting-baseline-theme', syncTheme)
          syncTheme()
          return () => document.removeEventListener('betting-baseline-theme', syncTheme)
        }, [C,w,T]),
    """
    source = source.replace(theme_context, theme_context + theme_effect)

    content = source.encode("utf-8")
    digest = hashlib.sha256(content).hexdigest()[:12]
    customized = entry.with_name(f"{entry.stem}.betting-baseline-{digest}{entry.suffix}")
    customized.write_bytes(content)
    entry.unlink()
    return "/native-client/" + customized.relative_to(target).as_posix()


def export_native_client():
    package = importlib.metadata.distribution("streamlit")
    if package.version != WHEELS["streamlit"]:
        raise RuntimeError(f'Install Streamlit {WHEELS["streamlit"]} to generate the matching UI assets.')
    source = package.locate_file("streamlit/static")
    target = ROOT.parent / "native-client"
    shutil.copytree(source / "static", target / "static", dirs_exist_ok=True)
    shutil.copyfile(Path(__file__).parent / "site/STREAMLIT-LICENSE", target / "LICENSE.txt")
    parser = StreamlitEntry()
    parser.feed((source / "index.html").read_text(encoding="utf-8"))
    parser.manifest["entry"] = export_site_entry(target, parser.manifest["entry"])
    (target / "frontend.json").write_text(json.dumps(parser.manifest), encoding="utf-8")


if __name__ == "__main__":
    main()
