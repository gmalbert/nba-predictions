"""Run Streamlit's UI protocol in the browser against the static snapshots."""

import asyncio
from base64 import b64encode
import json
from pathlib import Path
import sys
import threading

from streamlit import config
from streamlit.proto.BackMsg_pb2 import BackMsg
from streamlit.runtime import Runtime, RuntimeConfig
from streamlit.runtime.app_session import AppSession
from streamlit.runtime.caching.storage.dummy_cache_storage import MemoryCacheStorageManager
from streamlit.runtime.memory_media_file_storage import MemoryMediaFileStorage
from streamlit.runtime.memory_uploaded_file_manager import MemoryUploadedFileManager
from streamlit.runtime.script_data import ScriptData
from streamlit.runtime.scriptrunner import ScriptRunner
from streamlit.runtime.scriptrunner.script_cache import ScriptCache

import browser


class EmbeddedMediaStorage(MemoryMediaFileStorage):
    """Give native widgets media URLs that do not need a media endpoint."""

    def get_url(self, file_id):
        media = self.get_file(file_id)
        return f"data:{media.mimetype};base64,{b64encode(media.content).decode('ascii')}"


class BrowserTimer:
    """The Web Worker has its own timer queue and cannot create Python threads."""

    def __init__(self, interval, function, args=None, kwargs=None):
        self.interval = interval
        self.callback = lambda: function(*(args or ()), **(kwargs or {}))
        self.handle = None

    def run(self):
        self.callback()

    def start(self):
        self.handle = loop.call_later(self.interval, self.run)

    def cancel(self):
        if self.handle is not None:
            self.handle.cancel()


def start_on_worker(runner):
    runner._script_thread = threading.current_thread()
    loop.call_soon(runner._run_script_thread)


async def configure(root, read_file, catalog_json, emit):
    global session, emit_message, loop
    loop = asyncio.get_running_loop()
    emit_message = emit
    root = Path(root)
    browser.configure(root, read_file, json.loads(catalog_json))
    config.get_config_options(force_reparse=True, options_from_flags={
        "browser.gatherUsageStats": False,
        "server.fileWatcherType": "none",
    })
    ScriptRunner.start = start_on_worker
    threading.Timer = BrowserTimer

    path = str(root / "predictions.py")
    uploads = MemoryUploadedFileManager("/_stcore/upload_file")
    Runtime(RuntimeConfig(
        path, EmbeddedMediaStorage("/media"), uploads,
        cache_storage_manager=MemoryCacheStorageManager(),
    ))
    session = AppSession(ScriptData(path, False), uploads, ScriptCache(), flush, {})


def flush():
    for message in session.flush_browser_queue():
        emit_message(b64encode(message.SerializeToString()).decode("ascii"))


def receive(event):
    message = BackMsg.FromString(event.to_py())
    loop.call_soon(session.handle_backmsg, message)
