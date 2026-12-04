from os import environ, name as os_name
from pathlib import Path


def preload_msvc():
    configured = environ.get("WINDOWS_MSVC_RUNTIME_DLL", "").strip()
    if os_name != "nt" or not configured:
        return None
    from ctypes import WinDLL

    path = Path(configured)
    if not path.is_absolute() or not path.is_file() or path.name.lower() != "msvcp140.dll":
        raise RuntimeError("WINDOWS_MSVC_RUNTIME_DLL 必须指向有效的 msvcp140.dll 绝对路径")
    return WinDLL(str(path))
