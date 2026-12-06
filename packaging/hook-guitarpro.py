from PyInstaller.utils.hooks import copy_metadata

# Ship PyGuitarPro as replaceable source beside the frozen application modules.
module_collection_mode = {"guitarpro": "py"}
datas = copy_metadata("PyGuitarPro")
