# 第三方组件

Photo2Tab 使用下列运行时与构建组件。各组件适用各自的许可证。

| 组件 | 用途 | 上游 |
| --- | --- | --- |
| Python 与 Tcl/Tk | 运行环境与桌面窗口 | [Python](https://www.python.org/psf/license/) · [Tcl/Tk](https://www.tcl-lang.org/software/tcltk/license.html) |
| NumPy | 图像像素计算 | [项目和许可证](https://github.com/numpy/numpy) |
| Pillow | 图像和剪贴板输入 | [项目和许可证](https://github.com/python-pillow/Pillow) |
| PyGuitarPro 0.10.1 | Guitar Pro 5 文件读写 | [源码和 LGPL-3.0 许可证](https://github.com/Perlence/PyGuitarPro/tree/v0.10.1) · [发布包](https://pypi.org/project/PyGuitarPro/0.10.1/) |
| attrs | PyGuitarPro 的数据模型依赖 | [项目和许可证](https://github.com/python-attrs/attrs) |
| PyInstaller | Windows 便携包构建 | [许可证及 bootloader 例外](https://pyinstaller.org/en/stable/license.html) |

Windows 便携包的 `_internal` 目录内含相应组件的许可证文件。PyGuitarPro 的 Python 源码位于 `_internal/guitarpro`，可用兼容版本替换。其发布包版本由 `requirements.txt` 指定。
