"""Entry point."""

import argparse
import logging
import sys

from imgfx.proxy import DEFAULT_MAX_LONG_SIDE


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="imgfx", description="Experimental image manipulation tool.")
    parser.add_argument("image", nargs="?", help="image file to open as source A")
    parser.add_argument(
        "--proxy-size",
        type=int,
        default=DEFAULT_MAX_LONG_SIDE,
        help=f"long side of preview proxies in pixels (default {DEFAULT_MAX_LONG_SIDE})",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    from PySide6.QtWidgets import QApplication

    from imgfx.gui.main_window import MainWindow

    app = QApplication(sys.argv[:1])
    app.setApplicationName("imgfx")
    window = MainWindow(max_long_side=args.proxy_size)
    window.show()
    if args.image:
        window.load_source(args.image)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
