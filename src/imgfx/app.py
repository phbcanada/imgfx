"""Entry point."""

import argparse
import logging
import sys

from imgfx.proxy import DEFAULT_MAX_LONG_SIDE


def _setup_logging() -> None:
    """Terminal gets INFO and up; the in-window console also gets imgfx DEBUG."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for handler in logging.getLogger().handlers:
        handler.setLevel(logging.INFO)
    logging.getLogger("imgfx").setLevel(logging.DEBUG)
    logging.captureWarnings(True)


def _full_help(parser: argparse.ArgumentParser) -> str:
    """The app's help followed by each subcommand's, in full."""
    from imgfx import batch, render
    parts = [parser.format_help()]
    for sub in (render.make_parser(), batch.make_parser()):
        rule = "─" * 60
        parts.append(f"\n{rule}\n{sub.prog}\n{rule}\n{sub.format_help()}")
    return "".join(parts)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["render"]:
        from imgfx.render import cli
        return cli(argv[1:])
    if argv[:1] == ["batch"]:
        from imgfx.batch import cli
        return cli(argv[1:])
    parser = argparse.ArgumentParser(prog="imgfx", description="Experimental image manipulation tool.",
                                     usage="%(prog)s [-h] [--proxy-size PROXY_SIZE] [image]\n"
                                           "       %(prog)s render ...\n"
                                           "       %(prog)s batch ...",
                                     epilog="Subcommands run without the GUI; their help follows.")
    parser.add_argument("image", nargs="?", help="a network (.imgfx) to open, or an image to use as the canvas file (replaces the first file stage)")
    parser.add_argument(
        "--proxy-size",
        type=int,
        default=DEFAULT_MAX_LONG_SIDE,
        help=f"long side of preview proxies in pixels (default {DEFAULT_MAX_LONG_SIDE})",
    )
    if any(a in ("-h", "--help") for a in argv):
        print(_full_help(parser), end="")
        return 0
    args = parser.parse_args(argv)
    _setup_logging()

    from PySide6.QtWidgets import QApplication

    from imgfx.gui.main_window import MainWindow

    app = QApplication(sys.argv[:1])
    app.setOrganizationName("imgfx")
    app.setApplicationName("imgfx")
    window = MainWindow(max_long_side=args.proxy_size)
    window.show()
    if args.image:
        # Open once the event loop runs: a modal dialog (e.g. "file(s) not found") run
        # before app.exec() leaves a macOS app half-launched, with dead menus and a
        # window that can't be activated.
        from PySide6.QtCore import QTimer
        QTimer.singleShot(0, lambda: window.open_image(args.image))
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
