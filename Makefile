# Conveniences for working on imgfx.
#
# `make install` puts an `imgfx` command in ~/.local/bin: a link to run.sh,
# which runs the app from this checkout's .venv (creating or updating it when
# pyproject.toml changes). The app needs this checkout anyway (it loads
# algorithms/ and templates/ from it), and sharing .venv avoids a second copy
# of PyTorch. Moving the checkout breaks the link: run `make install` again.

BIN_DIR ?= $(HOME)/.local/bin

.PHONY: default run setup test install uninstall

default:
	@echo "Try: make run          (run the app from this checkout)"
	@echo "     make setup        (create or update .venv only)"
	@echo "     make test         (run the tests)"
	@echo "     make install      (link the imgfx command into $(BIN_DIR))"
	@echo "     make uninstall    (remove that link; keeps .venv)"

run:
	./run.sh

setup:
	IMGFX_SETUP_ONLY=1 ./run.sh

test: setup
	.venv/bin/python -m pytest

install: setup
	@mkdir -p "$(BIN_DIR)"
	ln -sfn "$(CURDIR)/run.sh" "$(BIN_DIR)/imgfx"
	@case ":$$PATH:" in *":$(BIN_DIR):"*) ;; \
	  *) echo "Note: $(BIN_DIR) is not on your PATH." ;; esac

uninstall:
	@if [ -L "$(BIN_DIR)/imgfx" ]; then rm "$(BIN_DIR)/imgfx" && echo "Removed $(BIN_DIR)/imgfx"; \
	  else echo "No imgfx link in $(BIN_DIR)"; fi
