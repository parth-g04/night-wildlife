"""Run held-out daytime validation through a trained V2 generator."""
import sys

from gan_v2 import main

if __name__ == "__main__":
    arguments = sys.argv[1:]
    config = []
    if arguments[:1] == ["--config"] and len(arguments) >= 2:
        config, arguments = arguments[:2], arguments[2:]
    raise SystemExit(main([*config, "validate", *arguments]))
