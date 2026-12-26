"""Train this external family through the shared pretraining entry point."""

import sys

from examples.templates.deepnw.tabkit_deepnw import register
from examples.training.pretrain import main

if __name__ == "__main__":
    register()
    main(["--model", "DeepNW", *sys.argv[1:]])
