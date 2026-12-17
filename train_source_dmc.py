"""Build a Walker VLM from one frozen source-task expert policy."""

import sys

from train_target_dmc import main


if __name__ == '__main__':
    if '--source_vlm_only' not in sys.argv:
        sys.argv.append('--source_vlm_only')
    main()
