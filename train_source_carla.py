"""Build a task-specific CARLA VLM from one frozen expert policy."""

import sys

from train_target_carla import main


if __name__ == '__main__':
    if '--source_vlm_only' not in sys.argv:
        sys.argv.append('--source_vlm_only')
    main()
