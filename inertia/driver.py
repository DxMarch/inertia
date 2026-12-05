"""Race-time driver behind the official `driver:Drive` entry point.

For now this delegates to the template's starter driver, which loads one of
the starter checkpoints from the staged weights directory. Replace it with our
own perception and strategy as they are built.
"""

from participants.worker_policy import Driver as StarterDriver


class Driver(StarterDriver):
    pass
