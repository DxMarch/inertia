"""Register lap memory with the model factory using the learned checkpoint trainer."""

from inertia.lap_memory_driver import Driver
from inertia.training.learned_plugin import train
from inertia.training.policies import PolicySpec

POLICIES = (PolicySpec("lap-memory", Driver, train),)
