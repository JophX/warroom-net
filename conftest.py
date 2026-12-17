"""pytest: the learner lock (bot/learner_lock.py) is the PC's own C:\WarRoomBot\gpu_train.lock in production. A test that builds a learner in
process must not meet a real training's lock (a skip inside a shared fixture left tests/test_staleness.py half built: KeyError 'tapes_a'),
so the test session gets a private lock file. tests/test_learner_lock.py sets its own per test."""
import os
import tempfile

os.environ.setdefault("WARROOM_LEARNER_LOCK", os.path.join(tempfile.mkdtemp(prefix="pytest_learner_lock_"), "gpu_train.lock"))
