package qupath.ext.dlclassifier.controller;

import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.concurrent.atomic.AtomicBoolean;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

class TrainingLockTest {

    @TempDir
    Path dir;

    private Path lockFile() {
        return dir.resolve("training.lock");
    }

    @Test
    void decliningBeforeLaunchFreesTheLock() {
        TrainingLock lock = new TrainingLock(lockFile());
        assertTrue(lock.tryAcquire());

        assertFalse(lock.launchOrRelease(() -> false));

        assertFalse(lock.isHeld());
        assertTrue(lock.tryAcquire(), "a second Train after declining must get the lock");
        lock.release();
    }

    @Test
    void failureBeforeLaunchFreesTheLock() {
        TrainingLock lock = new TrainingLock(lockFile());
        assertTrue(lock.tryAcquire());

        assertThrows(
                IllegalStateException.class,
                () -> lock.launchOrRelease(() -> {
                    throw new IllegalStateException("pre-launch failure");
                }));

        assertTrue(lock.tryAcquire());
        lock.release();
    }

    @Test
    void launchedRunKeepsTheLock() {
        TrainingLock lock = new TrainingLock(lockFile());
        assertTrue(lock.tryAcquire());

        assertTrue(lock.launchOrRelease(() -> true));

        assertTrue(lock.isHeld());
        assertFalse(lock.tryAcquire());
        lock.release();
    }

    @Test
    void resumeAfterPauseHoldsTheLock() {
        TrainingLock lock = new TrainingLock(lockFile());
        TrainingLock otherInstance = new TrainingLock(lockFile());
        assertTrue(lock.tryAcquire());
        lock.release(); // the run paused

        AtomicBoolean heldDuringResume = new AtomicBoolean();
        AtomicBoolean secondRunRefused = new AtomicBoolean();
        assertTrue(lock.runHolding(() -> {
            heldDuringResume.set(lock.isHeld());
            secondRunRefused.set(!lock.tryAcquire() && !otherInstance.tryAcquire());
        }));

        assertTrue(heldDuringResume.get(), "a resumed run must hold the lock");
        assertTrue(secondRunRefused.get(), "a second training must be refused during a resumed run");
        assertFalse(lock.isHeld());
    }

    @Test
    void resumeIsRefusedWhileAnotherRunHoldsTheLock() {
        TrainingLock lock = new TrainingLock(lockFile());
        assertTrue(lock.tryAcquire()); // another run in this QuPath

        AtomicBoolean ran = new AtomicBoolean();
        assertFalse(lock.runHolding(() -> ran.set(true)));

        assertFalse(ran.get());
        assertTrue(lock.isHeld(), "a refused resume must not release the other run's lock");
        lock.release();
    }

    @Test
    void releaseWithoutHoldingLeavesTheLockFile() {
        TrainingLock holder = new TrainingLock(lockFile());
        TrainingLock other = new TrainingLock(lockFile());
        assertTrue(holder.tryAcquire());
        assertFalse(other.tryAcquire());

        other.release();

        assertTrue(Files.exists(lockFile()), "the lock file must survive a release by a non-holder");
        assertFalse(other.tryAcquire(), "the holder still has the lock");
        holder.release();
    }

    @Test
    void releaseByTheHolderLeavesTheLockFile() {
        TrainingLock holder = new TrainingLock(lockFile());
        assertTrue(holder.tryAcquire());

        holder.release();

        assertTrue(Files.exists(lockFile()));
        TrainingLock next = new TrainingLock(lockFile());
        assertTrue(next.tryAcquire());
        next.release();
    }
}
