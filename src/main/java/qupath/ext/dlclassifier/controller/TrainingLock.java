package qupath.ext.dlclassifier.controller;

import java.io.IOException;
import java.io.RandomAccessFile;
import java.nio.channels.FileChannel;
import java.nio.channels.FileLock;
import java.nio.channels.OverlappingFileLockException;
import java.nio.file.Path;
import java.util.function.BooleanSupplier;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/**
 * Lock that allows one training run at a time across QuPath instances. It holds an OS-level
 * {@link FileLock} on a file, so the lock is released when the process ends.
 */
final class TrainingLock {

    private static final Logger logger = LoggerFactory.getLogger(TrainingLock.class);

    private final Path path;
    private RandomAccessFile lockRaf;
    private FileChannel lockChannel;
    private FileLock fileLock;
    private boolean held;

    /**
     * @param path the lock file; created when missing and left in place on release
     */
    TrainingLock(Path path) {
        this.path = path;
    }

    /**
     * Takes the lock if no training run holds it.
     *
     * @return true if this call took the lock; false if this or another QuPath instance holds it
     */
    synchronized boolean tryAcquire() {
        if (held) {
            return false;
        }
        try {
            lockRaf = new RandomAccessFile(path.toFile(), "rw");
            lockChannel = lockRaf.getChannel();
            fileLock = lockChannel.tryLock();
            if (fileLock == null) {
                closeLockResources();
                return false;
            }
            held = true;
            return true;
        } catch (OverlappingFileLockException e) {
            closeLockResources();
            return false;
        } catch (IOException e) {
            logger.warn("Could not acquire training lock: {}", e.getMessage());
            closeLockResources();
            // An unusable lock file does not block training.
            held = true;
            return true;
        }
    }

    /** Releases the lock if this object holds it; does nothing otherwise. */
    synchronized void release() {
        if (!held) {
            return;
        }
        held = false;
        try {
            if (fileLock != null) {
                fileLock.release();
                fileLock = null;
            }
        } catch (IOException e) {
            logger.debug("Error releasing training lock", e);
        }
        closeLockResources();
    }

    /**
     * @return true while this object holds the lock
     */
    synchronized boolean isHeld() {
        return held;
    }

    /**
     * Runs the steps between taking the lock and starting the training run. The caller must hold
     * the lock. The lock is released if the steps do not start a run or throw.
     *
     * @param launch the pre-launch steps; returns true once the run that will release the lock has started
     * @return what {@code launch} returned
     */
    boolean launchOrRelease(BooleanSupplier launch) {
        boolean launched = false;
        try {
            launched = launch.getAsBoolean();
            return launched;
        } finally {
            if (!launched) {
                release();
            }
        }
    }

    /**
     * Runs a resumed or continued part of a training run while holding the lock, and releases it
     * afterwards.
     *
     * @param segment the work to run
     * @return false, without running {@code segment}, if the lock is already held
     */
    boolean runHolding(Runnable segment) {
        if (!tryAcquire()) {
            return false;
        }
        try {
            segment.run();
        } finally {
            release();
        }
        return true;
    }

    private void closeLockResources() {
        try {
            if (lockChannel != null) lockChannel.close();
        } catch (IOException ignored) {
        }
        try {
            if (lockRaf != null) lockRaf.close();
        } catch (IOException ignored) {
        }
        lockChannel = null;
        lockRaf = null;
    }
}
