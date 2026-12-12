package qupath.ext.dlclassifier.service;

import java.util.concurrent.FutureTask;
import javafx.application.Platform;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import qupath.ext.dlclassifier.preferences.DLClassifierPreferences;
import qupath.lib.gui.QuPathGUI;

/**
 * Factory for obtaining the {@link ApposeClassifierBackend}.
 * <p>
 * Returns an Appose-based backend that runs Python inference
 * in an embedded environment via shared memory IPC.
 *
 * @author UW-LOCI
 * @since 0.2.0
 */
public final class BackendFactory {

    private static final Logger logger = LoggerFactory.getLogger(BackendFactory.class);

    private BackendFactory() {
        // Utility class
    }

    /**
     * Gets the Appose backend, initializing if necessary.
     *
     * @return the Appose backend
     * @throws IllegalStateException if Appose is not available
     */
    public static ClassifierBackend getBackend() {
        ApposeService appose = ApposeService.getInstance();
        if (!appose.isAvailable() && appose.getInitError() == null) {
            // Not yet initialized (background thread still running or hasn't started).
            // Try initializing here -- synchronized, so if the background thread is
            // already running initialize(), this blocks until it finishes.
            if (!ApposeService.isEnvironmentBuilt() && !confirmFirstBuild()) {
                throw new IllegalStateException("DL classifier backend not available: the Python environment "
                        + "is not set up and setup was canceled. Use Extensions > DL Pixel Classifier > "
                        + "Setup DL Environment to install.");
            }
            try {
                logger.info("Appose not yet available, waiting for initialization...");
                appose.initialize();
            } catch (Exception e) {
                logger.warn("Appose initialization failed: {}", e.getMessage());
            }
        }
        if (appose.isAvailable()) {
            return new ApposeClassifierBackend();
        }
        String error = appose.getInitError() != null ? appose.getInitError() : "Appose environment not initialized";
        throw new IllegalStateException("DL classifier backend not available: " + error
                + ". Use Extensions > DL Pixel Classifier > Setup DL Environment to install.");
    }

    /**
     * Asks before a first environment build started outside the setup window, showing where the
     * environment will go. Without a QuPath window there is no one to ask, so the build goes ahead
     * at the configured location (preference {@code dlclassifier.env.baseDir}), as before.
     *
     * @return true to build now
     */
    private static boolean confirmFirstBuild() {
        QuPathGUI qupath = QuPathGUI.getInstance();
        if (qupath == null || qupath.getStage() == null) {
            logger.info(
                    "Python environment not set up; building it at {} (no QuPath window to ask). "
                            + "Set the preference dlclassifier.env.baseDir to build elsewhere.",
                    ApposeService.getEnvironmentPath());
            return true;
        }
        FutureTask<Boolean> ask = new FutureTask<>(() -> ApposeEnvLocation.confirmFirstBuild(
                qupath.getStage(),
                DLClassifierPreferences::getEnvBaseDir,
                DLClassifierPreferences::setEnvBaseDirFromSetupWizard,
                "about 2-4 GB",
                "Set up now"));
        if (Platform.isFxApplicationThread()) {
            ask.run();
        } else {
            Platform.runLater(ask);
        }
        try {
            boolean build = ask.get();
            if (!build) {
                logger.info("First Python environment build canceled by the user");
            }
            return build;
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            return false;
        } catch (Exception e) {
            logger.warn("Could not ask before building the Python environment: {}", e.getMessage());
            return false;
        }
    }
}
