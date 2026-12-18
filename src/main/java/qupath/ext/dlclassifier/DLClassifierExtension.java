package qupath.ext.dlclassifier;

import java.awt.image.BufferedImage;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.ResourceBundle;
import java.util.concurrent.CompletableFuture;
import java.util.function.Consumer;
import javafx.application.Platform;
import javafx.beans.binding.Bindings;
import javafx.beans.binding.BooleanBinding;
import javafx.beans.property.BooleanProperty;
import javafx.beans.property.SimpleBooleanProperty;
import javafx.geometry.Insets;
import javafx.scene.control.Alert;
import javafx.scene.control.CheckBox;
import javafx.scene.control.CheckMenuItem;
import javafx.scene.control.Label;
import javafx.scene.control.Menu;
import javafx.scene.control.MenuItem;
import javafx.scene.control.SeparatorMenuItem;
import javafx.scene.layout.VBox;
import javafx.scene.paint.Color;
import javafx.scene.shape.Circle;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import qupath.ext.dlclassifier.controller.DLClassifierController;
import qupath.ext.dlclassifier.model.ChannelConfiguration;
import qupath.ext.dlclassifier.model.ClassifierMetadata;
import qupath.ext.dlclassifier.model.ComputeVariant;
import qupath.ext.dlclassifier.model.JobOutcome;
import qupath.ext.dlclassifier.preferences.DLClassifierPreferences;
import qupath.ext.dlclassifier.service.ApposeClassifierBackend;
import qupath.ext.dlclassifier.service.ApposeEnvLocation;
import qupath.ext.dlclassifier.service.ApposeService;
import qupath.ext.dlclassifier.service.BackendFactory;
import qupath.ext.dlclassifier.service.ClassifierBackend;
import qupath.ext.dlclassifier.service.ClassifierClient;
import qupath.ext.dlclassifier.service.GpuProbe;
import qupath.ext.dlclassifier.service.ModelManager;
import qupath.ext.dlclassifier.service.OverlayService;
import qupath.ext.dlclassifier.service.SessionLogBuffer;
import qupath.ext.dlclassifier.service.warnings.InteractionWarningRegistration;
import qupath.ext.dlclassifier.ui.AdaBNDialog;
import qupath.ext.dlclassifier.ui.BackgroundJob;
import qupath.ext.dlclassifier.ui.BugReportDialog;
import qupath.ext.dlclassifier.ui.DialogOwner;
import qupath.ext.dlclassifier.ui.MAEPretrainingDialog;
import qupath.ext.dlclassifier.ui.ProgressMonitorController;
import qupath.ext.dlclassifier.ui.PythonConsoleWindow;
import qupath.ext.dlclassifier.ui.SSLPretrainingDialog;
import qupath.ext.dlclassifier.ui.SetupEnvironmentDialog;
import qupath.ext.dlclassifier.ui.TooltipHelper;
import qupath.ext.dlclassifier.ui.TrainingAreaIssuesDialog;
import qupath.ext.dlclassifier.ui.UserErrors;
import qupath.ext.dlclassifier.utilities.CheckpointScanner;
import qupath.ext.dlclassifier.utilities.CheckpointScanner.OrphanedCheckpoint;
import qupath.fx.dialogs.Dialogs;
import qupath.lib.common.GeneralTools;
import qupath.lib.common.Version;
import qupath.lib.gui.QuPathGUI;
import qupath.lib.gui.extensions.GitHubProject;
import qupath.lib.gui.extensions.QuPathExtension;
import qupath.lib.images.ImageData;

/**
 * Entry point for the Deep Learning Pixel Classifier extension.
 * <p>
 * This extension provides deep learning-based pixel classification capabilities for QuPath,
 * supporting both brightfield RGB and multi-channel fluorescence/spectral images.
 * <p>
 * Key features:
 * <ul>
 *   <li>Train custom pixel classifiers using sparse annotations</li>
 *   <li>Support for multi-channel images with per-channel normalization</li>
 *   <li>Pluggable model architecture system (UNet, SegFormer, etc.)</li>
 *   <li>REST API communication with Python deep learning server</li>
 *   <li>Output as measurements, objects, or classification overlays</li>
 * </ul>
 *
 * @author UW-LOCI
 * @since 0.1.0
 */
public class DLClassifierExtension implements QuPathExtension, GitHubProject {

    private static final Logger logger = LoggerFactory.getLogger(DLClassifierExtension.class);

    // Load extension metadata
    private static final ResourceBundle res = ResourceBundle.getBundle("qupath.ext.dlclassifier.ui.strings");
    private static final String EXTENSION_NAME = res.getString("name");
    private static final String EXTENSION_DESCRIPTION = res.getString("description");
    private static final Version EXTENSION_QUPATH_VERSION = Version.parse("v0.7.0");
    private static final GitHubRepo EXTENSION_REPOSITORY =
            GitHubRepo.create(EXTENSION_NAME, "uw-loci", "qupath-extension-dl-pixel-classifier");

    /**
     * Observable property tracking whether the DL environment is ready for use.
     * When true, workflow menu items are enabled. When false, they are disabled
     * and the Setup item is shown at the top of the menu.
     */
    private final BooleanProperty environmentReady = new SimpleBooleanProperty(false);

    /** True if the backend (Appose or HTTP) has been initialized and is available. */
    private boolean serverAvailable;

    @Override
    public String getName() {
        return EXTENSION_NAME;
    }

    @Override
    public String getDescription() {
        return EXTENSION_DESCRIPTION;
    }

    @Override
    public Version getQuPathVersion() {
        return EXTENSION_QUPATH_VERSION;
    }

    @Override
    public GitHubRepo getRepository() {
        return EXTENSION_REPOSITORY;
    }

    // Set once the in-session update advisory has shown, so it shows once per session
    private static final java.util.concurrent.atomic.AtomicBoolean UPDATE_ADVISORY_SHOWN =
            new java.util.concurrent.atomic.AtomicBoolean(false);

    /**
     * Advises a restart in the session where this extension is updated. QuPath installs the
     * new jar but keeps running the classes it already loaded, and only runs the new version's
     * installExtension at the next launch, so a version check at startup would only ever fire
     * after the restart it asks for. Watches the installed-jar lists for a jar holding this
     * extension at another version instead. Unpackaged IDE/dev runs are skipped.
     */
    private void watchForInSessionUpdate(QuPathGUI qupath) {
        String current = GeneralTools.getPackageVersion(DLClassifierExtension.class);
        if (current == null || current.isBlank() || "dev".equals(current)) {
            return;
        }
        try {
            var manager = QuPathGUI.getExtensionCatalogManager();
            if (manager == null) {
                return;
            }
            javafx.collections.ListChangeListener<java.nio.file.Path> listener = change -> {
                while (change.next()) {
                    for (java.nio.file.Path jar : change.getAddedSubList()) {
                        Thread check = new Thread(() -> checkForUpdate(qupath, current, jar), "update-check");
                        check.setDaemon(true);
                        check.start();
                    }
                }
            };
            manager.getCatalogManagedInstalledJars().addListener(listener);
            manager.getManuallyInstalledJars().addListener(listener);
        } catch (LinkageError | RuntimeException e) {
            // The extension-manager API is QuPath-internal; never let it stop the extension loading
            logger.warn("Cannot watch for in-session updates: {}", e.toString());
        }
    }

    /**
     * Shows the advisory if {@code jar} holds this extension at another version. Retries while
     * the jar is unreadable: the folder watcher reports a file before a copy into it finishes.
     */
    private static void checkForUpdate(QuPathGUI qupath, String current, java.nio.file.Path jar) {
        for (int attempt = 0; attempt < 40; attempt++) {
            String installed;
            try {
                installed = versionOfThisExtensionIn(jar);
            } catch (java.io.IOException | RuntimeException e) {
                try {
                    Thread.sleep(250);
                } catch (InterruptedException ie) {
                    Thread.currentThread().interrupt();
                    return;
                }
                continue;
            }
            if (installed != null && !installed.equals(current) && UPDATE_ADVISORY_SHOWN.compareAndSet(false, true)) {
                logger.info(
                        "{} {} installed while {} is running; advising a restart", EXTENSION_NAME, installed, current);
                Platform.runLater(() -> showUpdateAdvisory(qupath, current, installed));
            }
            return;
        }
        logger.debug("Could not read {} to check for an update", jar);
    }

    /** @return the version packaged in {@code jar} if it holds this extension, else null */
    private static String versionOfThisExtensionIn(java.nio.file.Path jar) throws java.io.IOException {
        String entry = DLClassifierExtension.class.getName().replace('.', '/') + ".class";
        try (java.util.jar.JarFile file = new java.util.jar.JarFile(jar.toFile())) {
            if (file.getEntry(entry) == null) {
                return null;
            }
            java.util.jar.Manifest manifest = file.getManifest();
            String version =
                    manifest == null ? null : manifest.getMainAttributes().getValue("Implementation-Version");
            return version == null || version.isBlank() ? "unknown" : version;
        }
    }

    private static void showUpdateAdvisory(QuPathGUI qupath, String running, String installed) {
        javafx.scene.control.Alert alert =
                new javafx.scene.control.Alert(javafx.scene.control.Alert.AlertType.INFORMATION);
        alert.setTitle(EXTENSION_NAME + " - restart recommended");
        alert.setHeaderText(EXTENSION_NAME + " " + installed + " is installed");
        alert.setContentText(
                "QuPath is still running " + EXTENSION_NAME + " " + running
                        + ". Restart QuPath before you use it, so the new version loads; until then old "
                        + "and new code can mix and cause confusing errors.\n\nIf you are updating other extensions or QuPath too, finish those first, then restart once.");
        alert.getButtonTypes().setAll(javafx.scene.control.ButtonType.OK);
        alert.getDialogPane().setMinWidth(500);
        javafx.scene.control.Label content =
                (javafx.scene.control.Label) alert.getDialogPane().lookup(".content");
        if (content != null) {
            content.setWrapText(true);
        }
        showStartupAlert(qupath, alert);
    }

    /**
     * Shows a startup alert owned by the QuPath main window and non-modal. An owned window
     * always stays above its owner, and a non-modal one can never block input to QuPath --
     * an unowned APPLICATION_MODAL alert fired during startup can land behind the main window
     * and leave QuPath accepting no input with nothing visible to explain why. Uses the
     * {@code qupath} handed to {@code installExtension} directly (no dependence on
     * {@code QuPathGUI.getInstance()}) and, unlike {@link DialogOwner#own} alone, drops the
     * modality so QuPath stays usable whatever the window manager does. Skipped when the
     * main window is not showing (headless run).
     */
    private static void showStartupAlert(QuPathGUI qupath, Alert alert) {
        javafx.stage.Stage stage = qupath == null ? null : qupath.getStage();
        if (stage == null || !stage.isShowing()) {
            logger.info("Main window not showing; skipping startup alert '{}'", alert.getTitle());
            return;
        }
        alert.initOwner(stage);
        alert.initModality(javafx.stage.Modality.NONE);
        alert.show();
    }

    @Override
    public void installExtension(QuPathGUI qupath) {
        logger.info("Installing extension: {}", EXTENSION_NAME);

        // Start capturing QuPath's live log in memory so the bug reporter can
        // attach it even when file logging is disabled (the default).
        SessionLogBuffer.init();

        // Register persistent preferences
        DLClassifierPreferences.installPreferences(qupath);
        watchForInSessionUpdate(qupath);

        // Warm the GPU probe off the FX thread. It shells out to nvidia-smi,
        // which can hang on a broken driver, and both the setup wizard and the
        // compute-variant menu want the answer without freezing the UI.
        Thread gpuWarmup = new Thread(GpuProbe::detect, "DLClassifier-GpuProbe-Warmup");
        gpuWarmup.setDaemon(true);
        gpuWarmup.start();

        // Register interaction-warning watchers so pre-training,
        // pre-inference and preference-toggle checks know what to
        // evaluate. Safe to call before anything else uses the
        // service -- registration is idempotent by watcher id.
        InteractionWarningRegistration.registerAll();

        // Fast filesystem check to determine environment state (no downloads)
        updateEnvironmentState();

        // Build menu on the FX thread
        Platform.runLater(() -> addMenuItem(qupath));

        // If environment is already built, start background initialization of Python service
        if (environmentReady.get()) {
            startBackgroundInitialization();
        }

        // Surface orphaned training checkpoints after project open, so users
        // notice they can recover from an interrupted run without having to
        // remember the Utilities menu.
        installCheckpointRecoveryWatcher(qupath);
    }

    /**
     * Session-scoped record of orphaned checkpoints we have already toasted
     * about, so the user is not re-notified every time they switch projects.
     */
    private final java.util.Set<Path> toastedCheckpointsThisSession =
            java.util.concurrent.ConcurrentHashMap.newKeySet();

    /**
     * Installs a listener on the project property that scans the central
     * checkpoint registry for orphaned best-in-progress files whenever a
     * project is opened. If any are found (that we haven't already toasted
     * about this session), shows a non-modal info notification.
     */
    private void installCheckpointRecoveryWatcher(QuPathGUI qupath) {
        qupath.projectProperty().addListener((obs, oldProj, newProj) -> {
            if (newProj == null) return;
            Thread scanThread = new Thread(
                    () -> {
                        List<OrphanedCheckpoint> orphans =
                                CheckpointScanner.scanCentralRegistry(java.util.Collections.emptySet());
                        orphans.removeIf(o -> toastedCheckpointsThisSession.contains(o.file()));
                        if (orphans.isEmpty()) return;
                        orphans.forEach(o -> toastedCheckpointsThisSession.add(o.file()));

                        int count = orphans.size();
                        String first = orphans.get(0).classifierName();
                        String detail;
                        if (count == 1) {
                            detail = String.format(
                                    "Unfinished training checkpoint found: %s.\n"
                                            + "Open Extensions > DL Pixel Classifier to recover.",
                                    first);
                        } else {
                            detail = String.format(
                                    "%d unfinished training checkpoints found (including %s).\n"
                                            + "Open Extensions > DL Pixel Classifier to recover.",
                                    count, first);
                        }
                        Platform.runLater(() -> Dialogs.showInfoNotification(EXTENSION_NAME, detail));
                    },
                    "DLClassifier-CheckpointScan");
            scanThread.setDaemon(true);
            scanThread.start();
        });
    }

    /**
     * Determines the current environment state based on filesystem.
     */
    private void updateEnvironmentState() {
        if (ApposeService.isEnvironmentBuilt()) {
            environmentReady.set(true);
            logger.debug("Appose environment found on disk");
        } else {
            environmentReady.set(false);
            logger.info("Appose environment not found - setup required");
        }
    }

    /**
     * Starts background initialization of the Appose service when the environment
     * is already built. This pre-warms the Python subprocess so it is ready when
     * the user clicks a workflow item.
     * <p>
     * If initialization fails (e.g., packages not installed), sets
     * environmentReady to false so the setup item reappears.
     */
    private void startBackgroundInitialization() {
        Thread initThread = new Thread(
                () -> {
                    // Clean up orphaned temp directories from previous sessions before
                    // doing anything else.  These accumulate when QuPath is force-killed,
                    // training is paused without cleanup, or the dialog is closed mid-run.
                    cleanupOrphanedTempDirs();

                    try {
                        Platform.runLater(() -> Dialogs.showInfoNotification(
                                EXTENSION_NAME, "Setting up Python environment (first time may take a minute)..."));

                        ApposeService appose = ApposeService.getInstance();
                        appose.initialize();

                        // Use cached health/version info from the combined verification
                        // task inside initialize().  This avoids a separate health check
                        // task that can crash when the Appose worker exits between tasks.
                        boolean healthy = appose.isLastHealthy();
                        String versionWarn = appose.getLastVersionWarning();

                        if (!healthy || (versionWarn != null && !versionWarn.isEmpty())) {
                            serverAvailable = false;

                            // Distinguish version mismatch from generic health failure.
                            // A crash (e.g. worker killed by concurrent rebuild) should
                            // NOT trigger auto-rebuild -- only a real version warning should.
                            boolean isVersionMismatch = versionWarn != null && !versionWarn.isEmpty();

                            if (!isVersionMismatch) {
                                // Generic health check failure (crash, timeout, etc.)
                                logger.warn("Health check failed but no version mismatch detected. "
                                        + "The Python worker may have crashed or been shut down.");
                                Platform.runLater(() -> {
                                    // Don't disable menu -- the service initialized OK,
                                    // this may be a transient issue
                                    Dialogs.showWarningNotification(
                                            EXTENSION_NAME,
                                            "Python health check failed (worker may have crashed).\n"
                                                    + "Try using the extension normally -- it will reconnect.");
                                });
                            } else if (DLClassifierPreferences.isAutoRebuildEnvironment()) {
                                logger.info("Version mismatch detected -- auto-rebuilding environment");
                                Platform.runLater(() -> {
                                    environmentReady.set(false);
                                    Dialogs.showInfoNotification(
                                            EXTENSION_NAME,
                                            "Updating Python environment to match extension.\n"
                                                    + "Workflow menu items will re-appear when complete.");
                                });
                                try {
                                    ApposeService.getInstance()
                                            .upgradeServerPackage(msg -> logger.info("[Auto-rebuild] {}", msg));

                                    // Re-check health after upgrade
                                    boolean healthyNow = appose.isLastHealthy();
                                    String warnNow = appose.getLastVersionWarning();
                                    if (healthyNow && (warnNow == null || warnNow.isEmpty())) {
                                        serverAvailable = true;
                                        Platform.runLater(() -> {
                                            environmentReady.set(true);
                                            Dialogs.showInfoNotification(
                                                    EXTENSION_NAME, "Python environment updated successfully.");
                                        });
                                        logger.info("Auto-rebuild completed successfully");
                                    } else {
                                        logger.error("Auto-rebuild completed but health check still fails");
                                        Platform.runLater(() -> {
                                            environmentReady.set(false);
                                            UserErrors.notify(
                                                    logger,
                                                    EXTENSION_NAME,
                                                    "Auto-rebuild failed. Use Utilities >\n"
                                                            + "Rebuild DL Environment manually.");
                                        });
                                    }
                                } catch (Exception rebuildEx) {
                                    logger.error("Auto-rebuild failed: {}", rebuildEx.getMessage());
                                    Platform.runLater(() -> {
                                        environmentReady.set(false);
                                        UserErrors.notify(
                                                logger,
                                                EXTENSION_NAME,
                                                "Auto-rebuild failed: " + rebuildEx.getMessage()
                                                        + "\nUse Utilities > Rebuild DL Environment manually.");
                                    });
                                }
                            } else {
                                // Manual rebuild required
                                String message = versionWarn != null && !versionWarn.isEmpty()
                                        ? versionWarn
                                        : "Python environment health check failed.";
                                logger.error("Environment version mismatch: {}", message);
                                Platform.runLater(() -> {
                                    environmentReady.set(false);
                                    UserErrors.notify(
                                            logger,
                                            EXTENSION_NAME,
                                            "Python package version mismatch.\n" + "Go to Extensions > "
                                                    + EXTENSION_NAME
                                                    + " > Utilities >\nRebuild DL Environment to update.");
                                });
                            }
                        } else {
                            serverAvailable = true;
                            logger.info("Appose backend initialized successfully (background)");
                        }
                    } catch (Exception e) {
                        // The workflow menu is disabled below, so this is a real failure.
                        logger.error("Background Appose init failed: {}", e.getMessage(), e);
                        serverAvailable = false;
                        // Environment exists on disk but isn't functional --
                        // revert to "needs setup" state so the user can fix it
                        Platform.runLater(() -> {
                            environmentReady.set(false);
                            Dialogs.showWarningNotification(
                                    EXTENSION_NAME,
                                    "Python environment exists but failed to initialize.\n"
                                            + "Use Setup DL Environment... or Utilities > Rebuild DL Environment... to fix.");
                        });
                    }
                },
                "DLClassifier-BackgroundInit");
        initThread.setDaemon(true);
        initThread.start();
    }

    private void addMenuItem(QuPathGUI qupath) {
        // Create the top level Extensions > DL Pixel Classifier menu
        var extensionMenu = qupath.getMenu("Extensions>" + EXTENSION_NAME, true);

        // Add colored indicator dot for quick identification in the menu
        if (DLClassifierPreferences.isShowMenuDot()) {
            int argb = DLClassifierPreferences.getMenuDotColor();
            int a = (argb >> 24) & 0xFF;
            int r = (argb >> 16) & 0xFF;
            int g = (argb >> 8) & 0xFF;
            int b = argb & 0xFF;
            Color dotColor = Color.rgb(r, g, b, a / 255.0);
            extensionMenu.setGraphic(new Circle(4, dotColor));
        }

        // === SETUP MENU ITEM (visible only when environment not ready) ===
        MenuItem setupItem = new MenuItem(res.getString("menu.setupEnvironment"));
        TooltipHelper.installOnMenuItem(
                setupItem,
                "Download and configure the Python deep learning environment.\n"
                        + "Required for first-time use. Downloads approximately 2-4 GB.");
        setupItem.setOnAction(e -> showSetupDialog(qupath));

        // Binding: visible when environment is NOT ready
        BooleanBinding showSetup = environmentReady.not();
        setupItem.visibleProperty().bind(showSetup);

        // Setup separator - visible only with setup item
        SeparatorMenuItem setupSeparator = new SeparatorMenuItem();
        setupSeparator.visibleProperty().bind(showSetup);

        // === MAIN WORKFLOW MENU ITEMS (visible when environmentReady) ===

        // 1) Train Classifier - create a new classifier from annotations
        MenuItem trainOption = new MenuItem(res.getString("menu.training"));
        TooltipHelper.installOnMenuItem(
                trainOption,
                "Train a new deep learning pixel classifier from annotated regions.\n"
                        + "Requires at least 2 annotation classes (e.g. Foreground/Background).\n"
                        + "Supports single-image and multi-image training from project images.");
        trainOption
                .disableProperty()
                .bind(Bindings.createBooleanBinding(() -> qupath.getProject() == null, qupath.projectProperty())
                        .or(environmentReady.not()));
        trainOption.setOnAction(e -> DLClassifierController.getInstance().startWorkflow("training"));

        // 2) Apply Classifier - run inference on current image
        MenuItem inferenceOption = new MenuItem(res.getString("menu.inference"));
        TooltipHelper.installOnMenuItem(
                inferenceOption,
                "Apply a trained classifier to the current image\n"
                        + "or selected annotations.\n"
                        + "Results can be added as measurements, detection/annotation objects,\n"
                        + "or live classification overlays.");
        inferenceOption
                .disableProperty()
                .bind(Bindings.createBooleanBinding(() -> qupath.getImageData() == null, qupath.imageDataProperty())
                        .or(environmentReady.not()));
        inferenceOption.setOnAction(e -> DLClassifierController.getInstance().startWorkflow("inference"));

        // Separator between train/inference and overlay controls
        SeparatorMenuItem sep1 = new SeparatorMenuItem();

        OverlayService overlayService = OverlayService.getInstance();
        BooleanBinding noImage =
                Bindings.createBooleanBinding(() -> qupath.getImageData() == null, qupath.imageDataProperty());

        // When the user changes overlay smoothing or tile-averaging in
        // Preferences, rebuild the active overlay so the change is visible
        // immediately -- matching the old "Overlay Settings..." dialog.
        DLClassifierPreferences.overlaySmoothingProperty().addListener((obs, oldV, newV) -> {
            if (overlayService.hasOverlay()) overlayService.recreateOverlay();
        });
        DLClassifierPreferences.multiPassAveragingProperty().addListener((obs, oldV, newV) -> {
            if (overlayService.hasOverlay()) overlayService.recreateOverlay();
        });

        // 3) Select Overlay Model - choose which classifier to use for the overlay
        MenuItem selectModelOption = new MenuItem("Select Overlay Model...");
        TooltipHelper.installOnMenuItem(
                selectModelOption,
                "Choose a trained classifier for the prediction overlay.\n"
                        + "The selected model is used when toggling the overlay on/off.");
        selectModelOption.setOnAction(e -> selectOverlayModel(qupath, overlayService));
        selectModelOption.disableProperty().bind(noImage.or(environmentReady.not()));

        // 4) Toggle Prediction Overlay - simple on/off toggle
        CheckMenuItem livePredictionOption = new CheckMenuItem(res.getString("menu.toggleOverlay"));
        TooltipHelper.installOnMenuItem(
                livePredictionOption,
                "Toggle the DL classification overlay on/off.\n" + "Uses the model chosen via 'Select Overlay Model'.\n"
                        + "If no model is selected, you will be prompted to choose one.");
        // Sync CheckMenuItem state from the property (for programmatic changes)
        overlayService
                .livePredictionProperty()
                .addListener((obs, wasLive, isLive) -> livePredictionOption.setSelected(isLive));
        // Toggle overlay on/off
        livePredictionOption.setOnAction(e -> {
            if (livePredictionOption.isSelected()) {
                if (overlayService.hasOverlay()) {
                    overlayService.setLivePrediction(true);
                } else if (overlayService.hasSelectedModel()) {
                    // Model already selected - show notice then create overlay
                    showOverlayNoticeIfNeeded();
                    ImageData<BufferedImage> imageData = qupath.getImageData();
                    if (imageData != null) {
                        overlayService.createOverlayFromSelection(imageData);
                    } else {
                        livePredictionOption.setSelected(false);
                    }
                } else {
                    // No model selected - prompt user (notice shown after selection)
                    selectOverlayModel(qupath, overlayService);
                    if (!overlayService.hasOverlay()) {
                        livePredictionOption.setSelected(false);
                    }
                }
            } else {
                overlayService.removeOverlay();
            }
        });
        livePredictionOption
                .disableProperty()
                .bind(noImage.or(overlayService.trainingActiveProperty()).or(environmentReady.not()));

        // Separator before models
        SeparatorMenuItem sep2 = new SeparatorMenuItem();

        // 5) Manage Models - browse and manage saved classifiers
        MenuItem modelsOption = new MenuItem(res.getString("menu.manageModels"));
        TooltipHelper.installOnMenuItem(
                modelsOption,
                "Browse, import, export, and delete saved classifiers.\n"
                        + "View model metadata, training configuration, and class mappings.");
        modelsOption.setOnAction(e -> DLClassifierController.getInstance().startWorkflow("modelManagement"));
        modelsOption.disableProperty().bind(environmentReady.not());

        // Separator before utilities
        SeparatorMenuItem sep3 = new SeparatorMenuItem();

        // === UTILITIES SUBMENU ===
        Menu utilitiesMenu = new Menu("Utilities");

        // Free GPU Memory - disabled when environment not ready
        MenuItem freeGpuOption = new MenuItem("Free GPU Memory");
        TooltipHelper.installOnMenuItem(
                freeGpuOption,
                "Frees GPU memory the classifier is holding for inference:\n"
                        + "unloads cached models and releases PyTorch's spare GPU memory.\n"
                        + "Does not stop a training run. Use after a crash or a failed run.");
        BooleanProperty freeGpuRunning = new SimpleBooleanProperty(false);
        freeGpuOption.disableProperty().bind(freeGpuRunning.or(environmentReady.not()));
        freeGpuOption.setOnAction(e -> {
            freeGpuRunning.set(true);
            Thread clearThread = new Thread(
                    () -> {
                        try {
                            ClassifierBackend backend = BackendFactory.getBackend();
                            String result = backend.clearGPUMemory();
                            Platform.runLater(() -> {
                                freeGpuRunning.set(false);
                                if (result != null) {
                                    Dialogs.showInfoNotification(EXTENSION_NAME, result);
                                } else {
                                    UserErrors.notify(
                                            logger,
                                            EXTENSION_NAME,
                                            "Failed to clear GPU memory. Is the backend available?");
                                }
                            });
                        } catch (Exception ex) {
                            logger.error("GPU memory clear failed", ex);
                            Platform.runLater(() -> {
                                freeGpuRunning.set(false);
                                UserErrors.notify(
                                        logger, EXTENSION_NAME, "Error clearing GPU memory: " + ex.getMessage());
                            });
                        }
                    },
                    "DLClassifier-FreeGPU");
            clearThread.setDaemon(true);
            clearThread.start();
        });

        // Download Pretrained Encoders - the weights live in the shared
        // HuggingFace cache, outside the Appose environment, so a rebuilt
        // environment leaves them behind and the next training run needs the
        // network to fetch them again. At a workshop venue that is a live
        // failure mode, and it is the kind that looks like a broken extension.
        MenuItem prewarmOption = new MenuItem("Download Pretrained Encoders...");
        TooltipHelper.installOnMenuItem(
                prewarmOption,
                "Downloads the pretrained encoder weights now, so training works without a network.\n"
                        + "Also reports whether any cached weights have been superseded on the hub.\n"
                        + "Safe to re-run: anything already downloaded is left alone.");
        BooleanProperty prewarmRunning = new SimpleBooleanProperty(false);
        prewarmOption.disableProperty().bind(prewarmRunning.or(environmentReady.not()));
        prewarmOption.setOnAction(e -> {
            prewarmRunning.set(true);
            Thread t = new Thread(
                    () -> {
                        String result;
                        try {
                            result = BackendFactory.getBackend().encoderCache("prewarm");
                        } catch (Exception ex) {
                            logger.error("Encoder pre-warm failed", ex);
                            result = null;
                        }
                        String message = result;
                        Platform.runLater(() -> {
                            prewarmRunning.set(false);
                            if (message != null) {
                                Dialogs.showInfoNotification(EXTENSION_NAME, message);
                            } else {
                                UserErrors.notify(
                                        logger,
                                        EXTENSION_NAME,
                                        "Could not download the pretrained encoders. "
                                                + "Check the network and the Python Console.");
                            }
                        });
                    },
                    "DLClassifier-PrewarmEncoders");
            t.setDaemon(true);
            t.start();
        });

        // MAE Pretrain Encoder - visible when environment ready
        MenuItem maePretrainOption = new MenuItem("MAE Pretrain Encoder...");
        TooltipHelper.installOnMenuItem(
                maePretrainOption,
                "Teaches a MuViT model's encoder what your images look like, from\n"
                        + "unlabeled tiles, before you train it with annotations. Advanced;\n"
                        + "MuViT only. To use the result: open Train DL Pixel Classifier,\n"
                        + "switch to Show All Settings, pick the MuViT architecture, and choose\n"
                        + "'Use MAE pretrained encoder' under Weight Initialization.");
        maePretrainOption.setOnAction(e -> startMAEPretraining());
        maePretrainOption.disableProperty().bind(environmentReady.not());

        MenuItem sslPretrainOption = new MenuItem("SSL Pretrain Encoder...");
        TooltipHelper.installOnMenuItem(
                sslPretrainOption,
                "Self-supervised pretraining for CNN encoders (ResNet, EfficientNet).\n"
                        + "Uses SimCLR or BYOL on tiles from annotated regions.\n"
                        + "The resulting encoder can be loaded via 'Use SSL pretrained encoder'.");
        sslPretrainOption.setOnAction(e -> startSSLPretraining());
        sslPretrainOption.disableProperty().bind(environmentReady.not());

        MenuItem calibrateBNOption = new MenuItem("Calibrate model to current image...");
        TooltipHelper.installOnMenuItem(
                calibrateBNOption,
                "AdaBN (Adaptive Batch Normalization). Re-measures the brightness and\n"
                        + "contrast statistics the model uses internally, from tiles of the\n"
                        + "current image. Can reduce the drop in accuracy on images from a new\n"
                        + "scan or microscope, without labels or retraining. Saves a new model\n"
                        + "with an '_adabn' suffix; the original is kept.\n\n"
                        + "Works on models with BatchNorm or BatchRenorm layers (UNet, Fast\n"
                        + "Pretrained, Tiny UNet). MuViT, and a Tiny UNet built with GroupNorm,\n"
                        + "have neither and are refused.");
        calibrateBNOption.setOnAction(e -> startAdaBNCalibration());
        calibrateBNOption.disableProperty().bind(environmentReady.not());

        // Rebuild DL Environment - always visible so users can fix broken environments
        MenuItem rebuildItem = new MenuItem(res.getString("menu.rebuildEnvironment"));
        TooltipHelper.installOnMenuItem(
                rebuildItem,
                "Delete and re-download the Python deep learning environment.\n"
                        + "Use this if the environment becomes corrupted,\n"
                        + "or you want a fresh install.");
        rebuildItem.setOnAction(e -> rebuildEnvironment(qupath));

        // Compute environment (CPU/GPU) - always visible. This is the discoverable
        // route to the GPU switch; the preference alone was not findable, and the
        // setup wizard is only seen once.
        MenuItem computeVariantItem = new MenuItem(res.getString("menu.computeVariant"));
        TooltipHelper.installOnMenuItem(
                computeVariantItem,
                "Choose whether the Python environment is the CPU build or the\n"
                        + "CUDA (NVIDIA GPU) build, and rebuild it. GPU is many times\n"
                        + "faster; the CPU build installs on any machine.");
        computeVariantItem.setOnAction(e -> showComputeVariantDialog(qupath));

        // System Info - visible when environment ready
        MenuItem systemInfoOption = new MenuItem("System Info...");
        TooltipHelper.installOnMenuItem(
                systemInfoOption,
                "Show detailed system information including GPU status,\n"
                        + "Python package versions, and platform details.\n"
                        + "All information is copyable for bug reports.");
        systemInfoOption.setOnAction(e -> showSystemInfo());
        systemInfoOption.disableProperty().bind(environmentReady.not());

        // Python Console - visible when environment ready
        MenuItem pythonConsoleOption = new MenuItem(res.getString("menu.pythonConsole"));
        TooltipHelper.installOnMenuItem(
                pythonConsoleOption,
                "Show a live console window displaying Python process output.\n"
                        + "Useful for monitoring model loading, inference, and debugging.");
        pythonConsoleOption.setOnAction(e -> PythonConsoleWindow.getInstance().show());
        pythonConsoleOption.disableProperty().bind(environmentReady.not());

        // Where Are My Files? - always visible
        MenuItem whereFilesOption = new MenuItem("Where Are My Files?");
        TooltipHelper.installOnMenuItem(
                whereFilesOption,
                "Show all directories where this extension stores files:\n"
                        + "trained classifiers, Python environment, temp data, etc.\n"
                        + "Includes disk usage and links to open each folder.");
        whereFilesOption.setOnAction(e -> showWhereAreMyFiles());

        // Clean Up Storage
        MenuItem cleanUpOption = new MenuItem("Clean Up Storage...");
        TooltipHelper.installOnMenuItem(
                cleanUpOption,
                "Remove orphaned files from previous training sessions:\n"
                        + "temp directories, old checkpoints, and model leftovers.\n"
                        + "Shows what will be deleted before proceeding.");
        cleanUpOption.setOnAction(e -> cleanUpStorage());

        // Load Saved Training Area Issues - standalone reload entry point
        MenuItem loadIssuesOption = new MenuItem("Load Saved Training Area Issues...");
        TooltipHelper.installOnMenuItem(
                loadIssuesOption,
                "Reopen a previously saved Training Area Issues session\n"
                        + "for a specific classifier, without re-running evaluation.");
        loadIssuesOption.setOnAction(e -> openSavedTrainingIssuesDialog());
        loadIssuesOption.disableProperty().bind(environmentReady.not());

        // SSL pretraining is collapse-prone and rarely the right tool for
        // end-user workflows -- hidden by default. Toggle the
        // 'Show Developer Pretraining Options' preference to expose it.
        // Captured at install time; takes effect after restarting QuPath.
        boolean showSslOption = DLClassifierPreferences.isShowDeveloperPretrainingOptions();

        if (showSslOption) {
            utilitiesMenu
                    .getItems()
                    .addAll(
                            pythonConsoleOption,
                            whereFilesOption,
                            systemInfoOption,
                            new SeparatorMenuItem(),
                            freeGpuOption,
                            prewarmOption,
                            maePretrainOption,
                            sslPretrainOption,
                            calibrateBNOption,
                            cleanUpOption,
                            loadIssuesOption,
                            new SeparatorMenuItem(),
                            computeVariantItem,
                            rebuildItem);
        } else {
            utilitiesMenu
                    .getItems()
                    .addAll(
                            pythonConsoleOption,
                            whereFilesOption,
                            systemInfoOption,
                            new SeparatorMenuItem(),
                            freeGpuOption,
                            prewarmOption,
                            maePretrainOption,
                            calibrateBNOption,
                            cleanUpOption,
                            loadIssuesOption,
                            new SeparatorMenuItem(),
                            computeVariantItem,
                            rebuildItem);
        }

        // Report a Bug (always available -- files a GitHub issue via the shared
        // Cloudflare Worker; no GitHub account needed from the user)
        MenuItem reportBugItem = new MenuItem("Report a Bug...");
        reportBugItem.setOnAction(e -> BugReportDialog.show());

        // === BUILD FINAL MENU ===
        extensionMenu
                .getItems()
                .addAll(
                        setupItem,
                        setupSeparator,
                        trainOption,
                        inferenceOption,
                        sep1,
                        selectModelOption,
                        livePredictionOption,
                        sep2,
                        modelsOption,
                        sep3,
                        utilitiesMenu,
                        new SeparatorMenuItem(),
                        reportBugItem);

        logger.info("Menu items added for extension: {}", EXTENSION_NAME);
    }

    /**
     * Recovers a trained model from a specific checkpoint {@code .pt} file.
     * Runs {@code finalize_training.py} in the background and reports the
     * finalized model via an info notification. If no project is open, the
     * user is asked to confirm saving to the default fallback location.
     * <p>
     * Called from the project-open toast and the TrainingDialog banner,
     * both of which discover orphaned checkpoints automatically.
     */
    public static void recoverFromCheckpoint(QuPathGUI qupath, Path checkpointPath) {
        if (checkpointPath == null || !Files.isRegularFile(checkpointPath)) {
            UserErrors.notify(logger, EXTENSION_NAME, "Checkpoint file not found: " + checkpointPath);
            return;
        }

        // If no project is open, confirm with the user that recovery will
        // still proceed (finalize_training.py saves to its default location).
        if (qupath.getProject() == null) {
            Alert confirm = new Alert(Alert.AlertType.CONFIRMATION);
            confirm.setTitle("Recover Without Project");
            confirm.setHeaderText("No project is currently open");
            confirm.setContentText("The recovered model will be saved to the Python server's\n"
                    + "default model directory instead of a project folder.\n\n"
                    + "Continue?");
            DialogOwner.own(confirm);
            if (confirm.showAndWait().orElse(null) != javafx.scene.control.ButtonType.OK) {
                return;
            }
        }

        String checkpointPathStr = checkpointPath.toAbsolutePath().toString();
        logger.info("Recovering model from checkpoint: {}", checkpointPathStr);

        // Determine output directory: project classifiers dir if available
        String modelOutputDir = null;
        if (qupath.getProject() != null) {
            Path classifiersDir = qupath.getProject()
                    .getPath()
                    .getParent()
                    .resolve("classifiers")
                    .resolve("dl");
            String baseName = checkpointPath.getFileName().toString().replace(".pt", "");
            Path outputDir = classifiersDir.resolve("recovered_" + baseName);
            try {
                Files.createDirectories(outputDir);
                modelOutputDir = outputDir.toString();
            } catch (IOException ex) {
                logger.warn("Could not create output dir, using default location", ex);
            }
        }

        String finalOutputDir = modelOutputDir;
        Dialogs.showInfoNotification(EXTENSION_NAME, "Recovering model from checkpoint...\nThis may take a moment.");

        Thread recoverThread = new Thread(
                () -> {
                    try {
                        ClassifierBackend backend = BackendFactory.getBackend();
                        ClassifierClient.TrainingResult result =
                                backend.finalizeTraining(checkpointPathStr, finalOutputDir);
                        Platform.runLater(() -> {
                            String msg = String.format(
                                    "Model recovered successfully!\n\n"
                                            + "Best epoch: %d\nMean IoU: %.4f\nSaved to: %s",
                                    result.bestEpoch(), result.bestMeanIoU(), result.modelPath());
                            Dialogs.showInfoNotification(EXTENSION_NAME, msg);
                            logger.info(
                                    "Model recovered: {} (best epoch {}, mIoU {})",
                                    result.modelPath(),
                                    result.bestEpoch(),
                                    result.bestMeanIoU());
                            // Remove the source checkpoint from the central registry
                            // now that we've finalized it to a proper model. Leave
                            // any project-dir copy alone -- TrainingWorkflow cleans
                            // those up after its own runs.
                            try {
                                Path registry = CheckpointScanner.getRegistryDir();
                                if (checkpointPath.startsWith(registry)) {
                                    Files.deleteIfExists(checkpointPath);
                                }
                            } catch (IOException ignored) {
                            }
                        });
                    } catch (Exception ex) {
                        logger.error("Failed to recover from checkpoint", ex);
                        Platform.runLater(() -> UserErrors.notify(
                                logger, EXTENSION_NAME, "Failed to recover model: " + ex.getMessage()));
                    }
                },
                "DLClassifier-RecoverCheckpoint");
        recoverThread.setDaemon(true);
        recoverThread.start();
    }

    private void showSystemInfo() {
        // Collect Java-side info immediately
        StringBuilder sb = new StringBuilder();
        sb.append("=== QuPath / Extension ===\n");
        sb.append("QuPath version: ").append(GeneralTools.getVersion()).append("\n");
        String extVersion = GeneralTools.getPackageVersion(DLClassifierExtension.class);
        sb.append("Extension: ")
                .append(EXTENSION_NAME)
                .append(extVersion != null ? " v" + extVersion : "")
                .append("\n");
        sb.append("Backend mode: Appose (embedded Python)\n");

        ApposeService appose = ApposeService.getInstance();
        if (appose.isAvailable()) {
            sb.append("Appose status: initialized\n");
            sb.append("GPU type: ").append(appose.getGpuType()).append("\n");
        } else {
            String err = appose.getInitError();
            sb.append("Appose status: NOT available");
            if (err != null) sb.append(" (").append(err).append(")");
            sb.append("\n");
        }
        sb.append("Environment path: ")
                .append(ApposeService.getEnvironmentPath())
                .append("\n");
        sb.append("\n");

        sb.append("=== Java / OS ===\n");
        sb.append("OS: ")
                .append(System.getProperty("os.name"))
                .append(" ")
                .append(System.getProperty("os.version"))
                .append(" (")
                .append(System.getProperty("os.arch"))
                .append(")\n");
        sb.append("JVM: ")
                .append(System.getProperty("java.vm.name"))
                .append(" ")
                .append(System.getProperty("java.version"))
                .append("\n");
        sb.append("Max heap: ")
                .append(Runtime.getRuntime().maxMemory() / (1024 * 1024))
                .append(" MB\n");
        sb.append("Available processors: ")
                .append(Runtime.getRuntime().availableProcessors())
                .append("\n");
        sb.append("\n");

        String javaInfo = sb.toString();

        // Now run the Python system_info script for package versions & GPU details
        if (appose.isAvailable()) {
            Dialogs.showInfoNotification(EXTENSION_NAME, "Collecting system information...");
            Thread infoThread = new Thread(
                    () -> {
                        String pythonInfo;
                        try {
                            var task = appose.runTask("system_info", java.util.Map.of());
                            pythonInfo = String.valueOf(task.outputs.get("info_text"));
                        } catch (Exception ex) {
                            logger.warn("Failed to collect Python system info: {}", ex.getMessage());
                            pythonInfo = "=== Python ===\nFailed to collect: " + ex.getMessage() + "\n";
                        }

                        String fullInfo = javaInfo + pythonInfo;
                        Platform.runLater(() -> showSystemInfoDialog(fullInfo));
                    },
                    "DLClassifier-SystemInfo");
            infoThread.setDaemon(true);
            infoThread.start();
        } else {
            String fullInfo = javaInfo + "=== Python ===\nAppose service not available.\n"
                    + "Python system info requires a working Appose environment.\n";
            showSystemInfoDialog(fullInfo);
        }
    }

    /**
     * Shows the system info in a dialog with a copyable text area.
     */
    private void showSystemInfoDialog(String infoText) {
        javafx.scene.control.TextArea textArea = new javafx.scene.control.TextArea(infoText);
        textArea.setEditable(false);
        textArea.setWrapText(false);
        textArea.setFont(javafx.scene.text.Font.font("monospace", 12));
        textArea.setPrefWidth(600);
        textArea.setPrefHeight(500);

        javafx.scene.control.Dialog<Void> dialog = new javafx.scene.control.Dialog<>();
        dialog.setTitle(EXTENSION_NAME + " - System Info");
        dialog.setHeaderText("System configuration and package versions");
        dialog.getDialogPane().setContent(textArea);
        dialog.getDialogPane().getButtonTypes().add(javafx.scene.control.ButtonType.CLOSE);
        dialog.setResizable(true);

        // Add a Copy button
        javafx.scene.control.ButtonType copyType = new javafx.scene.control.ButtonType(
                "Copy to Clipboard", javafx.scene.control.ButtonBar.ButtonData.LEFT);
        dialog.getDialogPane().getButtonTypes().add(copyType);

        // Prevent the Copy button from closing the dialog
        dialog.getDialogPane().lookupButton(copyType).addEventFilter(javafx.event.ActionEvent.ACTION, event -> {
            javafx.scene.input.Clipboard clipboard = javafx.scene.input.Clipboard.getSystemClipboard();
            javafx.scene.input.ClipboardContent content = new javafx.scene.input.ClipboardContent();
            content.putString(infoText);
            clipboard.setContent(content);
            Dialogs.showInfoNotification(EXTENSION_NAME, "System info copied to clipboard.");
            event.consume();
        });

        DialogOwner.own(dialog);
        dialog.showAndWait();
    }

    /**
     * Shows a dialog listing all directories where this extension stores files,
     * with disk usage for each location and buttons to open them.
     */
    private void showWhereAreMyFiles() {
        String userHome = System.getProperty("user.home");
        String tempDir = System.getProperty("java.io.tmpdir");

        // Collect all file locations
        StringBuilder sb = new StringBuilder();

        // 1. Python environment
        Path envPath = ApposeService.getEnvironmentPath();
        sb.append("=== Python Environment (PyTorch, CUDA, dependencies) ===\n");
        sb.append("  ").append(envPath).append("\n");
        sb.append("  Size: ").append(formatDirSize(envPath)).append("\n\n");

        // 2. Project classifiers
        var project = QuPathGUI.getInstance().getProject();
        if (project != null) {
            Path projectClassifiers = project.getPath().getParent().resolve("classifiers/dl");
            sb.append("=== Project Classifiers (this project's trained models) ===\n");
            sb.append("  ").append(projectClassifiers).append("\n");
            sb.append("  Size: ").append(formatDirSize(projectClassifiers)).append("\n");
            sb.append("  Models: ").append(countSubdirs(projectClassifiers)).append("\n\n");
        } else {
            sb.append("=== Project Classifiers ===\n");
            sb.append("  No project open.\n\n");
        }

        // 3. User-level classifiers (shared across projects)
        Path userClassifiers = Path.of(userHome, ".qupath", "classifiers", "dl");
        sb.append("=== Shared Classifiers (available to all projects) ===\n");
        sb.append("  ").append(userClassifiers).append("\n");
        sb.append("  Size: ").append(formatDirSize(userClassifiers)).append("\n");
        sb.append("  Models: ").append(countSubdirs(userClassifiers)).append("\n\n");

        // 4. Default model storage (Python side)
        Path defaultModels = Path.of(userHome, ".dlclassifier", "models");
        sb.append("=== Default Model Storage (Python training output) ===\n");
        sb.append("  ").append(defaultModels).append("\n");
        sb.append("  Size: ").append(formatDirSize(defaultModels)).append("\n\n");

        // 5. Checkpoints
        Path checkpoints = Path.of(userHome, ".dlclassifier", "checkpoints");
        sb.append("=== Training Checkpoints (pause/resume state) ===\n");
        sb.append("  ").append(checkpoints).append("\n");
        sb.append("  Size: ").append(formatDirSize(checkpoints)).append("\n\n");

        // 6. Training data export
        String exportDir = DLClassifierPreferences.getTrainingExportDir();
        sb.append("=== Training Data Export (temporary tile images) ===\n");
        if (exportDir != null && !exportDir.isEmpty()) {
            sb.append("  Configured: ").append(exportDir).append("\n");
            sb.append("  Size: ").append(formatDirSize(Path.of(exportDir))).append("\n");
        } else {
            sb.append("  Using system temp: ").append(tempDir).append("\n");
        }
        sb.append("  (Normally cleaned up after training; orphaned on crash)\n\n");

        // 7. System temp - count dl-* orphans
        sb.append("=== System Temp Directory ===\n");
        sb.append("  ").append(tempDir).append("\n");
        long[] orphanInfo = countDLOrphans(Path.of(tempDir));
        sb.append("  DL classifier temp items: ").append(orphanInfo[0]).append("\n");
        if (orphanInfo[1] > 0) {
            sb.append("  Total size of DL temp items: ")
                    .append(formatBytes(orphanInfo[1]))
                    .append("\n");
        }
        if (orphanInfo[0] > 0) {
            sb.append("  (These may be orphaned from crashed/canceled training runs)\n");
        }
        sb.append("\n");

        // Summary
        sb.append("=== Notes ===\n");
        sb.append("- Trained classifiers are saved in your QuPath project's classifiers/dl/ folder.\n");
        sb.append("- The Python environment is shared across all projects (~2-4 GB).\n");
        sb.append("- Temp files (dl-training-*, dl-pause-*, dl-overlay-*) in the system temp\n");
        sb.append("  directory are safe to delete when QuPath is not training.\n");
        sb.append("- To change where training tiles are exported, go to:\n");
        sb.append("  Edit > Preferences > DL Pixel Classifier > Training Data Export Directory\n");

        // Show dialog
        showWhereAreMyFilesDialog(sb.toString());
    }

    /**
     * Shows the file locations dialog with open-folder and copy buttons.
     */
    private void showWhereAreMyFilesDialog(String infoText) {
        javafx.scene.control.TextArea textArea = new javafx.scene.control.TextArea(infoText);
        textArea.setEditable(false);
        textArea.setWrapText(false);
        textArea.setFont(javafx.scene.text.Font.font("monospace", 12));
        textArea.setPrefWidth(700);
        textArea.setPrefHeight(550);

        javafx.scene.control.Dialog<Void> dialog = new javafx.scene.control.Dialog<>();
        dialog.setTitle(EXTENSION_NAME + " - Where Are My Files?");
        dialog.setHeaderText("All directories used by the DL Pixel Classifier extension");
        dialog.getDialogPane().setContent(textArea);
        dialog.getDialogPane().getButtonTypes().add(javafx.scene.control.ButtonType.CLOSE);
        dialog.setResizable(true);

        // Copy button
        javafx.scene.control.ButtonType copyType = new javafx.scene.control.ButtonType(
                "Copy to Clipboard", javafx.scene.control.ButtonBar.ButtonData.LEFT);
        dialog.getDialogPane().getButtonTypes().add(copyType);
        dialog.getDialogPane().lookupButton(copyType).addEventFilter(javafx.event.ActionEvent.ACTION, event -> {
            javafx.scene.input.Clipboard clipboard = javafx.scene.input.Clipboard.getSystemClipboard();
            javafx.scene.input.ClipboardContent content = new javafx.scene.input.ClipboardContent();
            content.putString(infoText);
            clipboard.setContent(content);
            Dialogs.showInfoNotification(EXTENSION_NAME, "File locations copied to clipboard.");
            event.consume();
        });

        // Open Temp Folder button
        javafx.scene.control.ButtonType openTempType =
                new javafx.scene.control.ButtonType("Open Temp Folder", javafx.scene.control.ButtonBar.ButtonData.LEFT);
        dialog.getDialogPane().getButtonTypes().add(openTempType);
        dialog.getDialogPane().lookupButton(openTempType).addEventFilter(javafx.event.ActionEvent.ACTION, event -> {
            try {
                java.awt.Desktop.getDesktop().open(new java.io.File(System.getProperty("java.io.tmpdir")));
            } catch (Exception ex) {
                logger.warn("Could not open temp folder", ex);
            }
            event.consume();
        });

        DialogOwner.own(dialog);
        dialog.showAndWait();
    }

    /**
     * Formats the total size of a directory, or returns "does not exist" / "empty".
     */
    private static String formatDirSize(Path dir) {
        if (!Files.isDirectory(dir)) {
            return "(does not exist)";
        }
        try (var stream = Files.walk(dir)) {
            long totalBytes = stream.filter(Files::isRegularFile)
                    .mapToLong(p -> {
                        try {
                            return Files.size(p);
                        } catch (IOException e) {
                            return 0;
                        }
                    })
                    .sum();
            return totalBytes == 0 ? "(empty)" : formatBytes(totalBytes);
        } catch (IOException e) {
            return "(error reading)";
        }
    }

    /**
     * Counts immediate subdirectories in a directory.
     */
    private static int countSubdirs(Path dir) {
        if (!Files.isDirectory(dir)) return 0;
        try (var stream = Files.list(dir)) {
            return (int) stream.filter(Files::isDirectory).count();
        } catch (IOException e) {
            return 0;
        }
    }

    /**
     * Interactive cleanup utility: scans for orphaned files and shows the
     * user what will be deleted before proceeding.
     */
    /**
     * Presents a picker of available classifiers, then (via
     * {@link TrainingAreaIssuesDialog#openSavedSessionFromDisk}) a picker of
     * saved sessions, and reopens the dialog without re-running evaluation.
     */
    private void openSavedTrainingIssuesDialog() {
        try {
            ModelManager manager = new ModelManager();
            List<ClassifierMetadata> classifiers = manager.listClassifiers();
            if (classifiers == null || classifiers.isEmpty()) {
                Dialogs.showInfoNotification(
                        EXTENSION_NAME, "No classifiers found in project or user classifier directories.");
                return;
            }
            ClassifierMetadata metadata = Dialogs.showChoiceDialog(
                    "Load Saved Training Area Issues",
                    "Choose the classifier whose sessions you want to browse:",
                    classifiers,
                    classifiers.get(0));
            if (metadata == null) {
                return;
            }
            Path modelDir =
                    manager.getModelPath(metadata.getId()).map(Path::getParent).orElse(null);
            if (modelDir == null) {
                UserErrors.show(
                        logger,
                        EXTENSION_NAME,
                        "Could not locate model directory for classifier '" + metadata.getName() + "'.");
                return;
            }
            TrainingAreaIssuesDialog.openSavedSessionFromDisk(metadata, modelDir);
        } catch (Exception e) {
            logger.error("Failed to open saved Training Area Issues session", e);
            UserErrors.show(logger, EXTENSION_NAME, "Failed to open saved session: " + e.getMessage());
        }
    }

    private void cleanUpStorage() {
        try {
            String userHome = System.getProperty("user.home");
            Path modelsDir = Path.of(userHome, ".dlclassifier", "models");
            Path checkpointsDir = Path.of(userHome, ".dlclassifier", "checkpoints");
            Path tempDir = Path.of(System.getProperty("java.io.tmpdir"));

            StringBuilder report = new StringBuilder();
            long totalBytes = 0;
            int totalItems = 0;

            // 1. Orphaned models in ~/.dlclassifier/models/
            if (Files.isDirectory(modelsDir)) {
                try (var entries = Files.list(modelsDir)) {
                    var orphans = entries.filter(Files::isDirectory).toList();
                    if (!orphans.isEmpty()) {
                        long size = orphans.stream().mapToLong(this::dirSize).sum();
                        report.append(String.format(
                                "Orphaned model directories: %d (%.1f MB)\n  %s\n\n",
                                orphans.size(), size / (1024.0 * 1024.0), modelsDir));
                        totalBytes += size;
                        totalItems += orphans.size();
                    }
                }
            }

            // 2. Old checkpoints in ~/.dlclassifier/checkpoints/
            if (Files.isDirectory(checkpointsDir)) {
                try (var entries = Files.list(checkpointsDir)) {
                    var files = entries.filter(p -> {
                                String name = p.getFileName().toString();
                                return name.endsWith(".pt") || name.endsWith(".json");
                            })
                            .toList();
                    if (!files.isEmpty()) {
                        long size = files.stream()
                                .mapToLong(p -> {
                                    try {
                                        return Files.size(p);
                                    } catch (IOException e) {
                                        return 0;
                                    }
                                })
                                .sum();
                        report.append(String.format(
                                "Old checkpoint files: %d (%.1f MB)\n  %s\n\n",
                                files.size(), size / (1024.0 * 1024.0), checkpointsDir));
                        totalBytes += size;
                        totalItems += files.size();
                    }
                }
            }

            // 3. Orphaned temp directories (not active, any age)
            if (Files.isDirectory(tempDir)) {
                try (var entries = Files.list(tempDir)) {
                    var orphans = entries.filter(p -> {
                                String name = p.getFileName().toString();
                                return (name.startsWith("dl-training")
                                                || name.startsWith("dl-pause")
                                                || name.startsWith("dl-overlay")
                                                || name.startsWith("dl-pixel-inference")
                                                || name.startsWith("dl-rendered-overlay")
                                                || name.startsWith("dl-classifier-import"))
                                        && !Files.exists(p.resolve(
                                                qupath.ext.dlclassifier.controller.TrainingWorkflow.ACTIVE_MARKER));
                            })
                            .toList();
                    if (!orphans.isEmpty()) {
                        long size = orphans.stream().mapToLong(this::dirSize).sum();
                        report.append(String.format(
                                "Orphaned temp directories: %d (%.1f GB)\n  %s\n\n",
                                orphans.size(), size / (1024.0 * 1024.0 * 1024.0), tempDir));
                        totalBytes += size;
                        totalItems += orphans.size();
                    }
                }
            }

            // 4. Transient `disagreement/` folders inside each known classifier
            // directory. These hold the latest evaluation tiles and grow large
            // fast (full-resolution PNGs for every tile). Deleting them does
            // NOT touch saved sessions, but it does mean the Training Area
            // Issues dialog will be empty until evaluation is re-run.
            java.util.List<Path> disagreementDirs = collectDisagreementDirs();
            if (!disagreementDirs.isEmpty()) {
                long size = disagreementDirs.stream().mapToLong(this::dirSize).sum();
                report.append(String.format(
                        "Transient disagreement tile folders: %d (%.1f MB)\n"
                                + "  WARNING: these hold the latest evaluation output for each\n"
                                + "  classifier. Deleting them means you cannot reopen Training\n"
                                + "  Area Issues for that classifier without re-running evaluation.\n"
                                + "  Saved sessions (training_issues_sessions/) are NOT affected.\n\n",
                        disagreementDirs.size(), size / (1024.0 * 1024.0)));
                totalBytes += size;
                totalItems += disagreementDirs.size();
            }

            if (totalItems == 0) {
                Dialogs.showInfoNotification(EXTENSION_NAME, "No orphaned files found. Storage is clean.");
                return;
            }

            report.insert(
                    0,
                    String.format(
                            "Found %d items totaling %.1f GB that can be cleaned up:\n\n",
                            totalItems, totalBytes / (1024.0 * 1024.0 * 1024.0)));
            report.append("Delete all of the above?");

            boolean proceed = Dialogs.showConfirmDialog("Clean Up Storage", report.toString());
            if (!proceed) return;

            long deletedBytes = 0;
            int deletedItems = 0;

            // Delete orphaned models
            if (Files.isDirectory(modelsDir)) {
                try (var entries = Files.list(modelsDir)) {
                    for (Path orphan : entries.filter(Files::isDirectory).toList()) {
                        long size = dirSize(orphan);
                        deleteDirectory(orphan);
                        deletedBytes += size;
                        deletedItems++;
                    }
                }
            }

            // Delete old checkpoints
            if (Files.isDirectory(checkpointsDir)) {
                try (var entries = Files.list(checkpointsDir)) {
                    for (Path file : entries.toList()) {
                        long size = Files.size(file);
                        Files.deleteIfExists(file);
                        deletedBytes += size;
                        deletedItems++;
                    }
                }
            }

            // Delete orphaned temp dirs
            if (Files.isDirectory(tempDir)) {
                try (var entries = Files.list(tempDir)) {
                    for (Path orphan : entries.filter(p -> {
                                String name = p.getFileName().toString();
                                return (name.startsWith("dl-training")
                                                || name.startsWith("dl-pause")
                                                || name.startsWith("dl-overlay")
                                                || name.startsWith("dl-pixel-inference")
                                                || name.startsWith("dl-rendered-overlay")
                                                || name.startsWith("dl-classifier-import"))
                                        && !Files.exists(p.resolve(
                                                qupath.ext.dlclassifier.controller.TrainingWorkflow.ACTIVE_MARKER));
                            })
                            .toList()) {
                        long size = dirSize(orphan);
                        deleteDirectory(orphan);
                        deletedBytes += size;
                        deletedItems++;
                    }
                }
            }

            // Delete transient disagreement/ folders
            for (Path d : disagreementDirs) {
                long size = dirSize(d);
                deleteDirectory(d);
                deletedBytes += size;
                deletedItems++;
            }

            Dialogs.showInfoNotification(
                    EXTENSION_NAME,
                    String.format(
                            "Cleaned up %d items, freed %.1f GB",
                            deletedItems, deletedBytes / (1024.0 * 1024.0 * 1024.0)));
            logger.info(
                    "Storage cleanup: deleted {} items, freed {:.0f} MB",
                    deletedItems,
                    deletedBytes / (1024.0 * 1024.0));

        } catch (Exception e) {
            logger.error("Storage cleanup failed", e);
            UserErrors.show(logger, "Clean Up Storage", "Cleanup failed: " + e.getMessage());
        }
    }

    /**
     * Walks every known classifier directory (project + user) and returns the
     * {@code disagreement/} subfolders that actually exist on disk. Used by
     * the Clean Up Storage report so we can offer to reclaim the transient
     * evaluation tiles without touching saved sessions.
     */
    private java.util.List<Path> collectDisagreementDirs() {
        java.util.List<Path> out = new java.util.ArrayList<>();
        try {
            ModelManager mm = new ModelManager();
            for (ClassifierMetadata m : mm.listClassifiers()) {
                mm.getModelPath(m.getId())
                        .map(Path::getParent)
                        .map(p -> p.resolve("disagreement"))
                        .filter(Files::isDirectory)
                        .ifPresent(out::add);
            }
        } catch (Exception e) {
            logger.warn("Could not enumerate classifier disagreement folders: {}", e.getMessage());
        }
        return out;
    }

    private long dirSize(Path dir) {
        try (var walk = Files.walk(dir)) {
            return walk.filter(Files::isRegularFile)
                    .mapToLong(p -> {
                        try {
                            return Files.size(p);
                        } catch (IOException e) {
                            return 0;
                        }
                    })
                    .sum();
        } catch (IOException e) {
            return 0;
        }
    }

    private void deleteDirectory(Path dir) {
        try (var walk = Files.walk(dir)) {
            walk.sorted(java.util.Comparator.reverseOrder()).forEach(p -> {
                try {
                    Files.deleteIfExists(p);
                } catch (IOException ignored) {
                }
            });
        } catch (IOException e) {
            logger.debug("Could not delete directory: {}", dir, e);
        }
    }

    /**
     * Deletes orphaned dl-training-*, dl-pause-*, dl-overlay-* directories
     * from the system temp directory.  Only deletes directories older than
     * 1 hour to avoid interfering with an active training run in another
     * QuPath instance.
     */
    private static void cleanupOrphanedTempDirs() {
        try {
            Path tempDir = Path.of(System.getProperty("java.io.tmpdir"));

            // Also clean the configured export directory if set
            String exportPref = DLClassifierPreferences.getTrainingExportDir();
            java.util.List<Path> dirsToScan = new java.util.ArrayList<>();
            if (Files.isDirectory(tempDir)) dirsToScan.add(tempDir);
            if (exportPref != null && !exportPref.isEmpty()) {
                Path exportDir = Path.of(exportPref);
                if (Files.isDirectory(exportDir) && !exportDir.equals(tempDir)) {
                    dirsToScan.add(exportDir);
                }
            }
            if (dirsToScan.isEmpty()) return;

            long cutoffMs = System.currentTimeMillis() - 3_600_000; // 1 hour ago
            long deletedCount = 0;
            long deletedBytes = 0;

            for (Path scanDir : dirsToScan)
                try (var stream = Files.list(scanDir)) {
                    var orphans = stream.filter(p -> {
                                String name = p.getFileName().toString();
                                return name.startsWith("dl-training")
                                        || name.startsWith("dl-pause")
                                        || name.startsWith("dl-overlay")
                                        || name.startsWith("dl-pixel-inference")
                                        || name.startsWith("dl-rendered-overlay")
                                        || name.startsWith("dl-classifier-import");
                            })
                            .filter(p -> {
                                // Never delete directories with an active training marker.
                                // The marker is written by TrainingWorkflow when training
                                // starts and removed when it finishes.  This prevents a
                                // second QuPath instance from deleting files that a
                                // running training session needs.
                                if (Files.exists(
                                        p.resolve(qupath.ext.dlclassifier.controller.TrainingWorkflow.ACTIVE_MARKER))) {
                                    return false;
                                }
                                try {
                                    return Files.getLastModifiedTime(p).toMillis() < cutoffMs;
                                } catch (IOException e) {
                                    return false;
                                }
                            })
                            .toList();

                    for (Path orphan : orphans) {
                        try {
                            long size = 0;
                            if (Files.isDirectory(orphan)) {
                                try (var walk = Files.walk(orphan)) {
                                    size = walk.filter(Files::isRegularFile)
                                            .mapToLong(p -> {
                                                try {
                                                    return Files.size(p);
                                                } catch (IOException e) {
                                                    return 0;
                                                }
                                            })
                                            .sum();
                                }
                                try (var walk = Files.walk(orphan)) {
                                    walk.sorted(java.util.Comparator.reverseOrder())
                                            .forEach(p -> {
                                                try {
                                                    Files.deleteIfExists(p);
                                                } catch (IOException ignored) {
                                                }
                                            });
                                }
                            } else {
                                size = Files.size(orphan);
                                Files.deleteIfExists(orphan);
                            }
                            deletedCount++;
                            deletedBytes += size;
                        } catch (IOException e) {
                            logger.debug("Could not delete orphan: {}", orphan, e);
                        }
                    }
                }

            if (deletedCount > 0) {
                double mb = deletedBytes / (1024.0 * 1024.0);
                logger.info("Cleaned up {} orphaned temp directories ({} MB)", deletedCount, String.format("%.0f", mb));
                double finalMb = mb;
                Platform.runLater(() -> Dialogs.showInfoNotification(
                        EXTENSION_NAME,
                        String.format(
                                "Cleaned up %.0f MB of leftover training data " + "from previous sessions.", finalMb)));
            }
        } catch (Exception e) {
            logger.debug("Orphan cleanup failed: {}", e.getMessage());
        }
    }

    /**
     * Counts dl-* prefixed items in the temp directory and their total size.
     *
     * @return [count, totalBytes]
     */
    private static long[] countDLOrphans(Path tempDir) {
        if (!Files.isDirectory(tempDir)) return new long[] {0, 0};
        long count = 0;
        long totalSize = 0;
        try (var stream = Files.list(tempDir)) {
            var items = stream.filter(p -> p.getFileName().toString().startsWith("dl-"))
                    .toList();
            count = items.size();
            for (Path item : items) {
                if (Files.isDirectory(item)) {
                    try (var walk = Files.walk(item)) {
                        totalSize += walk.filter(Files::isRegularFile)
                                .mapToLong(p -> {
                                    try {
                                        return Files.size(p);
                                    } catch (IOException e) {
                                        return 0;
                                    }
                                })
                                .sum();
                    }
                } else {
                    totalSize += Files.size(item);
                }
            }
        } catch (IOException e) {
            // ignore
        }
        return new long[] {count, totalSize};
    }

    /**
     * Formats a byte count as a human-readable string.
     */
    private static String formatBytes(long bytes) {
        if (bytes < 1024) return bytes + " B";
        if (bytes < 1024 * 1024) return String.format("%.1f KB", bytes / 1024.0);
        if (bytes < 1024L * 1024 * 1024) return String.format("%.1f MB", bytes / (1024.0 * 1024));
        return String.format("%.2f GB", bytes / (1024.0 * 1024 * 1024));
    }

    /**
     * Shows the setup environment dialog for first-time installation.
     */
    private void showSetupDialog(QuPathGUI qupath) {
        showSetupDialog(qupath, null);
    }

    /**
     * Shows the setup dialog, optionally preselecting a compute variant.
     *
     * @param qupath         the GUI instance
     * @param initialVariant variant to preselect, or null to pick from detected hardware
     */
    private void showSetupDialog(QuPathGUI qupath, ComputeVariant initialVariant) {
        SetupEnvironmentDialog dialog = new SetupEnvironmentDialog(
                qupath.getStage(),
                () -> {
                    environmentReady.set(true);
                    serverAvailable = true;
                    logger.info("Environment setup completed via dialog");
                },
                target -> switchComputeVariant(qupath, target),
                initialVariant);
        dialog.show();
    }

    /**
     * Switches the compute environment between CPU and GPU.
     * <p>
     * The two variants install under different names, so they sit side by
     * side: the current environment is KEPT, and switching back later reuses it
     * instead of downloading it again. This follows QP-CAT, whose setup flow is
     * the tested one. This method used to delete the current environment first,
     * which removed the only working environment before the new one was proven;
     * when a GPU install then failed, the CPU fallback had to download
     * everything again.
     * <p>
     * The old environment is not orphaned: once the new one is built and
     * verified, ApposeService offers to remove the one it replaced, defaulting
     * to Keep. The service is detached rather than merely shut down, so the
     * environment path re-resolves from the new variant instead of continuing
     * to report the old environment.
     *
     * @param qupath the GUI instance
     * @param target the variant to install
     */
    private void switchComputeVariant(QuPathGUI qupath, ComputeVariant target) {
        ComputeVariant current = ComputeVariant.fromId(DLClassifierPreferences.getEnvVariant());
        if (current == target) {
            Dialogs.showInfoNotification(
                    EXTENSION_NAME, "Already using the " + target.displayLabel() + " environment.");
            return;
        }

        boolean targetBuilt = ApposeEnvLocation.isBuilt(
                ApposeEnvLocation.resolve(DLClassifierPreferences.getEnvBaseDir(), target.envName()));

        StringBuilder message = new StringBuilder()
                .append("Current: ")
                .append(current.displayLabel())
                .append("\n")
                .append(gpuSummaryIfKnown())
                .append("\n\nSwitch the Python environment to:\n  ")
                .append(target.displayLabel())
                .append("\n\n")
                .append(
                        targetBuilt
                                ? "That environment is already installed, so this is quick.\n"
                                : "That environment is downloaded now (~2-4 GB).\n")
                .append("The ")
                .append(current.name())
                .append(" environment is kept, so switching back\n")
                .append("does not download it again.\n");
        GpuProbe.Result probe = GpuProbe.cachedResult();
        if (target == ComputeVariant.GPU && probe != null && !probe.nvidiaPresent()) {
            // Do not silently let someone spend a 2-4 GB download on an
            // environment that cannot install. Setup falls back to CPU if it
            // fails, so this is a warning rather than a block.
            message.append("\n[!] No NVIDIA GPU was detected on this machine. The GPU ")
                    .append("environment may fail to install; setup will fall back to CPU if it does.\n");
        }
        message.append("\nTrained classifiers and settings are NOT affected. Continue?");

        if (!Dialogs.showConfirmDialog(res.getString("menu.computeVariant"), message.toString())) {
            return;
        }

        // Detaching stops the worker, which can wait 5 s behind the service's lock: off the
        // JavaFX thread. The preference changes only once the old environment is let go.
        environmentReady.set(false);
        serverAvailable = false;
        BackgroundJob.start(
                "DLClassifier-SwitchVariant",
                logger,
                () -> {
                    ApposeService.getInstance().detachEnvironment();
                    return JobOutcome.ok();
                },
                ended -> {
                    if (!ended.isOk()) {
                        UserErrors.notify(
                                logger,
                                EXTENSION_NAME,
                                "Could not stop the Python service to switch environments: " + ended.reason());
                        return;
                    }
                    DLClassifierPreferences.setEnvVariant(target.name());
                    logger.info(
                            "Compute variant switched from {} to {} ({}); the {} environment is kept",
                            current.name(),
                            target.name(),
                            targetBuilt ? "already built, reusing it" : "to be downloaded",
                            current.name());
                    showSetupDialog(qupath, target);
                });
    }

    /**
     * The probe summary, or a neutral line when the probe has not landed yet.
     * Never blocks: this runs on the JavaFX thread.
     *
     * @return a one-line hardware summary
     */
    private static String gpuSummaryIfKnown() {
        GpuProbe.Result probe = GpuProbe.cachedResult();
        return probe != null ? probe.summary() : "NVIDIA GPU detection has not finished yet.";
    }

    /**
     * Entry point for the "Compute Environment (CPU / GPU)" menu item.
     * <p>
     * There are exactly two variants, so this offers the one the user is not on
     * and lets {@link #switchComputeVariant} do the confirming -- one dialog
     * carrying the current state, the detected hardware, and the download size,
     * rather than two stacked prompts.
     *
     * @param qupath the GUI instance
     */
    private void showComputeVariantDialog(QuPathGUI qupath) {
        ComputeVariant current = ComputeVariant.fromId(DLClassifierPreferences.getEnvVariant());
        switchComputeVariant(qupath, current == ComputeVariant.GPU ? ComputeVariant.CPU : ComputeVariant.GPU);
    }

    /**
     * Rebuilds the DL environment by shutting down, deleting, and re-setting up.
     */
    private void rebuildEnvironment(QuPathGUI qupath) {
        boolean confirm = Dialogs.showConfirmDialog(
                res.getString("menu.rebuildEnvironment"),
                "This will shut down the Python service, delete the current environment,\n"
                        + "and re-download all dependencies (~2-4 GB).\n\n"
                        + "Continue?");
        if (!confirm) {
            return;
        }

        // Stopping the worker can wait 5 s and the delete removes a multi-GB tree, both behind
        // the service's lock: off the JavaFX thread.
        environmentReady.set(false);
        serverAvailable = false;
        Dialogs.showInfoNotification(EXTENSION_NAME, "Removing the Python environment...");
        BackgroundJob.start(
                "DLClassifier-RebuildEnv",
                logger,
                () -> {
                    ApposeService.getInstance().shutdown();
                    ApposeService.getInstance().deleteEnvironment();
                    return JobOutcome.ok();
                },
                ended -> {
                    if (!ended.isOk()) {
                        UserErrors.notify(logger, EXTENSION_NAME, "Failed to delete environment: " + ended.reason());
                        return;
                    }
                    showSetupDialog(qupath);
                });
    }

    /**
     * Launches the MAE pretraining workflow: health check, config dialog, progress monitor.
     */
    private void startMAEPretraining() {
        Dialogs.showInfoNotification(EXTENSION_NAME, "Connecting to classification backend...");

        CompletableFuture.supplyAsync(() -> DLClassifierChecks.checkServerHealth())
                .thenAcceptAsync(
                        healthy -> {
                            if (healthy) {
                                showMAEPretrainingDialog();
                            } else {
                                String versionWarning = ApposeClassifierBackend.getVersionWarning();
                                if (versionWarning != null && !versionWarning.isEmpty()) {
                                    UserErrors.notify(
                                            logger,
                                            EXTENSION_NAME,
                                            "Python environment is out of date.\n"
                                                    + "Go to Utilities > Rebuild DL Environment to update.");
                                } else {
                                    UserErrors.notify(
                                            logger,
                                            EXTENSION_NAME,
                                            "Cannot connect to classification backend.\n\n"
                                                    + "If this is the first launch, the Python environment\n"
                                                    + "may still be downloading (~2-4 GB). Check the QuPath\n"
                                                    + "log for progress and try again in a few minutes.");
                                }
                            }
                        },
                        Platform::runLater);
    }

    /**
     * Shows the MAE pretraining config dialog and launches pretraining on success.
     */
    private void showMAEPretrainingDialog() {
        var configOpt = MAEPretrainingDialog.showDialog();
        if (configOpt.isEmpty()) return;

        var config = configOpt.get();

        // Ensure output directory exists
        try {
            Files.createDirectories(config.outputDir());
        } catch (IOException e) {
            UserErrors.notify(logger, EXTENSION_NAME, "Cannot create output directory: " + e.getMessage());
            return;
        }

        // Project mode: make sure a temp tile dir can be created before opening progress
        final Path projectTempTileDir;
        if (config.sourceMode() == MAEPretrainingDialog.SourceMode.PROJECT_IMAGES) {
            try {
                // Use the configured training data export directory if set,
                // otherwise fall back to system temp
                String exportDirPref = DLClassifierPreferences.getTrainingExportDir();
                if (exportDirPref != null && !exportDirPref.isEmpty()) {
                    Path exportBase = Path.of(exportDirPref);
                    Files.createDirectories(exportBase);
                    projectTempTileDir = Files.createTempDirectory(exportBase, "mae-patches-");
                } else {
                    projectTempTileDir = Files.createTempDirectory("mae-patches-");
                }
            } catch (IOException e) {
                UserErrors.notify(logger, EXTENSION_NAME, "Cannot create temp tile directory: " + e.getMessage());
                return;
            }
        } else {
            projectTempTileDir = null;
        }

        // Get Appose backend (MAE pretraining is Appose-only)
        ClassifierBackend backend = BackendFactory.getBackend();
        if (!(backend instanceof ApposeClassifierBackend apposeBackend)) {
            UserErrors.notify(logger, EXTENSION_NAME, "MAE pretraining requires the Appose backend.");
            return;
        }

        // Create progress monitor for pretraining (loss chart + pause/stop)
        ProgressMonitorController progress = ProgressMonitorController.forPretraining();
        progress.show();

        // Tracks the currently-active pretraining job ID. Pause writes a signal
        // file keyed on this ID; the field is updated on resume so subsequent
        // pause/finalize calls hit the live worker.
        final String[] currentJobId = {null};
        final String runName = String.valueOf(config.config().getOrDefault("run_name", ""));
        final int totalEpochs = ((Number) config.config().getOrDefault("epochs", 100)).intValue();

        progress.setOnPause(v -> {
            if (currentJobId[0] != null) {
                try {
                    apposeBackend.pauseTraining(currentJobId[0]);
                    progress.log("Pause requested -- will pause after current epoch");
                } catch (IOException ex) {
                    logger.error("Failed to write pause signal", ex);
                    progress.log("ERROR: failed to write pause signal: " + ex.getMessage());
                }
            }
        });

        final boolean[] cleanupDeferred = {false};
        Runnable maeCleanup = () -> {
            if (projectTempTileDir != null) {
                try {
                    deleteRecursive(projectTempTileDir);
                    logger.info("Deleted MAE temp tile dir {}", projectTempTileDir);
                } catch (IOException ex) {
                    logger.warn("Failed to delete MAE temp tile dir {}: {}", projectTempTileDir, ex.toString());
                }
            }
        };

        Thread pretrainThread = new Thread(
                () -> {
                    try {
                        // Same reasons as TrainingWorkflow: overlay tile requests race the
                        // run on the shared worker and compete with it for GPU memory.
                        OverlayService.getInstance().suspendForTraining();
                        Path effectiveDataPath = config.dataPath();
                        if (config.sourceMode() == MAEPretrainingDialog.SourceMode.PROJECT_IMAGES) {
                            progress.log("Extracting MAE tiles from "
                                    + config.projectImages().size() + " project image(s) into " + projectTempTileDir);
                            progress.setStatus("Extracting MAE tiles...");
                            extractMAETilesFromProject(config, projectTempTileDir, progress);
                            effectiveDataPath =
                                    projectTempTileDir.resolve("train").resolve("images");
                            if (!Files.isDirectory(effectiveDataPath)) {
                                throw new IOException("MAE tile extraction produced no tiles under "
                                        + effectiveDataPath + ". Ensure selected images have "
                                        + "Tissue-classed annotations.");
                            }
                            progress.log("MAE tile extraction complete; using tiles from " + effectiveDataPath);
                        }

                        logger.info(
                                "Starting MAE pretraining: run={}, model={}, epochs={}, data={}",
                                runName,
                                config.config().get("model_config"),
                                config.config().get("epochs"),
                                effectiveDataPath);
                        progress.log("MAE pretraining starting" + (runName.isEmpty() ? "" : " (run: " + runName + ")")
                                + "...");
                        progress.log("Model: " + config.config().get("model_config")
                                + ", patch=" + config.config().get("patch_size")
                                + ", scales=" + config.config().get("level_scales"));
                        progress.log("Training: " + config.config().get("epochs")
                                + " epochs, batch=" + config.config().get("batch_size")
                                + ", lr=" + config.config().get("learning_rate")
                                + ", mask=" + config.config().get("mask_ratio"));
                        progress.log("Data: " + effectiveDataPath);
                        progress.log("Output: " + config.outputDir());
                        final Path dataPathForRun = effectiveDataPath;

                        Consumer<ClassifierClient.TrainingProgress> progressCb = buildPretrainProgressCallback(
                                progress, "Pretraining", runName, totalEpochs, new int[] {-1});

                        ClassifierClient.TrainingResult result = apposeBackend.startPretraining(
                                config.config(),
                                dataPathForRun,
                                config.outputDir(),
                                progressCb,
                                progress::isCancelled,
                                newJobId -> {
                                    currentJobId[0] = newJobId;
                                    progress.onTrainingJobStarted();
                                },
                                () -> cancelSaveModeToString(progress.getCancelSaveMode()));

                        if (result != null && result.isPaused()) {
                            cleanupDeferred[0] = true;
                        }

                        handlePretrainResult(
                                "MAE",
                                "pretrain_mae",
                                apposeBackend,
                                result,
                                progress,
                                config.outputDir(),
                                runName,
                                currentJobId,
                                dataPathForRun,
                                maeCleanup);

                    } catch (IOException e) {
                        if (progress.isCancelled()) {
                            progress.complete(false, "MAE pretraining canceled.");
                            logger.info("MAE pretraining canceled by user");
                        } else {
                            logger.error("MAE pretraining failed", e);
                            progress.log("ERROR: " + e.getMessage());
                            progress.complete(false, "MAE pretraining failed: " + e.getMessage());
                            Platform.runLater(() -> UserErrors.notify(
                                    logger, EXTENSION_NAME, "MAE pretraining failed: " + e.getMessage()));
                        }
                    } finally {
                        OverlayService.getInstance().resumeAfterTraining();
                        if (!cleanupDeferred[0]) {
                            maeCleanup.run();
                        }
                    }
                },
                "DLClassifier-MAEPretrain");
        pretrainThread.setDaemon(true);
        pretrainThread.start();
    }

    /**
     * Runs AnnotationExtractor on the MAE config's project images, writing
     * tiles gated by the "Tissue" class to {@code tempDir/train/images}.
     * Then enforces the per-run total tile cap by shuffling and deleting
     * surplus tiles.
     */
    private static void extractMAETilesFromProject(
            MAEPretrainingDialog.MAEPretrainingConfig config, Path tempDir, ProgressMonitorController progress)
            throws IOException {

        List<qupath.lib.projects.ProjectImageEntry<java.awt.image.BufferedImage>> entries = config.projectImages();
        if (entries == null || entries.isEmpty()) {
            throw new IOException("No project images selected for MAE extraction");
        }

        // Derive a ChannelConfiguration from the first image. MAE doesn't care
        // about channel names; we just need a shape + bit depth consistent with
        // what the extractor will write.
        qupath.ext.dlclassifier.model.ChannelConfiguration channelConfig;
        try (var imageData = entries.get(0).readImageData().getServer()) {
            int bitDepth = imageData.getPixelType().getBitsPerPixel();
            int nCh = imageData.nChannels();
            java.util.List<Integer> idx = new java.util.ArrayList<>();
            java.util.List<String> names = new java.util.ArrayList<>();
            for (int i = 0; i < nCh; i++) {
                idx.add(i);
                names.add(imageData.getChannel(i).getName());
            }
            channelConfig = qupath.ext.dlclassifier.model.ChannelConfiguration.builder()
                    .selectedChannels(idx)
                    .channelNames(names)
                    .bitDepth(bitDepth)
                    .normalizationStrategy(
                            qupath.ext.dlclassifier.model.ChannelConfiguration.NormalizationStrategy.PERCENTILE_99)
                    .build();
        } catch (Exception ex) {
            throw new IOException("Failed to derive channel config: " + ex.getMessage(), ex);
        }

        // Delegate to AnnotationExtractor using "Tissue" as the only class. The
        // existing extractor already handles context padding, uint8/raw split,
        // and manifest writing. MAE will ignore masks.
        qupath.ext.dlclassifier.utilities.AnnotationExtractor.ExportResult result =
                qupath.ext.dlclassifier.utilities.AnnotationExtractor.exportFromProject(
                        entries,
                        config.extractionTileSize(),
                        channelConfig,
                        java.util.List.of(qupath.ext.dlclassifier.utilities.TissueDetectionUtility.TISSUE_CLASS_NAME),
                        tempDir,
                        0.0, // validation split -- all to train/
                        3, // line stroke width (irrelevant for polygon tissue annotations)
                        java.util.Collections.emptyMap(),
                        config.extractionDownsample(),
                        1,
                        0,
                        java.util.Collections.emptySet(),
                        java.util.Collections.emptySet());

        int totalTiles = result.totalPatches();
        progress.log("Extracted " + totalTiles + " tiles total");

        int cap = config.maxTilesTotal();
        if (cap > 0 && totalTiles > cap) {
            capTilesTotal(tempDir, cap, progress);
        }
    }

    /**
     * Keeps {@code cap} randomly chosen tiles in {@code tempDir/train/images}
     * (with their corresponding masks and context tiles, if present), deleting
     * the rest.
     */
    private static void capTilesTotal(Path tempDir, int cap, ProgressMonitorController progress) throws IOException {
        Path imagesDir = tempDir.resolve("train").resolve("images");
        Path masksDir = tempDir.resolve("train").resolve("masks");
        Path contextDir = tempDir.resolve("train").resolve("context");
        if (!Files.isDirectory(imagesDir)) return;

        java.util.List<Path> imageFiles = new java.util.ArrayList<>();
        try (var stream = Files.list(imagesDir)) {
            stream.filter(Files::isRegularFile).forEach(imageFiles::add);
        }
        if (imageFiles.size() <= cap) return;

        java.util.Collections.shuffle(imageFiles, new java.util.Random(0xC0FFEE));
        int removed = 0;
        for (int i = cap; i < imageFiles.size(); i++) {
            Path img = imageFiles.get(i);
            try {
                Files.deleteIfExists(img);
            } catch (IOException ignored) {
            }
            String base = img.getFileName().toString().replaceFirst("\\.(tiff?|raw)$", "");
            Path mask = masksDir.resolve(base + ".png");
            try {
                Files.deleteIfExists(mask);
            } catch (IOException ignored) {
            }
            if (Files.isDirectory(contextDir)) {
                for (String ext : new String[] {".tiff", ".tif", ".raw"}) {
                    try {
                        Files.deleteIfExists(contextDir.resolve(base + ext));
                    } catch (IOException ignored) {
                    }
                }
            }
            removed++;
        }
        progress.log("Capped MAE tiles to " + cap + " (removed " + removed + ")");
    }

    // ==================== SSL Pretraining ====================

    private void startSSLPretraining() {
        Dialogs.showInfoNotification(EXTENSION_NAME, "Connecting to classification backend...");

        CompletableFuture.supplyAsync(() -> DLClassifierChecks.checkServerHealth())
                .thenAcceptAsync(
                        healthy -> {
                            if (healthy) {
                                showSSLPretrainingDialog();
                            } else {
                                String versionWarning = ApposeClassifierBackend.getVersionWarning();
                                if (versionWarning != null && !versionWarning.isEmpty()) {
                                    UserErrors.notify(
                                            logger,
                                            EXTENSION_NAME,
                                            "Python environment is out of date.\n"
                                                    + "Go to Utilities > Rebuild DL Environment to update.");
                                } else {
                                    UserErrors.notify(
                                            logger,
                                            EXTENSION_NAME,
                                            "Cannot connect to classification backend.\n\n"
                                                    + "If this is the first launch, the Python environment\n"
                                                    + "may still be downloading. Check the QuPath log\n"
                                                    + "for progress and try again in a few minutes.");
                                }
                            }
                        },
                        Platform::runLater);
    }

    private void showSSLPretrainingDialog() {
        var configOpt = SSLPretrainingDialog.showDialog();
        if (configOpt.isEmpty()) return;

        var config = configOpt.get();

        try {
            Files.createDirectories(config.outputDir());
        } catch (IOException e) {
            UserErrors.notify(logger, EXTENSION_NAME, "Cannot create output directory: " + e.getMessage());
            return;
        }

        final Path projectTempTileDir;
        if (config.sourceMode() == SSLPretrainingDialog.SourceMode.PROJECT_IMAGES) {
            try {
                // Use the configured training data export directory if set,
                // otherwise fall back to system temp
                String exportDirPref = DLClassifierPreferences.getTrainingExportDir();
                if (exportDirPref != null && !exportDirPref.isEmpty()) {
                    Path exportBase = Path.of(exportDirPref);
                    Files.createDirectories(exportBase);
                    projectTempTileDir = Files.createTempDirectory(exportBase, "ssl-patches-");
                } else {
                    projectTempTileDir = Files.createTempDirectory("ssl-patches-");
                }
            } catch (IOException e) {
                UserErrors.notify(logger, EXTENSION_NAME, "Cannot create temp tile directory: " + e.getMessage());
                return;
            }
        } else {
            projectTempTileDir = null;
        }

        ClassifierBackend backend = BackendFactory.getBackend();
        if (!(backend instanceof ApposeClassifierBackend apposeBackend)) {
            UserErrors.notify(logger, EXTENSION_NAME, "SSL pretraining requires the Appose backend.");
            return;
        }

        ProgressMonitorController progress = ProgressMonitorController.forSSLPretraining();
        progress.show();

        final String[] currentJobId = {null};
        final String runName = String.valueOf(config.config().getOrDefault("run_name", ""));
        final int totalEpochs = ((Number) config.config().getOrDefault("epochs", 100)).intValue();
        progress.setOnPause(v -> {
            if (currentJobId[0] != null) {
                try {
                    apposeBackend.pauseTraining(currentJobId[0]);
                    progress.log("Pause requested -- will pause after current epoch");
                } catch (IOException ex) {
                    logger.error("Failed to write pause signal", ex);
                    progress.log("ERROR: failed to write pause signal: " + ex.getMessage());
                }
            }
        });

        final boolean[] cleanupDeferred = {false};
        Runnable sslCleanup = () -> {
            if (projectTempTileDir != null) {
                try {
                    deleteRecursive(projectTempTileDir);
                    logger.info("Deleted SSL temp tile dir {}", projectTempTileDir);
                } catch (IOException ex) {
                    logger.warn("Failed to delete SSL temp tile dir {}: {}", projectTempTileDir, ex.toString());
                }
            }
        };

        Thread pretrainThread = new Thread(
                () -> {
                    try {
                        // Same reasons as TrainingWorkflow: overlay tile requests race the
                        // run on the shared worker and compete with it for GPU memory.
                        OverlayService.getInstance().suspendForTraining();
                        Path effectiveDataPath = config.dataPath();
                        if (config.sourceMode() == SSLPretrainingDialog.SourceMode.PROJECT_IMAGES) {
                            int nImages = config.projectImages().size();
                            progress.log("Extracting SSL tiles from " + nImages + " project image(s) into "
                                    + projectTempTileDir);
                            progress.setStatus("Extracting tiles (" + nImages + " images)...");

                            // Disk space pre-check
                            long estimatedBytes = (long) config.extractionTileSize()
                                    * config.extractionTileSize()
                                    * 3
                                    * 4
                                    * Math.min(config.maxTilesTotal(), 200000);
                            long freeBytes = projectTempTileDir.toFile().getUsableSpace();
                            if (freeBytes > 0 && estimatedBytes > freeBytes * 0.8) {
                                progress.log(String.format(
                                        "WARNING: Estimated %.1f GB needed, %.1f GB free on %s",
                                        estimatedBytes / 1e9, freeBytes / 1e9, projectTempTileDir.getRoot()));
                            }

                            extractSSLTilesFromProject(config, projectTempTileDir, progress);
                            effectiveDataPath =
                                    projectTempTileDir.resolve("train").resolve("images");
                            if (!Files.isDirectory(effectiveDataPath)) {
                                throw new IOException("SSL tile extraction produced no tiles under "
                                        + effectiveDataPath + ". Ensure selected images have "
                                        + "annotations of the selected classes.");
                            }
                            progress.log("SSL tile extraction complete; using tiles from " + effectiveDataPath);
                        }

                        String method = (String) config.config().get("method");
                        String encoder = (String) config.config().get("encoder_name");
                        Map<String, Object> sslCfg = config.config();
                        logger.info(
                                "Starting SSL pretraining: method={}, encoder={}, epochs={}, data={}",
                                method,
                                encoder,
                                sslCfg.get("epochs"),
                                effectiveDataPath);
                        progress.log("SSL pretraining starting...");
                        progress.log("Method: " + method + ", Backbone: " + encoder);
                        progress.log("Training: " + sslCfg.get("epochs")
                                + " epochs, batch=" + sslCfg.get("batch_size")
                                + ", lr=" + sslCfg.get("learning_rate")
                                + ", warmup=" + sslCfg.get("warmup_epochs") + " epochs"
                                + ", weight_decay=" + sslCfg.get("weight_decay")
                                + ", scale_lr_by_batch=" + sslCfg.get("scale_lr_by_batch"));
                        if ("byol".equalsIgnoreCase(method)) {
                            progress.log("BYOL: ema_decay=" + sslCfg.get("ema_decay")
                                    + " -> " + sslCfg.get("ema_decay_final")
                                    + ", projection_dim=" + sslCfg.get("projection_dim"));
                        } else {
                            progress.log("SimCLR: temperature=" + sslCfg.get("temperature") + ", projection_dim="
                                    + sslCfg.get("projection_dim"));
                        }
                        progress.log("Augmentation: tile_size=" + sslCfg.get("tile_size") + ", stain_aug="
                                + sslCfg.get("stain_aug"));
                        Object srcModel = sslCfg.get("pretrained_model_path");
                        if (srcModel != null && !srcModel.toString().isBlank()) {
                            progress.log("Domain-adaptive source: " + srcModel);
                        }
                        progress.log("Data: " + effectiveDataPath);
                        progress.log("Output: " + config.outputDir());
                        final Path dataPathForRun = effectiveDataPath;

                        Consumer<ClassifierClient.TrainingProgress> sslProgressCb =
                                buildSSLPretrainProgressCallback(progress, runName, totalEpochs, new int[] {-1});

                        ClassifierClient.TrainingResult result = apposeBackend.startSSLPretraining(
                                config.config(),
                                dataPathForRun,
                                config.outputDir(),
                                sslProgressCb,
                                progress::isCancelled,
                                newJobId -> {
                                    currentJobId[0] = newJobId;
                                    progress.onTrainingJobStarted();
                                },
                                () -> cancelSaveModeToString(progress.getCancelSaveMode()));

                        if (result != null && result.isPaused()) {
                            // Temp tile dir is still needed for resume; let
                            // handlePretrainResult run cleanup at the actual end.
                            cleanupDeferred[0] = true;
                        }

                        handlePretrainResult(
                                "SSL",
                                "pretrain_ssl",
                                apposeBackend,
                                result,
                                progress,
                                config.outputDir(),
                                runName,
                                currentJobId,
                                dataPathForRun,
                                sslCleanup);

                    } catch (IOException e) {
                        if (progress.isCancelled()) {
                            progress.complete(false, "SSL pretraining canceled.");
                            logger.info("SSL pretraining canceled by user");
                        } else {
                            logger.error("SSL pretraining failed", e);
                            progress.log("ERROR: " + e.getMessage());
                            progress.complete(false, "SSL pretraining failed: " + e.getMessage());
                            Platform.runLater(() -> UserErrors.notify(
                                    logger, EXTENSION_NAME, "SSL pretraining failed: " + e.getMessage()));
                        }
                    } finally {
                        OverlayService.getInstance().resumeAfterTraining();
                        if (!cleanupDeferred[0]) {
                            sslCleanup.run();
                        }
                    }
                },
                "DLClassifier-SSLPretrain");
        pretrainThread.setDaemon(true);
        pretrainThread.start();
    }

    /**
     * Extracts tiles from user-selected annotation classes for SSL pretraining.
     * Same approach as MAE extraction but with configurable annotation classes.
     */
    private static void extractSSLTilesFromProject(
            SSLPretrainingDialog.SSLPretrainingConfig config, Path tempDir, ProgressMonitorController progress)
            throws IOException {

        List<qupath.lib.projects.ProjectImageEntry<java.awt.image.BufferedImage>> entries = config.projectImages();
        if (entries == null || entries.isEmpty()) {
            throw new IOException("No project images selected for SSL extraction");
        }

        List<String> annotationClasses = config.annotationClasses();
        if (annotationClasses == null || annotationClasses.isEmpty()) {
            throw new IOException("No annotation classes selected for SSL extraction");
        }

        // Derive ChannelConfiguration from first image
        qupath.ext.dlclassifier.model.ChannelConfiguration channelConfig;
        try (var imageData = entries.get(0).readImageData().getServer()) {
            int bitDepth = imageData.getPixelType().getBitsPerPixel();
            int nCh = imageData.nChannels();
            java.util.List<Integer> idx = new java.util.ArrayList<>();
            java.util.List<String> names = new java.util.ArrayList<>();
            for (int i = 0; i < nCh; i++) {
                idx.add(i);
                names.add(imageData.getChannel(i).getName());
            }
            channelConfig = qupath.ext.dlclassifier.model.ChannelConfiguration.builder()
                    .selectedChannels(idx)
                    .channelNames(names)
                    .bitDepth(bitDepth)
                    .normalizationStrategy(
                            qupath.ext.dlclassifier.model.ChannelConfiguration.NormalizationStrategy.PERCENTILE_99)
                    .build();
        } catch (Exception ex) {
            throw new IOException("Failed to derive channel config: " + ex.getMessage(), ex);
        }

        qupath.ext.dlclassifier.utilities.AnnotationExtractor.ExportResult result =
                qupath.ext.dlclassifier.utilities.AnnotationExtractor.exportFromProject(
                        entries,
                        config.extractionTileSize(),
                        channelConfig,
                        annotationClasses,
                        tempDir,
                        0.0, // validation split -- all to train/
                        3, // line stroke width
                        java.util.Collections.emptyMap(),
                        config.extractionDownsample(),
                        1,
                        0,
                        java.util.Collections.emptySet(),
                        java.util.Collections.emptySet());

        int totalTiles = result.totalPatches();
        progress.log("Extracted " + totalTiles + " tiles total from " + annotationClasses.size()
                + " annotation class(es): " + annotationClasses);

        int cap = config.maxTilesTotal();
        if (cap > 0 && totalTiles > cap) {
            capTilesTotal(tempDir, cap, progress);
        }
    }

    /**
     * Launches AdaBN ('Calibrate model to current image').
     * <p>
     * Samples N random tiles from the currently-open image at the model's
     * training tile size, then calls {@code calibrate_batchnorm} on the
     * Python side to recompute BN running stats. Saves a new model with
     * the {@code _adabn} suffix; the source model is untouched.
     */
    private void startAdaBNCalibration() {
        QuPathGUI qupathGui = QuPathGUI.getInstance();
        ImageData<BufferedImage> imageData = qupathGui.getImageData();
        if (imageData == null) {
            Dialogs.showWarningNotification(EXTENSION_NAME, "AdaBN needs an open image to sample tiles from.");
            return;
        }

        var configOpt = AdaBNDialog.showDialog();
        if (configOpt.isEmpty()) return;
        AdaBNDialog.AdaBNConfig adaConfig = configOpt.get();

        ClassifierBackend backend = BackendFactory.getBackend();
        if (!(backend instanceof ApposeClassifierBackend apposeBackend)) {
            UserErrors.notify(logger, EXTENSION_NAME, "AdaBN requires the Appose backend.");
            return;
        }

        ModelManager modelManager = new ModelManager();
        ClassifierMetadata classifier = modelManager.loadClassifier(adaConfig.classifierId());
        if (classifier == null) {
            UserErrors.notify(
                    logger, EXTENSION_NAME, "Could not load classifier metadata for " + adaConfig.classifierId());
            return;
        }
        java.util.Optional<Path> modelFile = modelManager.getModelPath(adaConfig.classifierId());
        if (modelFile.isEmpty()) {
            UserErrors.notify(logger, EXTENSION_NAME, "Could not locate model files for " + classifier.getName());
            return;
        }
        Path sourceModelDir = modelFile.get().getParent();

        // Tile size: prefer trainingTileSizePx (post-0.7.9), fall back to inputWidth.
        int tileSize = classifier.getTrainingTileSizePx() > 0
                ? classifier.getTrainingTileSizePx()
                : classifier.getInputWidth();
        if (tileSize <= 0) {
            UserErrors.notify(logger, EXTENSION_NAME, "Classifier metadata has no usable tile size.");
            return;
        }

        // Output directory: parallel to source, '<id>_adabn' (deduped if exists).
        Path adaOutputDir =
                sourceModelDir.resolveSibling(sourceModelDir.getFileName().toString() + "_adabn");
        int dedupe = 1;
        while (Files.exists(adaOutputDir)) {
            adaOutputDir =
                    sourceModelDir.resolveSibling(sourceModelDir.getFileName().toString() + "_adabn_" + (++dedupe));
        }
        final Path outputDirFinal = adaOutputDir;

        // Reconstruct ChannelConfiguration from metadata (mirrors DLClassifierScripts).
        ChannelConfiguration channelConfig = ChannelConfiguration.builder()
                // The channels the model was actually trained on, not a
                // positional range. See ClassifierMetadata.selectedChannels.
                .selectedChannels(classifier.getSelectedChannelsOrRange())
                .channelNames(
                        classifier.getExpectedChannelNames().isEmpty()
                                ? List.of("Red", "Green", "Blue")
                                : classifier.getExpectedChannelNames())
                .bitDepth(classifier.getBitDepthTrained())
                .normalizationStrategy(classifier.getNormalizationStrategy())
                // Carry the trained normalization flags so inference matches
                // training -- see NORMALIZATION_ROUNDTRIP.md.
                .perChannelNormalization(classifier.isPerChannelNormalization())
                .clipPercentile(classifier.getClipPercentile())
                .build()
                // The rest of the model's normalization, including its fixed range.
                .withNormalizationOf(classifier);
        Map<String, Object> inputConfig = ApposeClassifierBackend.buildInputConfig(channelConfig);

        // Temp tile dir
        final Path tempTileDir;
        try {
            String exportDirPref = DLClassifierPreferences.getTrainingExportDir();
            if (exportDirPref != null && !exportDirPref.isEmpty()) {
                Path exportBase = Path.of(exportDirPref);
                Files.createDirectories(exportBase);
                tempTileDir = Files.createTempDirectory(exportBase, "adabn-tiles-");
            } else {
                tempTileDir = Files.createTempDirectory("adabn-tiles-");
            }
        } catch (IOException ex) {
            UserErrors.notify(logger, EXTENSION_NAME, "Cannot create temp tile directory: " + ex.getMessage());
            return;
        }

        Dialogs.showInfoNotification(
                EXTENSION_NAME,
                "Calibrating " + classifier.getName() + " on " + adaConfig.nTiles()
                        + " tiles. This runs in the background.");

        Thread worker = new Thread(
                () -> {
                    try {
                        qupath.lib.images.servers.ImageServer<BufferedImage> server = imageData.getServer();
                        int imgW = server.getWidth();
                        int imgH = server.getHeight();
                        if (imgW < tileSize || imgH < tileSize) {
                            throw new IOException("Image (" + imgW + "x" + imgH
                                    + ") is smaller than the model's tile size ("
                                    + tileSize + "). AdaBN cannot proceed.");
                        }

                        java.util.Random rng = new java.util.Random();
                        List<String> tilePaths = new java.util.ArrayList<>();
                        int written = 0;
                        int attempts = 0;
                        int maxAttempts = adaConfig.nTiles() * 3;
                        while (written < adaConfig.nTiles() && attempts < maxAttempts) {
                            attempts++;
                            int x = rng.nextInt(imgW - tileSize + 1);
                            int y = rng.nextInt(imgH - tileSize + 1);
                            qupath.lib.regions.RegionRequest request = qupath.lib.regions.RegionRequest.createInstance(
                                    server.getPath(), 1.0, x, y, tileSize, tileSize, 0, 0);
                            BufferedImage tile;
                            try {
                                tile = server.readRegion(request);
                            } catch (IOException ioe) {
                                logger.debug("Skipping tile at {},{}: {}", x, y, ioe.toString());
                                continue;
                            }
                            if (tile == null || tile.getWidth() != tileSize || tile.getHeight() != tileSize) {
                                continue;
                            }
                            String fname = String.format("tile_%05d.tif", written);
                            Path tilePath = tempTileDir.resolve(fname);
                            try {
                                // Shared writer, not a local copy of it. This
                                // block used to re-derive the TIFF-vs-raw
                                // decision inline, and being a copy it never
                                // learned about channel selection: calibrating
                                // a subset model fed it every band of the
                                // image and it died in the first convolution.
                                tilePath = qupath.ext.dlclassifier.utilities.AnnotationExtractor.writeModelInputTile(
                                        tile, tilePath, channelConfig.getSelectedChannels());
                            } catch (IOException ioe) {
                                logger.warn("Failed to write tile {}: {}", written, ioe.toString());
                                continue;
                            }
                            tilePaths.add(tilePath.toAbsolutePath().toString());
                            written++;
                        }

                        if (tilePaths.size() < 16) {
                            throw new IOException("Only " + tilePaths.size()
                                    + " usable tiles extracted (needed at least 16). "
                                    + "Image may be too small or unreadable.");
                        }

                        logger.info(
                                "AdaBN: extracted {} tiles into {}; calling backend", tilePaths.size(), tempTileDir);

                        String savedPath = apposeBackend.calibrateBatchnorm(
                                sourceModelDir.toAbsolutePath().toString(),
                                tilePaths,
                                outputDirFinal.toAbsolutePath().toString(),
                                inputConfig,
                                16);

                        Platform.runLater(() -> Dialogs.showInfoNotification(
                                EXTENSION_NAME,
                                "AdaBN finished: saved "
                                        + outputDirFinal.getFileName()
                                        + ". Refresh the model list to see it, then compare it with the "
                                        + "original on the new images."));
                        logger.info("AdaBN saved to {}", savedPath);
                    } catch (Exception ex) {
                        logger.error("AdaBN calibration failed", ex);
                        Platform.runLater(
                                () -> UserErrors.notify(logger, EXTENSION_NAME, "AdaBN failed: " + ex.getMessage()));
                    } finally {
                        try {
                            deleteRecursive(tempTileDir);
                        } catch (IOException ignored) {
                        }
                    }
                },
                "DLClassifier-AdaBN");
        worker.setDaemon(true);
        worker.start();
    }

    private static void deleteRecursive(Path root) throws IOException {
        if (!Files.exists(root)) return;
        try (var stream = Files.walk(root)) {
            stream.sorted(java.util.Comparator.reverseOrder()).forEach(p -> {
                try {
                    Files.deleteIfExists(p);
                } catch (IOException ignored) {
                }
            });
        }
    }

    /**
     * Shows a one-time informational notice about overlay generation time.
     * <p>
     * Returns true if the user acknowledged (or already dismissed it before),
     * false if cancelled.
     */
    private boolean showOverlayNoticeIfNeeded() {
        if (DLClassifierPreferences.isOverlayNoticeDismissed()) {
            return true;
        }

        Alert alert = new Alert(Alert.AlertType.INFORMATION);
        alert.setTitle(EXTENSION_NAME + " - Overlay generation");
        alert.setHeaderText("Overlay Generation");

        Label message = new Label("Depending on your hardware and model size, the prediction overlay "
                + "may take a moment to appear as tiles are classified on demand.\n\n"
                + "The overlay will fill in progressively as you pan and zoom.");
        message.setWrapText(true);
        message.setMaxWidth(400);

        CheckBox dontShowAgain = new CheckBox("Do not show this message again");

        VBox content = new VBox(10, message, dontShowAgain);
        content.setPadding(new Insets(10, 0, 0, 0));
        alert.getDialogPane().setContent(content);

        DialogOwner.own(alert);
        alert.showAndWait();
        if (dontShowAgain.isSelected()) {
            DLClassifierPreferences.setOverlayNoticeDismissed(true);
        }
        return true;
    }

    /**
     * Prompts the user to select a classifier for overlay use.
     * Stores the selection in OverlayService and immediately creates the overlay
     * if an image is open.
     */
    private void selectOverlayModel(QuPathGUI qupath, OverlayService overlayService) {
        ImageData<BufferedImage> imageData = qupath.getImageData();
        if (imageData == null) {
            Dialogs.showWarningNotification(EXTENSION_NAME, "No image is open.");
            return;
        }

        // List available classifiers
        ModelManager modelManager = new ModelManager();
        List<ClassifierMetadata> classifiers = modelManager.listClassifiers();
        if (classifiers.isEmpty()) {
            Dialogs.showWarningNotification(EXTENSION_NAME, "No classifiers available. Train a classifier first.");
            return;
        }

        // Sort by creation date (newest first)
        classifiers.sort((a, b) -> {
            if (a.getCreatedAt() == null && b.getCreatedAt() == null) return 0;
            if (a.getCreatedAt() == null) return 1;
            if (b.getCreatedAt() == null) return -1;
            return b.getCreatedAt().compareTo(a.getCreatedAt());
        });

        // Show a choice dialog with informative labels:
        // Name | architecture/backbone | classes | date
        List<String> names = classifiers.stream()
                .map(c -> {
                    String arch = c.getModelType() != null ? c.getModelType() : "?";
                    String backbone = c.getBackbone() != null ? c.getBackbone() : "";
                    String classCount = c.getClasses() != null ? c.getClasses().size() + " classes" : "";
                    String date = "";
                    if (c.getCreatedAt() != null) {
                        var dt = c.getCreatedAt();
                        date = String.format(
                                "%d-%02d-%02d %02d:%02d",
                                dt.getYear(), dt.getMonthValue(), dt.getDayOfMonth(), dt.getHour(), dt.getMinute());
                    }
                    return String.format(
                            "%s  [%s%s, %s]  %s",
                            c.getName(), arch, backbone.isEmpty() ? "" : "/" + backbone, classCount, date);
                })
                .toList();
        String defaultChoice = names.get(0);
        if (overlayService.getSelectedMetadata() != null) {
            String currentId = overlayService.getSelectedMetadata().getId();
            for (int i = 0; i < classifiers.size(); i++) {
                if (classifiers.get(i).getId().equals(currentId)) {
                    defaultChoice = names.get(i);
                    break;
                }
            }
        }
        String choice = Dialogs.showChoiceDialog(
                "Select Overlay Model", "Choose a classifier for the prediction overlay:", names, defaultChoice);
        if (choice == null) {
            return;
        }

        // Find the selected classifier
        int selectedIdx = names.indexOf(choice);
        ClassifierMetadata metadata = classifiers.get(selectedIdx);

        // Build channel config from metadata
        List<String> expectedChannels = metadata.getExpectedChannelNames();
        // The channels the model was actually trained on. Before 0.9.8 this
        // was a positional range, which fed bands 0..N-1 to a model trained
        // on some other set -- silently wrong for any non-prefix selection.
        List<Integer> selectedChannels = metadata.getSelectedChannelsOrRange();
        ChannelConfiguration channelConfig = ChannelConfiguration.builder()
                .selectedChannels(selectedChannels)
                .channelNames(expectedChannels)
                .bitDepth(metadata.getBitDepthTrained())
                .normalizationStrategy(metadata.getNormalizationStrategy())
                // Carry the trained normalization flags so inference matches
                // training -- see NORMALIZATION_ROUNDTRIP.md.
                .perChannelNormalization(metadata.isPerChannelNormalization())
                .clipPercentile(metadata.getClipPercentile())
                .build()
                // The rest of the model's normalization, including its fixed range.
                .withNormalizationOf(metadata);

        // Store selection and create overlay
        overlayService.selectModel(metadata, channelConfig);
        showOverlayNoticeIfNeeded();
        overlayService.createOverlayFromSelection(imageData);
        Dialogs.showInfoNotification(EXTENSION_NAME, "Overlay model: " + metadata.getName());
    }

    /**
     * Formats a user-friendly device message from progress info.
     */
    /** Format a duration in milliseconds to a short human-readable string (e.g., "5m 30s"). */
    private static String formatSSLDuration(long millis) {
        long totalSec = millis / 1000;
        if (totalSec < 60) return totalSec + "s";
        long min = totalSec / 60;
        long sec = totalSec % 60;
        if (min < 60) return min + "m " + sec + "s";
        long hr = min / 60;
        min = min % 60;
        return hr + "h " + min + "m";
    }

    private static String formatDeviceMessage(String device, String deviceInfo) {
        if (device == null || device.isEmpty()) {
            return "Python backend ready, building model...";
        }
        return switch (device) {
            case "cuda" -> {
                String gpuName = (deviceInfo != null && !deviceInfo.isEmpty() && !"CPU".equals(deviceInfo))
                        ? deviceInfo
                        : "NVIDIA GPU";
                yield "Pretraining on " + gpuName + " (CUDA)";
            }
            case "mps" -> "Pretraining on Apple Silicon (MPS)";
            case "cpu" -> "Pretraining on CPU (no GPU detected -- this will be slow)";
            default -> "Pretraining on device: " + device;
        };
    }

    /**
     * Converts a setup phase identifier to a user-friendly status message.
     */
    private static String formatSetupPhase(String phase) {
        if (phase == null) return "Setting up...";
        return switch (phase) {
            case "creating_model" -> "Creating model architecture...";
            case "loading_data" -> "Loading image tiles...";
            case "computing_stats" -> "Computing normalization statistics...";
            case "starting_training" -> "Starting first epoch...";
            case "saving_model" -> "Saving encoder weights...";
            case "training_batch" -> "Training...";
            default -> "Setting up (" + phase + ")...";
        };
    }

    /**
     * Builds a progress callback for MAE pretraining. Tracks first-epoch logging
     * and prefixes the status line with the run name when one was provided.
     */
    private Consumer<ClassifierClient.TrainingProgress> buildPretrainProgressCallback(
            ProgressMonitorController progress, String verb, String runName, int totalEpochs, int[] lastLoggedEpoch) {
        String runLabel = (runName != null && !runName.isEmpty()) ? " " + runName : "";
        return maeProgress -> {
            if (maeProgress.isSetupPhase()) {
                if ("initializing".equals(maeProgress.status())) {
                    String deviceMsg = formatDeviceMessage(maeProgress.device(), maeProgress.deviceInfo());
                    progress.log(deviceMsg);
                    progress.setStatus("Initializing for " + maeProgress.totalEpochs() + " epoch run...");
                } else {
                    String phaseMsg = formatSetupPhase(maeProgress.setupPhase());
                    progress.setStatus(phaseMsg);
                    progress.log(phaseMsg);
                }
                return;
            }
            if (lastLoggedEpoch[0] < 0) {
                progress.log("Training loop started");
                progress.setStatus(verb + runLabel + " (" + maeProgress.totalEpochs() + " epochs)...");
            }
            if (maeProgress.totalEpochs() > 0) {
                progress.setOverallProgress((double) maeProgress.epoch() / maeProgress.totalEpochs());
            }
            progress.setDetail(String.format(
                    "Epoch %d/%d  |  Loss: %.4f", maeProgress.epoch(), maeProgress.totalEpochs(), maeProgress.loss()));
            progress.updateTrainingMetrics(
                    maeProgress.epoch(), maeProgress.totalEpochs(), maeProgress.loss(), Double.NaN, null, null);
            int epoch = maeProgress.epoch();
            if (epoch == 1 || epoch % 10 == 0 || epoch == maeProgress.totalEpochs()) {
                progress.log(
                        String.format("Epoch %d/%d: loss=%.6f", epoch, maeProgress.totalEpochs(), maeProgress.loss()));
                lastLoggedEpoch[0] = epoch;
            }
        };
    }

    /**
     * Builds a progress callback for SSL pretraining. Same shape as MAE but
     * forwards SSL-specific timing fields (images/sec, ETA) into the detail line.
     */
    private Consumer<ClassifierClient.TrainingProgress> buildSSLPretrainProgressCallback(
            ProgressMonitorController progress, String runName, int totalEpochs, int[] lastLoggedEpoch) {
        String runLabel = (runName != null && !runName.isEmpty()) ? " " + runName : "";
        return sslProgress -> {
            if (sslProgress.isSetupPhase()) {
                if ("initializing".equals(sslProgress.status())) {
                    progress.log(formatDeviceMessage(sslProgress.device(), sslProgress.deviceInfo()));
                    progress.setStatus("Initializing for " + sslProgress.totalEpochs() + " epoch run...");
                } else {
                    String phase = sslProgress.setupPhase();
                    String dataMsg = sslProgress.configSummary() != null
                            ? sslProgress.configSummary().get("message")
                            : null;
                    if (dataMsg != null && !dataMsg.isEmpty()) {
                        progress.log(dataMsg);
                    }
                    String phaseMsg = formatSetupPhase(phase);
                    progress.setStatus(phaseMsg);
                    if (dataMsg == null || dataMsg.isEmpty()) {
                        progress.log(phaseMsg);
                    }
                }
                return;
            }
            if (lastLoggedEpoch[0] < 0) {
                progress.log("Training loop started");
                progress.setStatus("Pretraining" + runLabel + " (" + sslProgress.totalEpochs() + " epochs)...");
            }
            if (sslProgress.totalEpochs() > 0) {
                progress.setOverallProgress((double) sslProgress.epoch() / sslProgress.totalEpochs());
            }
            Map<String, String> timing = sslProgress.configSummary();
            double imgPerSec = 0, remainingSec = 0;
            try {
                if (timing != null && timing.containsKey("images_per_sec"))
                    imgPerSec = Double.parseDouble(timing.get("images_per_sec"));
                if (timing != null && timing.containsKey("remaining_sec"))
                    remainingSec = Double.parseDouble(timing.get("remaining_sec"));
            } catch (NumberFormatException ignored) {
            }
            if (imgPerSec > 0 && remainingSec > 0) {
                progress.setDetail(String.format(
                        "Epoch %d/%d  |  Loss: %.4f  |  %.0f img/s  |  ~%s left",
                        sslProgress.epoch(),
                        sslProgress.totalEpochs(),
                        sslProgress.loss(),
                        imgPerSec,
                        formatSSLDuration((long) (remainingSec * 1000))));
            } else {
                progress.setDetail(String.format(
                        "Epoch %d/%d  |  Loss: %.4f",
                        sslProgress.epoch(), sslProgress.totalEpochs(), sslProgress.loss()));
            }
            progress.updateTrainingMetrics(
                    sslProgress.epoch(), sslProgress.totalEpochs(), sslProgress.loss(), Double.NaN, null, null);
            int epoch = sslProgress.epoch();
            progress.log(String.format("Epoch %d/%d: loss=%.6f", epoch, sslProgress.totalEpochs(), sslProgress.loss()));
            lastLoggedEpoch[0] = epoch;
        };
    }

    /**
     * Handles the result of a pretraining (or resumed pretraining) run.
     * On pause, shows the paused state and wires Resume/Complete callbacks.
     * On normal completion, shows the success message and offers a notification.
     *
     * @param label        "MAE" or "SSL" -- used in user-visible messages
     * @param taskName     Appose task name for resume ("pretrain_mae" or "pretrain_ssl")
     * @param backend      Appose backend
     * @param result       result of the just-finished run
     * @param progress     progress monitor
     * @param outputDir    pretraining output directory (where pause_checkpoint.pt lives)
     * @param runName      run name to show in resumed/pretraining headers
     * @param currentJobId mutable holder for the active job ID
     * @param dataPath     data path used for the original run (re-used on resume)
     * @param terminalCleanup  one-shot cleanup (e.g. delete temp tile dir) that
     *                          must run when the run truly ends -- not when it
     *                          merely pauses. Threaded through resume so a
     *                          paused-then-resumed run cleans up at the actual
     *                          finish, and never on the pause path.
     */
    private void handlePretrainResult(
            String label,
            String taskName,
            ApposeClassifierBackend backend,
            ClassifierClient.TrainingResult result,
            ProgressMonitorController progress,
            Path outputDir,
            String runName,
            String[] currentJobId,
            Path dataPath,
            Runnable terminalCleanup) {
        Runnable cleanup = terminalCleanup != null ? terminalCleanup : () -> {};
        if (result.isPaused()) {
            int last = result.lastEpoch();
            int total = result.totalEpochs();
            progress.showPausedState(last, total);
            progress.log(label + " pretraining paused at epoch " + last + "/" + total
                    + ". Resume to continue or Complete Training to save best encoder.");

            progress.setOnResume(v -> {
                Thread resumeThread = new Thread(
                        () -> {
                            try {
                                OverlayService.getInstance().suspendForTraining();
                                progress.showResumedState();
                                Consumer<ClassifierClient.TrainingProgress> cb = "pretrain_ssl".equals(taskName)
                                        ? buildSSLPretrainProgressCallback(progress, runName, total, new int[] {-1})
                                        : buildPretrainProgressCallback(
                                                progress, "Pretraining", runName, total, new int[] {-1});
                                ClassifierClient.TrainingResult resumeResult = backend.resumePretraining(
                                        taskName, currentJobId[0], outputDir, cb, progress::isCancelled, newJobId -> {
                                            currentJobId[0] = newJobId;
                                            progress.onTrainingJobStarted();
                                        });
                                handlePretrainResult(
                                        label,
                                        taskName,
                                        backend,
                                        resumeResult,
                                        progress,
                                        outputDir,
                                        runName,
                                        currentJobId,
                                        dataPath,
                                        cleanup);
                            } catch (IOException ex) {
                                logger.error("{} resume failed", label, ex);
                                progress.log("ERROR: resume failed: " + ex.getMessage());
                                progress.complete(false, label + " resume failed: " + ex.getMessage());
                                cleanup.run();
                            } finally {
                                OverlayService.getInstance().resumeAfterTraining();
                            }
                        },
                        "DLClassifier-" + label + "Resume");
                resumeThread.setDaemon(true);
                resumeThread.start();
            });

            progress.setOnCompleteEarly(v -> {
                Thread finalizeThread = new Thread(
                        () -> {
                            try {
                                progress.setStatus("Saving encoder...");
                                progress.log("Finalizing: extracting best encoder from " + result.checkpointPath());
                                ClassifierClient.TrainingResult finalResult =
                                        backend.finalizePretraining(result.checkpointPath(), outputDir);
                                String encoderPath = finalResult.modelPath();
                                progress.complete(
                                        true,
                                        String.format(
                                                "Encoder saved to:%n%s%n%nBest loss: %.4f",
                                                encoderPath, finalResult.finalLoss()));
                                Platform.runLater(() -> Dialogs.showInfoNotification(
                                        EXTENSION_NAME,
                                        label + " pretraining complete (early stop). Encoder saved to:\n"
                                                + encoderPath));
                            } catch (IOException ex) {
                                logger.error("{} finalize failed", label, ex);
                                progress.log("ERROR: finalize failed: " + ex.getMessage());
                                progress.complete(false, label + " finalize failed: " + ex.getMessage());
                            } finally {
                                cleanup.run();
                            }
                        },
                        "DLClassifier-" + label + "Finalize");
                finalizeThread.setDaemon(true);
                finalizeThread.start();
            });
            return;
        }

        String encoderPath = result.modelPath();
        boolean hasSavedModel = encoderPath != null && !encoderPath.isEmpty();
        if (hasSavedModel) {
            // Quality flags from Python: "ok", "warn", "likely_collapse",
            // "aborted_collapse", "cancelled". The collapse-probe variants
            // mean the encoder is almost certainly unusable -- show that
            // prominently rather than burying it under a "complete!"
            // headline. Cancelled runs get their own banner so the user
            // doesn't mistake an early-stop encoder for a finished one.
            String quality = result.quality();
            java.util.List<String> warnings = result.warnings();
            boolean collapsed = "likely_collapse".equals(quality) || "aborted_collapse".equals(quality);
            boolean cancelled = result.cancelled() || "cancelled".equals(quality);
            boolean hasWarnings = result.hasQualityWarnings();

            StringBuilder messageBuilder = new StringBuilder();
            if (collapsed) {
                messageBuilder
                        .append("[REVIEW WARNINGS] The collapse probe flagged this run.\n")
                        .append("The saved encoder is almost certainly unusable for downstream\n")
                        .append("supervised training. See details below.\n\n");
            } else if (cancelled) {
                messageBuilder
                        .append("[CANCELED] Training was stopped before normal completion.\n")
                        .append("The encoder reflects the best epoch's weights up to the\n")
                        .append("point of cancellation, NOT a fully trained model.\n\n");
            } else if (hasWarnings) {
                messageBuilder.append("[REVIEW WARNINGS] This run completed with quality warnings.\n\n");
            }
            if ("MAE".equals(label)) {
                messageBuilder.append(String.format(
                        "Encoder saved to:%n%s%n%nFinal reconstruction loss: %.4f%n%n"
                                + "To use it: open Train DL Pixel Classifier, switch to%n"
                                + "Show All Settings, pick the MuViT architecture, and choose%n"
                                + "'Use MAE pretrained encoder' under Weight Initialization.",
                        encoderPath, result.finalLoss()));
            } else {
                messageBuilder.append(String.format(
                        "Encoder saved to:%n%s%n%nFinal loss: %.4f%n%n"
                                + "To use: In the training dialog, select UNet and%n"
                                + "choose 'Use SSL pretrained encoder' to load this backbone.",
                        encoderPath, result.finalLoss()));
            }
            if (hasWarnings) {
                messageBuilder.append("\n\n--- Warnings ---");
                for (String w : warnings) {
                    messageBuilder.append("\n* ").append(w);
                }
            }
            String message = messageBuilder.toString();
            progress.complete(true, message);
            logger.info(
                    "{} pretraining {}: loss={}, path={}, quality={}, warnings={}",
                    label,
                    cancelled ? "canceled (saved)" : "complete",
                    result.finalLoss(),
                    encoderPath,
                    quality,
                    warnings.size());
            for (String w : warnings) {
                logger.warn("{} pretraining warning: {}", label, w);
            }
            Platform.runLater(() -> {
                if (collapsed) {
                    // Use a blocking warning dialog so the user can't miss it,
                    // then a notification as a follow-up reminder.
                    Dialogs.showWarningNotification(
                            EXTENSION_NAME,
                            label + " pretraining flagged: encoder may be unusable. See dialog for details.");
                    Alert alert = new Alert(Alert.AlertType.WARNING);
                    alert.setTitle(label + " pretraining: encoder collapsed");
                    alert.setHeaderText(
                            "aborted_collapse".equals(quality)
                                    ? "Training stopped: the encoder collapsed"
                                    : "The finished encoder looks collapsed");
                    alert.setContentText(message);
                    alert.getDialogPane().setPrefWidth(560);
                    DialogOwner.own(alert);
                    alert.show();
                } else if (cancelled) {
                    Dialogs.showWarningNotification(
                            EXTENSION_NAME, label + " pretraining canceled. Partial encoder saved -- see dialog.");
                    Alert alert = new Alert(Alert.AlertType.WARNING);
                    alert.setTitle(label + " pretraining: canceled");
                    alert.setHeaderText("Training stopped early; partial encoder saved");
                    alert.setContentText(message);
                    alert.getDialogPane().setPrefWidth(560);
                    DialogOwner.own(alert);
                    alert.show();
                } else if (hasWarnings) {
                    Dialogs.showWarningNotification(
                            EXTENSION_NAME, label + " pretraining complete with warnings. See dialog for details.");
                } else {
                    Dialogs.showInfoNotification(
                            EXTENSION_NAME, label + " pretraining complete! Encoder saved to:\n" + encoderPath);
                }
            });
        } else {
            progress.complete(false, label + " pretraining canceled (no model saved).");
            logger.info("{} pretraining canceled, no model saved", label);
        }
        cleanup.run();
    }

    /**
     * Maps the JavaFX cancel-dialog enum to the lowercase string Python's
     * SSL/MAE pretraining service expects in the cancel signal file.
     * Null/unknown maps to "best" so a stale or unwired path still saves
     * the best-epoch encoder rather than producing nothing.
     */
    private static String cancelSaveModeToString(
            qupath.ext.dlclassifier.ui.ProgressMonitorController.CancelSaveMode mode) {
        if (mode == null) return "best";
        switch (mode) {
            case BEST_EPOCH:
                return "best";
            case LAST_EPOCH:
                return "last";
            case DO_NOT_SAVE:
                return "none";
            default:
                return "best";
        }
    }
}
