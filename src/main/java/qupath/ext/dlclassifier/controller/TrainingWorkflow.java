package qupath.ext.dlclassifier.controller;

import java.awt.image.BufferedImage;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.LocalDateTime;
import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;
import java.util.Set;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;
import java.util.stream.Collectors;
import javafx.application.Platform;
import javafx.geometry.Insets;
import javafx.scene.control.Alert;
import javafx.scene.control.ButtonType;
import javafx.scene.control.Dialog;
import javafx.scene.control.Label;
import javafx.scene.control.Spinner;
import javafx.scene.control.SpinnerValueFactory;
import javafx.scene.layout.GridPane;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import qupath.ext.dlclassifier.BuildInfo;
import qupath.ext.dlclassifier.DLClassifierChecks;
import qupath.ext.dlclassifier.classifier.ClassifierHandler;
import qupath.ext.dlclassifier.classifier.ClassifierRegistry;
import qupath.ext.dlclassifier.model.ChannelConfiguration;
import qupath.ext.dlclassifier.model.ClassifierMetadata;
import qupath.ext.dlclassifier.model.InferenceConfig;
import qupath.ext.dlclassifier.model.TrainingConfig;
import qupath.ext.dlclassifier.preferences.DLClassifierPreferences;
import qupath.ext.dlclassifier.scripting.ScriptGenerator;
import qupath.ext.dlclassifier.service.ApposeClassifierBackend;
import qupath.ext.dlclassifier.service.ApposeService;
import qupath.ext.dlclassifier.service.BackendFactory;
import qupath.ext.dlclassifier.service.ClassifierBackend;
import qupath.ext.dlclassifier.service.ClassifierClient;
import qupath.ext.dlclassifier.service.ModelManager;
import qupath.ext.dlclassifier.service.OverlayService;
import qupath.ext.dlclassifier.ui.DialogOwner;
import qupath.ext.dlclassifier.ui.ProgressMonitorController;
import qupath.ext.dlclassifier.ui.PythonConsoleWindow;
import qupath.ext.dlclassifier.ui.ThemeColors;
import qupath.ext.dlclassifier.ui.TrainingAreaIssuesDialog;
import qupath.ext.dlclassifier.ui.TrainingDialog;
import qupath.ext.dlclassifier.ui.UserErrors;
import qupath.ext.dlclassifier.utilities.AnnotationExtractor;
import qupath.ext.dlclassifier.utilities.ImageClassCoverageSplitter;
import qupath.fx.dialogs.Dialogs;
import qupath.lib.common.ColorTools;
import qupath.lib.gui.QuPathGUI;
import qupath.lib.images.ImageData;
import qupath.lib.objects.PathObject;
import qupath.lib.objects.classes.PathClass;
import qupath.lib.plugins.workflow.DefaultScriptableWorkflowStep;
import qupath.lib.projects.Project;
import qupath.lib.projects.ProjectImageEntry;
import qupath.lib.roi.interfaces.ROI;
import qupath.lib.scripting.QP;

/**
 * Workflow for training a new deep learning pixel classifier.
 * <p>
 * This workflow guides the user through:
 * <ol>
 *   <li>Selecting classification classes from annotations</li>
 *   <li>Configuring channel selection and normalization</li>
 *   <li>Setting training hyperparameters</li>
 *   <li>Exporting training data</li>
 *   <li>Training the model on the server</li>
 *   <li>Saving the trained classifier</li>
 * </ol>
 *
 * @author UW-LOCI
 * @since 0.1.0
 */
public class TrainingWorkflow {

    private static final Logger logger = LoggerFactory.getLogger(TrainingWorkflow.class);

    /**
     * Loads the metadata written beside a trained model, or null when it cannot be read.
     *
     * <p>Kept separate so callers get an effectively-final value they can capture
     * in a lambda.
     */
    private static ClassifierMetadata loadTrainedMetadata(Path modelDir) {
        try {
            return new ModelManager().loadMetadata(modelDir);
        } catch (Exception e) {
            logger.debug("Could not load classifier metadata from {}: {}", modelDir, e.getMessage());
            return null;
        }
    }

    /**
     * Returns {@code channelConfig} carrying the dataset normalization statistics the
     * model actually trained with.
     *
     * <p>Training computes these in Python and records them in metadata.json. Any
     * later pass that re-runs the model -- Training Area Issues in particular --
     * has to normalize the same way or it measures a model nobody trained. Without
     * them the Python side normalizes each tile against its own percentiles, which
     * is indistinguishable on a varied tile and wildly different on a uniform one.
     *
     * @return the configuration with stats attached, or the original when the
     *     metadata has none to give
     */
    static ChannelConfiguration withTrainedNormalizationStats(
            ChannelConfiguration channelConfig, ClassifierMetadata metadata, Path modelDir) {
        List<Map<String, Double>> stats = metadata == null ? null : metadata.getNormalizationStats();
        if (stats == null || stats.isEmpty()) {
            logger.warn(
                    "No precomputed normalization stats in metadata at {} -- tile review will normalize "
                            + "per tile, which can disagree with the trained model on uniform tiles",
                    modelDir);
            return channelConfig;
        }
        logger.info("Tile review will normalize with the {} dataset channel stats the model trained on", stats.size());
        return channelConfig.withPrecomputedStats(stats);
    }

    /** Name of the marker file written inside active training temp directories. */
    public static final String ACTIVE_MARKER = ".dl-training-active";

    /**
     * Global lockfile preventing concurrent training across QuPath instances.
     * See {@link TrainingLock}.
     */
    private static final Path TRAINING_LOCK_PATH =
            Path.of(System.getProperty("java.io.tmpdir"), "dl-classifier-training.lock");

    private static final TrainingLock TRAINING_LOCK = new TrainingLock(TRAINING_LOCK_PATH);

    private QuPathGUI qupath;

    public TrainingWorkflow() {
        this.qupath = QuPathGUI.getInstance();
    }

    /**
     * Writes a marker file inside a training temp directory to indicate it is
     * actively in use.  The cleanup code skips directories containing this file.
     */
    static void writeActiveMarker(Path tempDir) {
        try {
            Files.writeString(
                    tempDir.resolve(ACTIVE_MARKER),
                    "Training in progress - do not delete\n"
                            + "PID: " + ProcessHandle.current().pid() + "\n"
                            + "Started: " + java.time.Instant.now() + "\n");
        } catch (IOException e) {
            logger.debug("Could not write active marker in {}", tempDir, e);
        }
    }

    /**
     * Removes the active marker file from a training temp directory.
     */
    static void removeActiveMarker(Path tempDir) {
        if (tempDir == null) return;
        try {
            Files.deleteIfExists(tempDir.resolve(ACTIVE_MARKER));
        } catch (IOException e) {
            logger.debug("Could not remove active marker from {}", tempDir, e);
        }
    }

    // ==================== Headless Result Record ====================

    /**
     * Result of a headless training run.
     *
     * @param classifierId    the saved classifier ID
     * @param classifierName  the classifier display name
     * @param finalLoss       best model validation loss
     * @param finalAccuracy   best model accuracy
     * @param bestEpoch       epoch that produced the best model
     * @param bestMeanIoU     best model mean IoU
     * @param epochsCompleted number of epochs completed
     * @param success         whether training completed successfully
     * @param message         summary or error message
     */
    public record TrainingResult(
            String classifierId,
            String classifierName,
            double finalLoss,
            double finalAccuracy,
            int bestEpoch,
            double bestMeanIoU,
            int epochsCompleted,
            boolean success,
            String message,
            String focusClassName,
            double focusClassIoU,
            boolean focusClassTargetMet) {
        /** Compact constructor without focus class info. */
        public TrainingResult(
                String classifierId,
                String classifierName,
                double finalLoss,
                double finalAccuracy,
                int bestEpoch,
                double bestMeanIoU,
                int epochsCompleted,
                boolean success,
                String message) {
            this(
                    classifierId,
                    classifierName,
                    finalLoss,
                    finalAccuracy,
                    bestEpoch,
                    bestMeanIoU,
                    epochsCompleted,
                    success,
                    message,
                    null,
                    0.0,
                    true);
        }
    }

    /**
     * Parameters for resuming training.
     *
     * @param totalEpochs new total epoch count
     * @param learningRate new learning rate
     * @param batchSize new batch size
     */
    public record ResumeParams(int totalEpochs, double learningRate, int batchSize) {}

    // ==================== Builder API ====================

    /**
     * Creates a new builder for configuring and running training without GUI.
     * <p>
     * Example usage:
     * <pre>{@code
     * TrainingResult result = TrainingWorkflow.builder()
     *     .name("Collagen_Classifier")
     *     .config(trainingConfig)
     *     .channels(channelConfig)
     *     .classes(List.of("Background", "Collagen"))
     *     .build()
     *     .run();
     * }</pre>
     *
     * @return a new TrainingBuilder
     */
    public static TrainingBuilder builder() {
        return new TrainingBuilder();
    }

    /**
     * Builder for configuring headless training runs.
     */
    public static class TrainingBuilder {
        private String name;
        private String description = "";
        private TrainingConfig config;
        private ChannelConfiguration channels;
        private List<String> classes;
        private ImageData<BufferedImage> imageData;
        private List<ProjectImageEntry<BufferedImage>> projectImages;
        private Set<String> trainOnlyImageNames = Collections.emptySet();
        private Set<String> valOnlyImageNames = Collections.emptySet();
        private Map<String, Integer> classColors;

        private TrainingBuilder() {}

        /** Sets the classifier name (required). */
        public TrainingBuilder name(String name) {
            this.name = name;
            return this;
        }

        /** Sets the classifier description (optional, defaults to empty). */
        public TrainingBuilder description(String description) {
            this.description = description;
            return this;
        }

        /** Sets the training configuration (required). */
        public TrainingBuilder config(TrainingConfig config) {
            this.config = config;
            return this;
        }

        /** Sets the channel configuration (required). */
        public TrainingBuilder channels(ChannelConfiguration channels) {
            this.channels = channels;
            return this;
        }

        /** Sets the class names for training (required, minimum 2). */
        public TrainingBuilder classes(List<String> classes) {
            this.classes = classes;
            return this;
        }

        /**
         * Sets the image data to use. If not provided, falls back to
         * {@code QP.getCurrentImageData()} at run time. Ignored when
         * {@link #projectImages(List)} is set (multi-image mode wins).
         */
        public TrainingBuilder imageData(ImageData<BufferedImage> imageData) {
            this.imageData = imageData;
            return this;
        }

        /**
         * Sets the project image entries to train on. When provided, training
         * runs in multi-image mode -- the dialog's primary path. Use together
         * with {@link #trainOnlyImageNames(Set)} / {@link #valOnlyImageNames(Set)}
         * to fix per-image split roles.
         */
        public TrainingBuilder projectImages(List<ProjectImageEntry<BufferedImage>> images) {
            this.projectImages = images;
            return this;
        }

        /** Image names assigned exclusively to training. Empty = all "Both". */
        public TrainingBuilder trainOnlyImageNames(Set<String> names) {
            this.trainOnlyImageNames = (names == null) ? Collections.emptySet() : names;
            return this;
        }

        /** Image names assigned exclusively to validation. Empty = all "Both". */
        public TrainingBuilder valOnlyImageNames(Set<String> names) {
            this.valOnlyImageNames = (names == null) ? Collections.emptySet() : names;
            return this;
        }

        /** Map of class name to packed RGB color, or null for default palette. */
        public TrainingBuilder classColors(Map<String, Integer> colors) {
            this.classColors = colors;
            return this;
        }

        /**
         * Validates parameters and builds a {@link TrainingRunner}.
         *
         * @return a runner ready to execute training
         * @throws IllegalStateException if required parameters are missing
         */
        public TrainingRunner build() {
            Objects.requireNonNull(name, "Classifier name is required");
            Objects.requireNonNull(config, "TrainingConfig is required");
            Objects.requireNonNull(channels, "ChannelConfiguration is required");
            if (classes == null || classes.size() < 2) {
                throw new IllegalStateException("At least 2 class names are required");
            }
            return new TrainingRunner(
                    name,
                    description,
                    config,
                    channels,
                    classes,
                    imageData,
                    projectImages,
                    trainOnlyImageNames,
                    valOnlyImageNames,
                    classColors);
        }
    }

    /**
     * Executes training synchronously without GUI dependencies.
     */
    public static class TrainingRunner {
        private final String name;
        private final String description;
        private final TrainingConfig config;
        private final ChannelConfiguration channels;
        private final List<String> classes;
        private final ImageData<BufferedImage> imageData;
        private final List<ProjectImageEntry<BufferedImage>> projectImages;
        private final Set<String> trainOnlyImageNames;
        private final Set<String> valOnlyImageNames;
        private final Map<String, Integer> classColors;

        private TrainingRunner(
                String name,
                String description,
                TrainingConfig config,
                ChannelConfiguration channels,
                List<String> classes,
                ImageData<BufferedImage> imageData,
                List<ProjectImageEntry<BufferedImage>> projectImages,
                Set<String> trainOnlyImageNames,
                Set<String> valOnlyImageNames,
                Map<String, Integer> classColors) {
            this.name = name;
            this.description = description;
            this.config = config;
            this.channels = channels;
            this.classes = new ArrayList<>(classes);
            this.imageData = imageData;
            this.projectImages = projectImages;
            this.trainOnlyImageNames = trainOnlyImageNames == null ? Collections.emptySet() : trainOnlyImageNames;
            this.valOnlyImageNames = valOnlyImageNames == null ? Collections.emptySet() : valOnlyImageNames;
            this.classColors = classColors;
        }

        /**
         * Runs training synchronously and returns the result.
         *
         * @return the training result
         */
        public TrainingResult run() {
            ClassifierHandler handler =
                    ClassifierRegistry.getHandler(config.getModelType()).orElse(ClassifierRegistry.getDefaultHandler());

            // Multi-image mode wins when projectImages is provided. The
            // deepest trainCore overload accepts the per-image role sets;
            // the single-image branch below stays for the legacy
            // .imageData(...) path.
            if (projectImages != null && !projectImages.isEmpty()) {
                return trainCore(
                        name,
                        description,
                        handler,
                        config,
                        channels,
                        classes,
                        null,
                        projectImages,
                        null,
                        null,
                        classColors,
                        null,
                        null,
                        null,
                        null,
                        null,
                        trainOnlyImageNames,
                        valOnlyImageNames);
            }

            ImageData<BufferedImage> imgData = this.imageData;
            if (imgData == null) {
                imgData = QP.getCurrentImageData();
            }
            if (imgData == null) {
                logger.warn("No image data available for training");
                return new TrainingResult(null, name, 0.0, 0.0, 0, 0.0, 0, false, "No image data available");
            }
            return trainCore(name, description, handler, config, channels, classes, imgData, null, null);
        }
    }

    /**
     * Starts the training workflow.
     * <p>
     * Quick prerequisites (project check) run on the FX thread. The backend
     * health check runs asynchronously because Appose initialization may
     * take time on first launch (building the pixi environment, importing
     * PyTorch, etc.).
     */
    public void start() {
        logger.info("Starting training workflow");

        // Quick prerequisite: project must be open (instant check on FX thread)
        if (qupath.getProject() == null) {
            showError(
                    "No Project",
                    "A QuPath project must be open to train a classifier.\n\n"
                            + "Classifiers are saved within the project, and training data\n"
                            + "is exported from project images.\n\n"
                            + "Please create or open a project first.");
            return;
        }

        // Backend health check may block while Appose initializes.
        // Run it on a background thread with a status notification.
        Dialogs.showInfoNotification("DL Pixel Classifier", "Connecting to classification backend...");

        CompletableFuture.supplyAsync(() -> DLClassifierChecks.checkServerHealth())
                .thenAcceptAsync(
                        healthy -> {
                            if (healthy) {
                                showTrainingDialog();
                            } else {
                                String versionWarning = ApposeClassifierBackend.getVersionWarning();
                                if (versionWarning != null && !versionWarning.isEmpty()) {
                                    showError(
                                            "Python Environment Update Required",
                                            "The Python environment is out of date and must be rebuilt.\n\n"
                                                    + "Go to Extensions > DL Pixel Classifier > Utilities > Rebuild DL Environment\n"
                                                    + "to update. Training is disabled until the environment matches\n"
                                                    + "the installed extension version.");
                                } else {
                                    showError(
                                            "Server Unavailable",
                                            "Cannot connect to classification backend.\n\n"
                                                    + "If this is the first launch, the Python environment\n"
                                                    + "may still be downloading (~2-4 GB). Check the QuPath\n"
                                                    + "log for progress and try again in a few minutes.\n\n"
                                                    + "Alternatively, start the Python server manually and\n"
                                                    + "disable 'Use Appose' in Edit > Preferences.");
                                }
                            }
                        },
                        Platform::runLater);
    }

    /**
     * Shows the welcome/getting-started message on first use.
     * Returns true if the user dismissed or already dismissed it,
     * false if the user closed the dialog (cancel).
     */
    private boolean showWelcomeMessageIfNeeded() {
        if (!DLClassifierPreferences.isShowWelcomeMessage()) {
            return true;
        }

        javafx.scene.control.CheckBox neverAgain = new javafx.scene.control.CheckBox("Don't show this message again");

        javafx.scene.control.Label message =
                new javafx.scene.control.Label("Deep learning pixel classifiers are powerful but significantly slower "
                        + "than QuPath's built-in pixel classifiers and most other segmentation "
                        + "methods. They require training on annotated examples before they can "
                        + "be used.\n\n"
                        + "Performance considerations:\n"
                        + "  - A modern NVIDIA GPU with CUDA support is strongly recommended.\n"
                        + "    Without GPU acceleration, training can be extremely slow.\n"
                        + "  - Fast storage (SSD/NVMe) and a modern CPU also help, but training\n"
                        + "    will always take time -- minutes to hours depending on dataset size.\n\n"
                        + "Tips for creating training annotations efficiently:\n"
                        + "  - Use QuPath's built-in Pixel Classifier to generate initial annotations,\n"
                        + "    then correct mistakes manually.\n"
                        + "  - Use the Segment Anything Model (SAM) extension for targeted regions,\n"
                        + "    then refine the results.\n"
                        + "  - Editing existing annotations is much faster than drawing from scratch.\n"
                        + "  - High-quality annotations give high-quality results, and more is better.\n"
                        + "    Beware of getting sloppy at the end of a long annotation session --\n"
                        + "    consistency in labeling is important.");
        message.setWrapText(true);
        message.setMaxWidth(520);

        javafx.scene.control.Hyperlink tipsLink = ThemeColors.hyperlink("Tips & Tricks Guide");
        tipsLink.setOnAction(ev -> {
            try {
                java.awt.Desktop.getDesktop()
                        .browse(java.net.URI.create("https://github.com/uw-loci/qupath-extension-dl-pixel-classifier"
                                + "/blob/main/docs/TIPS_AND_TRICKS.md"));
            } catch (Exception ex) {
                logger.debug("Could not open Tips & Tricks URL: {}", ex.getMessage());
            }
        });

        javafx.scene.layout.VBox content = new javafx.scene.layout.VBox(12, message, tipsLink, neverAgain);
        content.setPadding(new javafx.geometry.Insets(10));

        javafx.scene.control.Dialog<javafx.scene.control.ButtonType> dialog = new javafx.scene.control.Dialog<>();
        dialog.setTitle("Getting Started with DL Pixel Classification");
        dialog.setHeaderText("Before you begin");
        dialog.getDialogPane().setContent(content);
        dialog.getDialogPane()
                .getButtonTypes()
                .addAll(javafx.scene.control.ButtonType.OK, javafx.scene.control.ButtonType.CANCEL);
        dialog.getDialogPane().setPrefWidth(560);

        DialogOwner.own(dialog);
        var result = dialog.showAndWait();
        if (result.isPresent() && result.get() == javafx.scene.control.ButtonType.OK) {
            if (neverAgain.isSelected()) {
                DLClassifierPreferences.setShowWelcomeMessage(false);
            }
            return true;
        }
        return false;
    }

    /**
     * Shows the training configuration dialog.
     */
    private void showTrainingDialog() {
        if (!showWelcomeMessageIfNeeded()) {
            return;
        }

        TrainingDialog.showDialog()
                .thenAccept(result -> {
                    if (result != null) {
                        logger.info("Training dialog completed. Classifier: {}", result.classifierName());

                        // Get the classifier handler
                        ClassifierHandler handler = ClassifierRegistry.getHandler(
                                        result.trainingConfig().getModelType())
                                .orElse(ClassifierRegistry.getDefaultHandler());

                        // Start training with progress monitor
                        trainClassifierWithProgress(
                                result.classifierName(),
                                result.description(),
                                handler,
                                result.trainingConfig(),
                                result.channelConfig(),
                                result.selectedClasses(),
                                result.selectedImages(),
                                result.classColors(),
                                result.handlerParameters(),
                                result.trainOnlyImages(),
                                result.valOnlyImages());
                    }
                })
                .exceptionally(ex -> {
                    // User cancelling the dialog produces a CancellationException - not an error
                    Throwable cause = ex instanceof java.util.concurrent.CompletionException ? ex.getCause() : ex;
                    if (cause instanceof java.util.concurrent.CancellationException) {
                        logger.info("Training dialog canceled by user");
                    } else {
                        logger.error("Training dialog failed", ex);
                        showError("Error", "Failed to show training dialog: " + ex.getMessage());
                    }
                    return null;
                });
    }

    /**
     * Executes the training process with progress monitoring.
     *
     * @param classifierName  name for the classifier
     * @param description     classifier description
     * @param handler         the classifier handler
     * @param trainingConfig  training configuration
     * @param channelConfig   channel configuration
     * @param classNames      list of class names
     * @param selectedImages  project images to train from, or null for current image only
     * @param classColors     map of class name to packed RGB color for chart styling, or null
     * @param trainOnlyImages image names assigned exclusively to training (may be null/empty)
     * @param valOnlyImages   image names assigned exclusively to validation (may be null/empty)
     */
    public void trainClassifierWithProgress(
            String classifierName,
            String description,
            ClassifierHandler handler,
            TrainingConfig trainingConfig,
            ChannelConfiguration channelConfig,
            List<String> classNames,
            List<ProjectImageEntry<BufferedImage>> selectedImages,
            Map<String, Integer> classColors,
            Map<String, Object> handlerParameters,
            Set<String> trainOnlyImages,
            Set<String> valOnlyImages) {
        // Check for unsaved changes before training
        if (!checkUnsavedChanges(selectedImages)) {
            return;
        }

        // Start Python log file in project directory
        PythonConsoleWindow.startFileLogging();

        // Prevent concurrent training across QuPath instances
        if (!TRAINING_LOCK.tryAcquire()) {
            showTrainingLockTaken();
            return;
        }
        TRAINING_LOCK.launchOrRelease(() -> confirmAndLaunchTraining(
                classifierName,
                description,
                handler,
                trainingConfig,
                channelConfig,
                classNames,
                selectedImages,
                classColors,
                handlerParameters,
                trainOnlyImages,
                valOnlyImages));
    }

    /** Logs and shows the message for a training run refused because the training lock is taken. */
    private static void showTrainingLockTaken() {
        UserErrors.show(
                logger,
                "Training In Progress",
                "A DL classifier is already being trained, in this QuPath or in another one.\n\n"
                        + "Only one training session can run at a time.\n"
                        + "Wait for the other training to finish, or close the other "
                        + "QuPath instance before starting a new training run.");
    }

    /**
     * Asks the pre-launch questions, opens the progress window and starts the training run. The
     * caller holds the training lock; the started run releases it.
     *
     * @return true if the run was started; false if the user declined
     */
    private boolean confirmAndLaunchTraining(
            String classifierName,
            String description,
            ClassifierHandler handler,
            TrainingConfig trainingConfig,
            ChannelConfiguration channelConfig,
            List<String> classNames,
            List<ProjectImageEntry<BufferedImage>> selectedImages,
            Map<String, Integer> classColors,
            Map<String, Object> handlerParameters,
            Set<String> trainOnlyImages,
            Set<String> valOnlyImages) {

        // Warn user if training will run on CPU (very slow)
        try {
            ApposeService appose = ApposeService.getInstance();
            if (appose.isAvailable() && !appose.isGpuAvailable()) {
                boolean isMac = System.getProperty("os.name", "")
                        .toLowerCase(Locale.ROOT)
                        .contains("mac");
                String message;
                if (isMac) {
                    message = "No GPU acceleration detected. Training on CPU will be very slow "
                            + "(potentially hours instead of minutes).\n\n"
                            + "If you have Apple Silicon, try rebuilding the DL environment\n"
                            + "to enable MPS acceleration.\n\n"
                            + "Continue training on CPU?";
                } else {
                    message = "No GPU (CUDA) detected. Training on CPU will be very slow "
                            + "(potentially hours instead of minutes).\n\n"
                            + "To enable GPU acceleration:\n"
                            + "  1. Install or update NVIDIA GPU drivers\n"
                            + "  2. Use Extensions > DL Pixel Classifier > Utilities >\n"
                            + "     Compute Environment (CPU / GPU)... and choose GPU\n\n"
                            + "Continue training on CPU?";
                }
                boolean proceed = Dialogs.showConfirmDialog("CPU Training Warning", message);
                if (!proceed) {
                    return false;
                }
            }
        } catch (Exception e) {
            // Don't block training if we can't check GPU status
            logger.debug("Could not check GPU status: {}", e.getMessage());
        }

        // Store classifier name in config so it survives in checkpoints
        trainingConfig.setClassifierName(classifierName);

        // Detect classes with too few source slides. The Python training
        // loop excludes these from best-epoch / early-stopping selection
        // because their per-class val IoU is single-slide noise -- they
        // would otherwise yank the selection metric around epoch-to-epoch
        // and surface false "best" epochs whose mIoU was inflated by a
        // lucky guess on the limited class. See ImageClassCoverageSplitter.
        try {
            java.util.Set<String> limitedClasses = detectLimitedDataClasses(selectedImages, trainingConfig);
            trainingConfig.setLimitedDataClasses(limitedClasses);
            if (!limitedClasses.isEmpty()) {
                logger.info(
                        "Limited-data classes (excluded from best-epoch selection): {}",
                        String.join(", ", limitedClasses));
            }

            // Focus-class conflict check: the focus class drives best-epoch
            // selection by its own per-class val IoU. If that class is also
            // limited-data, the signal is either single-slide noise (when
            // the carrier slide sits in val) or training-set IoU (when
            // Auto-Distribute moved it to Both). Either way, best-epoch
            // selection is unreliable. We ask before proceeding rather
            // than silently demoting the user's stated priority.
            String focus = trainingConfig.getFocusClass();
            if (focus != null && limitedClasses.contains(focus)) {
                boolean proceed = Dialogs.showConfirmDialog(
                        "Focus Class Has Limited Data",
                        String.format(
                                "Focus class '%s' is also a limited-data class (fewer than 4 source "
                                        + "slides in this project).%n%n"
                                        + "Best-epoch selection uses its per-class validation IoU. With so few "
                                        + "source slides, that IoU is either single-slide noise (when the carrier "
                                        + "slide is in val) or optimistic (when Auto-Distribute moved the carrier "
                                        + "to Both), so best-epoch will be unreliable.%n%n"
                                        + "Options:%n"
                                        + "  - Cancel, then pick a different focus class.%n"
                                        + "  - Cancel, then add this class to more slides.%n"
                                        + "  - Continue anyway (the model will train and the per-class IoU is "
                                        + "still reported, but best-epoch selection will follow a noisy signal).",
                                focus));
                if (!proceed) {
                    logger.info("Training canceled by user: focus class '{}' is limited-data", focus);
                    return false;
                }
                logger.warn(
                        "Training proceeding with focus class '{}' on limited data -- "
                                + "best-epoch selection will be unreliable",
                        focus);
            }
        } catch (Exception e) {
            logger.debug("Limited-data class detection skipped: {}", e.getMessage());
        }

        // Generate classifierId early so model files can be saved directly
        // to the project directory during training (not just at the end).
        String classifierId = classifierName.toLowerCase(Locale.ROOT).replaceAll("[^a-z0-9_-]", "_") + "_"
                + System.currentTimeMillis();

        // Create project-local model output directory
        Path modelOutputDir = null;
        try {
            var project = qupath.getProject();
            if (project != null) {
                modelOutputDir =
                        project.getPath().getParent().resolve("classifiers/dl").resolve(classifierId);
                Files.createDirectories(modelOutputDir);
                trainingConfig.setModelOutputDir(modelOutputDir.toString());
                logger.info("Model output directory: {}", modelOutputDir);
            }
        } catch (IOException e) {
            logger.warn("Could not create project model directory, using default: {}", e.getMessage());
        }
        // Capture for use in closures
        final Path finalModelOutputDir = modelOutputDir;
        final String finalClassifierId = classifierId;

        // Create progress monitor
        ProgressMonitorController progress = ProgressMonitorController.forTraining();
        if (classColors != null && !classColors.isEmpty()) {
            progress.setClassColors(classColors);
        }
        progress.setOnCancel(v -> logger.info("Training cancellation requested"));
        progress.show();

        // Shared state for pause/resume and review
        final String[] currentJobId = {null};
        final Path[] trainingDataPathHolder = {null};
        final String[] modelPathHolder = {null};

        // Wire review training areas callback
        progress.setOnReviewTrainingAreas(v -> {
            Path dataPath = trainingDataPathHolder[0];
            String modelPath = modelPathHolder[0];
            if (dataPath == null || modelPath == null) {
                progress.log("Cannot review: training data or model path not available");
                return;
            }
            // Build input config map for evaluation.
            //
            // The normalization stats MUST come from the trained model's
            // metadata, not from the live channelConfig. Dataset-level stats
            // are computed inside training_service (compute_dataset_stats) and
            // written to metadata.json; the Java channelConfig never receives
            // them. Passing it unmodified left "precomputed" unset, so
            // evaluate_tiles.py fell back to normalizing each tile by its OWN
            // percentiles. On a tile of plain glass that stretches sensor
            // noise across the full range, and a model trained on dataset
            // stats reads the noise as tissue -- 38% of the annotated
            // background reported as a confusion the exported model does not
            // make (measured against model.onnx, 2026-09-28). The result was a
            // review dialog that condemned a good model.
            // See docs/NORMALIZATION_ROUNDTRIP.md.
            final Path modelDirCandidate = Path.of(modelPath);
            final Path modelDir =
                    Files.isDirectory(modelDirCandidate) ? modelDirCandidate : modelDirCandidate.getParent();
            final ClassifierMetadata trainedMetadata = loadTrainedMetadata(modelDir);
            final ChannelConfiguration evalChannelConfig =
                    withTrainedNormalizationStats(channelConfig, trainedMetadata, modelDir);
            Map<String, Object> inputConfig = ApposeClassifierBackend.buildInputConfig(evalChannelConfig);
            CompletableFuture.runAsync(() -> {
                try {
                    progress.setStatus("Evaluating training tiles...");
                    progress.log("Starting post-training evaluation...");

                    ClassifierBackend backend = BackendFactory.getBackend();
                    List<ClassifierClient.TileEvaluationResult> results = backend.evaluateTiles(
                            Path.of(modelPath),
                            dataPath,
                            trainingConfig.getModelType(),
                            trainingConfig.getBackbone(),
                            inputConfig,
                            classNames,
                            classColors,
                            evalProgress -> {
                                progress.setDetail(evalProgress.message());
                                double pct = evalProgress.totalTiles() > 0
                                        ? (double) evalProgress.currentTile() / evalProgress.totalTiles()
                                        : -1;
                                progress.setOverallProgress(pct);
                            },
                            () -> false);

                    progress.setStatus("Complete");
                    progress.setOverallProgress(1.0);
                    progress.log("Evaluation complete: " + results.size() + " tiles analyzed");

                    // Open the results dialog on the FX thread. Pass the
                    // model directory and metadata so the dialog can offer
                    // Save/Load session functionality.
                    //
                    // Python's model_path IS the classifier directory (contains
                    // model.pt, metadata.json, disagreement/). If the path points
                    // to a file (legacy/fallback), fall back to its parent.
                    // modelDir and trainedMetadata are resolved above, where the
                    // evaluation's normalization stats are read from the same file.
                    if (trainedMetadata == null) {
                        logger.warn(
                                "No classifier metadata found at {} -- " + "Save/Load Session will be disabled",
                                modelDir);
                    }
                    Platform.runLater(() -> {
                        TrainingAreaIssuesDialog dialog = new TrainingAreaIssuesDialog(
                                classifierName,
                                trainedMetadata,
                                modelDir,
                                results,
                                trainingConfig.getDownsample(),
                                trainingConfig.getTileSize(),
                                classColors);
                        dialog.show();
                        progress.setReviewButtonRunning(false);
                    });
                } catch (Exception e) {
                    logger.error("Tile evaluation failed", e);
                    progress.log("ERROR: Evaluation failed: " + e.getMessage());
                    progress.setStatus("Complete");
                    progress.setReviewButtonRunning(false);
                }
            });
        });

        // Wire pause callback
        progress.setOnPause(v -> {
            if (currentJobId[0] != null) {
                try {
                    ClassifierBackend backend = BackendFactory.getBackend();
                    backend.pauseTraining(currentJobId[0]);
                } catch (Exception e) {
                    logger.error("Failed to pause training", e);
                    progress.log("ERROR: Failed to pause: " + e.getMessage());
                }
            } else {
                // Defensive: the pause button is disabled until jobIdCallback
                // fires (ProgressMonitorController.onTrainingJobStarted), so
                // this branch should be unreachable. If it fires, a new
                // regression has reintroduced the race.
                logger.warn("Pause clicked but currentJobId is null -- " + "button-disable fix regressed?");
                progress.log("ERROR: Pause clicked before training job id was assigned. "
                        + "Nothing will happen -- please report this.");
            }
        });

        // Wire resume callback -- uses the SAME classifierId/modelOutputDir
        progress.setOnResume(v -> {
            CompletableFuture.runAsync(() -> handleResume(
                    currentJobId[0],
                    classifierName,
                    description,
                    handler,
                    trainingConfig,
                    channelConfig,
                    classNames,
                    selectedImages,
                    progress,
                    currentJobId,
                    finalClassifierId,
                    finalModelOutputDir,
                    trainingDataPathHolder,
                    modelPathHolder,
                    trainOnlyImages,
                    valOnlyImages));
        });

        // Wire complete-early callback -- uses the SAME classifierId/modelOutputDir
        progress.setOnCompleteEarly(v -> {
            CompletableFuture.runAsync(() -> handleCompleteEarly(
                    currentJobId[0],
                    classifierName,
                    description,
                    handler,
                    trainingConfig,
                    channelConfig,
                    classNames,
                    selectedImages,
                    progress,
                    classColors,
                    finalClassifierId,
                    finalModelOutputDir,
                    modelPathHolder,
                    trainOnlyImages,
                    valOnlyImages));
        });

        // Wire continue-training callback -- resumes from completion checkpoint
        progress.setOnContinueTraining(v -> {
            CompletableFuture.runAsync(() -> handleResume(
                    currentJobId[0],
                    classifierName,
                    description,
                    handler,
                    trainingConfig,
                    channelConfig,
                    classNames,
                    selectedImages,
                    progress,
                    currentJobId,
                    finalClassifierId,
                    finalModelOutputDir,
                    trainingDataPathHolder,
                    modelPathHolder,
                    trainOnlyImages,
                    valOnlyImages));
        });

        // Clean up training data when the progress dialog is closed
        progress.getStage().setOnHidden(e -> {
            Path dataPath = trainingDataPathHolder[0];
            if (dataPath != null) {
                removeActiveMarker(dataPath);
                cleanupTempDir(dataPath);
                trainingDataPathHolder[0] = null;
                logger.info("Cleaned up training data on dialog close");
            }
        });

        // Suspend overlay during training to prevent Appose "thread death" races
        // from concurrent tile requests and to free GPU memory for training.
        OverlayService overlayService = OverlayService.getInstance();
        overlayService.suspendForTraining();

        CompletableFuture.runAsync(() -> {
            try {
                TrainingResult result = trainCore(
                        classifierName,
                        description,
                        handler,
                        trainingConfig,
                        channelConfig,
                        classNames,
                        null,
                        selectedImages,
                        progress,
                        currentJobId,
                        classColors,
                        finalClassifierId,
                        finalModelOutputDir,
                        trainingDataPathHolder,
                        modelPathHolder,
                        handlerParameters,
                        trainOnlyImages != null ? trainOnlyImages : Collections.emptySet(),
                        valOnlyImages != null ? valOnlyImages : Collections.emptySet());

                if (result.success()) {
                    String completionMsg;
                    if (result.message() != null && result.message().contains("cancel")) {
                        completionMsg = result.message();
                    } else {
                        tagImageTrainingRoles(selectedImages, trainOnlyImages, valOnlyImages, classifierName);
                        StringBuilder sb = new StringBuilder();
                        sb.append(String.format(
                                "Classifier trained successfully!\nBest model: epoch %d\n"
                                        + "Loss: %.4f | Pixel accuracy: %.2f%% | Overlap score (mean IoU): %.4f\n"
                                        + "The overlap score runs from 0 to 1; higher means the predictions match "
                                        + "your validation annotations more closely. Pixel accuracy counts every "
                                        + "pixel, so a large background class makes it look high.",
                                result.bestEpoch(),
                                result.finalLoss(),
                                result.finalAccuracy() * 100,
                                result.bestMeanIoU()));
                        // Surface early-stopping termination in the popup. The
                        // Python log already emits a banner-format line, but
                        // users typically only read the completion message --
                        // make it obvious that training did not run all epochs.
                        int configuredEpochs = trainingConfig.getEpochs();
                        if (result.epochsCompleted() > 0
                                && configuredEpochs > 0
                                && result.epochsCompleted() < configuredEpochs) {
                            sb.append(String.format(
                                    "%nStopped early at epoch %d of %d (early stopping triggered -- "
                                            + "raise patience or disable in dialog to run all epochs).",
                                    result.epochsCompleted(), configuredEpochs));
                        }
                        if (result.focusClassName() != null) {
                            sb.append(String.format(
                                    "\nFocus class '%s' IoU: %.4f", result.focusClassName(), result.focusClassIoU()));
                            if (!result.focusClassTargetMet()) {
                                sb.append(" [TARGET NOT MET]");
                            }
                        }
                        // Point at the hints rather than repeating them. They are
                        // already written into the log above, in the same dialog
                        // and visible at the same time, so printing them again
                        // here just doubles several paragraphs of text.
                        if (result.message() != null && result.message().contains("Diagnostic hints:")) {
                            int idx = result.message().indexOf("\n\nDiagnostic hints:");
                            if (idx >= 0) {
                                long count = result.message()
                                        .substring(idx)
                                        .lines()
                                        .filter(l -> l.startsWith("- "))
                                        .count();
                                sb.append(String.format(
                                        "%n%n%d diagnostic hint%s in the log above.", count, count == 1 ? "" : "s"));
                            }
                        }
                        completionMsg = sb.toString();
                    }
                    // Warn with a dialog if focus class target was not met
                    if (result.focusClassName() != null && !result.focusClassTargetMet()) {
                        String warningMsg = completionMsg;
                        progress.complete(true, completionMsg);
                        Platform.runLater(() -> {
                            var alert = new javafx.scene.control.Alert(javafx.scene.control.Alert.AlertType.WARNING);
                            alert.setTitle("Focus Class Target Not Met");
                            alert.setHeaderText(String.format(
                                    "Focus class '%s' did not reach the target IoU", result.focusClassName()));
                            alert.setContentText(String.format(
                                    "Best IoU: %.4f\n\n"
                                            + "The model was saved but may not perform well "
                                            + "for class '%s'. Consider:\n"
                                            + "- Adding more training annotations for this class\n"
                                            + "- Training for more epochs\n"
                                            + "- Checking that the class appears in the validation split",
                                    result.focusClassIoU(), result.focusClassName()));
                            DialogOwner.own(alert);
                            alert.show();
                        });
                    } else {
                        progress.complete(true, completionMsg);
                    }
                } else if (result.message() != null && result.message().contains("paused")) {
                    // Paused state is handled by showPausedState - don't close
                    logger.info("Training paused, waiting for user action");
                } else {
                    progress.complete(false, result.message());
                    // Clean up training data on failure (not needed for review)
                    cleanupTempDir(trainingDataPathHolder[0]);
                    trainingDataPathHolder[0] = null;
                }
            } finally {
                overlayService.resumeAfterTraining();
                TRAINING_LOCK.release();
                PythonConsoleWindow.flushLogFile();
            }
        });

        return true;
    }

    /**
     * Core training logic shared by GUI and headless paths.
     * <p>
     * When {@code progress} is {@code null}, progress updates and cancellation
     * checks are skipped, enabling headless execution.
     *
     * @param classifierName name for the classifier
     * @param description    classifier description
     * @param handler        the classifier handler
     * @param trainingConfig training configuration
     * @param channelConfig  channel configuration
     * @param classNames     list of class names
     * @param imageData      image data for extracting training patches (single-image mode)
     * @param selectedImages project images for multi-image training, or null for single-image
     * @param progress       progress monitor (nullable for headless execution)
     * @return the training result
     */
    static TrainingResult trainCore(
            String classifierName,
            String description,
            ClassifierHandler handler,
            TrainingConfig trainingConfig,
            ChannelConfiguration channelConfig,
            List<String> classNames,
            ImageData<BufferedImage> imageData,
            List<ProjectImageEntry<BufferedImage>> selectedImages,
            ProgressMonitorController progress) {
        return trainCore(
                classifierName,
                description,
                handler,
                trainingConfig,
                channelConfig,
                classNames,
                imageData,
                selectedImages,
                progress,
                null,
                null);
    }

    /**
     * Core training logic shared by GUI and headless paths.
     *
     * @param classifierName name for the classifier
     * @param description    classifier description
     * @param handler        the classifier handler
     * @param trainingConfig training configuration
     * @param channelConfig  channel configuration
     * @param classNames     list of class names
     * @param imageData      image data for extracting training patches (single-image mode)
     * @param selectedImages project images for multi-image training, or null for single-image
     * @param progress       progress monitor (nullable for headless execution)
     * @param jobIdHolder    optional array to receive the job ID (element 0 is set)
     * @param classColors    map of class name to packed RGB color, or null
     * @return the training result
     */
    static TrainingResult trainCore(
            String classifierName,
            String description,
            ClassifierHandler handler,
            TrainingConfig trainingConfig,
            ChannelConfiguration channelConfig,
            List<String> classNames,
            ImageData<BufferedImage> imageData,
            List<ProjectImageEntry<BufferedImage>> selectedImages,
            ProgressMonitorController progress,
            String[] jobIdHolder,
            Map<String, Integer> classColors) {
        return trainCore(
                classifierName,
                description,
                handler,
                trainingConfig,
                channelConfig,
                classNames,
                imageData,
                selectedImages,
                progress,
                jobIdHolder,
                classColors,
                null,
                null);
    }

    /**
     * Core training logic shared by GUI and headless paths.
     *
     * @param classifierName  name for the classifier
     * @param description     classifier description
     * @param handler         the classifier handler
     * @param trainingConfig  training configuration
     * @param channelConfig   channel configuration
     * @param classNames      list of class names
     * @param imageData       image data for extracting training patches (single-image mode)
     * @param selectedImages  project images for multi-image training, or null for single-image
     * @param progress        progress monitor (nullable for headless execution)
     * @param jobIdHolder     optional array to receive the job ID (element 0 is set)
     * @param classColors     map of class name to packed RGB color, or null
     * @param classifierId    pre-generated classifier ID, or null to generate at save time
     * @param modelOutputDir  project-local model output directory, or null for default
     * @return the training result
     */
    static TrainingResult trainCore(
            String classifierName,
            String description,
            ClassifierHandler handler,
            TrainingConfig trainingConfig,
            ChannelConfiguration channelConfig,
            List<String> classNames,
            ImageData<BufferedImage> imageData,
            List<ProjectImageEntry<BufferedImage>> selectedImages,
            ProgressMonitorController progress,
            String[] jobIdHolder,
            Map<String, Integer> classColors,
            String classifierId,
            Path modelOutputDir) {
        return trainCore(
                classifierName,
                description,
                handler,
                trainingConfig,
                channelConfig,
                classNames,
                imageData,
                selectedImages,
                progress,
                jobIdHolder,
                classColors,
                classifierId,
                modelOutputDir,
                null,
                null,
                null,
                Collections.emptySet(),
                Collections.emptySet());
    }

    /**
     * Core training logic shared by GUI and headless paths.
     *
     * @param classifierName        name for the classifier
     * @param description           classifier description
     * @param handler               the classifier handler
     * @param trainingConfig        training configuration
     * @param channelConfig         channel configuration
     * @param classNames            list of class names
     * @param imageData             image data for single-image mode
     * @param selectedImages        project images for multi-image training, or null
     * @param progress              progress monitor (nullable for headless execution)
     * @param jobIdHolder           optional array to receive the job ID
     * @param classColors           map of class name to packed RGB color, or null
     * @param classifierId          pre-generated classifier ID, or null
     * @param modelOutputDir        project-local model output directory, or null
     * @param trainingDataPathHolder if non-null, element 0 is set to the training data temp dir;
     *                               caller is responsible for cleanup. If null, tempDir is cleaned up.
     * @param modelPathHolder       if non-null, element 0 is set to the saved model path on success
     * @param handlerParameters     handler-specific parameters (e.g. MAE pretraining config), or null
     * @param trainOnlyImages       image names assigned exclusively to training (may be null/empty)
     * @param valOnlyImages         image names assigned exclusively to validation (may be null/empty)
     * @return the training result
     */
    static TrainingResult trainCore(
            String classifierName,
            String description,
            ClassifierHandler handler,
            TrainingConfig trainingConfig,
            ChannelConfiguration channelConfig,
            List<String> classNames,
            ImageData<BufferedImage> imageData,
            List<ProjectImageEntry<BufferedImage>> selectedImages,
            ProgressMonitorController progress,
            String[] jobIdHolder,
            Map<String, Integer> classColors,
            String classifierId,
            Path modelOutputDir,
            Path[] trainingDataPathHolder,
            String[] modelPathHolder,
            Map<String, Object> handlerParameters,
            Set<String> trainOnlyImages,
            Set<String> valOnlyImages) {
        Path tempDir = null;
        try {
            if (progress != null) {
                progress.setStatus("Exporting training patches...");
                progress.setCurrentProgress(-1);
            }
            logger.info("Starting training for classifier: {}", classifierName);
            if (progress != null) {
                progress.log("DL Pixel Classifier " + BuildInfo.getSummary());
                progress.log("Starting training for classifier: " + classifierName);
            }

            // Export training data (use configured export directory if set)
            String exportDirPref = DLClassifierPreferences.getTrainingExportDir();
            if (exportDirPref != null && !exportDirPref.isEmpty()) {
                Path exportBase = Path.of(exportDirPref);
                Files.createDirectories(exportBase);
                tempDir = Files.createTempDirectory(exportBase, "dl-training");
            } else {
                tempDir = Files.createTempDirectory("dl-training");
            }
            writeActiveMarker(tempDir);
            logger.info("Exporting training data to: {}", tempDir);
            if (progress != null) progress.log("Export directory: " + tempDir);
            if (trainingDataPathHolder != null && trainingDataPathHolder.length > 0) {
                trainingDataPathHolder[0] = tempDir;
            }

            Map<String, Double> weightMultipliers = trainingConfig.getClassWeightMultipliers();

            // Compute effective tile size (whole-image mode uses actual image dimensions)
            // For ViT models, cap at the handler's max supported tile size since
            // global self-attention is O(n^2) in patch count and huge tiles
            // produce too many patches for the model to learn from effectively.
            List<Integer> supportedSizes = handler.getSupportedTileSizes();
            int maxHandlerTileSize = supportedSizes.isEmpty()
                    ? Integer.MAX_VALUE
                    : supportedSizes.stream().mapToInt(Integer::intValue).max().orElse(Integer.MAX_VALUE);

            int effectiveTileSize;
            if (trainingConfig.isWholeImage()) {
                int maxW = 0, maxH = 0;
                if (selectedImages != null && !selectedImages.isEmpty()) {
                    for (ProjectImageEntry<BufferedImage> entry : selectedImages) {
                        try {
                            ImageData<BufferedImage> entryData = entry.readImageData();
                            maxW = Math.max(maxW, entryData.getServer().getWidth());
                            maxH = Math.max(maxH, entryData.getServer().getHeight());
                            entryData.getServer().close();
                        } catch (Exception e) {
                            logger.warn("Could not read dimensions for {}: {}", entry.getImageName(), e.getMessage());
                        }
                    }
                } else if (imageData != null) {
                    maxW = imageData.getServer().getWidth();
                    maxH = imageData.getServer().getHeight();
                }

                int uncappedSize = trainingConfig.computeEffectiveTileSize(maxW, maxH);
                effectiveTileSize = trainingConfig.computeEffectiveTileSize(maxW, maxH, maxHandlerTileSize);

                if (effectiveTileSize < uncappedSize) {
                    logger.warn(
                            "Whole-image tile size capped from {}px to {}px "
                                    + "(max for {} architecture). The image will be tiled "
                                    + "instead of processed whole.",
                            uncappedSize,
                            effectiveTileSize,
                            handler.getType());
                    if (progress != null) {
                        progress.log(String.format(
                                "Whole-image mode: tile size capped at %dpx (max for %s). "
                                        + "Image (%dx%d) will be tiled -- ViT self-attention is O(n^2) "
                                        + "and %dpx would create too many patches to learn from.",
                                effectiveTileSize, handler.getDisplayName(), maxW, maxH, uncappedSize));
                    }
                } else {
                    logger.info(
                            "Whole-image mode: max dimensions {}x{}, effective tile size {}",
                            maxW,
                            maxH,
                            effectiveTileSize);
                    if (progress != null) {
                        progress.log("Whole-image mode: effective tile size " + effectiveTileSize + "px (from " + maxW
                                + "x" + maxH + " image)");
                    }
                }
            } else {
                effectiveTileSize = trainingConfig.getTileSize();
            }

            // Set the effective tile size on the config so the Python backend receives it
            trainingConfig.setEffectiveTileSize(effectiveTileSize);

            // Auto-reduce batch size for large tiles to prevent GPU OOM
            trainingConfig.adjustBatchForTileSize(effectiveTileSize);
            if (trainingConfig.getBatchSize() == 1
                    && progress != null
                    && trainingConfig.getGradientAccumulationSteps() > 1) {
                progress.log(String.format(
                        "Large tile size (%dpx): batch reduced to 1, gradient accumulation %d "
                                + "(effective batch %d)",
                        effectiveTileSize,
                        trainingConfig.getGradientAccumulationSteps(),
                        trainingConfig.getGradientAccumulationSteps()));
            }

            // Compute context padding: real image data around each tile to match inference geometry.
            // Disabled for whole-image mode (no surrounding data available).
            int contextPadding = trainingConfig.isWholeImage()
                    ? 0
                    : computeTrainingContextPadding(effectiveTileSize, trainingConfig);
            if (contextPadding > 0) {
                int paddedSize = effectiveTileSize + 2 * contextPadding;
                logger.info(
                        "Context padding: {}px per side (tiles will be {}x{})", contextPadding, paddedSize, paddedSize);
                if (progress != null) {
                    progress.log("Context padding: " + contextPadding + "px per side (tiles will be " + paddedSize + "x"
                            + paddedSize + ")");
                }
            }

            int patchCount;
            int trainPatchCount;
            int valPatchCount;
            if (selectedImages != null && !selectedImages.isEmpty()) {
                // Multi-image project export
                if (progress != null) {
                    progress.setStatus("Exporting patches from " + selectedImages.size() + " images...");
                    progress.log("Exporting from " + selectedImages.size() + " project images...");
                }
                AnnotationExtractor.ExportResult exportResult = AnnotationExtractor.exportFromProject(
                        selectedImages,
                        effectiveTileSize,
                        channelConfig,
                        classNames,
                        tempDir,
                        trainingConfig.getValidationSplit(),
                        trainingConfig.getLineStrokeWidth(),
                        weightMultipliers,
                        trainingConfig.getDownsample(),
                        trainingConfig.getContextScale(),
                        contextPadding,
                        trainOnlyImages,
                        valOnlyImages,
                        trainingConfig.getMinAnnotationCoverage(),
                        trainingConfig.getMinTileLabelFraction(),
                        trainingConfig.getOverlap());
                patchCount = exportResult.totalPatches();
                trainPatchCount = exportResult.trainPatches();
                valPatchCount = exportResult.validationPatches();
            } else {
                // Single-image export
                AnnotationExtractor extractor = new AnnotationExtractor(
                        imageData,
                        effectiveTileSize,
                        channelConfig,
                        trainingConfig.getLineStrokeWidth(),
                        trainingConfig.getDownsample(),
                        trainingConfig.getContextScale(),
                        contextPadding);
                extractor.setSliverFilter(
                        trainingConfig.getMinAnnotationCoverage(), trainingConfig.getMinTileLabelFraction());
                extractor.setTileOverlap(trainingConfig.getOverlap());
                AnnotationExtractor.ExportResult exportResult = extractor.exportTrainingData(
                        tempDir, classNames, trainingConfig.getValidationSplit(), weightMultipliers);
                patchCount = exportResult.totalPatches();
                trainPatchCount = exportResult.trainPatches();
                valPatchCount = exportResult.validationPatches();
            }
            trainingConfig.setExportedPatchCounts(patchCount, trainPatchCount, valPatchCount);
            if (progress != null) {
                progress.log("Exported " + patchCount + " training patches (" + trainPatchCount + " train, "
                        + valPatchCount + " validation)");
                progress.setStatus("Exported " + patchCount + " patches. Connecting to backend...");
                logInMemoryCacheEstimate(progress, trainingConfig, channelConfig, patchCount);
            }

            // Step-budget pre-flight. The export is the first moment both
            // numbers are known, and the arithmetic is decisive: a batch at
            // or above the training-patch count yields a single batch, so
            // each epoch buys one optimizer step and the epoch setting stops
            // being a training budget. Ask rather than proceed, because the
            // run that follows will look healthy for its whole length.
            if (!confirmStepBudget(trainingConfig, trainPatchCount, progress)) {
                return new TrainingResult(null, classifierName, 0, 0, 0, 0.0, 0, false, "Training canceled by user");
            }

            if (progress != null && progress.isCancelled()) {
                return new TrainingResult(null, classifierName, 0, 0, 0, 0.0, 0, false, "Training canceled by user");
            }

            // Get appropriate backend (Appose or HTTP) and start training
            ClassifierBackend backend = BackendFactory.getBackend();
            if (progress != null) {
                progress.log("Connected to classification backend");
            }

            if (progress != null) {
                // Log frozen layer configuration
                List<String> frozen = trainingConfig.getFrozenLayers();
                if (frozen != null && !frozen.isEmpty()) {
                    progress.log("Transfer learning: " + frozen.size() + " layer groups frozen: "
                            + String.join(", ", frozen));
                } else if (trainingConfig.isUsePretrainedWeights()) {
                    progress.log("Transfer learning: pretrained weights loaded, all layers trainable");
                }

                progress.setStatus("Building model and starting first epoch...");
                progress.setOverallProgress(0);
            }

            final AtomicInteger lastLoggedEpoch = new AtomicInteger(-1);
            final AtomicReference<Map<String, Double>> lastPerClassIoU = new AtomicReference<>(Map.of());
            // Best per-class IoU seen across the whole run. The "never learned"
            // hint used the LAST epoch, which says "never learned" about a class
            // that reached 0.840 earlier and only collapsed at the end -- while
            // the model actually handed to the user is the BEST epoch, where
            // that class was fine. A run can also seesaw between collapsing onto
            // one class and collapsing onto the other, so the final epoch is a
            // coin flip rather than a summary.
            final Map<String, Double> bestPerClassIoU = new LinkedHashMap<>();
            final AtomicReference<Double> lastTrainLoss = new AtomicReference<>(0.0);
            final AtomicReference<Double> lastValLoss = new AtomicReference<>(0.0);

            // DataLoader worker processes cannot share the Python worker's
            // stdio with Appose's protocol; make sure the worker is set up for
            // them before the run starts, not after it hangs.
            ApposeService.getInstance().ensureProtocolSeparation(trainingConfig.getDataLoaderWorkers() > 0);

            ClassifierClient.TrainingResult serverResult = backend.startTraining(
                    trainingConfig,
                    channelConfig,
                    classNames,
                    tempDir,
                    trainingProgress -> {
                        if (progress != null && progress.isCancelled()) {
                            return;
                        }
                        if (progress != null) {
                            // Handle setup phase updates (before training loop starts)
                            if (trainingProgress.isSetupPhase()) {
                                // "initializing" = first update with device info
                                if ("initializing".equals(trainingProgress.status())) {
                                    String deviceMsg = formatDeviceMessage(
                                            trainingProgress.device(), trainingProgress.deviceInfo());
                                    progress.log(deviceMsg);
                                    progress.setStatus("Initializing model for " + trainingProgress.totalEpochs()
                                            + " epoch run...");
                                } else if ("training_config".equals(trainingProgress.setupPhase())) {
                                    // Training configuration summary
                                    progress.log("--- Training Configuration ---");
                                    var config = trainingProgress.configSummary();
                                    if (config != null) {
                                        for (var entry : config.entrySet()) {
                                            progress.log("  " + entry.getKey() + ": " + entry.getValue());
                                        }
                                    }
                                } else if ("step_budget".equals(trainingProgress.setupPhase())) {
                                    // How many times the optimizer actually
                                    // moves. Python computes this from the
                                    // loader that will train, so it accounts
                                    // for anything that shrank the dataset
                                    // after export.
                                    var cfg = trainingProgress.configSummary();
                                    if (cfg != null) {
                                        progress.log(String.format(
                                                "Step budget: %s train / %s val patches, batch %s, "
                                                        + "accumulation %s -> %s optimizer step(s) per epoch, "
                                                        + "%s over %s epochs",
                                                cfg.getOrDefault("train_patches", "?"),
                                                cfg.getOrDefault("val_patches", "?"),
                                                cfg.getOrDefault("batch_size", "?"),
                                                cfg.getOrDefault("accumulation_steps", "?"),
                                                cfg.getOrDefault("steps_per_epoch", "?"),
                                                cfg.getOrDefault("total_steps", "?"),
                                                cfg.getOrDefault("epochs", "?")));
                                        String budgetMsg = cfg.get("message");
                                        if (budgetMsg != null && !budgetMsg.isEmpty()) {
                                            boolean critical =
                                                    "critical".equals(cfg.getOrDefault("severity", "warning"));
                                            logDiagnostic(
                                                    progress, critical ? "STEP BUDGET" : "Step budget", budgetMsg);
                                            if (critical) {
                                                Dialogs.showWarningNotification(
                                                        "Training step budget",
                                                        "Batch size is not smaller than the training set -- "
                                                                + "see the training log.");
                                            }
                                        }
                                        String valMsg = cfg.get("val_message");
                                        if (valMsg != null && !valMsg.isEmpty()) {
                                            logDiagnostic(progress, "Validation size", valMsg);
                                        }
                                    }
                                } else if ("diagnostic_warning".equals(trainingProgress.setupPhase())) {
                                    // Training diagnostics used to reach only
                                    // the Python log, so a run could sit
                                    // collapsed for 80 epochs behind a dialog
                                    // that looked healthy.
                                    var cfg = trainingProgress.configSummary();
                                    if (cfg != null) {
                                        String msg = cfg.get("message");
                                        if (msg != null && !msg.isEmpty()) {
                                            logDiagnostic(
                                                    progress,
                                                    // "at_epoch", not "epoch": setup_callback in
                                                    // train.py hoists a config "epoch" into the
                                                    // progress bar's position.
                                                    "Diagnostic (epoch " + cfg.getOrDefault("at_epoch", "?") + ")",
                                                    msg);
                                        }
                                    }
                                } else if ("bounded_cache_subset".equals(trainingProgress.setupPhase())) {
                                    // Bounded cache: Python computed the subset.
                                    // Surface to the user in three places so the
                                    // gotcha is visible regardless of where they
                                    // are looking (toast / log / detail line).
                                    var cfg = trainingProgress.configSummary();
                                    if (cfg != null) {
                                        String subsetSize = cfg.getOrDefault("subset_size", "?");
                                        String fullSize = cfg.getOrDefault("full_size", "?");
                                        String coverage = cfg.getOrDefault("coverage_pct", "?");
                                        String subsetGb = cfg.getOrDefault("subset_bytes_gb", "?");
                                        String availGb = cfg.getOrDefault("available_bytes_gb", "?");
                                        String summary = String.format(
                                                "Bounded subset: %s / %s patches (%s%% coverage)",
                                                subsetSize, fullSize, coverage);
                                        Dialogs.showInfoNotification("Bounded cache active", summary);
                                        progress.log("");
                                        progress.log("=== BOUNDED CACHE ACTIVE ===");
                                        progress.log("  " + summary);
                                        progress.log(
                                                "  RAM: " + subsetGb + " GB cached / " + availGb + " GB available");
                                        progress.log(
                                                "  The model will train ONLY on this " + "subset for the entire run.");
                                        progress.log("  Patches outside the subset are NOT seen.");
                                        progress.log("============================");
                                        progress.setDetail(summary + "  -  full dataset NOT in this run");
                                    }
                                } else if ("training_batch".equals(trainingProgress.setupPhase())) {
                                    // Batch-level progress within an epoch (for long epochs on slow devices)
                                    var cfg = trainingProgress.configSummary();
                                    if (cfg != null) {
                                        String batch = cfg.getOrDefault("batch", "?");
                                        String totalBatches = cfg.getOrDefault("total_batches", "?");
                                        String batchEpoch = cfg.getOrDefault("epoch", "?");
                                        String totalEp = cfg.getOrDefault(
                                                "total_epochs", String.valueOf(trainingProgress.totalEpochs()));
                                        String elapsed = cfg.getOrDefault("elapsed_seconds", "");
                                        String elapsedStr = elapsed.isEmpty() ? "" : " (" + elapsed + "s)";
                                        progress.setStatus(String.format(
                                                "Epoch %s/%s - batch %s/%s%s",
                                                batchEpoch, totalEp, batch, totalBatches, elapsedStr));
                                        progress.setDetail(String.format(
                                                "Batch %s/%s - loss: %s",
                                                batch, totalBatches, cfg.getOrDefault("batch_loss", "?")));
                                    }
                                } else {
                                    // "setup" = granular phase updates during setup
                                    progress.setStatus(formatSetupPhase(trainingProgress.setupPhase()));
                                }
                                return;
                            }

                            // Update status on first real epoch
                            if (lastLoggedEpoch.get() < 0) {
                                String runLabel = (classifierName != null && !classifierName.isEmpty())
                                        ? " " + classifierName
                                        : "";
                                progress.setStatus(
                                        "Training" + runLabel + " (" + trainingProgress.totalEpochs() + " epochs)...");
                            }

                            // Always update progress bar and detail text (lightweight, keeps UI responsive)
                            double progressValue = (double) trainingProgress.epoch() / trainingProgress.totalEpochs();
                            progress.setOverallProgress(progressValue);
                            progress.setDetail(String.format(
                                    "Epoch %d/%d - Loss: %.4f - mIoU: %.4f",
                                    trainingProgress.epoch(),
                                    trainingProgress.totalEpochs(),
                                    trainingProgress.loss(),
                                    trainingProgress.meanIoU()));

                            // Only log and update charts once per epoch
                            int currentEpoch = trainingProgress.epoch();
                            if (lastLoggedEpoch.getAndSet(currentEpoch) < currentEpoch) {
                                progress.updateTrainingMetrics(
                                        trainingProgress.epoch(),
                                        trainingProgress.totalEpochs(),
                                        trainingProgress.loss(),
                                        trainingProgress.valLoss(),
                                        trainingProgress.perClassIoU(),
                                        trainingProgress.perClassLoss());

                                // Store latest metrics for post-training diagnostic hints
                                if (trainingProgress.perClassIoU() != null) {
                                    lastPerClassIoU.set(trainingProgress.perClassIoU());
                                    synchronized (bestPerClassIoU) {
                                        trainingProgress.perClassIoU().forEach((name, iou) -> {
                                            if (iou == null) return;
                                            Double prev = bestPerClassIoU.get(name);
                                            if (prev == null || iou > prev) bestPerClassIoU.put(name, iou);
                                        });
                                    }
                                }
                                lastTrainLoss.set(trainingProgress.loss());
                                lastValLoss.set(trainingProgress.valLoss());

                                // Log with per-class breakdown
                                // Use scientific notation for very small train_loss
                                // to avoid misleading 0.0000 (overfitting small dataset)
                                String tlFmt = (trainingProgress.loss() > 0 && trainingProgress.loss() < 0.0001)
                                        ? String.format("%.2e", trainingProgress.loss())
                                        : String.format("%.4f", trainingProgress.loss());
                                StringBuilder logMsg = new StringBuilder();
                                logMsg.append(String.format(
                                        "Epoch %d: train_loss=%s, val_loss=%.4f, acc=%.1f%%, mIoU=%.4f",
                                        trainingProgress.epoch(),
                                        tlFmt,
                                        trainingProgress.valLoss(),
                                        trainingProgress.accuracy() * 100,
                                        trainingProgress.meanIoU()));
                                progress.log(logMsg.toString());

                                if (trainingProgress.perClassIoU() != null
                                        && !trainingProgress.perClassIoU().isEmpty()) {
                                    StringBuilder iouLine = new StringBuilder("  IoU:");
                                    for (var entry :
                                            trainingProgress.perClassIoU().entrySet()) {
                                        iouLine.append(String.format(" %s=%.3f", entry.getKey(), entry.getValue()));
                                    }
                                    progress.log(iouLine.toString());
                                }
                                if (trainingProgress.perClassLoss() != null
                                        && !trainingProgress.perClassLoss().isEmpty()) {
                                    StringBuilder lossLine = new StringBuilder("  Loss:");
                                    for (var entry :
                                            trainingProgress.perClassLoss().entrySet()) {
                                        lossLine.append(String.format(" %s=%.4f", entry.getKey(), entry.getValue()));
                                    }
                                    progress.log(lossLine.toString());
                                }
                            }
                        }
                    },
                    () -> progress != null && progress.isCancelled(),
                    jobId -> {
                        if (jobIdHolder != null && jobIdHolder.length > 0) {
                            jobIdHolder[0] = jobId;
                        }
                        // Python worker is now ready to receive pause signals.
                        if (progress != null) {
                            progress.onTrainingJobStarted();
                        }
                    });

            if (serverResult.isPaused()) {
                if (progress != null) {
                    progress.log("Training paused at epoch " + serverResult.lastEpoch());
                    progress.showPausedState(serverResult.lastEpoch(), serverResult.totalEpochs());
                }
                return new TrainingResult(
                        null,
                        classifierName,
                        0,
                        0,
                        0,
                        0.0,
                        0,
                        false,
                        "Training paused at epoch " + serverResult.lastEpoch());
            }

            if (serverResult.isCancelled()) {
                ProgressMonitorController.CancelSaveMode saveMode = progress != null
                        ? progress.getCancelSaveMode()
                        : ProgressMonitorController.CancelSaveMode.DO_NOT_SAVE;

                if (saveMode == ProgressMonitorController.CancelSaveMode.DO_NOT_SAVE
                        || !serverResult.isCancelledWithSave()) {
                    return new TrainingResult(
                            null, classifierName, 0, 0, 0, 0.0, 0, false, "Training canceled by user");
                }

                // User chose to save -- pick the appropriate model path
                String savedModelPath = (saveMode == ProgressMonitorController.CancelSaveMode.LAST_EPOCH
                                && serverResult.lastModelPath() != null)
                        ? serverResult.lastModelPath()
                        : serverResult.modelPath();

                String epochLabel = (saveMode == ProgressMonitorController.CancelSaveMode.LAST_EPOCH)
                        ? "last epoch"
                        : "best epoch (" + serverResult.bestEpoch() + ")";
                logger.info("Saving canceled training ({}) from: {}", epochLabel, savedModelPath);
                if (progress != null) {
                    progress.log("Saving " + epochLabel + " model...");
                    progress.setStatus("Saving classifier...");
                }

                String effectiveId = classifierId != null
                        ? classifierId
                        : classifierName.toLowerCase(Locale.ROOT).replaceAll("[^a-z0-9_-]", "_") + "_"
                                + System.currentTimeMillis();
                List<ClassifierMetadata.ClassInfo> classInfoList = buildClassInfoList(classNames, classColors);
                ClassifierMetadata cancelMetadata = ClassifierMetadata.builder()
                        .id(effectiveId)
                        .name(classifierName)
                        .description(description)
                        .modelType(trainingConfig.getModelType())
                        .backbone(trainingConfig.getBackbone())
                        .inputChannels(channelConfig.getSelectedChannels().size())
                        .contextScale(trainingConfig.getContextScale())
                        .downsample(trainingConfig.getDownsample())
                        .expectedChannelNames(channelConfig.getChannelNames())
                        .inputSize(effectiveTileSize, effectiveTileSize)
                        // Resolution contract. Without these the saved model cannot be
                        // checked or resampled when applied to a batch acquired at a
                        // different pixel size, which is the cross-batch use case.
                        .trainingPixelSizeMicrons(trainingConfig.getTrainingPixelSizeMicrons())
                        .trainingTileSizePx(effectiveTileSize)
                        .trainingPatchCounts(
                                trainingConfig.getExportedPatchesTotal(),
                                trainingConfig.getExportedPatchesTrain(),
                                trainingConfig.getExportedPatchesValidation())
                        .classes(classInfoList)
                        .normalizationStrategy(channelConfig.getNormalizationStrategy())
                        // Record the normalization actually used, not the builder
                        // default. ApposeClassifierBackend.buildInputConfig sends
                        // these same two values to training, and every inference
                        // path that rebuilds its config FROM METADATA (overlay,
                        // AdaBN, scripting, retrain) has to see what training saw.
                        .perChannelNormalization(channelConfig.isPerChannelNormalization())
                        .clipPercentile(channelConfig.getClipPercentile())
                        .fixedRange(channelConfig.getFixedMin(), channelConfig.getFixedMax())
                        .bitDepthTrained(channelConfig.getBitDepth())
                        .trainingEpochs(serverResult.lastEpoch())
                        .finalLoss(serverResult.finalLoss())
                        .finalAccuracy(serverResult.finalAccuracy())
                        .trainingSettings(buildTrainingSettingsMap(trainingConfig, trainOnlyImages, valOnlyImages))
                        .createdAt(LocalDateTime.now())
                        .build();
                boolean filesInPlace = modelOutputDir != null;
                ModelManager modelManager = new ModelManager();
                modelManager.saveClassifier(cancelMetadata, Path.of(savedModelPath), true, filesInPlace);
                // The cancel-with-save path returns success=true, which enables
                // the Review Training Areas button -- but Review needs the model
                // path holder populated. Without this assignment the button is
                // enabled yet immediately reports "Cannot review: training data
                // or model path not available."
                if (modelPathHolder != null && modelPathHolder.length > 0) {
                    modelPathHolder[0] = savedModelPath;
                }
                String msg = "Saved " + epochLabel + " model as " + effectiveId;
                logger.info(msg);
                if (progress != null) progress.log(msg);
                return new TrainingResult(
                        effectiveId,
                        classifierName,
                        serverResult.finalLoss(),
                        serverResult.finalAccuracy(),
                        serverResult.bestEpoch(),
                        serverResult.bestMeanIoU(),
                        serverResult.lastEpoch(),
                        true,
                        "Training canceled -- " + epochLabel + " model saved");
            }

            logger.info("Training completed. Model saved to: {}", serverResult.modelPath());
            if (progress != null) progress.log("Training completed. Model path: " + serverResult.modelPath());
            if (modelPathHolder != null && modelPathHolder.length > 0) {
                modelPathHolder[0] = serverResult.modelPath();
            }

            // Build and save metadata
            if (progress != null) progress.setStatus("Saving classifier...");

            // Use pre-generated classifierId if provided (GUI path), otherwise generate
            String effectiveId = classifierId != null
                    ? classifierId
                    : classifierName.toLowerCase(Locale.ROOT).replaceAll("[^a-z0-9_-]", "_") + "_"
                            + System.currentTimeMillis();

            List<ClassifierMetadata.ClassInfo> classInfoList = buildClassInfoList(classNames, classColors);

            ClassifierMetadata metadata = ClassifierMetadata.builder()
                    .id(effectiveId)
                    .name(classifierName)
                    .description(description)
                    .modelType(trainingConfig.getModelType())
                    .backbone(trainingConfig.getBackbone())
                    .inputChannels(channelConfig.getSelectedChannels().size())
                    .contextScale(trainingConfig.getContextScale())
                    .downsample(trainingConfig.getDownsample())
                    .expectedChannelNames(channelConfig.getChannelNames())
                    .inputSize(effectiveTileSize, effectiveTileSize)
                    // Resolution contract. Without these the saved model cannot be
                    // checked or resampled when applied to a batch acquired at a
                    // different pixel size, which is the cross-batch use case.
                    .trainingPixelSizeMicrons(trainingConfig.getTrainingPixelSizeMicrons())
                    .trainingTileSizePx(effectiveTileSize)
                    .trainingPatchCounts(
                            trainingConfig.getExportedPatchesTotal(),
                            trainingConfig.getExportedPatchesTrain(),
                            trainingConfig.getExportedPatchesValidation())
                    .classes(classInfoList)
                    .normalizationStrategy(channelConfig.getNormalizationStrategy())
                    // Record the normalization actually used, not the builder
                    // default. ApposeClassifierBackend.buildInputConfig sends
                    // these same two values to training, and every inference
                    // path that rebuilds its config FROM METADATA (overlay,
                    // AdaBN, scripting, retrain) has to see what training saw.
                    .perChannelNormalization(channelConfig.isPerChannelNormalization())
                    .clipPercentile(channelConfig.getClipPercentile())
                    .fixedRange(channelConfig.getFixedMin(), channelConfig.getFixedMax())
                    .bitDepthTrained(channelConfig.getBitDepth())
                    .trainingEpochs(trainingConfig.getEpochs())
                    .finalLoss(serverResult.finalLoss())
                    .finalAccuracy(serverResult.finalAccuracy())
                    .trainingSettings(buildTrainingSettingsMap(trainingConfig, trainOnlyImages, valOnlyImages))
                    .createdAt(LocalDateTime.now())
                    .build();

            // Save the classifier. When modelOutputDir is set, files are already
            // in the project directory -- skip the copy step.
            boolean filesInPlace = modelOutputDir != null;
            ModelManager modelManager = new ModelManager();
            modelManager.saveClassifier(metadata, Path.of(serverResult.modelPath()), true, filesInPlace);
            if (progress != null) progress.log("Classifier saved: " + metadata.getId());

            // Workflow-history step so the project remembers this training run
            // (scientist M-4 / clinical m2). Mirrors the pattern used on the
            // inference side at InferenceWorkflow.addWorkflowStep. We attach
            // to the currently-active image because workflow history is
            // per-image; a multi-image training run only records on the
            // currently-open one. Best-effort: failures here must not break
            // the training completion path.
            try {
                @SuppressWarnings("unchecked")
                ImageData<BufferedImage> currentImageData = (ImageData<BufferedImage>) QP.getCurrentImageData();
                if (currentImageData != null) {
                    // Use ScriptGenerator so the recorded step is a real,
                    // re-runnable training script (scientist W2 M-3) instead
                    // of a single loadClassifier line that loses every
                    // hyperparameter at replay time.
                    List<String> selectedImageNames = (selectedImages == null)
                            ? java.util.Collections.emptyList()
                            : selectedImages.stream()
                                    .map(ProjectImageEntry::getImageName)
                                    .collect(Collectors.toList());
                    String script = String.format(
                            "// Trained classifier: %s%n"
                                    + "// Best epoch: %d / %d  best mIoU: %.4f%n"
                                    + "// Saved as: %s%n%n",
                            metadata.getName(),
                            serverResult.bestEpoch(),
                            serverResult.lastEpoch(),
                            serverResult.bestMeanIoU(),
                            metadata.getId());
                    script += ScriptGenerator.generateTrainingScript(
                            metadata.getName(),
                            metadata.getDescription(),
                            trainingConfig,
                            channelConfig,
                            classNames,
                            selectedImageNames,
                            trainOnlyImages == null ? java.util.Collections.emptySet() : trainOnlyImages,
                            valOnlyImages == null ? java.util.Collections.emptySet() : valOnlyImages);
                    currentImageData
                            .getHistoryWorkflow()
                            .addStep(new DefaultScriptableWorkflowStep(
                                    "DL Pixel Classifier Training (" + metadata.getName() + ")", script));
                    logger.info("Added workflow step for training of classifier '{}'", metadata.getName());
                }
            } catch (Exception wfErr) {
                logger.debug("Could not add training workflow step: {}", wfErr.getMessage());
            }

            // Build diagnostic hints from final training metrics
            String completionMessage = "Training completed successfully";
            List<String> hints = new ArrayList<>();
            boolean lowAccuracy = serverResult.bestMeanIoU() < 0.5;

            // Did early stopping end the run, and did it end it too soon?
            //
            // A from-scratch model on a two-class problem can sit collapsed on
            // one class for ten or more consecutive epochs before it escapes.
            // To early stopping that stretch is indistinguishable from
            // convergence, so a patience shorter than the collapse kills the
            // run during it -- and the "best" epoch it keeps is whatever
            // transient blip happened on the way in. Observed: a run that
            // reached mIoU 0.89 at epoch 85 when left alone, versus the same
            // configuration stopped at epoch 22 holding mIoU 0.31 from
            // epoch 11. This hint goes first because it explains the result
            // better than anything computed from the final metrics.
            boolean earlyStoppingOn = trainingConfig.getEarlyStoppingMetric() != null
                    && !"disabled".equalsIgnoreCase(trainingConfig.getEarlyStoppingMetric());
            int ranEpochs = serverResult.lastEpoch();
            int configuredEpochs = trainingConfig.getEpochs();
            boolean stoppedShort = earlyStoppingOn && ranEpochs > 0 && ranEpochs < configuredEpochs;
            if (stoppedShort) {
                hints.add(String.format(
                        "Early stopping ended this run at epoch %d of %d, keeping epoch %d (mIoU %.4f). "
                                + "Patience was %d. A model training from scratch can stay collapsed on one "
                                + "class for longer than that, and early stopping cannot tell a collapse from "
                                + "convergence -- so if the result looks weak, raise the patience or switch "
                                + "early stopping off and judge the run from its full curve.",
                        ranEpochs,
                        configuredEpochs,
                        serverResult.bestEpoch(),
                        serverResult.bestMeanIoU(),
                        trainingConfig.getEarlyStoppingPatience()));
            }

            if (lowAccuracy) {
                hints.add("Low accuracy. Try: more annotations, different downsample, longer training.");
            }
            // From-scratch models converge slowly and noisily; suggest more
            // runway and the IoU-based stop metric when results are weak.
            if (lowAccuracy && !trainingConfig.isUsePretrainedWeights()) {
                String hint = String.format(
                        "Training from scratch ('%s', no pretrained weights) converges slowly. "
                                + "Try: more epochs (2-3x the current %d), a higher early-stopping patience, "
                                + "and a lower learning rate if the loss oscillated.",
                        trainingConfig.getModelType(), trainingConfig.getEpochs());
                if (!"mean_iou".equals(trainingConfig.getEarlyStoppingMetric())) {
                    hint += " Also set the Early Stop Metric to 'Mean IoU' so the best-segmenting "
                            + "checkpoint is kept (Validation Loss can save a weaker model).";
                }
                hints.add(hint);
            }
            // A run that ended collapsed onto one class also ends with
            // val_loss far above train_loss, so the overfitting test fires --
            // and then tells the user to shrink the model and add augmentation
            // while the low-accuracy hint tells them to train longer. Two
            // opposite prescriptions for one run, neither addressing the
            // collapse. Name the collapse instead; it is the reason for the
            // loss gap, and "smaller model" is the wrong move for it.
            boolean endedCollapsed = false;
            {
                Map<String, Double> lastIoU = lastPerClassIoU.get();
                if (lastIoU != null && lastIoU.size() >= 2) {
                    long atZero = lastIoU.values().stream()
                            .filter(v -> v != null && v <= 0.0)
                            .count();
                    boolean someClassHeld = lastIoU.values().stream().anyMatch(v -> v != null && v > 0.0);
                    endedCollapsed = atZero > 0 && someClassHeld;
                }
            }
            double tl = lastTrainLoss.get(), vl = lastValLoss.get();
            if (tl > 0 && vl > 0 && vl > tl * 2.0) {
                if (endedCollapsed) {
                    hints.add("Validation loss ended far above training loss because the run finished "
                            + "collapsed onto one class, not because the model memorized the training set. "
                            + "Shrinking the model or adding augmentation will not help; the run needs to "
                            + "escape the collapse. See the collapse hint above.");
                } else {
                    hints.add("Possible overfitting. Try: more augmentation, smaller model, more data.");
                }
            }
            // "Never learned" must mean never, across the whole run -- judged on
            // the best IoU each class reached, not the last epoch's. A class that
            // peaked at 0.84 and collapsed by the final epoch is not a class with
            // bad annotations, and saying so sends the user to fix the wrong
            // thing. The two cases get different advice.
            boolean anyNeverLearned = false;
            Map<String, Double> bestIoUSnapshot;
            synchronized (bestPerClassIoU) {
                bestIoUSnapshot = new LinkedHashMap<>(bestPerClassIoU);
            }
            for (var iouEntry : bestIoUSnapshot.entrySet()) {
                Double best = iouEntry.getValue();
                if (best != null && best <= 0.0) {
                    anyNeverLearned = true;
                    hints.add(String.format(
                            "Class '%s' was never learned -- its IoU stayed at 0 for every epoch. "
                                    + "Check annotation quality/quantity.",
                            iouEntry.getKey()));
                }
            }
            // Collapsed at the end but fine earlier: the saved checkpoint is the
            // best epoch, so the model is usable, and the run wanted more time
            // or less regularisation rather than better annotations.
            for (var iouEntry : lastPerClassIoU.get().entrySet()) {
                Double last = iouEntry.getValue();
                Double best = bestIoUSnapshot.get(iouEntry.getKey());
                if (last != null && last <= 0.0 && best != null && best > 0.1) {
                    hints.add(String.format(
                            "Class '%s' ended at 0 IoU but reached %.3f earlier, so the run collapsed onto "
                                    + "another class late. The saved model is the best epoch, not the last, so it "
                                    + "is not the collapsed one. If this repeats, the run is oscillating: give it "
                                    + "more epochs so the scheduler can cut the learning rate, turn early stopping "
                                    + "on with 'Mean IoU' as the metric, or lower the weight decay.",
                            iouEntry.getKey(), best));
                }
            }
            // Fine structures are easily lost at coarse downsample; nudge toward
            // higher resolution when a class failed to learn at >= 4x.
            if (anyNeverLearned && trainingConfig.getDownsample() >= 4.0) {
                hints.add(String.format(
                        "Some classes were never learned at downsample %.0fx. Fine structures (e.g. small "
                                + "cells) may be too coarse to resolve -- try a lower downsample (higher resolution).",
                        trainingConfig.getDownsample()));
            }
            if (!hints.isEmpty()) {
                completionMessage += "\n\nDiagnostic hints:\n- " + String.join("\n- ", hints);
                if (progress != null) {
                    progress.log("--- Diagnostic hints ---");
                    for (String hint : hints) {
                        progress.log("  - " + hint);
                    }
                }
            }

            return new TrainingResult(
                    effectiveId,
                    classifierName,
                    serverResult.finalLoss(),
                    serverResult.finalAccuracy(),
                    serverResult.bestEpoch(),
                    serverResult.bestMeanIoU(),
                    trainingConfig.getEpochs(),
                    true,
                    completionMessage,
                    serverResult.focusClassName(),
                    serverResult.focusClassIoU(),
                    serverResult.focusClassTargetMet());

        } catch (Exception e) {
            logger.error("Training failed", e);
            if (progress != null) progress.log("ERROR: " + e.getMessage());
            // Clean up partial model directory on failure
            if (modelOutputDir != null) {
                cleanupTempDir(modelOutputDir);
            }
            return new TrainingResult(
                    null, classifierName, 0, 0, 0, 0.0, 0, false, "Training failed: " + e.getMessage());
        } finally {
            // Skip cleanup if caller wants to keep training data for post-training review
            if (trainingDataPathHolder == null) {
                removeActiveMarker(tempDir);
                cleanupTempDir(tempDir);
            }
        }
    }

    /**
     * Executes the training process.
     *
     * @param handler       the classifier handler
     * @param trainingConfig training configuration
     * @param channelConfig channel configuration
     * @param classNames    list of class names
     * @deprecated Use {@link #trainClassifierWithProgress} instead
     */
    @Deprecated
    public void trainClassifier(
            ClassifierHandler handler,
            TrainingConfig trainingConfig,
            ChannelConfiguration channelConfig,
            List<String> classNames) {
        trainClassifierWithProgress(
                "Untitled",
                "",
                handler,
                trainingConfig,
                channelConfig,
                classNames,
                null,
                null,
                null,
                Collections.emptySet(),
                Collections.emptySet());
    }

    /**
     * Handles the resume flow after training has been paused.
     * <p>
     * This method runs on a background thread and uses Platform.runLater
     * for any UI interactions (dialogs, unsaved changes check).
     */
    private void handleResume(
            String jobId,
            String classifierName,
            String description,
            ClassifierHandler handler,
            TrainingConfig trainingConfig,
            ChannelConfiguration channelConfig,
            List<String> classNames,
            List<ProjectImageEntry<BufferedImage>> selectedImages,
            ProgressMonitorController progress,
            String[] currentJobId,
            String classifierId,
            Path modelOutputDir,
            Path[] trainingDataPathHolder,
            String[] modelPathHolder,
            Set<String> trainOnlyImages,
            Set<String> valOnlyImages) {
        boolean ran = TRAINING_LOCK.runHolding(() -> resumeHoldingLock(
                jobId,
                classifierName,
                description,
                handler,
                trainingConfig,
                channelConfig,
                classNames,
                selectedImages,
                progress,
                currentJobId,
                classifierId,
                modelOutputDir,
                trainingDataPathHolder,
                modelPathHolder,
                trainOnlyImages,
                valOnlyImages));
        if (!ran) {
            progress.log("Not resumed: another DL classifier training is running.");
            showTrainingLockTaken();
        }
    }

    /**
     * Runs the resume flow of {@link #handleResume}. The caller holds the training lock and
     * releases it when this returns.
     */
    private void resumeHoldingLock(
            String jobId,
            String classifierName,
            String description,
            ClassifierHandler handler,
            TrainingConfig trainingConfig,
            ChannelConfiguration channelConfig,
            List<String> classNames,
            List<ProjectImageEntry<BufferedImage>> selectedImages,
            ProgressMonitorController progress,
            String[] currentJobId,
            String classifierId,
            Path modelOutputDir,
            Path[] trainingDataPathHolder,
            String[] modelPathHolder,
            Set<String> trainOnlyImages,
            Set<String> valOnlyImages) {
        Path tempDir = null;
        // Early returns and failures below skip the suspend; resume only what was suspended.
        boolean overlaySuspended = false;
        try {
            // 1. Check for unsaved changes (on FX thread)
            CompletableFuture<Boolean> unsavedCheck = new CompletableFuture<>();
            Platform.runLater(() -> {
                boolean proceed = checkUnsavedChanges(selectedImages);
                unsavedCheck.complete(proceed);
            });
            if (!unsavedCheck.get()) {
                // User cancelled -- stay in paused state
                return;
            }

            // 2. Look up how many epochs have already been trained
            int epochsCompleted = 0;
            ClassifierBackend resumeBackend = BackendFactory.getBackend();
            if (resumeBackend instanceof ApposeClassifierBackend apposeBackend) {
                var checkpointInfo = apposeBackend.getCheckpointInfo(jobId);
                if (checkpointInfo != null) {
                    epochsCompleted = checkpointInfo.lastEpoch();
                }
            }

            // 3. Show resume param dialog (on FX thread)
            final int completedEpochs = epochsCompleted;
            CompletableFuture<Optional<ResumeParams>> paramsFuture = new CompletableFuture<>();
            Platform.runLater(() -> {
                Optional<ResumeParams> params = showResumeParamDialog(
                        completedEpochs,
                        trainingConfig.getEpochs(),
                        trainingConfig.getLearningRate(),
                        trainingConfig.getBatchSize());
                paramsFuture.complete(params);
            });
            Optional<ResumeParams> paramsOpt = paramsFuture.get();
            if (paramsOpt.isEmpty()) {
                // User cancelled dialog -- stay in paused state
                return;
            }
            ResumeParams params = paramsOpt.get();

            // 4. Re-export training data
            progress.showResumedState();
            progress.setStatus("Re-exporting training data...");
            progress.log("Re-exporting annotations (includes any new/modified annotations)...");

            String exportDirPref = DLClassifierPreferences.getTrainingExportDir();
            if (exportDirPref != null && !exportDirPref.isEmpty()) {
                Path exportBase = Path.of(exportDirPref);
                Files.createDirectories(exportBase);
                tempDir = Files.createTempDirectory(exportBase, "dl-training-resume");
            } else {
                tempDir = Files.createTempDirectory("dl-training-resume");
            }
            // Update the outer holder so the dialog close handler can clean up
            // and Review Training Areas can find the data
            if (trainingDataPathHolder != null && trainingDataPathHolder.length > 0) {
                // Clean up old temp dir from previous run
                Path oldTempDir = trainingDataPathHolder[0];
                if (oldTempDir != null && !oldTempDir.equals(tempDir)) {
                    cleanupTempDir(oldTempDir);
                }
                trainingDataPathHolder[0] = tempDir;
            }
            // Compute effective tile size for resume (same logic as trainCore)
            // Cap at handler's max supported tile size for ViT models
            List<Integer> resumeSizes = handler.getSupportedTileSizes();
            int resumeMaxTile = resumeSizes.isEmpty()
                    ? Integer.MAX_VALUE
                    : resumeSizes.stream().mapToInt(Integer::intValue).max().orElse(Integer.MAX_VALUE);

            int effectiveTileSize;
            if (trainingConfig.isWholeImage()) {
                int maxW = 0, maxH = 0;
                if (selectedImages != null && !selectedImages.isEmpty()) {
                    for (ProjectImageEntry<BufferedImage> entry : selectedImages) {
                        try {
                            ImageData<BufferedImage> entryData = entry.readImageData();
                            maxW = Math.max(maxW, entryData.getServer().getWidth());
                            maxH = Math.max(maxH, entryData.getServer().getHeight());
                            entryData.getServer().close();
                        } catch (Exception e) {
                            logger.warn("Could not read dimensions for {}: {}", entry.getImageName(), e.getMessage());
                        }
                    }
                } else {
                    ImageData<BufferedImage> currentImageData = qupath.getImageData();
                    if (currentImageData != null) {
                        maxW = currentImageData.getServer().getWidth();
                        maxH = currentImageData.getServer().getHeight();
                    }
                }
                effectiveTileSize = trainingConfig.computeEffectiveTileSize(maxW, maxH, resumeMaxTile);
                progress.log("Whole-image mode: effective tile size " + effectiveTileSize + "px");
            } else {
                effectiveTileSize = trainingConfig.getTileSize();
            }

            // Set effective tile size and auto-reduce batch for large tiles
            trainingConfig.setEffectiveTileSize(effectiveTileSize);
            trainingConfig.adjustBatchForTileSize(effectiveTileSize);

            Map<String, Double> resumeMultipliers = trainingConfig.getClassWeightMultipliers();
            int contextPadding = trainingConfig.isWholeImage()
                    ? 0
                    : computeTrainingContextPadding(effectiveTileSize, trainingConfig);
            int patchCount;
            if (selectedImages != null && !selectedImages.isEmpty()) {
                AnnotationExtractor.ExportResult exportResult = AnnotationExtractor.exportFromProject(
                        selectedImages,
                        effectiveTileSize,
                        channelConfig,
                        classNames,
                        tempDir,
                        trainingConfig.getValidationSplit(),
                        trainingConfig.getLineStrokeWidth(),
                        resumeMultipliers,
                        trainingConfig.getDownsample(),
                        trainingConfig.getContextScale(),
                        contextPadding,
                        // Preserve the original per-image train/val roles across
                        // resume. Without this, every image falls into the "Both"
                        // branch and is tile-split within the image, so overlapping
                        // tiles from one slide leak across train and val.
                        trainOnlyImages != null ? trainOnlyImages : java.util.Collections.<String>emptySet(),
                        valOnlyImages != null ? valOnlyImages : java.util.Collections.<String>emptySet(),
                        trainingConfig.getMinAnnotationCoverage(),
                        trainingConfig.getMinTileLabelFraction(),
                        trainingConfig.getOverlap());
                patchCount = exportResult.totalPatches();
                trainingConfig.setExportedPatchCounts(
                        exportResult.totalPatches(), exportResult.trainPatches(), exportResult.validationPatches());
            } else {
                ImageData<BufferedImage> imageData = qupath.getImageData();
                AnnotationExtractor extractor = new AnnotationExtractor(
                        imageData,
                        effectiveTileSize,
                        channelConfig,
                        trainingConfig.getLineStrokeWidth(),
                        trainingConfig.getDownsample(),
                        trainingConfig.getContextScale(),
                        contextPadding);
                extractor.setSliverFilter(
                        trainingConfig.getMinAnnotationCoverage(), trainingConfig.getMinTileLabelFraction());
                extractor.setTileOverlap(trainingConfig.getOverlap());
                AnnotationExtractor.ExportResult exportResult = extractor.exportTrainingData(
                        tempDir, classNames, trainingConfig.getValidationSplit(), resumeMultipliers);
                patchCount = exportResult.totalPatches();
                trainingConfig.setExportedPatchCounts(
                        exportResult.totalPatches(), exportResult.trainPatches(), exportResult.validationPatches());
            }
            progress.log("Re-exported " + patchCount + " training patches");
            progress.setStatus("Resuming training...");

            // Log frozen layer configuration
            List<String> frozen = trainingConfig.getFrozenLayers();
            if (frozen != null && !frozen.isEmpty()) {
                progress.log(
                        "Transfer learning: " + frozen.size() + " layer groups frozen: " + String.join(", ", frozen));
            } else if (trainingConfig.isUsePretrainedWeights()) {
                progress.log("Transfer learning: pretrained weights loaded, all layers trainable");
            }

            // 5. Suspend overlay during resumed training to free GPU memory
            OverlayService.getInstance().suspendForTraining();
            overlaySuspended = true;

            // Resume training via backend
            ClassifierBackend backend = BackendFactory.getBackend();

            final AtomicInteger lastLoggedEpochResume = new AtomicInteger(-1);

            ClassifierClient.TrainingResult serverResult = backend.resumeTraining(
                    jobId,
                    tempDir,
                    params.totalEpochs(),
                    params.learningRate(),
                    params.batchSize(),
                    trainingProgress -> {
                        if (progress.isCancelled()) return;

                        // Handle setup phase updates (same filter as initial training)
                        if (trainingProgress.isSetupPhase()) {
                            if ("initializing".equals(trainingProgress.status())) {
                                String deviceMsg =
                                        formatDeviceMessage(trainingProgress.device(), trainingProgress.deviceInfo());
                                progress.log(deviceMsg);
                            } else if ("training_config".equals(trainingProgress.setupPhase())) {
                                progress.log("--- Resumed Training Configuration ---");
                                var config = trainingProgress.configSummary();
                                if (config != null) {
                                    for (var entry : config.entrySet()) {
                                        progress.log("  " + entry.getKey() + ": " + entry.getValue());
                                    }
                                }
                            } else if ("bounded_cache_subset".equals(trainingProgress.setupPhase())) {
                                var cfg = trainingProgress.configSummary();
                                if (cfg != null) {
                                    String summary = String.format(
                                            "Bounded subset: %s / %s patches (%s%% coverage)",
                                            cfg.getOrDefault("subset_size", "?"),
                                            cfg.getOrDefault("full_size", "?"),
                                            cfg.getOrDefault("coverage_pct", "?"));
                                    Dialogs.showInfoNotification("Bounded cache active", summary);
                                    progress.log("=== BOUNDED CACHE ACTIVE === " + summary);
                                    progress.setDetail(summary);
                                }
                            } else if ("training_batch".equals(trainingProgress.setupPhase())) {
                                var cfg = trainingProgress.configSummary();
                                if (cfg != null) {
                                    String batch = cfg.getOrDefault("batch", "?");
                                    String totalBatches = cfg.getOrDefault("total_batches", "?");
                                    String batchEpoch = cfg.getOrDefault("epoch", "?");
                                    String totalEp = cfg.getOrDefault(
                                            "total_epochs", String.valueOf(trainingProgress.totalEpochs()));
                                    String elapsed = cfg.getOrDefault("elapsed_seconds", "");
                                    String elapsedStr = elapsed.isEmpty() ? "" : " (" + elapsed + "s)";
                                    progress.setStatus(String.format(
                                            "Epoch %s/%s - batch %s/%s%s",
                                            batchEpoch, totalEp, batch, totalBatches, elapsedStr));
                                    progress.setDetail(String.format(
                                            "Batch %s/%s - loss: %s",
                                            batch, totalBatches, cfg.getOrDefault("batch_loss", "?")));
                                }
                            } else {
                                progress.setStatus(formatSetupPhase(trainingProgress.setupPhase()));
                            }
                            return;
                        }

                        // Update status on first real epoch
                        if (lastLoggedEpochResume.get() < 0) {
                            progress.setStatus("Training (" + trainingProgress.totalEpochs() + " epochs)...");
                        }

                        // Always update progress bar and detail text (lightweight, keeps UI responsive)
                        double progressValue = (double) trainingProgress.epoch() / trainingProgress.totalEpochs();
                        progress.setOverallProgress(progressValue);
                        progress.setDetail(String.format(
                                "Epoch %d/%d - Loss: %.4f - mIoU: %.4f",
                                trainingProgress.epoch(),
                                trainingProgress.totalEpochs(),
                                trainingProgress.loss(),
                                trainingProgress.meanIoU()));

                        // Only log and update charts once per epoch
                        int currentEpoch = trainingProgress.epoch();
                        if (lastLoggedEpochResume.getAndSet(currentEpoch) < currentEpoch) {
                            progress.updateTrainingMetrics(
                                    trainingProgress.epoch(),
                                    trainingProgress.totalEpochs(),
                                    trainingProgress.loss(),
                                    trainingProgress.valLoss(),
                                    trainingProgress.perClassIoU(),
                                    trainingProgress.perClassLoss());

                            String tlFmt = (trainingProgress.loss() > 0 && trainingProgress.loss() < 0.0001)
                                    ? String.format("%.2e", trainingProgress.loss())
                                    : String.format("%.4f", trainingProgress.loss());
                            StringBuilder logMsg = new StringBuilder();
                            logMsg.append(String.format(
                                    "Epoch %d: train_loss=%s, val_loss=%.4f, acc=%.1f%%, mIoU=%.4f",
                                    trainingProgress.epoch(),
                                    tlFmt,
                                    trainingProgress.valLoss(),
                                    trainingProgress.accuracy() * 100,
                                    trainingProgress.meanIoU()));
                            progress.log(logMsg.toString());

                            if (trainingProgress.perClassIoU() != null
                                    && !trainingProgress.perClassIoU().isEmpty()) {
                                StringBuilder iouLine = new StringBuilder("  IoU:");
                                for (var entry : trainingProgress.perClassIoU().entrySet()) {
                                    iouLine.append(String.format(" %s=%.3f", entry.getKey(), entry.getValue()));
                                }
                                progress.log(iouLine.toString());
                            }
                            if (trainingProgress.perClassLoss() != null
                                    && !trainingProgress.perClassLoss().isEmpty()) {
                                StringBuilder lossLine = new StringBuilder("  Loss:");
                                for (var entry : trainingProgress.perClassLoss().entrySet()) {
                                    lossLine.append(String.format(" %s=%.4f", entry.getKey(), entry.getValue()));
                                }
                                progress.log(lossLine.toString());
                            }
                        }
                    },
                    progress::isCancelled,
                    newJobId -> {
                        if (currentJobId != null && currentJobId.length > 0) {
                            currentJobId[0] = newJobId;
                        }
                        // Python worker is now ready to receive pause signals.
                        progress.onTrainingJobStarted();
                    });

            // 6. Handle result -- may be paused again, completed, or cancelled
            if (serverResult.isPaused()) {
                progress.log("Training paused again at epoch " + serverResult.lastEpoch());
                progress.showPausedState(serverResult.lastEpoch(), serverResult.totalEpochs());
                currentJobId[0] = serverResult.jobId();
            } else if (serverResult.isCancelled()) {
                ProgressMonitorController.CancelSaveMode resumeSaveMode = progress.getCancelSaveMode();
                if (resumeSaveMode != ProgressMonitorController.CancelSaveMode.DO_NOT_SAVE
                        && serverResult.isCancelledWithSave()) {
                    // Save the model from the resumed training
                    String savedPath = (resumeSaveMode == ProgressMonitorController.CancelSaveMode.LAST_EPOCH
                                    && serverResult.lastModelPath() != null)
                            ? serverResult.lastModelPath()
                            : serverResult.modelPath();
                    progress.log("Saving canceled model from resumed training...");
                    progress.setStatus("Saving classifier...");
                    String rId = classifierId != null
                            ? classifierId
                            : classifierName.toLowerCase(Locale.ROOT).replaceAll("[^a-z0-9_-]", "_") + "_"
                                    + System.currentTimeMillis();
                    List<ClassifierMetadata.ClassInfo> rClassInfo = buildClassInfoList(classNames, null);
                    ClassifierMetadata rMeta = ClassifierMetadata.builder()
                            .id(rId)
                            .name(classifierName)
                            .description(description)
                            .modelType(trainingConfig.getModelType())
                            .backbone(trainingConfig.getBackbone())
                            .inputChannels(channelConfig.getSelectedChannels().size())
                            .contextScale(trainingConfig.getContextScale())
                            .downsample(trainingConfig.getDownsample())
                            .expectedChannelNames(channelConfig.getChannelNames())
                            .inputSize(effectiveTileSize, effectiveTileSize)
                            // Resolution contract. Without these the saved model cannot be
                            // checked or resampled when applied to a batch acquired at a
                            // different pixel size, which is the cross-batch use case.
                            .trainingPixelSizeMicrons(trainingConfig.getTrainingPixelSizeMicrons())
                            .trainingTileSizePx(effectiveTileSize)
                            .trainingPatchCounts(
                                    trainingConfig.getExportedPatchesTotal(),
                                    trainingConfig.getExportedPatchesTrain(),
                                    trainingConfig.getExportedPatchesValidation())
                            .classes(rClassInfo)
                            .normalizationStrategy(channelConfig.getNormalizationStrategy())
                            // Record the normalization actually used, not the builder
                            // default. ApposeClassifierBackend.buildInputConfig sends
                            // these same two values to training, and every inference
                            // path that rebuilds its config FROM METADATA (overlay,
                            // AdaBN, scripting, retrain) has to see what training saw.
                            .perChannelNormalization(channelConfig.isPerChannelNormalization())
                            .clipPercentile(channelConfig.getClipPercentile())
                            .fixedRange(channelConfig.getFixedMin(), channelConfig.getFixedMax())
                            .bitDepthTrained(channelConfig.getBitDepth())
                            .trainingEpochs(serverResult.lastEpoch())
                            .finalLoss(serverResult.finalLoss())
                            .finalAccuracy(serverResult.finalAccuracy())
                            // Roles are preserved across resume, so recorded split
                            // provenance matches the original run.
                            .trainingSettings(buildTrainingSettingsMap(trainingConfig, trainOnlyImages, valOnlyImages))
                            .createdAt(LocalDateTime.now())
                            .build();
                    ModelManager rManager = new ModelManager();
                    rManager.saveClassifier(rMeta, Path.of(savedPath), true, false);
                    tagImageTrainingRoles(selectedImages, trainOnlyImages, valOnlyImages, classifierName);
                    // Populate the model-path holder so the Review Training
                    // Areas button (enabled by progress.complete(true,...))
                    // can find the model. Without this, Review reports
                    // "Cannot review: training data or model path not available."
                    if (modelPathHolder != null && modelPathHolder.length > 0) {
                        modelPathHolder[0] = savedPath;
                    }
                    progress.complete(true, "Saved model as " + rId);
                } else {
                    progress.complete(false, "Training canceled by user");
                }
            } else {
                // Completed -- save the classifier
                progress.setStatus("Saving classifier...");
                // Use the same classifierId from the initial training
                String effectiveId = classifierId != null
                        ? classifierId
                        : classifierName.toLowerCase(Locale.ROOT).replaceAll("[^a-z0-9_-]", "_") + "_"
                                + System.currentTimeMillis();

                List<ClassifierMetadata.ClassInfo> classInfoList = buildClassInfoList(classNames, null);

                ClassifierMetadata metadata = ClassifierMetadata.builder()
                        .id(effectiveId)
                        .name(classifierName)
                        .description(description)
                        .modelType(trainingConfig.getModelType())
                        .backbone(trainingConfig.getBackbone())
                        .inputChannels(channelConfig.getSelectedChannels().size())
                        .contextScale(trainingConfig.getContextScale())
                        .downsample(trainingConfig.getDownsample())
                        .expectedChannelNames(channelConfig.getChannelNames())
                        .inputSize(effectiveTileSize, effectiveTileSize)
                        // Resolution contract. Without these the saved model cannot be
                        // checked or resampled when applied to a batch acquired at a
                        // different pixel size, which is the cross-batch use case.
                        .trainingPixelSizeMicrons(trainingConfig.getTrainingPixelSizeMicrons())
                        .trainingTileSizePx(effectiveTileSize)
                        .trainingPatchCounts(
                                trainingConfig.getExportedPatchesTotal(),
                                trainingConfig.getExportedPatchesTrain(),
                                trainingConfig.getExportedPatchesValidation())
                        .classes(classInfoList)
                        .normalizationStrategy(channelConfig.getNormalizationStrategy())
                        // Record the normalization actually used, not the builder
                        // default. ApposeClassifierBackend.buildInputConfig sends
                        // these same two values to training, and every inference
                        // path that rebuilds its config FROM METADATA (overlay,
                        // AdaBN, scripting, retrain) has to see what training saw.
                        .perChannelNormalization(channelConfig.isPerChannelNormalization())
                        .clipPercentile(channelConfig.getClipPercentile())
                        .fixedRange(channelConfig.getFixedMin(), channelConfig.getFixedMax())
                        .bitDepthTrained(channelConfig.getBitDepth())
                        .trainingEpochs(params.totalEpochs())
                        .finalLoss(serverResult.finalLoss())
                        .finalAccuracy(serverResult.finalAccuracy())
                        // Roles are preserved across resume, so recorded split
                        // provenance matches the original run.
                        .trainingSettings(buildTrainingSettingsMap(trainingConfig, trainOnlyImages, valOnlyImages))
                        .createdAt(LocalDateTime.now())
                        .build();

                boolean filesInPlace = modelOutputDir != null;
                ModelManager modelManager = new ModelManager();
                modelManager.saveClassifier(metadata, Path.of(serverResult.modelPath()), true, filesInPlace);
                progress.log("Classifier saved: " + metadata.getId());
                tagImageTrainingRoles(selectedImages, trainOnlyImages, valOnlyImages, classifierName);

                // Update jobId so "Continue Training" can find the new checkpoint
                currentJobId[0] = serverResult.jobId();

                // Populate the model-path holder so the Review Training Areas
                // button (enabled by progress.complete(true,...) below) can
                // find the resumed-and-completed model. The initial trainCore
                // call set this for the not-resumed path; handleResume must
                // set it again here for the resumed-and-completed path.
                if (modelPathHolder != null && modelPathHolder.length > 0) {
                    modelPathHolder[0] = serverResult.modelPath();
                }

                StringBuilder resumeMsg = new StringBuilder(String.format(
                        "Classifier trained successfully!\nBest model: epoch %d\n"
                                + "Loss: %.4f | Pixel accuracy: %.2f%% | Overlap score (mean IoU): %.4f\n"
                                + "The overlap score runs from 0 to 1; higher means the predictions match "
                                + "your validation annotations more closely. Pixel accuracy counts every "
                                + "pixel, so a large background class makes it look high.",
                        serverResult.bestEpoch(),
                        serverResult.finalLoss(),
                        serverResult.finalAccuracy() * 100,
                        serverResult.bestMeanIoU()));
                if (serverResult.lastEpoch() > 0
                        && serverResult.totalEpochs() > 0
                        && serverResult.lastEpoch() < serverResult.totalEpochs()) {
                    resumeMsg.append(String.format(
                            "%nStopped early at epoch %d of %d (early stopping triggered -- "
                                    + "raise patience or disable in dialog to run all epochs).",
                            serverResult.lastEpoch(), serverResult.totalEpochs()));
                }
                progress.complete(true, resumeMsg.toString());
            }

        } catch (Exception e) {
            logger.error("Resume failed", e);
            progress.log("ERROR: Resume failed: " + e.getMessage());
            progress.complete(false, "Resume failed: " + e.getMessage());
        } finally {
            if (overlaySuspended) {
                OverlayService.getInstance().resumeAfterTraining();
            }
            // Only clean up if the outer holder isn't managing this temp dir.
            // When the holder IS set, the dialog close handler cleans up
            // (allowing Review Training Areas to access the data first).
            if (trainingDataPathHolder == null
                    || trainingDataPathHolder.length == 0
                    || trainingDataPathHolder[0] != tempDir) {
                removeActiveMarker(tempDir);
                cleanupTempDir(tempDir);
            }
        }
    }

    /**
     * Handles the "Complete Training" action from the paused state.
     * Loads the best model from the training checkpoint and saves it as
     * the final classifier.
     */
    private void handleCompleteEarly(
            String jobId,
            String classifierName,
            String description,
            ClassifierHandler handler,
            TrainingConfig trainingConfig,
            ChannelConfiguration channelConfig,
            List<String> classNames,
            List<ProjectImageEntry<BufferedImage>> selectedImages,
            ProgressMonitorController progress,
            Map<String, Integer> classColors,
            String classifierId,
            Path modelOutputDir,
            String[] modelPathHolder,
            Set<String> trainOnlyImages,
            Set<String> valOnlyImages) {
        try {
            ClassifierBackend backend = BackendFactory.getBackend();
            if (!(backend instanceof ApposeClassifierBackend apposeBackend)) {
                progress.complete(
                        false, "Finishing early is only available with the built-in Python environment (Appose).");
                return;
            }

            ApposeClassifierBackend.CheckpointInfo checkpoint = apposeBackend.getCheckpointInfo(jobId);
            if (checkpoint == null
                    || checkpoint.path() == null
                    || checkpoint.path().isEmpty()) {
                progress.complete(false, "No checkpoint available for this training job");
                return;
            }

            progress.setStatus("Finalizing model from checkpoint...");
            progress.log("Loading best model from checkpoint...");

            String modelOutputDirStr = modelOutputDir != null ? modelOutputDir.toString() : null;
            ClassifierClient.TrainingResult serverResult =
                    apposeBackend.finalizeTraining(checkpoint.path(), modelOutputDirStr);

            if (serverResult.modelPath() == null || serverResult.modelPath().isEmpty()) {
                progress.complete(false, "Failed to save model from checkpoint");
                return;
            }

            // Save metadata (same pattern as normal completion)
            progress.setStatus("Saving classifier...");
            String effectiveId = classifierId != null
                    ? classifierId
                    : classifierName.toLowerCase(Locale.ROOT).replaceAll("[^a-z0-9_-]", "_") + "_"
                            + System.currentTimeMillis();

            // Compute effective tile size for metadata
            int effectiveTileSize = trainingConfig.getTileSize();
            if (trainingConfig.isWholeImage()) {
                int maxW = 0, maxH = 0;
                if (selectedImages != null && !selectedImages.isEmpty()) {
                    for (ProjectImageEntry<BufferedImage> entry : selectedImages) {
                        try {
                            ImageData<BufferedImage> entryData = entry.readImageData();
                            maxW = Math.max(maxW, entryData.getServer().getWidth());
                            maxH = Math.max(maxH, entryData.getServer().getHeight());
                            entryData.getServer().close();
                        } catch (Exception e) {
                            logger.warn("Could not read dimensions for {}: {}", entry.getImageName(), e.getMessage());
                        }
                    }
                } else {
                    ImageData<BufferedImage> currentImageData = qupath.getImageData();
                    if (currentImageData != null) {
                        maxW = currentImageData.getServer().getWidth();
                        maxH = currentImageData.getServer().getHeight();
                    }
                }
                effectiveTileSize = trainingConfig.computeEffectiveTileSize(maxW, maxH);
            }

            List<ClassifierMetadata.ClassInfo> classInfoList = buildClassInfoList(classNames, classColors);

            ClassifierMetadata metadata = ClassifierMetadata.builder()
                    .id(effectiveId)
                    .name(classifierName)
                    .description(description)
                    .modelType(trainingConfig.getModelType())
                    .backbone(trainingConfig.getBackbone())
                    .inputChannels(channelConfig.getSelectedChannels().size())
                    .contextScale(trainingConfig.getContextScale())
                    .downsample(trainingConfig.getDownsample())
                    .expectedChannelNames(channelConfig.getChannelNames())
                    .inputSize(effectiveTileSize, effectiveTileSize)
                    // Resolution contract. Without these the saved model cannot be
                    // checked or resampled when applied to a batch acquired at a
                    // different pixel size, which is the cross-batch use case.
                    .trainingPixelSizeMicrons(trainingConfig.getTrainingPixelSizeMicrons())
                    .trainingTileSizePx(effectiveTileSize)
                    .trainingPatchCounts(
                            trainingConfig.getExportedPatchesTotal(),
                            trainingConfig.getExportedPatchesTrain(),
                            trainingConfig.getExportedPatchesValidation())
                    .classes(classInfoList)
                    .normalizationStrategy(channelConfig.getNormalizationStrategy())
                    // Record the normalization actually used, not the builder
                    // default. ApposeClassifierBackend.buildInputConfig sends
                    // these same two values to training, and every inference
                    // path that rebuilds its config FROM METADATA (overlay,
                    // AdaBN, scripting, retrain) has to see what training saw.
                    .perChannelNormalization(channelConfig.isPerChannelNormalization())
                    .clipPercentile(channelConfig.getClipPercentile())
                    .fixedRange(channelConfig.getFixedMin(), channelConfig.getFixedMax())
                    .bitDepthTrained(channelConfig.getBitDepth())
                    .trainingEpochs(checkpoint.lastEpoch())
                    .finalLoss(serverResult.finalLoss())
                    .finalAccuracy(serverResult.finalAccuracy())
                    // Roles are preserved across resume, so recorded split
                    // provenance matches the original run.
                    .trainingSettings(buildTrainingSettingsMap(trainingConfig, trainOnlyImages, valOnlyImages))
                    .createdAt(LocalDateTime.now())
                    .build();

            boolean filesInPlace = modelOutputDir != null;
            ModelManager modelManager = new ModelManager();
            modelManager.saveClassifier(metadata, Path.of(serverResult.modelPath()), true, filesInPlace);
            progress.log("Classifier saved: " + metadata.getId());
            tagImageTrainingRoles(selectedImages, trainOnlyImages, valOnlyImages, classifierName);

            // Set model path so Review Training Areas can find the model
            if (modelPathHolder != null && modelPathHolder.length > 0) {
                modelPathHolder[0] = serverResult.modelPath();
            }

            // Clean up training checkpoint files from the model directory.
            // These are only needed for crash recovery and resume -- the final
            // model.pt is the only file needed for inference.
            Path modelDir = modelOutputDir != null ? modelOutputDir : Path.of(serverResult.modelPath());
            if (Files.isDirectory(modelDir)) {
                try (var files = Files.list(modelDir)) {
                    files.filter(p -> {
                                String name = p.getFileName().toString();
                                return name.startsWith("best_in_progress_") || name.startsWith("checkpoint_");
                            })
                            .forEach(p -> {
                                try {
                                    Files.deleteIfExists(p);
                                    logger.debug("Cleaned up training artifact: {}", p.getFileName());
                                } catch (IOException ignored) {
                                }
                            });
                } catch (IOException e) {
                    logger.debug("Could not clean up training artifacts: {}", e.getMessage());
                }
            }

            // Disable continue-training -- checkpoints were cleaned up above
            // and there is nothing to resume from.
            progress.setOnContinueTraining(null);
            progress.setOnResume(null);

            progress.complete(
                    true,
                    String.format(
                            "Training completed early!\nBest model: epoch %d\n"
                                    + "Loss: %.4f | Pixel accuracy: %.2f%% | Overlap score (mean IoU): %.4f\n"
                                    + "The overlap score runs from 0 to 1; higher means the predictions match "
                                    + "your validation annotations more closely. Pixel accuracy counts every "
                                    + "pixel, so a large background class makes it look high.",
                            serverResult.bestEpoch(),
                            serverResult.finalLoss(),
                            serverResult.finalAccuracy() * 100,
                            serverResult.bestMeanIoU()));

        } catch (Exception e) {
            logger.error("Complete early failed", e);
            progress.log("ERROR: " + e.getMessage());
            progress.complete(false, "Failed to complete training: " + e.getMessage());
        }
    }

    /**
     * Shows a dialog to configure resume parameters.
     *
     * @param currentEpochs current total epochs setting
     * @param currentLR     current learning rate
     * @param currentBatch  current batch size
     * @return optional resume params, or empty if user cancelled
     */
    private Optional<ResumeParams> showResumeParamDialog(
            int epochsCompleted, int originalEpochs, double currentLR, int currentBatch) {
        Dialog<ResumeParams> dialog = new Dialog<>();
        dialog.setTitle("Resume Training");
        dialog.setHeaderText("How many additional epochs?");
        dialog.getDialogPane().getButtonTypes().addAll(ButtonType.OK, ButtonType.CANCEL);

        GridPane grid = new GridPane();
        grid.setHgap(10);
        grid.setVgap(10);
        grid.setPadding(new Insets(20));

        int row = 0;

        // Show how many epochs have been completed
        if (epochsCompleted > 0) {
            Label completedLabel = new Label(epochsCompleted + " epochs completed so far");
            completedLabel.setStyle("-fx-text-fill: " + ThemeColors.MUTED + "; -fx-font-style: italic;");
            grid.add(completedLabel, 0, row, 2, 1);
            row++;
        }

        // Default additional epochs to the remaining portion of the original
        // configured count (or at least 10 if we have already hit the target).
        int defaultAdditional = Math.max(originalEpochs - epochsCompleted, 10);
        Spinner<Integer> epochSpinner =
                new Spinner<>(new SpinnerValueFactory.IntegerSpinnerValueFactory(1, 1000, defaultAdditional));
        epochSpinner.setEditable(true);
        epochSpinner.setPrefWidth(120);

        grid.add(new Label("Additional Epochs:"), 0, row);
        grid.add(epochSpinner, 1, row);
        row++;

        // Reassure the user that other hyperparameters are unchanged on resume
        // (they still take effect through currentLR / currentBatch below).
        Label hint = new Label("Learning rate and batch size are unchanged from the original run.");
        hint.setStyle("-fx-text-fill: " + ThemeColors.MUTED + "; -fx-font-style: italic; -fx-font-size: 11px;");
        hint.setWrapText(true);
        grid.add(hint, 0, row, 2, 1);

        dialog.getDialogPane().setContent(grid);

        final int completed = epochsCompleted;
        dialog.setResultConverter(buttonType -> {
            if (buttonType == ButtonType.OK) {
                int totalEpochs = completed + epochSpinner.getValue();
                return new ResumeParams(totalEpochs, currentLR, currentBatch);
            }
            return null;
        });

        DialogOwner.own(dialog);
        return dialog.showAndWait();
    }

    /**
     * Checks for unsaved changes and saves them before training.
     * <p>
     * In single-image mode, training uses the live in-memory ImageData, so
     * unsaved annotations are included automatically.
     * <p>
     * In multi-image mode, training reads from saved .qpdata files on disk,
     * so this method auto-saves the current image to ensure the newest
     * annotations are included.
     * <p>
     * This method must be called on the JavaFX Application Thread.
     *
     * @param selectedImages the selected project images, or null for single-image mode
     * @return true if training should proceed, false if user cancelled
     */
    private boolean checkUnsavedChanges(List<ProjectImageEntry<BufferedImage>> selectedImages) {
        ImageData<BufferedImage> currentImageData = qupath.getImageData();
        if (currentImageData == null) {
            return true;
        }

        boolean isMultiImage = selectedImages != null && !selectedImages.isEmpty();
        boolean hasUnsavedChanges = currentImageData.isChanged();

        if (!hasUnsavedChanges) {
            return true;
        }

        if (isMultiImage) {
            // Multi-image mode reads from saved .qpdata files -- auto-save to include latest changes
            var project = qupath.getProject();
            if (project != null) {
                var currentEntry = project.getEntry(currentImageData);
                if (currentEntry != null) {
                    try {
                        logger.info("Auto-saving current image data before multi-image training...");
                        currentEntry.saveImageData(currentImageData);
                        logger.info("Saved current image: {}", currentEntry.getImageName());
                    } catch (Exception e) {
                        logger.error("Failed to auto-save current image data", e);
                        return Dialogs.showConfirmDialog(
                                "Save Failed",
                                "Could not auto-save the current image:\n" + e.getMessage()
                                        + "\n\n" + "Unsaved annotation changes will NOT be included\n"
                                        + "in multi-image training.\n\n"
                                        + "Continue anyway?");
                    }
                }
            }
            return true;
        } else {
            // Single-image mode uses live in-memory data -- unsaved annotations are included
            logger.info("Current image has unsaved changes - these will be included in single-image training");
            return true;
        }
    }

    /**
     * Builds a map of all training hyperparameters for metadata persistence.
     * This allows loading settings from a previously trained model.
     *
     * @param config the training configuration
     * @return map of parameter names to values
     */
    /** Prefix for the per-image training-role project metadata key; the
     * classifier name is appended so each classifier keeps an independent,
     * sortable column in the QuPath project pane. */
    private static final String ROLE_METADATA_PREFIX = "DL role: ";

    /**
     * Tags each training image's project entry with its train/val/both role for
     * this classifier, so the user can sort/filter the QuPath project by
     * training status. The key is namespaced by classifier name
     * ({@code "DL role: <name>"}) so different classifiers do not clobber each
     * other; re-training a classifier refreshes its own column to reflect the
     * most recent run (images dropped from the run lose the tag). Non-fatal: any
     * failure is logged and training completion proceeds.
     */
    private static void tagImageTrainingRoles(
            List<ProjectImageEntry<BufferedImage>> selectedImages,
            Set<String> trainOnlyImages,
            Set<String> valOnlyImages,
            String classifierName) {
        if (selectedImages == null || selectedImages.isEmpty() || classifierName == null) {
            return;
        }
        try {
            Project<BufferedImage> project =
                    QuPathGUI.getInstance() != null ? QuPathGUI.getInstance().getProject() : null;
            if (project == null) {
                return;
            }
            Set<String> trainOnly = trainOnlyImages != null ? trainOnlyImages : Collections.emptySet();
            Set<String> valOnly = valOnlyImages != null ? valOnlyImages : Collections.emptySet();
            String key = ROLE_METADATA_PREFIX + classifierName;
            // Clear this classifier's key everywhere first so the column reflects
            // only the most recent run.
            for (ProjectImageEntry<BufferedImage> entry : project.getImageList()) {
                entry.getMetadata().remove(key);
            }
            for (ProjectImageEntry<BufferedImage> entry : selectedImages) {
                String name = entry.getImageName();
                String role = trainOnly.contains(name) ? "Train" : valOnly.contains(name) ? "Val" : "Both";
                entry.getMetadata().put(key, role);
            }
            project.syncChanges();
            logger.info(
                    "Tagged {} image(s) with training role under project metadata key '{}'",
                    selectedImages.size(),
                    key);
        } catch (Exception e) {
            logger.warn("Could not tag image training roles in project metadata: {}", e.getMessage());
        }
    }

    /**
     * Overload that also records train/val split provenance.
     *
     * <p>Captures how the partition was produced so it can be shown in Manage
     * Classifiers and inspected later:
     * <ul>
     *   <li>{@code split_method} -- {@code "image_roles"} when whole images were
     *       assigned to train or val (Auto Distribute or manual per-image roles),
     *       so no image contributes tiles to both sides; {@code "tile_stratified"}
     *       when images in the default "Both" role had their tiles split by
     *       fraction within each image (overlapping tiles from one image can then
     *       land on opposite sides); {@code "none"} when there is no validation
     *       split.
     *   <li>{@code train_only_images} / {@code val_only_images} -- the exact
     *       per-image role assignments (sorted), or empty when tile-stratified.
     * </ul>
     *
     * @param trainOnlyImages images assigned exclusively to training (may be null/empty)
     * @param valOnlyImages   images assigned exclusively to validation (may be null/empty)
     */
    public static Map<String, Object> buildTrainingSettingsMap(
            TrainingConfig config, Set<String> trainOnlyImages, Set<String> valOnlyImages) {
        Map<String, Object> settings = buildTrainingSettingsMap(config);

        java.util.List<String> trainOnly =
                new java.util.ArrayList<>(trainOnlyImages == null ? Collections.emptySet() : trainOnlyImages);
        java.util.List<String> valOnly =
                new java.util.ArrayList<>(valOnlyImages == null ? Collections.emptySet() : valOnlyImages);
        Collections.sort(trainOnly);
        Collections.sort(valOnly);

        String method;
        if (!trainOnly.isEmpty() || !valOnly.isEmpty()) {
            method = "image_roles";
        } else if (config.getValidationSplit() > 0.0) {
            method = "tile_stratified";
        } else {
            method = "none";
        }
        settings.put("split_method", method);
        // Only record the role lists when present, so tile-stratified / resumed
        // models don't show empty rows in Manage Classifiers.
        if (!trainOnly.isEmpty()) {
            settings.put("train_only_images", trainOnly);
        }
        if (!valOnly.isEmpty()) {
            settings.put("val_only_images", valOnly);
        }
        return settings;
    }

    public static Map<String, Object> buildTrainingSettingsMap(TrainingConfig config) {
        Map<String, Object> settings = new LinkedHashMap<>();
        settings.put("learning_rate", config.getLearningRate());
        settings.put("batch_size", config.getBatchSize());
        settings.put("weight_decay", config.getWeightDecay());
        settings.put("validation_split", config.getValidationSplit());
        settings.put("overlap", config.getOverlap());
        settings.put("line_stroke_width", config.getLineStrokeWidth());
        settings.put("min_annotation_coverage", config.getMinAnnotationCoverage());
        settings.put("min_tile_label_fraction", config.getMinTileLabelFraction());
        settings.put("use_pretrained_weights", config.isUsePretrainedWeights());
        settings.put("freeze_encoder_layers", config.getFreezeEncoderLayers());
        settings.put("frozen_layers", config.getFrozenLayers());
        settings.put("scheduler_type", config.getSchedulerType());
        settings.put("loss_function", config.getLossFunction());
        String lf = config.getLossFunction();
        if ("focal_dice".equals(lf) || "focal".equals(lf)) {
            settings.put("focal_gamma", config.getFocalGamma());
        }
        if ("boundary_ce".equals(lf) || "boundary_ce_dice".equals(lf)) {
            settings.put("boundary_sigma", config.getBoundarySigma());
            settings.put("boundary_w_min", config.getBoundaryWMin());
        }
        if (config.getOhemHardRatio() < 1.0) {
            settings.put("ohem_hard_ratio", config.getOhemHardRatio());
            settings.put("ohem_hard_ratio_start", config.getOhemHardRatioStart());
            settings.put("ohem_schedule", config.getOhemSchedule());
            settings.put("ohem_adaptive_floor", config.isOhemAdaptiveFloor());
        }
        settings.put("data_loader_workers", config.getDataLoaderWorkers());
        settings.put("in_memory_dataset", config.getInMemoryDataset());
        settings.put("early_stopping_metric", config.getEarlyStoppingMetric());
        settings.put("early_stopping_patience", config.getEarlyStoppingPatience());
        settings.put("marginal_stop_enabled", config.isMarginalStopEnabled());
        settings.put("marginal_stop_min_improvement", config.getMarginalStopMinImprovement());
        settings.put("marginal_stop_window", config.getMarginalStopWindow());
        settings.put("mixed_precision", config.isMixedPrecision());
        settings.put("augmentation_config", config.getAugmentationConfig());
        if (config.getIntensityAugMode() != null) {
            settings.put("intensity_aug_mode", config.getIntensityAugMode());
        }
        if (!config.getClassWeightMultipliers().isEmpty()) {
            settings.put("class_weight_multipliers", config.getClassWeightMultipliers());
        }
        if (config.getFocusClass() != null) {
            settings.put("focus_class", config.getFocusClass());
            settings.put("focus_class_min_iou", config.getFocusClassMinIoU());
        }
        settings.put("whole_image", config.isWholeImage());
        settings.put("gradient_accumulation_steps", config.getGradientAccumulationSteps());
        settings.put("progressive_resize", config.isProgressiveResize());
        // Persist handler-specific params (e.g., MuViT model_config, patch_size,
        // level_scales, rope_mode) so they can be restored when loading from model.
        Map<String, Object> handlerParams = config.getHandlerParameters();
        if (handlerParams != null && !handlerParams.isEmpty()) {
            settings.put("handler_parameters", handlerParams);
        }
        // Seven previously-unpersisted fields. Without these, a model
        // re-train ("Load Settings From Model") came back with a random
        // seed and a fresh weight decay -- scientist persona M-6.
        if (config.getSeed() != null) {
            settings.put("seed", config.getSeed());
        }
        settings.put("discriminative_lr_ratio", config.getDiscriminativeLrRatio());
        settings.put("use_lr_finder", config.isUseLrFinder());
        settings.put("fused_optimizer", config.isFusedOptimizer());
        settings.put("gpu_augmentation", config.isGpuAugmentation());
        settings.put("use_torch_compile", config.isUseTorchCompile());
        return settings;
    }

    /**
     * Builds a list of ClassInfo objects with proper hex color strings.
     * Uses the class colors from the training dialog when available,
     * falling back to a distinct color palette.
     */
    static List<ClassifierMetadata.ClassInfo> buildClassInfoList(
            List<String> classNames, Map<String, Integer> classColors) {
        List<ClassifierMetadata.ClassInfo> classInfoList = new ArrayList<>();
        for (int i = 0; i < classNames.size(); i++) {
            String name = classNames.get(i);
            String hexColor;
            if (classColors != null && classColors.containsKey(name)) {
                int packed = classColors.get(name);
                hexColor = String.format(
                        "#%02X%02X%02X", ColorTools.red(packed), ColorTools.green(packed), ColorTools.blue(packed));
            } else {
                hexColor = getDefaultClassColor(i);
            }
            classInfoList.add(new ClassifierMetadata.ClassInfo(i, name, hexColor));
        }
        return classInfoList;
    }

    /**
     * Returns a distinct default color for a class index.
     * Used when class colors are not available (e.g. headless training).
     */
    /**
     * Counts source slides per class across {@code selectedImages} and asks
     * {@link ImageClassCoverageSplitter} which fall below the limited-data
     * floor. Returns an empty set if {@code selectedImages} is null/empty
     * (single-image mode -- nothing to compare against).
     * <p>
     * Reads only the project hierarchies (lightweight), not full image
     * data; safe to call on the FX thread.
     */
    private static java.util.Set<String> detectLimitedDataClasses(
            List<ProjectImageEntry<BufferedImage>> selectedImages, TrainingConfig config) {
        if (selectedImages == null || selectedImages.isEmpty()) {
            return java.util.Set.of();
        }
        int strokeWidth = Math.max(1, config.getLineStrokeWidth());
        List<ImageClassCoverageSplitter.ImageInput<ProjectImageEntry<BufferedImage>>> inputs =
                new ArrayList<>(selectedImages.size());
        for (ProjectImageEntry<BufferedImage> entry : selectedImages) {
            java.util.Map<String, Double> areas = new java.util.LinkedHashMap<>();
            try {
                var hierarchy = entry.readHierarchy();
                for (PathObject ann : hierarchy.getAnnotationObjects()) {
                    PathClass pc = ann.getPathClass();
                    if (pc == null || pc.isDerivedClass()) continue;
                    ROI roi = ann.getROI();
                    if (roi == null) continue;
                    double presence = roi.isLine() ? roi.getLength() * strokeWidth : roi.getArea();
                    if (presence <= 0) continue;
                    areas.merge(pc.getName(), presence, Double::sum);
                }
            } catch (Exception e) {
                logger.debug(
                        "Limited-data scan: could not read hierarchy for '{}': {}",
                        entry.getImageName(),
                        e.getMessage());
            }
            inputs.add(new ImageClassCoverageSplitter.ImageInput<>(entry, areas));
        }
        return ImageClassCoverageSplitter.detectLimitedDataClasses(inputs);
    }

    private static String getDefaultClassColor(int classIndex) {
        String[] palette = {
            "#FF0000", "#00AA00", "#0000FF", "#FFFF00",
            "#FF00FF", "#00FFFF", "#FF8800", "#8800FF"
        };
        return palette[classIndex % palette.length];
    }

    /**
     * Computes context padding for training tiles to match inference geometry.
     * Delegates to the shared {@link InferenceConfig#computeEffectivePadding}
     * so training, overlay, and Apply Classifier all use the same computation.
     *
     * @param tileSize tile size in pixels
     * @param config   training configuration (provides overlap setting)
     * @return padding in pixels (at least 64, at most tileSize*3/8)
     */
    private static int computeTrainingContextPadding(int tileSize, TrainingConfig config) {
        return InferenceConfig.computeEffectivePadding(tileSize, config.getOverlap());
    }

    /**
     * Logs a pre-flight estimate of the in-memory dataset cache size versus
     * available system RAM so the user sees it before training starts. The
     * actual decision still happens in Python (the Java estimate may differ
     * slightly because Python measures a real tile after export), but the
     * two agree to within a factor of two and that is good enough for the
     * user to decide whether to cancel and flip the preference off.
     */
    /**
     * How many times the optimizer will move, given what was exported.
     *
     * @param trainPatches   training patches written by the exporter
     * @param batchSize      configured batch size
     * @param accumulation   gradient accumulation steps (>= 1)
     * @param epochs         configured epoch count
     * @param batchesPerEpoch batches the loader will yield per epoch
     * @param stepsPerEpoch  optimizer steps per epoch
     * @param totalSteps     optimizer steps over the whole run
     */
    public record StepBudget(
            int trainPatches,
            int batchSize,
            int accumulation,
            int epochs,
            int batchesPerEpoch,
            int stepsPerEpoch,
            int totalSteps) {

        /**
         * Whether the epoch count has stopped meaning anything.
         * <p>
         * One optimizer step per epoch is not a slow configuration, it is a
         * broken one: the run performs exactly as many gradient updates as it
         * has epochs, so raising the epochs cannot fix it.
         *
         * @return true when each epoch buys fewer than two optimizer steps
         */
        public boolean isUntrainable() {
            return trainPatches > 0 && stepsPerEpoch < 2;
        }
    }

    /**
     * Computes the optimizer-step budget for a configuration.
     * <p>
     * Mirrors the loader arithmetic in {@code training_service._run_training}:
     * the DataLoader keeps its short final batch ({@code drop_last} defaults
     * to false), and the optimizer steps every {@code accumulation} batches
     * and again on the last batch of the epoch, so both divisions round up.
     * <p>
     * This is an upper bound on what the run will actually do. Progressive
     * resizing and the bounded in-memory cache can shrink the dataset after
     * export, which only lowers the step count; Python reports the exact
     * figure from the loader once it exists.
     *
     * @param trainPatches training patches written by the exporter
     * @param batchSize    configured batch size
     * @param accumulation gradient accumulation steps; values below 1 count as 1
     * @param epochs       configured epoch count
     * @return the computed budget
     */
    public static StepBudget computeStepBudget(int trainPatches, int batchSize, int accumulation, int epochs) {
        int batch = Math.max(1, batchSize);
        int accum = Math.max(1, accumulation);
        int batchesPerEpoch = trainPatches <= 0 ? 0 : ceilDiv(trainPatches, batch);
        int stepsPerEpoch = ceilDiv(batchesPerEpoch, accum);
        return new StepBudget(
                trainPatches,
                batch,
                accum,
                Math.max(0, epochs),
                batchesPerEpoch,
                stepsPerEpoch,
                stepsPerEpoch * Math.max(0, epochs));
    }

    private static int ceilDiv(int numerator, int denominator) {
        if (denominator <= 0) return 0;
        return (numerator + denominator - 1) / denominator;
    }

    /**
     * Asks before running a configuration that cannot train.
     * <p>
     * Placed after export because that is the first point where the patch
     * count exists. The alternative -- logging it and starting anyway -- is
     * what the training log already did for other findings, and a run in this
     * state gives no other sign that anything is wrong.
     *
     * @param config       the configuration about to be trained
     * @param trainPatches training patches written by the exporter
     * @param progress     the monitor, for the log trail
     * @return true to proceed
     */
    private static boolean confirmStepBudget(
            TrainingConfig config, int trainPatches, ProgressMonitorController progress) {
        StepBudget budget = computeStepBudget(
                trainPatches, config.getBatchSize(), config.getGradientAccumulationSteps(), config.getEpochs());
        if (!budget.isUntrainable()) {
            return true;
        }
        String summary = String.format(
                "Batch size %d with %d training patches gives %d batch per epoch, "
                        + "so the model's weights are updated only %d time(s) per epoch, %d times in total.",
                budget.batchSize(),
                budget.trainPatches(),
                budget.batchesPerEpoch(),
                budget.stepsPerEpoch(),
                budget.totalSteps());
        logger.warn("Step budget: {}", summary);
        logDiagnostic(progress, "STEP BUDGET", summary);
        String message = summary
                + "\n\nThe epoch count no longer measures how much the model learns: "
                + "with so few weight updates per epoch, raising the epochs will not "
                + "make up for it.\n\n"
                + "To get more updates, pick any of:\n"
                + "  - a smaller batch size (the direct fix)\n"
                + "  - less gradient accumulation, if it is above 1\n"
                + "  - more patches: more annotated area, a lower downsample, "
                + "a smaller tile size, or more tile overlap\n\n"
                + "Continue anyway?";
        boolean proceed = Dialogs.showConfirmDialog("Training Step Budget", message);
        if (!proceed) {
            logger.info("Training canceled by user: {} optimizer step(s) per epoch", budget.stepsPerEpoch());
        } else {
            logger.warn("Training proceeding with {} optimizer step(s) per epoch", budget.stepsPerEpoch());
        }
        return proceed;
    }

    /**
     * Writes a diagnostic message into the training log, wrapped.
     * <p>
     * Diagnostics arrive from Python as one long sentence-per-finding string.
     * The progress log does not wrap, so an unwrapped message is read as far
     * as the window is wide and no further -- which is how a run could report
     * majority-class collapse and still look healthy. Wrapping at a fixed
     * column keeps the whole finding on screen.
     *
     * @param progress the monitor to write to
     * @param label    short prefix identifying the kind of finding
     * @param message  the finding text
     */
    private static void logDiagnostic(ProgressMonitorController progress, String label, String message) {
        if (progress == null || message == null || message.isEmpty()) return;
        progress.log("");
        progress.log("*** " + label + " ***");
        int width = 88;
        StringBuilder line = new StringBuilder("  ");
        for (String word : message.split("\\s+")) {
            if (line.length() > 2 && line.length() + 1 + word.length() > width) {
                progress.log(line.toString());
                line = new StringBuilder("  ");
            }
            if (line.length() > 2) line.append(' ');
            line.append(word);
        }
        if (line.length() > 2) progress.log(line.toString());
        progress.log("");
    }

    private static void logInMemoryCacheEstimate(
            ProgressMonitorController progress, TrainingConfig config, ChannelConfiguration channels, int patchCount) {
        if (progress == null) return;
        String mode = config.getInMemoryDataset();
        if ("off".equals(mode)) {
            progress.log("In-memory cache: off (streaming from disk). "
                    + "Set preference to 'auto' if you want to try caching.");
            return;
        }
        int tile = config.getTileSize();
        int chs = Math.max(1, channels.getNumChannels());
        int bitDepth = channels.getBitDepth();
        // AnnotationExtractor.savePatch exports uint8 TIFF only when
        // numBands <= 4 AND dataType == TYPE_BYTE; otherwise float32 .raw.
        int bytesPerPixel = (chs <= 4 && bitDepth == 8) ? 1 : 4;
        boolean hasContext = config.getContextScale() > 1;
        long perImage = (long) tile * tile * chs * bytesPerPixel;
        if (hasContext) perImage *= 2L;
        long perMask = (long) tile * tile; // uint8 in cache
        long totalBytes = (long) patchCount * (perImage + perMask);

        long availableBytes = -1L;
        try {
            java.lang.management.OperatingSystemMXBean osBean =
                    java.lang.management.ManagementFactory.getOperatingSystemMXBean();
            if (osBean instanceof com.sun.management.OperatingSystemMXBean sun) {
                availableBytes = sun.getFreeMemorySize();
            }
        } catch (Throwable t) {
            // com.sun.* not available on some JVMs -- fall through
        }

        double estGb = totalBytes / 1e9;
        String header =
                String.format("In-memory cache: ~%.2f GB needed for %d patches (mode=%s)", estGb, patchCount, mode);
        if (availableBytes <= 0) {
            progress.log(header + ". Free RAM unknown -- Python will make the " + "final decision based on psutil.");
            return;
        }
        double availGb = availableBytes / 1e9;
        double usedPct = 100.0 * totalBytes / availableBytes;
        String body = String.format(" / %.2f GB OS free RAM (would use %.0f%% of free).", availGb, usedPct);
        progress.log(header + body);

        if ("auto".equals(mode)) {
            if (totalBytes < 0.25 * availableBytes) {
                progress.log("  auto -> ENABLED (fits under the 25% ceiling).");
            } else {
                progress.log("  auto -> DISABLED (would exceed 25% ceiling). "
                        + "Training will stream from disk. Set preference "
                        + "to 'on' to override.");
            }
        } else if ("on".equals(mode)) {
            if (totalBytes > availableBytes) {
                progress.log("  on -> FORCED despite ESTIMATE EXCEEDING FREE RAM. "
                        + "Preload may fail with MemoryError. "
                        + "Consider Cancel -> set preference to 'auto' or 'off'.");
            } else if (totalBytes > 0.5 * availableBytes) {
                progress.log("  on -> forced. Warning: cache will use more than "
                        + "50% of free RAM -- other processes may be squeezed.");
            } else {
                progress.log("  on -> forced (comfortably within free RAM).");
            }
        }
    }

    /**
     * Formats a user-friendly device message from the epoch-0 training progress.
     */
    private static String formatDeviceMessage(String device, String deviceInfo) {
        if (device == null || device.isEmpty()) {
            return "Python backend ready, building model...";
        }
        switch (device) {
            case "cuda":
                String gpuName = (deviceInfo != null && !deviceInfo.isEmpty() && !"CPU".equals(deviceInfo))
                        ? deviceInfo
                        : "NVIDIA GPU";
                return "Training on " + gpuName + " (CUDA)";
            case "mps":
                return "Training on Apple Silicon (MPS)";
            case "cpu":
                return "Training on CPU (no GPU detected -- this will be slow)";
            default:
                return "Training on device: " + device;
        }
    }

    /**
     * Converts a setup phase identifier to a user-friendly status message.
     */
    private static String formatSetupPhase(String phase) {
        if (phase == null) return "Setting up...";
        switch (phase) {
            case "creating_model":
                return "Creating model architecture...";
            case "loading_data":
                return "Loading training data...";
            case "computing_stats":
                return "Computing normalization statistics...";
            case "configuring_optimizer":
                return "Configuring optimizer and scheduler...";
            case "finding_learning_rate":
                return "Running learning rate finder...";
            case "loading_pretrained_weights":
                return "Loading pretrained weights...";
            case "loading_checkpoint":
                return "Loading checkpoint...";
            case "starting_training":
                return "Starting first epoch...";
            default:
                return "Setting up (" + phase + ")...";
        }
    }

    /**
     * Shows an error dialog.
     */
    private void showError(String title, String message) {
        Platform.runLater(() -> {
            Alert alert = new Alert(Alert.AlertType.ERROR);
            alert.setTitle(title);
            alert.setHeaderText(null);
            alert.setContentText(message);
            DialogOwner.own(alert);
            UserErrors.logAlert(logger, alert);
            alert.showAndWait();
        });
    }

    /**
     * Deletes a temporary training data directory and all its contents.
     * Logs warnings on failure but does not throw.
     */
    private static void cleanupTempDir(Path tempDir) {
        if (tempDir == null || !Files.exists(tempDir)) return;
        try (java.util.stream.Stream<Path> paths = Files.walk(tempDir)) {
            paths.sorted(java.util.Comparator.reverseOrder()).forEach(path -> {
                try {
                    Files.deleteIfExists(path);
                } catch (IOException e) {
                    logger.warn("Failed to delete temp file: {}", path);
                }
            });
            logger.info("Cleaned up training temp directory: {}", tempDir);
        } catch (IOException e) {
            logger.warn("Failed to clean up training temp directory: {}", tempDir, e);
        }
    }
}
