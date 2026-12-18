package qupath.ext.dlclassifier.ui;

import com.google.gson.Gson;
import com.google.gson.GsonBuilder;
import com.google.gson.JsonObject;
import com.google.gson.reflect.TypeToken;
import java.awt.image.BufferedImage;
import java.io.File;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.*;
import java.util.concurrent.CompletableFuture;
import java.util.function.Consumer;
import java.util.stream.Collectors;
import javafx.animation.PauseTransition;
import javafx.application.Platform;
import javafx.collections.FXCollections;
import javafx.geometry.Insets;
import javafx.geometry.Pos;
import javafx.scene.Scene;
import javafx.scene.chart.PieChart;
import javafx.scene.control.*;
import javafx.scene.input.Clipboard;
import javafx.scene.input.ClipboardContent;
import javafx.scene.layout.*;
import javafx.stage.FileChooser;
import javafx.stage.Modality;
import javafx.stage.Stage;
import javafx.stage.Window;
import javafx.util.Duration;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import qupath.ext.dlclassifier.DLClassifierExtension;
import qupath.ext.dlclassifier.classifier.ClassifierHandler;
import qupath.ext.dlclassifier.classifier.ClassifierRegistry;
import qupath.ext.dlclassifier.classifier.handlers.UNetHandler;
import qupath.ext.dlclassifier.controller.TrainingWorkflow;
import qupath.ext.dlclassifier.model.ChannelConfiguration;
import qupath.ext.dlclassifier.model.ClassifierMetadata;
import qupath.ext.dlclassifier.model.TrainingConfig;
import qupath.ext.dlclassifier.preferences.DLClassifierPreferences;
import qupath.ext.dlclassifier.scripting.ScriptGenerator;
import qupath.ext.dlclassifier.service.ApposeService;
import qupath.ext.dlclassifier.service.BackendFactory;
import qupath.ext.dlclassifier.service.ClassifierBackend;
import qupath.ext.dlclassifier.service.ClassifierClient;
import qupath.ext.dlclassifier.service.ModelManager;
import qupath.ext.dlclassifier.ui.hud.ChangeTracker;
import qupath.ext.dlclassifier.ui.hud.HudInputs;
import qupath.ext.dlclassifier.ui.hud.TrainingHudView;
import qupath.ext.dlclassifier.ui.hud.TrainingHudWindow;
import qupath.ext.dlclassifier.utilities.CheckpointScanner;
import qupath.ext.dlclassifier.utilities.CheckpointScanner.OrphanedCheckpoint;
import qupath.ext.dlclassifier.utilities.ClassifierNames;
import qupath.ext.dlclassifier.utilities.ImageClassCoverageSplitter;
import qupath.ext.dlclassifier.utilities.PatchCountEstimator;
import qupath.ext.dlclassifier.utilities.PatchSampler;
import qupath.ext.dlclassifier.utilities.SystemMemory;
import qupath.ext.dlclassifier.utilities.VramEstimator;
import qupath.fx.dialogs.Dialogs;
import qupath.lib.gui.QuPathGUI;
import qupath.lib.gui.commands.MiniViewers;
import qupath.lib.gui.prefs.PathPrefs;
import qupath.lib.gui.viewer.QuPathViewer;
import qupath.lib.images.ImageData;
import qupath.lib.objects.PathObject;
import qupath.lib.objects.classes.PathClass;
import qupath.lib.projects.Project;
import qupath.lib.projects.ProjectImageEntry;

/**
 * Dialog for configuring deep learning classifier training.
 * <p>
 * This dialog provides a comprehensive interface for:
 * <ul>
 *   <li>Classifier naming and description</li>
 *   <li>Model architecture selection</li>
 *   <li>Training hyperparameter configuration</li>
 *   <li>Channel selection for multi-channel images</li>
 *   <li>Annotation class selection for training data</li>
 * </ul>
 *
 * @author UW-LOCI
 * @since 0.1.0
 */
public class TrainingDialog {

    private static final Logger logger = LoggerFactory.getLogger(TrainingDialog.class);

    /**
     * Result of the training dialog.
     *
     * @param classifierName   name for the classifier
     * @param description      classifier description
     * @param trainingConfig   training configuration
     * @param channelConfig    channel configuration
     * @param selectedClasses  selected class names
     * @param selectedImages   project images to train from, or null for current image only
     * @param classColors      map of class name to packed RGB color (from QuPath PathClass)
     * @param trainOnlyImages  image names assigned exclusively to the training set (advanced mode)
     * @param valOnlyImages    image names assigned exclusively to the validation set (advanced mode)
     */
    public record TrainingDialogResult(
            String classifierName,
            String description,
            TrainingConfig trainingConfig,
            ChannelConfiguration channelConfig,
            List<String> selectedClasses,
            List<ProjectImageEntry<BufferedImage>> selectedImages,
            Map<String, Integer> classColors,
            Map<String, Object> handlerParameters,
            Set<String> trainOnlyImages,
            Set<String> valOnlyImages) {
        /** Returns true if training should use multiple project images. */
        public boolean isMultiImage() {
            return selectedImages != null && !selectedImages.isEmpty();
        }

        /** Returns true if MAE pretraining should run before fine-tuning. */
        public boolean isMaePretrainEnabled() {
            return handlerParameters != null && Boolean.TRUE.equals(handlerParameters.get("mae_pretrain_enabled"));
        }
    }

    private TrainingDialog() {
        // Utility class
    }

    /**
     * Singleton guard: at most one training dialog may be open at a time.
     * Prevents confusion from a second configuration window being opened
     * mid-training or while another is being configured. Access on FX thread.
     */
    private static Stage activeDialog;

    /**
     * Shows the training configuration dialog.
     * <p>
     * If a training dialog is already open, it is brought to the front and
     * the returned future is cancelled (no new dialog is created).
     *
     * @return CompletableFuture with the result, or cancelled if user cancels
     *         or a dialog is already open
     */
    public static CompletableFuture<TrainingDialogResult> showDialog() {
        CompletableFuture<TrainingDialogResult> future = new CompletableFuture<>();

        Platform.runLater(() -> {
            try {
                if (activeDialog != null && activeDialog.isShowing()) {
                    logger.info("Training dialog already open -- focusing existing window");
                    activeDialog.toFront();
                    activeDialog.requestFocus();
                    Dialogs.showInfoNotification("Training Dialog", "A training configuration window is already open.");
                    future.cancel(true);
                    return;
                }
                TrainingDialogBuilder builder = new TrainingDialogBuilder();
                builder.buildAndShow(result -> {
                    if (result != null) {
                        future.complete(result);
                    } else {
                        future.cancel(true);
                    }
                });
            } catch (Exception e) {
                logger.error("Error showing training dialog", e);
                future.completeExceptionally(e);
            }
        });

        return future;
    }

    /**
     * Inner builder class for constructing the dialog.
     */
    // Package-private rather than private so the profile-loading helpers
    // below can be unit tested. Load profile shipped broken for every
    // profile because nothing could reach it to test it.
    static class TrainingDialogBuilder {

        private Stage dialog;
        private Consumer<TrainingDialogResult> onResult;
        private boolean resultDelivered;
        private VBox checkpointRecoveryBanner;
        private final Map<String, String> validationErrors = new LinkedHashMap<>();

        /** Controls basic/advanced mode visibility. Persisted across sessions. */
        private final javafx.beans.property.BooleanProperty advancedMode =
                new javafx.beans.property.SimpleBooleanProperty(DLClassifierPreferences.isAdvancedMode());

        // Basic info fields
        private TextField classifierNameField;
        private TextArea descriptionField;

        // Model architecture
        private ComboBox<String> architectureCombo;
        private CheckBox pretrainedOnlyCheck;

        /**
         * The architecture types to offer.
         *
         * @param pretrainedOnly true to drop architectures that always train from scratch
         * @return the types to show, in registry order
         */
        static List<String> architectureChoices(boolean pretrainedOnly) {
            // Only architectures the dialog can actually train (Custom ONNX is inference-only).
            List<String> all = ClassifierRegistry.getAllTypes().stream()
                    .filter(t -> ClassifierRegistry.getHandler(t)
                            .map(ClassifierHandler::trainableInDialog)
                            .orElse(true))
                    .collect(java.util.stream.Collectors.toCollection(ArrayList::new));
            if (!pretrainedOnly) {
                return all;
            }
            List<String> kept = all.stream()
                    .filter(t -> ClassifierRegistry.getHandler(t)
                            .map(ClassifierHandler::offersPretrainedWeights)
                            .orElse(false))
                    .collect(java.util.stream.Collectors.toList());
            // Never hand back an empty dropdown: a registry where nothing
            // advertises pretrained weights would otherwise leave the user
            // unable to pick anything at all.
            return kept.isEmpty() ? all : kept;
        }

        /**
         * Re-populates the architecture dropdown when the filter is toggled.
         *
         * <p>Keeps the current selection when it survives the filter, so ticking
         * the box next to an already-pretrained architecture changes nothing.
         *
         * @param pretrainedOnly the new filter state
         */
        private void applyPretrainedArchitectureFilter(boolean pretrainedOnly) {
            DLClassifierPreferences.setPretrainedArchitecturesOnly(pretrainedOnly);
            if (architectureCombo == null) {
                return;
            }
            String current = architectureCombo.getValue();
            List<String> choices = architectureChoices(pretrainedOnly);
            architectureCombo.setItems(FXCollections.observableArrayList(choices));
            if (current != null && choices.contains(current)) {
                architectureCombo.setValue(current);
            } else if (!choices.isEmpty()) {
                architectureCombo.setValue(choices.get(0));
            }
            // The architecture may not have changed, so its listener may not run:
            // re-check the weight options for the new filter state directly.
            if (weightInitGroup != null && architectureCombo.getValue() != null) {
                updateWeightInitOptions(architectureCombo.getValue());
            }
        }

        private ComboBox<String> backboneCombo;

        // Handler-specific UI (populated dynamically from ClassifierHandler.createTrainingUI())
        private javafx.scene.layout.VBox handlerUIContainer;
        private ClassifierHandler.TrainingUI currentHandlerUI;

        // Training parameters
        private Spinner<Integer> epochsSpinner;
        private Spinner<Integer> batchSizeSpinner;
        private Spinner<Double> learningRateSpinner;
        private Label lrInfoLabel;
        private Spinner<Integer> validationSplitSpinner;
        // Shows derived train/val counts when users have imposed per-image roles.
        private Label validationSplitObservedLabel;
        private Label allBothBadgeLabel;
        // Stashed user-entered spinner value, restored when we leave fully-manual mode.
        private Integer lastUserValidationSplitPct;
        // Guard so our own programmatic spinner updates don't overwrite lastUserValidationSplitPct.
        private boolean updatingSpinnerProgrammatically;

        // Tiling parameters
        private Spinner<Integer> tileSizeSpinner;
        private Spinner<Integer> overlapSpinner;
        private CheckBox wholeImageCheck;
        private Label wholeImageInfoLabel;
        private ComboBox<String> downsampleCombo;
        private ComboBox<String> contextScaleCombo;
        private Spinner<Integer> lineStrokeWidthSpinner;
        private Label lineStrokeLabel;
        // Sliver-tile filter (advanced-only). Both spinners are percentages
        // shown to the user; converted to fractions before being passed to
        // TrainingConfig.
        private Spinner<Double> minAnnotationCoveragePctSpinner;
        private Spinner<Double> minTileLabelFractionPctSpinner;

        // Channel selection
        private ChannelSelectionPanel channelPanel;

        // Class selection
        private ListView<ClassItem> classListView;
        private PieChart classDistributionChart;
        private CheckBox rebalanceByDefaultCheck;

        // Augmentation
        private CheckBox flipHorizontalCheck;
        private CheckBox flipVerticalCheck;
        private CheckBox rotationCheck;
        private ComboBox<String> intensityAugCombo;
        private boolean intensityAugUserModified = false;
        private CheckBox elasticCheck;

        // Training strategy
        private ComboBox<String> schedulerCombo;
        private ComboBox<String> lossFunctionCombo;
        private Spinner<Double> focalGammaSpinner;
        private Label focalGammaLabel;
        private Spinner<Double> boundarySigmaSpinner;
        private Label boundarySigmaLabel;
        private Spinner<Double> boundaryWMinSpinner;
        private Label boundaryWMinLabel;
        private Spinner<Integer> ohemSpinner;
        private Spinner<Integer> ohemStartSpinner;
        private CheckBox ohemAdaptiveFloorCheck;
        private ComboBox<String> ohemScheduleCombo;
        private Label ohemScheduleLabel;
        private CheckBox earlyStoppingEnabledCheck;
        private Label epochsHintLabel;
        private ComboBox<String> earlyStoppingMetricCombo;
        private Spinner<Integer> earlyStoppingPatienceSpinner;
        private CheckBox marginalStopCheckBox;
        private Spinner<Double> marginalStopMinImprovementSpinner;
        private Spinner<Integer> marginalStopWindowSpinner;
        private Button autoDistributeBtn;
        private Label basicSplitStatusLabel;
        private boolean inAutoDistribute = false;
        private CheckBox mixedPrecisionCheck;
        private Spinner<Integer> gradientAccumulationSpinner;
        private CheckBox progressiveResizeCheck;
        private CheckBox fusedOptimizerCheck;
        private CheckBox useLrFinderCheck;
        private CheckBox gpuAugmentationCheck;
        private CheckBox useTorchCompileCheck;
        private ComboBox<String> inMemoryDatasetCombo;
        private Spinner<Integer> dataLoaderWorkersSpinner;

        // Focus class
        private ComboBox<String> focusClassCombo;
        private Spinner<Double> focusClassMinIoUSpinner;
        private Label focusClassMinIoULabel;

        // Weight initialization (unified radio group)
        private ToggleGroup weightInitGroup;
        private RadioButton scratchRadio;
        private RadioButton backbonePretrainedRadio;
        private RadioButton maeEncoderRadio;
        private RadioButton sslEncoderRadio;
        private RadioButton continueTrainingRadio;
        private Label continueRequiresModelLabel;
        private VBox backbonePretrainedContent;
        private VBox maeEncoderContent;
        private VBox sslEncoderContent;
        private VBox continueTrainingContent;
        private TextField maeEncoderPathField;
        private Label maeEncoderInfoLabel;
        private int maeEncoderInputChannels = -1; // -1 = no MAE loaded
        private int maeEncoderTileSize = -1; // -1 = unknown
        private TextField sslEncoderPathField;
        private Label sslEncoderInfoLabel;
        private LayerFreezePanel layerFreezePanel;
        private VBox layerFreezeContainer;
        private Label layerFreezeInfoLabel;
        private ClassifierBackend backend;

        // Image source selection
        private ListView<ImageSelectionItem> imageSelectionList;
        private List<TitledPane> gatedSections = new ArrayList<>();
        private Label gatedSectionsHint;
        private boolean classesLoaded = false;
        private boolean hasLineAnnotations = false;
        private Button loadClassesButton;

        // Architecture-dependent sections
        private Label backboneLabel;
        private Label contextScaleLabel;

        // Load settings from model
        private Label loadedModelLabel;
        private List<String> sourceModelClassNames;
        private String pretrainedModelPtPath;
        private String pretrainedModelArchitecture;
        private String pretrainedModelBackbone;
        // Class-weight multipliers parsed from the loaded model's training
        // settings. Buffered here so they can apply whether classes are
        // loaded before or after the model. Cleared once applied.
        private final Map<String, Double> pendingClassWeightMultipliers = new LinkedHashMap<>();

        // Per-control "user has explicitly edited this in the current
        // dialog session" markers. loadSettingsFromModel checks these and
        // skips controls the user has already touched, so a Load Settings
        // From Model click can no longer silently flip Early Stopping back
        // to mean_iou after the user picked Disabled. Set by the reactive
        // listeners ONLY when the change is user-initiated (suppression
        // flags below distinguish that from programmatic setValue calls
        // we make during init / model load).
        private boolean esMetricUserEdited = false;
        private boolean esEnabledUserEdited = false;
        private boolean suppressEsEnabledListener = false;
        private boolean esPatienceUserEdited = false;
        // Advisory shown beneath Epochs when a from-scratch model is configured
        // with fewer epochs than it usually needs. Advice only -- nothing is
        // overridden, so the spinner value is always what trains.
        private Label epochAdvisoryLabel;
        // Suppression: when true, value-change listeners skip both the
        // userEdited flip and the preference write. Wrapped around any
        // setValue() we issue programmatically (init from prefs, load
        // from model) so those don't masquerade as user edits.
        private boolean suppressEsMetricListener = false;
        private boolean suppressEsPatienceListener = false;

        // Spatial info labels
        private Label resolutionInfoLabel;
        private Label contextInfoLabel;
        private double nativePixelSizeMicrons = Double.NaN;

        // Mini viewer preview (nullable, set when preview window is open)
        private MiniViewers.MiniViewerManager previewManager;
        private Stage previewStage;

        // Context scale preview (shows what the context view sees)
        private MiniViewers.MiniViewerManager contextPreviewManager;
        private Stage contextPreviewStage;

        // Preview window linking: when both are open, they move together
        private boolean syncingPreviews = false;
        private javafx.beans.value.ChangeListener<Number> resPosXListener;
        private javafx.beans.value.ChangeListener<Number> resPosYListener;
        private javafx.beans.value.ChangeListener<Number> ctxPosXListener;
        private javafx.beans.value.ChangeListener<Number> ctxPosYListener;

        // Live VRAM estimation
        private Label vramEstimateLabel;

        // Live tile-settings advisory (small tile, low/high overlap, zero stride).
        // Purely informational -- the values are not rewritten silently.
        private Label tileAdvisoryLabel;
        private Label earlyStoppingStatusLabel;
        private Spinner<Double> discriminativeLrSpinner;
        private Label discLrLabel;
        private Label discLrNotApplicableHint;
        private Label effectiveLrLabel;
        private Spinner<Double> weightDecaySpinner;
        private Spinner<Integer> seedSpinner;
        private Label advancedSettingsWarning;
        private Label backboneCompatWarning;
        private boolean lastImageIsBrightfield = true;
        private int gpuTotalMb = 0; // cached GPU memory (0 = unknown/CPU)

        // Pre-training tile/time estimate
        private Label tileEstimateLabel;
        // Annotation geometry of the images classes were loaded from, so the
        // patch count can be recomputed by the exporter's own sampler
        private List<HudImage> hudImages = List.of();
        private int lastLoadedClassCount = 0;
        private int lastLoadedImageCount = 0;

        // Error display
        private VBox errorSummaryPanel;
        private VBox errorListBox;
        private Button okButton;

        public void buildAndShow(Consumer<TrainingDialogResult> resultCallback) {
            this.onResult = resultCallback;

            dialog = new Stage();
            dialog.initOwner(QuPathGUI.getInstance().getStage());
            dialog.initModality(Modality.NONE);
            dialog.setTitle("Train DL Pixel Classifier");
            dialog.setResizable(true);
            // Note: alwaysOnTop dropped per scientist W2 m-1. With it on, the
            // dialog floats above the Script Editor and Log windows, breaking
            // the "tune config + paste Groovy script + watch logs" workflow.
            // Modal=NONE plus QuPath stage as owner already keeps the dialog
            // visible while the user works with QuPath windows.

            // Create buttons
            Button copyScriptButton = new Button("Copy as Groovy Script");
            TooltipHelper.install(
                    copyScriptButton,
                    "Copy current settings as a Groovy script for QuPath's script editor.\n"
                            + "The script captures all training parameters so you can\n"
                            + "reproduce or share the configuration.");
            copyScriptButton.setOnAction(e -> copyTrainingScript(copyScriptButton));

            okButton = new Button("Start Training");
            okButton.setDisable(true);
            // Intentionally NOT setDefaultButton(true): the dialog has many
            // text fields and Enter used to kick off training while the user
            // was still typing a value. Training is a long-running, not-
            // trivially-reversible action, so require an explicit click.
            okButton.setOnAction(e -> {
                var result = buildResult();
                if (result == null) {
                    // buildResult() returned null (e.g. user chose "go back"
                    // from VRAM warning or channel mismatch) -- keep dialog open
                    return;
                }
                resultDelivered = true;
                onResult.accept(result);
                dialog.close();
            });

            Button cancelButton = new Button("Cancel");
            cancelButton.setCancelButton(true);
            cancelButton.setOnAction(e -> dialog.close());

            // When window closes via Cancel or X, signal cancellation
            dialog.setOnHidden(e -> {
                if (!resultDelivered) {
                    onResult.accept(null);
                }
                // Close any open preview windows
                if (previewStage != null) {
                    previewStage.close();
                    previewManager = null;
                    previewStage = null;
                }
                if (contextPreviewStage != null) {
                    contextPreviewStage.close();
                    contextPreviewManager = null;
                    contextPreviewStage = null;
                }
                if (hudWindow != null) {
                    hudWindow.hide();
                }
                if (activeDialog == dialog) {
                    activeDialog = null;
                }
            });

            // Reset to defaults: re-applies every preference-backed control to
            // its DLClassifierPreferences default (scientist W2 m-5). Confirms
            // first because experimentation-then-revert is the use case; an
            // accidental click should not wipe a tuned config.
            Button resetDefaultsButton = new Button("Reset to defaults");
            TooltipHelper.install(
                    resetDefaultsButton,
                    "Reset every spinner, combo, and checkbox in this dialog to its\n"
                            + "preference default. Does not touch image selection, class\n"
                            + "selection, per-image train/val roles, weight initialization,\n"
                            + "or the classifier name.");
            resetDefaultsButton.setOnAction(e -> {
                boolean proceed = Dialogs.showConfirmDialog(
                        "Reset to defaults",
                        "Reset every spinner, combo, and checkbox to its preference default?\n\n"
                                + "Your image selection, class selection, per-image train/val roles, "
                                + "weight initialization choice, and classifier name will NOT be touched.");
                if (proceed) resetTrainingControlsToDefaults();
            });

            // Save / Load profile: round-trip the entire dialog configuration
            // (training settings + selected classes + channel config + name /
            // description) through a JSON file the user can share or reload.
            // Scientist W2 M-6: lets a user iterate on settings, save a known-
            // good profile, and re-load it after experimenting without having
            // to retrain a placeholder model and "Load Settings From Model".
            Button saveProfileButton = new Button("Save profile...");
            TooltipHelper.install(
                    saveProfileButton,
                    "Save the current dialog configuration to a JSON file: training\n"
                            + "parameters, selected classes, channel setup, name, and\n"
                            + "description. Useful for sharing tuned configs across\n"
                            + "projects or machines without saving a placeholder model.");
            saveProfileButton.setOnAction(e -> saveProfileToFile(saveProfileButton));

            Button loadProfileButton = new Button("Load profile...");
            TooltipHelper.install(
                    loadProfileButton,
                    "Load a previously saved profile JSON file. Applies training\n"
                            + "parameters, normalization, name, and description. Classes\n"
                            + "and image selection stay as they are. Per-image train/val\n"
                            + "roles change only if the file lists them (profiles saved\n"
                            + "here do not).");
            loadProfileButton.setOnAction(e -> loadProfileFromFile(loadProfileButton));

            hudToggle = new ToggleButton("Training HUD");
            TooltipHelper.install(
                    hudToggle,
                    "Open a live instrument panel beside this dialog.\n"
                            + "Change any option and it shows what that change did:\n"
                            + "blue where it helps you, orange where it costs you.\n"
                            + "Speed is always shown beside learning steps, because\n"
                            + "a run can be fast only because it is learning less.");
            hudToggle.selectedProperty().addListener((obs, was, on) -> setHudVisible(on));

            Region spacer = new Region();
            HBox.setHgrow(spacer, Priority.ALWAYS);
            // Training HUD and Load profile sit in the header (createHeaderBox): both
            // are wanted before working down the dialog, not after.
            HBox buttonBar = new HBox(
                    8, copyScriptButton, saveProfileButton, resetDefaultsButton, spacer, okButton, cancelButton);
            buttonBar.setPadding(new Insets(10, 0, 0, 0));

            // Create content
            VBox content = new VBox(10);
            content.setPadding(new Insets(10));

            // Checkpoint recovery banner -- populated asynchronously below.
            // Lives at the very top of the dialog so users cannot miss it
            // after an interrupted training run.
            VBox checkpointRecoveryBanner = new VBox(6);
            checkpointRecoveryBanner.setVisible(false);
            checkpointRecoveryBanner.setManaged(false);
            this.checkpointRecoveryBanner = checkpointRecoveryBanner;

            // Initialize backend for server communication
            try {
                backend = BackendFactory.getBackend();
            } catch (Exception e) {
                logger.warn("Could not initialize classifier backend: {}", e.getMessage());
            }

            // Create channel and class sections first so their fields exist
            // before the model section's backbone listener fires
            TitledPane channelSection = createChannelSection();
            TitledPane classSection = createClassSection();

            // Image source section is always enabled
            TitledPane imageSourceSection = createImageSourceSection();

            // All other sections are gated behind "Load Classes"
            TitledPane basicInfoSection = createBasicInfoSection();
            TitledPane modelSection = createModelSection();
            TitledPane weightInitSection = createWeightInitializationSection();
            // Section creators are called in this dependency-driven order:
            //   Duration creates epochsSpinner; BatchMemory creates batch/AMP
            //   plus VRAM listeners on architecture/backbone; TilesResolution
            //   creates tile/downsample/context/overlap and registers the VRAM,
            //   spatial, and tile-estimate listeners that depend on
            //   vramEstimateLabel and epochsSpinner; LearningRate registers the
            //   updateSchedulerDesc listener on epochsSpinner; Loss and
            //   Performance are otherwise self-contained.
            TitledPane durationSection = createDurationSection();
            TitledPane batchMemorySection = createBatchMemorySection();
            TitledPane tilesResolutionSection = createTilesResolutionSection();
            TitledPane learningRateSection = createLearningRateSection();
            TitledPane lossSection = createLossSection();
            TitledPane performanceSection = createPerformanceSection();
            TitledPane augmentationSection = createAugmentationSection();
            wireHudInputListeners();

            gatedSections.addAll(List.of(
                    basicInfoSection,
                    modelSection,
                    weightInitSection,
                    durationSection,
                    batchMemorySection,
                    tilesResolutionSection,
                    learningRateSection,
                    lossSection,
                    performanceSection,
                    channelSection,
                    classSection,
                    augmentationSection));

            gatedSectionsHint = new Label("Load classes from the section above to unlock the rest of the dialog.");
            gatedSectionsHint.setStyle("-fx-text-fill: " + ThemeColors.WARNING_ON_BG + "; -fx-background-color: "
                    + ThemeColors.WARNING_BG + "; "
                    + "-fx-padding: 6 10; -fx-border-color: " + ThemeColors.WARNING_BORDER + "; "
                    + "-fx-border-width: 0 0 0 4; -fx-font-style: italic;");
            gatedSectionsHint.setMaxWidth(Double.MAX_VALUE);
            gatedSectionsHint.setWrapText(true);

            // Build layout: header, image source, gated sections, error panel, button bar.
            // Display order groups training-time concerns (tiles/resolution -> duration ->
            // batch/memory) before deeper hyperparameters (LR, loss, performance), then
            // channels/classes/augmentation, and finally the basic-info naming row.
            content.getChildren()
                    .addAll(
                            checkpointRecoveryBanner,
                            createHeaderBox(loadProfileButton, hudToggle),
                            imageSourceSection,
                            gatedSectionsHint,
                            modelSection,
                            weightInitSection,
                            tilesResolutionSection,
                            durationSection,
                            batchMemorySection,
                            learningRateSection,
                            lossSection,
                            performanceSection,
                            channelSection,
                            classSection,
                            augmentationSection,
                            basicInfoSection,
                            createErrorSummaryPanel(),
                            buttonBar);

            // Advanced-only sections: fully hidden in basic mode
            // (Model, weight init, tiles/resolution, duration, batch/memory and
            //  channel sections are visible in basic mode with per-control
            //  visibility bindings instead.)
            for (TitledPane advSection :
                    List.of(learningRateSection, lossSection, performanceSection, augmentationSection)) {
                advSection.visibleProperty().bind(advancedMode);
                advSection.managedProperty().bind(advancedMode);
            }

            // Disable gated sections until classes are loaded
            setGatedSectionsEnabled(false);

            ScrollPane scrollPane = new ScrollPane(content);
            scrollPane.setFitToWidth(true);
            scrollPane.setMaxHeight(Double.MAX_VALUE);
            scrollPane.setPrefHeight(advancedMode.get() ? 700 : 650);
            // 680 instead of 550: the Retraining preset combo's longest item
            // ("Medium dataset (500-5000 tiles)") fits with margin even at the
            // dialog's minimum width.
            scrollPane.setPrefWidth(680);

            // Resize dialog when toggling modes
            advancedMode.addListener((obs, wasAdvanced, isAdvanced) -> {
                if (isAdvanced) {
                    double maxH =
                            javafx.stage.Screen.getPrimary().getVisualBounds().getHeight() - 100;
                    dialog.setHeight(Math.min(900, maxH));
                } else {
                    dialog.setHeight(700);
                }
            });

            dialog.setScene(new Scene(scrollPane));

            // Generate default classifier name
            String timestamp = java.time.LocalDate.now().toString().replace("-", "");
            classifierNameField.setText("Classifier_" + timestamp);

            // Trigger initial layer load now that all UI components exist
            updateLayerFreezePanel();

            // Show LR info based on initial scheduler selection
            updateLrInfoLabel();

            // Apply architecture-specific section visibility
            updateSectionsForArchitecture(architectureCombo.getValue());

            // Cache GPU memory for live VRAM estimation
            cacheGpuMemory();

            // Free RAM for the cache verdict and the HUD's RAM gauge. A jlinked QuPath
            // runtime cannot answer from the JVM, so the OS is asked on a background
            // thread; the reply re-paints the label and the HUD when it arrives.
            SystemMemory.probe(bytes -> Platform.runLater(() -> onFreeRamResolved(bytes)));

            // Initial validation and VRAM estimate
            updateValidation();
            updateVramEstimate();
            updateTileAdvisory();
            updateEpochAdvisory();

            // Scan for orphaned best-in-progress checkpoints so we can offer
            // one-click recovery for any interrupted training.
            refreshCheckpointRecoveryBanner();

            activeDialog = dialog;
            dialog.show();
        }

        /**
         * Scans the central checkpoint registry on a background thread and
         * populates the banner with any orphaned best-in-progress files.
         * Called once when the dialog opens and again after the user clicks
         * Delete/Recover on a row, to remove handled entries.
         */
        private void refreshCheckpointRecoveryBanner() {
            Thread scanThread = new Thread(
                    () -> {
                        List<OrphanedCheckpoint> orphans =
                                CheckpointScanner.scanCentralRegistry(Collections.emptySet());
                        Platform.runLater(() -> populateCheckpointBanner(orphans));
                    },
                    "DLClassifier-DialogCheckpointScan");
            scanThread.setDaemon(true);
            scanThread.start();
        }

        private void populateCheckpointBanner(List<OrphanedCheckpoint> orphans) {
            checkpointRecoveryBanner.getChildren().clear();
            if (orphans.isEmpty()) {
                checkpointRecoveryBanner.setVisible(false);
                checkpointRecoveryBanner.setManaged(false);
                return;
            }

            Label header = new Label("Unfinished training detected");
            header.setStyle("-fx-font-weight: bold; -fx-text-fill: " + ThemeColors.WARNING + ";");

            Label subtitle = new Label("These runs were interrupted before they could finish. "
                    + "Click Recover to finalize the best model so far.");
            subtitle.setStyle("-fx-text-fill: " + ThemeColors.MUTED + "; -fx-font-size: 11px;");
            subtitle.setWrapText(true);

            VBox rows = new VBox(4);
            for (OrphanedCheckpoint orphan : orphans) {
                rows.getChildren().add(createCheckpointRow(orphan));
            }

            VBox bannerContent = new VBox(4, header, subtitle, rows);
            bannerContent.setPadding(new Insets(8, 10, 8, 10));
            bannerContent.setStyle("-fx-background-color: " + ThemeColors.WARNING_BG + "; "
                    + "-fx-border-color: " + ThemeColors.WARNING_BORDER + "; "
                    + "-fx-border-width: 1; "
                    + "-fx-background-radius: 4; "
                    + "-fx-border-radius: 4;");

            checkpointRecoveryBanner.getChildren().add(bannerContent);
            checkpointRecoveryBanner.setVisible(true);
            checkpointRecoveryBanner.setManaged(true);
        }

        private HBox createCheckpointRow(OrphanedCheckpoint orphan) {
            double sizeMb = orphan.sizeBytes() / (1024.0 * 1024.0);
            long ageSeconds = java.time.Duration.between(orphan.modified(), java.time.Instant.now())
                    .getSeconds();
            String ageLabel = formatAge(ageSeconds);

            Label info = new Label(
                    String.format("%s  -  %.0f MB, last saved %s ago", orphan.classifierName(), sizeMb, ageLabel));
            info.setStyle("-fx-font-size: 11px;");
            HBox.setHgrow(info, Priority.ALWAYS);
            info.setMaxWidth(Double.MAX_VALUE);

            Button recoverButton = new Button("Recover");
            TooltipHelper.install(
                    recoverButton,
                    "Save the best model this interrupted run reached as a\n" + "classifier in this project.");
            recoverButton.setOnAction(e -> {
                DLClassifierExtension.recoverFromCheckpoint(QuPathGUI.getInstance(), orphan.file());
                // Recovery runs on a background thread; optimistically remove
                // the row so the user sees feedback. The file itself is deleted
                // by the recovery code once it succeeds.
                refreshCheckpointRecoveryBanner();
            });

            Button deleteButton = new Button("Delete");
            TooltipHelper.install(deleteButton, "Permanently delete this checkpoint file without recovering.");
            deleteButton.setOnAction(e -> {
                Alert confirm = new Alert(
                        Alert.AlertType.CONFIRMATION,
                        "Delete checkpoint for '" + orphan.classifierName() + "'?\n\n" + "This cannot be undone.",
                        ButtonType.OK,
                        ButtonType.CANCEL);
                confirm.setHeaderText("Delete Checkpoint");
                // The Train dialog is alwaysOnTop, so child dialogs must own up
                // to it AND flip their own alwaysOnTop flag, otherwise the
                // confirmation opens behind the dialog and becomes unclickable.
                if (dialog != null) {
                    confirm.initOwner(dialog);
                }
                Stage confirmStage = (Stage) confirm.getDialogPane().getScene().getWindow();
                confirmStage.setAlwaysOnTop(true);
                if (confirm.showAndWait().orElse(null) == ButtonType.OK) {
                    try {
                        java.nio.file.Files.deleteIfExists(orphan.file());
                    } catch (java.io.IOException ex) {
                        UserErrors.notify(
                                logger, "DL Pixel Classifier", "Could not delete checkpoint: " + ex.getMessage());
                    }
                    refreshCheckpointRecoveryBanner();
                }
            });

            Button dismissButton = new Button("Dismiss");
            TooltipHelper.install(
                    dismissButton,
                    "Hide this row for the current session. The checkpoint\n"
                            + "file is preserved and will reappear next time.");
            dismissButton.setOnAction(e -> {
                HBox row = (HBox) ((Button) e.getSource()).getParent();
                VBox parent = (VBox) row.getParent();
                parent.getChildren().remove(row);
                if (parent.getChildren().isEmpty()) {
                    checkpointRecoveryBanner.setVisible(false);
                    checkpointRecoveryBanner.setManaged(false);
                }
            });

            HBox row = new HBox(6, info, recoverButton, deleteButton, dismissButton);
            row.setAlignment(Pos.CENTER_LEFT);
            return row;
        }

        private static String formatAge(long seconds) {
            if (seconds < 60) return seconds + "s";
            long minutes = seconds / 60;
            if (minutes < 60) return minutes + "m";
            long hours = minutes / 60;
            if (hours < 24) return hours + "h";
            long days = hours / 24;
            return days + "d";
        }

        /**
         * The title row, with the controls a user wants before working down the dialog:
         * loading a saved profile, the Training HUD, and the basic/advanced switch.
         */
        private VBox createHeaderBox(Button loadProfileButton, ToggleButton hudButton) {
            VBox headerBox = new VBox(5);
            headerBox.setPadding(new Insets(0, 0, 5, 0));

            Label titleLabel = new Label("Configure Classifier Training");
            titleLabel.setStyle("-fx-font-size: 14px; -fx-font-weight: bold;");

            // Toggle button for basic/advanced mode
            javafx.scene.control.ToggleButton advancedToggle = new javafx.scene.control.ToggleButton();
            advancedToggle.selectedProperty().bindBidirectional(advancedMode);
            advancedToggle
                    .textProperty()
                    .bind(javafx.beans.binding.Bindings.when(advancedMode)
                            .then("Show Basic View")
                            .otherwise("Show All Settings"));
            advancedToggle.setStyle("-fx-font-size: 11px;");
            TooltipHelper.install(
                    advancedToggle,
                    "Toggle between a simplified view for quick training\n"
                            + "and the full settings for fine-tuning all parameters.\n\n"
                            + "Basic: Select images, classes, name, then train.\n"
                            + "Advanced: All architecture, training, and augmentation options.");

            Region headerSpacer = new Region();
            javafx.scene.layout.HBox.setHgrow(headerSpacer, Priority.ALWAYS);
            javafx.scene.layout.HBox titleRow = new javafx.scene.layout.HBox(
                    10, titleLabel, headerSpacer, loadProfileButton, hudButton, advancedToggle);
            titleRow.setAlignment(javafx.geometry.Pos.CENTER_LEFT);

            Label subtitleLabel = new Label("Train a deep learning model to classify pixels in your images");
            subtitleLabel.setStyle("-fx-text-fill: " + ThemeColors.MUTED + ";");

            Label ruoLabel = new Label("Research use only -- not for clinical or diagnostic use.");
            ruoLabel.setStyle("-fx-text-fill: " + ThemeColors.MUTED + "; -fx-font-size: 11px; -fx-font-style: italic;");

            // Basic mode hint (hidden in advanced)
            Label basicHint = new Label("Select images, load classes, pick a model size, "
                    + "name your classifier, and click Start Training. "
                    + "Use Fast for simple, obvious classes (background/tissue/artifact); "
                    + "otherwise start with Small or Medium -- larger models need more data and time.");
            basicHint.setWrapText(true);
            basicHint.setStyle("-fx-text-fill: " + ThemeColors.MUTED + "; -fx-font-size: 11px;");
            basicHint.visibleProperty().bind(advancedMode.not());
            basicHint.managedProperty().bind(advancedMode.not());

            // Warning label when advanced settings differ from defaults (shown in basic mode)
            advancedSettingsWarning =
                    new Label("Note: Some advanced settings are still active. Switch to All Settings to review.");
            advancedSettingsWarning.setWrapText(true);
            advancedSettingsWarning.setStyle(
                    "-fx-text-fill: " + ThemeColors.WARNING_ON_BG + "; -fx-background-color: " + ThemeColors.WARNING_BG
                            + "; " + "-fx-padding: 4 8; -fx-background-radius: 3; -fx-font-size: 11px;");
            advancedSettingsWarning.setVisible(false);
            advancedSettingsWarning.setManaged(false);

            // Persist mode preference and refresh conditional visibility
            advancedMode.addListener((obs, old, newVal) -> {
                DLClassifierPreferences.setAdvancedMode(newVal);
                updateLineStrokeVisibility();
                if (!newVal) {
                    // Switching to basic -- check if advanced settings differ from defaults
                    boolean hasNonDefaults = checkAdvancedSettingsDiffer();
                    advancedSettingsWarning.setVisible(hasNonDefaults);
                    advancedSettingsWarning.setManaged(hasNonDefaults);
                } else {
                    advancedSettingsWarning.setVisible(false);
                    advancedSettingsWarning.setManaged(false);
                }
            });

            headerBox
                    .getChildren()
                    .addAll(titleRow, subtitleLabel, ruoLabel, basicHint, advancedSettingsWarning, new Separator());
            return headerBox;
        }

        private TitledPane createWeightInitializationSection() {
            VBox content = new VBox(10);
            content.setPadding(new Insets(10));

            weightInitGroup = new ToggleGroup();

            // --- Train from scratch ---
            scratchRadio = new RadioButton(ClassifierHandler.WeightInitStrategy.SCRATCH.getDisplayName());
            scratchRadio.setToggleGroup(weightInitGroup);
            scratchRadio.setUserData(ClassifierHandler.WeightInitStrategy.SCRATCH);
            TooltipHelper.install(
                    scratchRadio,
                    "Initialize all model weights randomly.\n" + "Requires more data and epochs to converge.");

            Label scratchInfo = new Label("All model weights are randomly initialized.");
            scratchInfo.setWrapText(true);
            scratchInfo.setStyle("-fx-text-fill: " + ThemeColors.MUTED + "; -fx-font-size: 11px;");
            scratchInfo.setPadding(new Insets(0, 0, 0, 20));

            // --- Pretrained backbone (CNN) ---
            backbonePretrainedRadio =
                    new RadioButton(ClassifierHandler.WeightInitStrategy.BACKBONE_PRETRAINED.getDisplayName());
            backbonePretrainedRadio.setToggleGroup(weightInitGroup);
            backbonePretrainedRadio.setUserData(ClassifierHandler.WeightInitStrategy.BACKBONE_PRETRAINED);
            TooltipHelper.installWithLink(
                    backbonePretrainedRadio,
                    "Initialize encoder with pretrained weights.\n"
                            + "Dramatically improves convergence and final accuracy,\n"
                            + "especially with limited training data.",
                    "https://cs231n.github.io/transfer-learning/");

            // Initial text is a neutral placeholder; updateBackboneInfoText
            // below replaces it with the correct text for the currently
            // selected backbone (foundation / histology / ImageNet). The
            // previous hardcoded "from ImageNet" sentence was wrong when
            // the dialog opened on a histology-pretrained backbone.
            Label backboneInfo = new Label("Transfer learning uses pretrained weights. "
                    + "Freeze early layers to preserve general features, train later layers to adapt to your data.");
            backboneInfo.setWrapText(true);
            backboneInfo.setStyle("-fx-text-fill: " + ThemeColors.MUTED + "; -fx-font-size: 11px;");

            // Update info text when backbone or mode changes (ImageNet vs histology vs foundation)
            backboneCombo.valueProperty().addListener((obs, old, newVal) -> {
                updateBackboneInfoText(newVal, backboneInfo);
                checkBackboneImageCompatibility();
            });
            advancedMode.addListener((obs, old, isAdv) -> {
                updateBackboneInfoText(backboneCombo.getValue(), backboneInfo);
            });
            // Set the correct text for the initially-selected backbone so the
            // label is right before the user interacts with the combo.
            updateBackboneInfoText(backboneCombo.getValue(), backboneInfo);

            layerFreezePanel = new LayerFreezePanel();
            layerFreezePanel.setBackend(backend);

            // Mode-aware info/warning label that sits above the freeze panel.
            // Text is updated by updateLayerFreezeInfoLabel() depending on whether
            // the user is starting from a backbone or continuing from a saved model.
            layerFreezeInfoLabel = new Label();
            layerFreezeInfoLabel.setWrapText(true);
            layerFreezeInfoLabel.setStyle("-fx-text-fill: " + ThemeColors.MUTED + "; -fx-font-size: 11px;");

            layerFreezeContainer = new VBox(5, layerFreezeInfoLabel, layerFreezePanel);
            layerFreezeContainer.setPadding(new Insets(0, 0, 0, 20));

            // Backbone-image type compatibility warning (non-blocking)
            backboneCompatWarning = new Label();
            backboneCompatWarning.setWrapText(true);
            backboneCompatWarning.setStyle(
                    "-fx-text-fill: " + ThemeColors.WARNING_ON_BG + "; -fx-background-color: " + ThemeColors.WARNING_BG
                            + "; " + "-fx-padding: 4 8; -fx-background-radius: 3; -fx-font-size: 11px;");
            backboneCompatWarning.setVisible(false);
            backboneCompatWarning.setManaged(false);

            backbonePretrainedContent = new VBox(5, backboneInfo, backboneCompatWarning);
            backbonePretrainedContent.setPadding(new Insets(0, 0, 0, 20));

            // --- MAE pretrained encoder (MuViT) ---
            maeEncoderRadio = new RadioButton(ClassifierHandler.WeightInitStrategy.MAE_ENCODER.getDisplayName());
            maeEncoderRadio.setToggleGroup(weightInitGroup);
            maeEncoderRadio.setUserData(ClassifierHandler.WeightInitStrategy.MAE_ENCODER);
            TooltipHelper.install(
                    maeEncoderRadio,
                    "Load encoder weights from a self-supervised MAE pretrained model.\n"
                            + "Matching layers are loaded; non-matching layers (decoder) are skipped.");

            maeEncoderPathField = new TextField();
            maeEncoderPathField.setEditable(false);
            maeEncoderPathField.setFocusTraversable(false);
            maeEncoderPathField.setMouseTransparent(true);
            maeEncoderPathField.setStyle("-fx-control-inner-background: " + ThemeColors.PANEL_BG + "; -fx-text-fill: "
                    + ThemeColors.MUTED + "; -fx-background-insets: 0; " + "-fx-background-radius: 2;"
                    // The prompt is the only text in an empty path field, so it must read. QuPath's
                    // dark theme sets prompt colors !important; this has to say so too to apply.
                    + " -fx-prompt-text-fill: " + ThemeColors.MUTED + " !important;");
            maeEncoderPathField.setPromptText("(no file selected -- click Browse to choose)");
            maeEncoderPathField.setMaxWidth(Double.MAX_VALUE);
            HBox.setHgrow(maeEncoderPathField, Priority.ALWAYS);

            Button maeBrowseButton = new Button("Browse...");
            maeBrowseButton.setOnAction(e -> {
                FileChooser chooser = new FileChooser();
                chooser.setTitle("Select MAE Pretrained Encoder (.pt)");
                chooser.getExtensionFilters().add(new FileChooser.ExtensionFilter("PyTorch model", "*.pt"));
                // Default to previously selected path, then project's mae_pretrained dir
                String currentPath = maeEncoderPathField.getText();
                if (currentPath != null && !currentPath.isEmpty()) {
                    java.io.File parent = new java.io.File(currentPath).getParentFile();
                    if (parent != null && parent.isDirectory()) {
                        chooser.setInitialDirectory(parent);
                    }
                } else {
                    Project<?> project = QuPathGUI.getInstance().getProject();
                    if (project != null) {
                        try {
                            java.nio.file.Path maeDir =
                                    project.getPath().getParent().resolve("mae_pretrained");
                            if (java.nio.file.Files.isDirectory(maeDir)) {
                                chooser.setInitialDirectory(maeDir.toFile());
                            } else {
                                chooser.setInitialDirectory(
                                        project.getPath().getParent().toFile());
                            }
                        } catch (Exception ex) {
                            logger.debug("Could not resolve project MAE directory: {}", ex.getMessage());
                        }
                    }
                }
                java.io.File file = chooser.showOpenDialog(dialog);
                if (file != null) {
                    maeEncoderPathField.setText(file.getAbsolutePath());
                    loadMaeEncoderMetadata(file);
                    updateValidation();
                }
            });
            maeBrowseButton.setTooltip(new Tooltip("Browse for a .pt encoder file"));

            Button maeClearButton = new Button("Clear");
            maeClearButton.setOnAction(e -> {
                maeEncoderPathField.setText("");
                maeEncoderInputChannels = -1;
                maeEncoderTileSize = -1;
                if (currentHandlerUI != null) {
                    currentHandlerUI.setLocked(false);
                }
                maeEncoderInfoLabel.setText("");
                maeEncoderInfoLabel.setVisible(false);
                maeEncoderInfoLabel.setManaged(false);
                updateValidation();
            });

            HBox maeFileRow = new HBox(5, maeEncoderPathField, maeBrowseButton, maeClearButton);
            maeFileRow.setAlignment(Pos.CENTER_LEFT);
            HBox.setHgrow(maeEncoderPathField, Priority.ALWAYS);

            maeEncoderInfoLabel = new Label();
            maeEncoderInfoLabel.setWrapText(true);
            maeEncoderInfoLabel.setStyle("-fx-font-size: 11px; -fx-text-fill: " + ThemeColors.INFO + ";");
            maeEncoderInfoLabel.setVisible(false);
            maeEncoderInfoLabel.setManaged(false);

            maeEncoderContent = new VBox(5, maeFileRow, maeEncoderInfoLabel);
            maeEncoderContent.setPadding(new Insets(0, 0, 0, 20));

            // --- SSL pretrained encoder (SimCLR/BYOL) ---
            sslEncoderRadio = new RadioButton(ClassifierHandler.WeightInitStrategy.SSL_ENCODER.getDisplayName());
            sslEncoderRadio.setToggleGroup(weightInitGroup);
            sslEncoderRadio.setUserData(ClassifierHandler.WeightInitStrategy.SSL_ENCODER);
            TooltipHelper.install(
                    sslEncoderRadio,
                    "Load encoder weights from a self-supervised\n"
                            + "SimCLR/BYOL pretrained model.\n"
                            + "Matching encoder layers are loaded; the decoder\n"
                            + "and head are randomly initialized.\n"
                            + "Use the 'SSL Pretrain Encoder' utility to create these weights.");

            sslEncoderPathField = new TextField();
            sslEncoderPathField.setEditable(false);
            sslEncoderPathField.setFocusTraversable(false);
            sslEncoderPathField.setMouseTransparent(true);
            sslEncoderPathField.setStyle("-fx-control-inner-background: " + ThemeColors.PANEL_BG + "; -fx-text-fill: "
                    + ThemeColors.MUTED + "; -fx-background-insets: 0; " + "-fx-background-radius: 2;"
                    // The prompt is the only text in an empty path field, so it must read. QuPath's
                    // dark theme sets prompt colors !important; this has to say so too to apply.
                    + " -fx-prompt-text-fill: " + ThemeColors.MUTED + " !important;");
            sslEncoderPathField.setPromptText("(no file selected -- click Browse to choose)");
            sslEncoderPathField.setMaxWidth(Double.MAX_VALUE);
            HBox.setHgrow(sslEncoderPathField, Priority.ALWAYS);

            Button sslBrowseButton = new Button("Browse...");
            sslBrowseButton.setOnAction(e -> {
                FileChooser chooser = new FileChooser();
                chooser.setTitle("Select SSL Pretrained Encoder (.pt)");
                chooser.getExtensionFilters().add(new FileChooser.ExtensionFilter("PyTorch model", "*.pt"));
                String currentPath = sslEncoderPathField.getText();
                if (currentPath != null && !currentPath.isEmpty()) {
                    java.io.File parent = new java.io.File(currentPath).getParentFile();
                    if (parent != null && parent.isDirectory()) {
                        chooser.setInitialDirectory(parent);
                    }
                } else {
                    Project<?> project = QuPathGUI.getInstance().getProject();
                    if (project != null) {
                        try {
                            java.nio.file.Path sslDir =
                                    project.getPath().getParent().resolve("ssl_pretrained");
                            if (java.nio.file.Files.isDirectory(sslDir)) {
                                chooser.setInitialDirectory(sslDir.toFile());
                            } else {
                                chooser.setInitialDirectory(
                                        project.getPath().getParent().toFile());
                            }
                        } catch (Exception ex) {
                            logger.debug("Could not resolve project SSL directory: {}", ex.getMessage());
                        }
                    }
                }
                java.io.File file = chooser.showOpenDialog(dialog);
                if (file != null) {
                    sslEncoderPathField.setText(file.getAbsolutePath());
                    loadSSLEncoderMetadata(file);
                    updateValidation();
                }
            });

            Button sslClearButton = new Button("Clear");
            sslClearButton.setOnAction(e -> {
                sslEncoderPathField.setText("");
                sslEncoderInfoLabel.setText("");
                sslEncoderInfoLabel.setVisible(false);
                sslEncoderInfoLabel.setManaged(false);
                updateValidation();
            });

            HBox sslFileRow = new HBox(5, sslEncoderPathField, sslBrowseButton, sslClearButton);
            sslFileRow.setAlignment(Pos.CENTER_LEFT);
            HBox.setHgrow(sslEncoderPathField, Priority.ALWAYS);

            sslEncoderInfoLabel = new Label();
            sslEncoderInfoLabel.setWrapText(true);
            sslEncoderInfoLabel.setStyle("-fx-font-size: 11px; -fx-text-fill: " + ThemeColors.INFO + ";");
            sslEncoderInfoLabel.setVisible(false);
            sslEncoderInfoLabel.setManaged(false);

            sslEncoderContent = new VBox(5, sslFileRow, sslEncoderInfoLabel);
            sslEncoderContent.setPadding(new Insets(0, 0, 0, 20));

            // --- Continue training from saved model ---
            continueTrainingRadio =
                    new RadioButton(ClassifierHandler.WeightInitStrategy.CONTINUE_TRAINING.getDisplayName());
            continueTrainingRadio.setToggleGroup(weightInitGroup);
            continueTrainingRadio.setUserData(ClassifierHandler.WeightInitStrategy.CONTINUE_TRAINING);
            TooltipHelper.install(
                    continueTrainingRadio,
                    "Load all weights from a previously trained model\n"
                            + "as the starting point.\n"
                            + "The optimizer and learning rate schedule start fresh.\n"
                            + "Architecture, backbone, tile size, downsample, and context scale\n"
                            + "are locked to match the saved model.\n"
                            + "Useful for fine-tuning on additional data or adjusted classes.");
            // Radio is always selectable so the user can see the "Select model..." button.
            // The Train button validates that a model has actually been loaded.

            Button selectModelButton = new Button("Select model...");
            selectModelButton.setOnAction(e -> {
                ModelManager modelManager = new ModelManager();
                List<ClassifierMetadata> classifiers = modelManager.listClassifiers();
                if (classifiers.isEmpty()) {
                    Dialogs.showWarningNotification(
                            "Load Settings", "No trained classifiers found in the project or user directory.");
                    return;
                }
                String currentArch = (architectureCombo != null) ? architectureCombo.getValue() : null;
                Optional<ClassifierMetadata> selected = ModelPickerDialog.show(dialog, classifiers, currentArch);
                selected.ifPresent(this::loadSettingsFromModel);
            });
            TooltipHelper.install(
                    selectModelButton,
                    "Load settings from a previously trained model to retrain or refine it.\n"
                            + "Populates all dialog fields from the selected model's configuration.");

            Button loadCheckpointButton = new Button("Load checkpoint...");
            loadCheckpointButton.setOnAction(e -> loadCheckpointFile());
            TooltipHelper.install(
                    loadCheckpointButton,
                    "Recover from an interrupted training checkpoint (.pt file).\n"
                            + "Finalizes the checkpoint into a usable model, then loads its\n"
                            + "settings so you can continue training from where it left off.\n\n"
                            + "Look for checkpoint files in:\n"
                            + "  - Your project's classifiers/dl/ directory (opened by default)\n"
                            + "  - ~/.dlclassifier/checkpoints/ (pause/resume + best_in_progress files)\n"
                            + "  - Files named checkpoint_*.pt or best_in_progress_*.pt");

            loadedModelLabel = new Label();
            loadedModelLabel.setStyle("-fx-text-fill: " + ThemeColors.MUTED + "; -fx-font-style: italic;");

            continueRequiresModelLabel =
                    new Label("No model selected -- click 'Select model...' or 'Load checkpoint...'");
            continueRequiresModelLabel.setStyle("-fx-text-fill: " + ThemeColors.ERROR + "; -fx-font-weight: bold;");
            continueRequiresModelLabel.setVisible(false);
            continueRequiresModelLabel.setManaged(false);

            Label continueInfo = new Label("Picks up a classifier you trained before and trains it further. "
                    + "To fine-tune ImageNet or other pretrained weights instead, use \"Continue from provided "
                    + "weights\" above.");
            continueInfo.setWrapText(true);
            continueInfo.setStyle("-fx-font-size: 11px;");

            continueTrainingContent = new VBox(
                    5,
                    continueInfo,
                    continueRequiresModelLabel,
                    new HBox(10, selectModelButton, loadCheckpointButton),
                    loadedModelLabel);
            continueTrainingContent.setPadding(new Insets(0, 0, 0, 20));

            // Toggle group listener: show/hide sub-content + re-validate
            weightInitGroup.selectedToggleProperty().addListener((obs, old, newVal) -> {
                updateWeightInitSubContent();
                updateValidation();
            });

            // Basic mode: hide scratch and MAE options, hide layer freeze panel.
            // "Only architectures with pretrained weights" takes Train from scratch off
            // the list too: ticking it means "start from pretrained weights".
            javafx.beans.binding.BooleanBinding scratchShown = pretrainedOnlyCheck == null
                    ? javafx.beans.binding.Bindings.createBooleanBinding(advancedMode::get, advancedMode)
                    : advancedMode.and(pretrainedOnlyCheck.selectedProperty().not());
            scratchRadio.visibleProperty().bind(scratchShown);
            scratchRadio.managedProperty().bind(scratchShown);
            scratchInfo.visibleProperty().bind(scratchShown);
            scratchInfo.managedProperty().bind(scratchShown);
            maeEncoderRadio.visibleProperty().bind(advancedMode);
            maeEncoderRadio.managedProperty().bind(advancedMode);
            maeEncoderContent.visibleProperty().bind(advancedMode);
            maeEncoderContent.managedProperty().bind(advancedMode);
            sslEncoderRadio.visibleProperty().bind(advancedMode);
            sslEncoderRadio.managedProperty().bind(advancedMode);
            sslEncoderContent.visibleProperty().bind(advancedMode);
            sslEncoderContent.managedProperty().bind(advancedMode);
            // The layer freeze panel is advanced-mode-only AND only relevant for
            // strategies that load pretrained weights (backbone pretrained or
            // continue training). updateWeightInitSubContent() ANDs both conditions.
            // Re-run the visibility check whenever advanced mode toggles.
            advancedMode.addListener((obs, wasAdvanced, isAdvanced) -> updateWeightInitSubContent());

            // Assemble all options. The freeze container sits at the bottom and is
            // shared by BACKBONE_PRETRAINED and CONTINUE_TRAINING -- it stays hidden
            // for SCRATCH/MAE/SSL via updateWeightInitSubContent().
            content.getChildren()
                    .addAll(
                            scratchRadio,
                            scratchInfo,
                            backbonePretrainedRadio,
                            backbonePretrainedContent,
                            maeEncoderRadio,
                            maeEncoderContent,
                            sslEncoderRadio,
                            sslEncoderContent,
                            continueTrainingRadio,
                            continueTrainingContent,
                            layerFreezeContainer);

            // Set initial selection based on handler + preferences
            ClassifierHandler handler = ClassifierRegistry.getHandler(architectureCombo.getValue())
                    .orElse(ClassifierRegistry.getDefaultHandler());
            updateWeightInitOptions(architectureCombo.getValue());

            TitledPane pane = new TitledPane("Weight Initialization", content);
            pane.setExpanded(true);
            pane.setStyle("-fx-font-weight: bold;");
            TooltipHelper.install(
                    pane,
                    "Choose how to initialize model weights.\n"
                            + "Pretrained weights (default) transfer learned\n"
                            + "features and train faster.\n"
                            + "Continue training picks up from a previously saved model.");
            return pane;
        }

        /**
         * Shows/hides sub-content panels based on the selected weight initialization radio.
         */
        /**
         * Sets visible/managed on a node only if the property is not already bound.
         */
        private void setVisibleIfUnbound(javafx.scene.Node node, boolean visible) {
            if (!node.visibleProperty().isBound()) node.setVisible(visible);
            if (!node.managedProperty().isBound()) node.setManaged(visible);
        }

        private void updateWeightInitSubContent() {
            ClassifierHandler.WeightInitStrategy selected = getSelectedWeightInitStrategy();

            setVisibleIfUnbound(
                    backbonePretrainedContent, selected == ClassifierHandler.WeightInitStrategy.BACKBONE_PRETRAINED);

            setVisibleIfUnbound(maeEncoderContent, selected == ClassifierHandler.WeightInitStrategy.MAE_ENCODER);

            setVisibleIfUnbound(sslEncoderContent, selected == ClassifierHandler.WeightInitStrategy.SSL_ENCODER);

            setVisibleIfUnbound(
                    continueTrainingContent, selected == ClassifierHandler.WeightInitStrategy.CONTINUE_TRAINING);

            // The freeze panel applies to strategies that load pretrained weights
            // (backbone pretrained AND continue-training). Hide it for SCRATCH/MAE/SSL,
            // and also hide it entirely in basic mode.
            boolean freezeApplicable = selected == ClassifierHandler.WeightInitStrategy.BACKBONE_PRETRAINED
                    || selected == ClassifierHandler.WeightInitStrategy.CONTINUE_TRAINING;
            boolean showFreeze = freezeApplicable && advancedMode.get();
            setVisibleIfUnbound(layerFreezeContainer, showFreeze);
            updateLayerFreezeInfoLabel(selected);

            // Refresh the layer list whenever a transfer-learning path is selected.
            if (freezeApplicable) {
                updateLayerFreezePanel();
            }

            // Lock/unlock handler UI (e.g., MuViT model size, patch size, level scales).
            // Must stay locked for MAE_ENCODER, SSL_ENCODER (encoder weights require
            // matching arch), and CONTINUE_TRAINING (saved model weights require matching arch).
            boolean continuing = selected == ClassifierHandler.WeightInitStrategy.CONTINUE_TRAINING;
            boolean sslSelected = selected == ClassifierHandler.WeightInitStrategy.SSL_ENCODER;
            if (currentHandlerUI != null) {
                if (selected == ClassifierHandler.WeightInitStrategy.MAE_ENCODER || sslSelected || continuing) {
                    currentHandlerUI.setLocked(true);
                } else {
                    currentHandlerUI.setLocked(false);
                }
            }
            if (selected != ClassifierHandler.WeightInitStrategy.MAE_ENCODER && maeEncoderInfoLabel != null) {
                maeEncoderInfoLabel.setText("");
                maeEncoderInfoLabel.setVisible(false);
                maeEncoderInfoLabel.setManaged(false);
            }
            if (selected != ClassifierHandler.WeightInitStrategy.SSL_ENCODER && sslEncoderInfoLabel != null) {
                sslEncoderInfoLabel.setText("");
                sslEncoderInfoLabel.setVisible(false);
                sslEncoderInfoLabel.setManaged(false);
            }

            // Lock architecture, resolution, and context scale when continuing from
            // a saved model or using an MAE/SSL encoder. The saved/pretrained weights
            // are tied to the exact architecture type.
            // Guard: these controls may not exist yet during initial construction.
            boolean maeSelected = selected == ClassifierHandler.WeightInitStrategy.MAE_ENCODER;
            if (architectureCombo != null) architectureCombo.setDisable(continuing || maeSelected || sslSelected);
            if (backboneCombo != null) backboneCombo.setDisable(continuing || maeSelected || sslSelected);
            boolean wholeImage = wholeImageCheck != null && wholeImageCheck.isSelected();
            if (tileSizeSpinner != null) tileSizeSpinner.setDisable(continuing || wholeImage);
            // Downsample stays enabled in whole-image mode so the user can adjust
            // it to fit within the architecture's max tile size.
            if (downsampleCombo != null) downsampleCombo.setDisable(continuing);
            if (contextScaleCombo != null) contextScaleCombo.setDisable(continuing || wholeImage);

            updateEncoderLrApplicability();
        }

        /**
         * Disables the Encoder LR Factor spinner when training from scratch,
         * since with no pretrained encoder the discriminative-LR ratio has no effect.
         */
        private void updateEncoderLrApplicability() {
            if (discriminativeLrSpinner == null || discLrNotApplicableHint == null) return;
            boolean fromScratch = getSelectedWeightInitStrategy() == ClassifierHandler.WeightInitStrategy.SCRATCH;
            boolean showHint = fromScratch && advancedMode.get();
            discriminativeLrSpinner.setDisable(fromScratch);
            discLrNotApplicableHint.setVisible(showHint);
            discLrNotApplicableHint.setManaged(showHint);
        }

        /**
         * Updates the visible radio buttons based on the handler's supported strategies.
         * Falls back to the handler's default if the current selection is no longer supported.
         */
        private void updateWeightInitOptions(String architecture) {
            ClassifierHandler handler =
                    ClassifierRegistry.getHandler(architecture).orElse(ClassifierRegistry.getDefaultHandler());
            java.util.Set<ClassifierHandler.WeightInitStrategy> supported = handler.getSupportedWeightInitStrategies();

            // Show/hide each radio based on handler support
            setRadioAvailable(scratchRadio, supported.contains(ClassifierHandler.WeightInitStrategy.SCRATCH));
            setRadioAvailable(
                    backbonePretrainedRadio,
                    supported.contains(ClassifierHandler.WeightInitStrategy.BACKBONE_PRETRAINED));
            setRadioAvailable(maeEncoderRadio, supported.contains(ClassifierHandler.WeightInitStrategy.MAE_ENCODER));
            setRadioAvailable(sslEncoderRadio, supported.contains(ClassifierHandler.WeightInitStrategy.SSL_ENCODER));
            // Continue training is always shown but may be disabled
            setRadioAvailable(
                    continueTrainingRadio, supported.contains(ClassifierHandler.WeightInitStrategy.CONTINUE_TRAINING));

            // If current selection is no longer supported, fall back to handler default.
            // Train from scratch is also off the list while only pretrained architectures
            // are shown, so a scratch selection left over from before the box was ticked
            // moves to the pretrained start.
            ClassifierHandler.WeightInitStrategy current = getSelectedWeightInitStrategy();
            boolean scratchHidden = current == ClassifierHandler.WeightInitStrategy.SCRATCH
                    && pretrainedOnlyCheck != null
                    && pretrainedOnlyCheck.isSelected()
                    && supported.contains(ClassifierHandler.WeightInitStrategy.BACKBONE_PRETRAINED);
            if (scratchHidden) {
                selectWeightInitStrategy(ClassifierHandler.WeightInitStrategy.BACKBONE_PRETRAINED);
            } else if (current == null || !supported.contains(current)) {
                ClassifierHandler.WeightInitStrategy defaultStrategy = handler.getDefaultWeightInitStrategy();
                // Check preferences for CNN backbone pretrained
                if (supported.contains(ClassifierHandler.WeightInitStrategy.BACKBONE_PRETRAINED)
                        && DLClassifierPreferences.isUsePretrainedWeights()) {
                    selectWeightInitStrategy(ClassifierHandler.WeightInitStrategy.BACKBONE_PRETRAINED);
                } else {
                    selectWeightInitStrategy(defaultStrategy);
                }
            }

            updateWeightInitSubContent();
        }

        private void setRadioAvailable(RadioButton radio, boolean available) {
            // Skip nodes whose visibility is already bound (e.g., to advancedMode)
            if (!radio.visibleProperty().isBound()) {
                radio.setVisible(available);
            }
            if (!radio.managedProperty().isBound()) {
                radio.setManaged(available);
            }
            if (!available && radio.isSelected()) {
                radio.setSelected(false);
            }
        }

        /**
         * Returns the currently selected weight initialization strategy.
         */
        private ClassifierHandler.WeightInitStrategy getSelectedWeightInitStrategy() {
            Toggle selected = weightInitGroup.getSelectedToggle();
            if (selected == null) return null;
            return (ClassifierHandler.WeightInitStrategy) selected.getUserData();
        }

        /**
         * Programmatically selects a weight initialization strategy radio button.
         */
        private void selectWeightInitStrategy(ClassifierHandler.WeightInitStrategy strategy) {
            if (strategy == null) return;
            for (Toggle toggle : weightInitGroup.getToggles()) {
                if (toggle.getUserData() == strategy) {
                    toggle.setSelected(true);
                    return;
                }
            }
        }

        /**
         * Reads metadata.json alongside an MAE encoder .pt file and locks
         * architecture controls to match the encoder configuration.
         */
        private void loadMaeEncoderMetadata(java.io.File ptFile) {
            maeEncoderInputChannels = -1;
            maeEncoderTileSize = -1;

            java.io.File metadataFile = new java.io.File(ptFile.getParentFile(), "metadata.json");
            if (!metadataFile.exists()) {
                logger.warn(
                        "No metadata.json found alongside {}. " + "Architecture settings will not be locked.",
                        ptFile.getName());
                maeEncoderInfoLabel.setText("");
                maeEncoderInfoLabel.setVisible(false);
                maeEncoderInfoLabel.setManaged(false);
                return;
            }

            try (java.io.Reader reader = java.nio.file.Files.newBufferedReader(
                    metadataFile.toPath(), java.nio.charset.StandardCharsets.UTF_8)) {
                JsonObject root = new Gson().fromJson(reader, JsonObject.class);
                JsonObject arch = root.has("architecture") ? root.getAsJsonObject("architecture") : null;
                if (arch == null) {
                    logger.warn("metadata.json has no 'architecture' key; cannot lock settings.");
                    return;
                }

                Map<String, Object> archParams = new HashMap<>();
                if (arch.has("model_config"))
                    archParams.put("model_config", arch.get("model_config").getAsString());
                if (arch.has("patch_size"))
                    archParams.put("patch_size", arch.get("patch_size").getAsInt());
                if (arch.has("level_scales"))
                    archParams.put("level_scales", arch.get("level_scales").getAsString());
                if (arch.has("rope_mode"))
                    archParams.put("rope_mode", arch.get("rope_mode").getAsString());

                // Store input_channels for validation at build time
                if (arch.has("input_channels"))
                    maeEncoderInputChannels = arch.get("input_channels").getAsInt();

                // Store tile_size for the info label (not locked -- tile size
                // can differ, but showing the pretraining value helps the user
                // choose a compatible setting)
                if (arch.has("tile_size"))
                    maeEncoderTileSize = arch.get("tile_size").getAsInt();

                if (currentHandlerUI != null) {
                    currentHandlerUI.applyParameters(archParams);
                    currentHandlerUI.setLocked(true);
                }

                // Set tile size to match MAE pretraining (editable -- user can
                // change it, but the pretrained resolution is a good default)
                if (maeEncoderTileSize > 0 && tileSizeSpinner != null) {
                    tileSizeSpinner.getValueFactory().setValue(maeEncoderTileSize);
                }

                // Sync the hidden backboneCombo so TrainingConfig.backbone matches
                if (archParams.containsKey("model_config")) {
                    String config = (String) archParams.get("model_config");
                    if (backboneCombo.getItems().contains(config)) {
                        backboneCombo.setValue(config);
                    }
                }

                // Build a summary string for the info label
                StringBuilder info = new StringBuilder("Locked to encoder:");
                if (archParams.containsKey("model_config")) info.append(" ").append(archParams.get("model_config"));
                if (archParams.containsKey("patch_size"))
                    info.append(", patch ").append(archParams.get("patch_size"));
                if (archParams.containsKey("level_scales"))
                    info.append(", scales ").append(archParams.get("level_scales"));
                if (maeEncoderInputChannels > 0)
                    info.append(", ").append(maeEncoderInputChannels).append("ch");
                if (maeEncoderTileSize > 0)
                    info.append(" (pretrained at ").append(maeEncoderTileSize).append("px)");

                maeEncoderInfoLabel.setText(info.toString());
                maeEncoderInfoLabel.setVisible(true);
                maeEncoderInfoLabel.setManaged(true);

                logger.info("Loaded MAE encoder metadata: {}", archParams);
            } catch (Exception e) {
                logger.warn("Failed to read metadata.json: {}", e.getMessage());
                maeEncoderInfoLabel.setText("");
                maeEncoderInfoLabel.setVisible(false);
                maeEncoderInfoLabel.setManaged(false);
            }
        }

        /**
         * Reads metadata.json alongside the SSL encoder .pt file to detect the
         * backbone and lock the architecture/backbone combos to match.
         */
        private void loadSSLEncoderMetadata(java.io.File ptFile) {
            java.io.File metadataFile = new java.io.File(ptFile.getParentFile(), "metadata.json");
            if (!metadataFile.exists()) {
                logger.warn(
                        "No metadata.json found alongside {}. " + "Architecture settings will not be locked.",
                        ptFile.getName());
                sslEncoderInfoLabel.setText("");
                sslEncoderInfoLabel.setVisible(false);
                sslEncoderInfoLabel.setManaged(false);
                return;
            }

            try (java.io.Reader reader = java.nio.file.Files.newBufferedReader(
                    metadataFile.toPath(), java.nio.charset.StandardCharsets.UTF_8)) {
                JsonObject root = new Gson().fromJson(reader, JsonObject.class);
                JsonObject arch = root.has("architecture") ? root.getAsJsonObject("architecture") : null;
                if (arch == null) {
                    logger.warn("SSL metadata.json has no 'architecture' key.");
                    return;
                }

                String encoderName =
                        arch.has("encoder_name") ? arch.get("encoder_name").getAsString() : null;
                int inputChannels =
                        arch.has("input_channels") ? arch.get("input_channels").getAsInt() : -1;
                int tileSize = arch.has("tile_size") ? arch.get("tile_size").getAsInt() : -1;

                String sslMethod =
                        root.has("ssl_method") ? root.get("ssl_method").getAsString() : "unknown";

                // Lock architecture to UNet and backbone to the pretrained encoder
                if (architectureCombo != null && architectureCombo.getItems().contains("unet")) {
                    architectureCombo.setValue("unet");
                    architectureCombo.setDisable(true);
                }
                if (encoderName != null
                        && backboneCombo != null
                        && backboneCombo.getItems().contains(encoderName)) {
                    backboneCombo.setValue(encoderName);
                    backboneCombo.setDisable(true);
                }
                if (tileSize > 0 && tileSizeSpinner != null) {
                    tileSizeSpinner.getValueFactory().setValue(tileSize);
                }

                // Build info label
                StringBuilder info = new StringBuilder("Locked to SSL encoder:");
                info.append(" ").append(sslMethod.toUpperCase(Locale.ROOT));
                if (encoderName != null) info.append(" ").append(encoderName);
                if (inputChannels > 0) info.append(", ").append(inputChannels).append("ch");
                if (tileSize > 0)
                    info.append(" (pretrained at ").append(tileSize).append("px)");

                sslEncoderInfoLabel.setText(info.toString());
                sslEncoderInfoLabel.setVisible(true);
                sslEncoderInfoLabel.setManaged(true);

                logger.info(
                        "Loaded SSL encoder metadata: method={}, backbone={}, ch={}, tile={}",
                        sslMethod,
                        encoderName,
                        inputChannels,
                        tileSize);
            } catch (Exception e) {
                logger.warn("Failed to read SSL metadata.json: {}", e.getMessage());
                sslEncoderInfoLabel.setText("");
                sslEncoderInfoLabel.setVisible(false);
                sslEncoderInfoLabel.setManaged(false);
            }
        }

        @SuppressWarnings("unchecked")
        /**
         * Opens a file chooser for checkpoint .pt files, finalizes the checkpoint
         * into a usable model, then loads its settings into the dialog.
         */
        private void loadCheckpointFile() {
            FileChooser fileChooser = new FileChooser();
            fileChooser.setTitle("Select Checkpoint File");
            fileChooser
                    .getExtensionFilters()
                    .addAll(
                            new FileChooser.ExtensionFilter("PyTorch Checkpoint", "*.pt"),
                            new FileChooser.ExtensionFilter("All Files", "*.*"));

            // Default to the project's classifiers/dl directory when available
            // (where completed models live, plus where in-progress .pt files land
            // when modelOutputDir is set). Fall back to the per-user checkpoints
            // dir where the Python backend writes best_in_progress_*.pt files.
            java.nio.file.Path initialDir = null;
            QuPathGUI qupathForInitDir = QuPathGUI.getInstance();
            if (qupathForInitDir != null
                    && qupathForInitDir.getProject() != null
                    && qupathForInitDir.getProject().getPath() != null) {
                java.nio.file.Path projectClassifiersDl = qupathForInitDir
                        .getProject()
                        .getPath()
                        .getParent()
                        .resolve("classifiers")
                        .resolve("dl");
                if (java.nio.file.Files.isDirectory(projectClassifiersDl)) {
                    initialDir = projectClassifiersDl;
                }
            }
            if (initialDir == null) {
                java.nio.file.Path userCheckpointDir =
                        java.nio.file.Path.of(System.getProperty("user.home"), ".dlclassifier", "checkpoints");
                if (java.nio.file.Files.isDirectory(userCheckpointDir)) {
                    initialDir = userCheckpointDir;
                }
            }
            if (initialDir != null) {
                fileChooser.setInitialDirectory(initialDir.toFile());
            }

            java.io.File selected = fileChooser.showOpenDialog(dialog.getOwner());
            if (selected == null) return;

            String checkpointPath = selected.getAbsolutePath();
            loadedModelLabel.setText("Recovering checkpoint...");
            loadedModelLabel.setStyle("-fx-text-fill: " + ThemeColors.MUTED + "; -fx-font-style: italic;");

            // Determine output directory for the recovered model
            String modelOutputDir = null;
            QuPathGUI qupath = QuPathGUI.getInstance();
            if (qupath != null && qupath.getProject() != null) {
                java.nio.file.Path classifiersDir = qupath.getProject()
                        .getPath()
                        .getParent()
                        .resolve("classifiers")
                        .resolve("dl");
                String baseName = selected.getName().replace(".pt", "");
                java.nio.file.Path outputDir = classifiersDir.resolve("recovered_" + baseName);
                try {
                    java.nio.file.Files.createDirectories(outputDir);
                    modelOutputDir = outputDir.toString();
                } catch (java.io.IOException ex) {
                    logger.warn("Could not create output dir, using default", ex);
                }
            }

            String finalOutputDir = modelOutputDir;

            // Run finalization in background to keep UI responsive
            Thread recoverThread = new Thread(
                    () -> {
                        try {
                            ClassifierBackend backend = BackendFactory.getBackend();
                            ClassifierClient.TrainingResult result =
                                    backend.finalizeTraining(checkpointPath, finalOutputDir);

                            // Load metadata using ModelManager's parser (handles the
                            // custom JSON structure that Gson can't auto-map)
                            ModelManager modelManager = new ModelManager();
                            java.nio.file.Path modelDir = java.nio.file.Path.of(result.modelPath());
                            ClassifierMetadata recovered = modelManager.loadMetadata(modelDir);

                            // Store the .pt path directly (getModelPath can't find it
                            // because the directory name doesn't match the model ID)
                            java.nio.file.Path recoveredPt = java.nio.file.Path.of(result.modelPath(), "model.pt");
                            String recoveredPtPath =
                                    java.nio.file.Files.exists(recoveredPt) ? recoveredPt.toString() : null;

                            ClassifierMetadata finalRecovered = recovered;
                            String finalPtPath = recoveredPtPath;
                            Platform.runLater(() -> {
                                if (finalRecovered != null) {
                                    loadSettingsFromModel(finalRecovered);
                                    // Override the .pt path and arch/backbone since
                                    // getModelPath can't find the recovered model by ID
                                    // (directory name doesn't match model ID).
                                    // Must set AFTER loadSettingsFromModel which clears these.
                                    if (finalPtPath != null) {
                                        pretrainedModelPtPath = finalPtPath;
                                        pretrainedModelArchitecture = finalRecovered.getModelType();
                                        pretrainedModelBackbone = finalRecovered.getBackbone();
                                        selectWeightInitStrategy(
                                                ClassifierHandler.WeightInitStrategy.CONTINUE_TRAINING);
                                        updateValidation();
                                    }
                                    loadedModelLabel.setText("Recovered from: " + selected.getName());
                                    loadedModelLabel.setStyle(
                                            "-fx-text-fill: " + ThemeColors.MUTED + "; -fx-font-style: italic;");
                                    logger.info(
                                            "Loaded settings from recovered checkpoint: {} "
                                                    + "(ptPath={}, arch={}, backbone={})",
                                            selected.getName(),
                                            finalPtPath,
                                            finalRecovered.getModelType(),
                                            finalRecovered.getBackbone());
                                } else {
                                    loadedModelLabel.setText("Recovered but could not load metadata");
                                    loadedModelLabel.setStyle(
                                            "-fx-text-fill: " + ThemeColors.WARNING + "; -fx-font-style: italic;");
                                    logger.warn(
                                            "Checkpoint finalized to {} but metadata not found", result.modelPath());
                                }
                            });
                        } catch (Exception ex) {
                            logger.error("Failed to recover checkpoint: {}", ex.getMessage(), ex);
                            Platform.runLater(() -> {
                                loadedModelLabel.setText("Recovery failed: " + ex.getMessage());
                                loadedModelLabel.setStyle(
                                        "-fx-text-fill: " + ThemeColors.ERROR + "; -fx-font-style: italic;");
                            });
                        }
                    },
                    "DLClassifier-RecoverCheckpoint");
            recoverThread.setDaemon(true);
            recoverThread.start();
        }

        private void loadSettingsFromModel(ClassifierMetadata metadata) {
            // A profile or a saved model's settings arrive as one action that
            // may set a dozen controls: the HUD shows it as one named change
            // and keeps the result as a baseline to compare against later.
            if (hudTracker != null) {
                hudTracker.settingsLoaded(metadata.getName());
            }
            logger.info("Loading settings from model: {} ({})", metadata.getName(), metadata.getId());

            // --- Always available from ClassifierMetadata ---

            // Architecture and backbone
            String modelType = metadata.getModelType();
            if (modelType != null && architectureCombo.getItems().contains(modelType)) {
                architectureCombo.setValue(modelType);
            } else if (modelType != null) {
                logger.warn("Architecture '{}' from model not available in current registry", modelType);
                Dialogs.showWarningNotification(
                        "Load Settings",
                        "Architecture '" + modelType + "' is not available.\nKeeping current selection.");
            }

            String backbone = metadata.getBackbone();
            if (backbone != null && !backbone.isEmpty()) {
                // Backbone options may have changed after architecture was set; check after a brief delay
                Platform.runLater(() -> {
                    if (backboneCombo.getItems().contains(backbone)) {
                        backboneCombo.setValue(backbone);
                    } else {
                        logger.warn(
                                "Backbone '{}' from model not available for architecture '{}'",
                                backbone,
                                architectureCombo.getValue());
                    }
                    // Sync handler UI (e.g., MuViT modelConfigCombo) to match the
                    // loaded backbone. Without this, the hidden backboneCombo has
                    // "muvit-large" but the visible handler UI defaults to "muvit-base".
                    if (currentHandlerUI != null) {
                        currentHandlerUI.applyParameters(Map.of("model_config", backbone));
                    }
                });
            }

            // Tile size
            if (metadata.getInputWidth() > 0) {
                tileSizeSpinner.getValueFactory().setValue(metadata.getInputWidth());
            }

            // Downsample
            if (metadata.getDownsample() > 0) {
                downsampleCombo.setValue(mapDownsampleToDisplay(metadata.getDownsample()));
            }

            // Context scale
            if (metadata.getContextScale() > 0) {
                contextScaleCombo.setValue(mapContextScaleToDisplay(metadata.getContextScale()));
            }

            // Epochs
            if (metadata.getTrainingEpochs() > 0) {
                epochsSpinner.getValueFactory().setValue(metadata.getTrainingEpochs());
            }

            // Normalization strategy
            if (metadata.getNormalizationStrategy() != null && channelPanel != null) {
                channelPanel.setNormalizationStrategy(metadata.getNormalizationStrategy());
            }

            // --- From training_settings map (null for older models) ---
            Map<String, Object> ts = metadata.getTrainingSettings();
            if (ts != null) {
                // Learning rate
                if (ts.containsKey("learning_rate")) {
                    learningRateSpinner.getValueFactory().setValue(((Number) ts.get("learning_rate")).doubleValue());
                }

                // Batch size
                if (ts.containsKey("batch_size")) {
                    batchSizeSpinner.getValueFactory().setValue(((Number) ts.get("batch_size")).intValue());
                }

                // Validation split (stored as 0.0-1.0, display as %)
                if (ts.containsKey("validation_split")) {
                    double vs = ((Number) ts.get("validation_split")).doubleValue();
                    validationSplitSpinner.getValueFactory().setValue((int) Math.round(vs * 100));
                }

                // Overlap: stored as output-resolution tile pixels; the spinner
                // is a percentage of the tile size. Convert px -> % using the tile
                // size loaded just above, and clamp to the spinner's 0-50 range.
                if (ts.containsKey("overlap")) {
                    int overlapPx = ((Number) ts.get("overlap")).intValue();
                    int tsize = tileSizeSpinner.getValue();
                    int pct = tsize > 0 ? (int) Math.round(100.0 * overlapPx / tsize) : 0;
                    overlapSpinner.getValueFactory().setValue(Math.max(0, Math.min(50, pct)));
                }

                // Restore per-image train/val roles from a model trained with
                // image-level splitting (Auto Distribute / manual roles). The
                // metadata records the exact TRAIN_ONLY / VAL_ONLY image names
                // (keyed by ProjectImageEntry.getImageName, the same key used at
                // export); any selected image not listed was "Both". Applied
                // only when the model used image-role splitting (lists present) --
                // tile-stratified / older models leave the current roles alone.
                Set<String> trainOnlyNames = readStringSet(ts.get("train_only_images"));
                Set<String> valOnlyNames = readStringSet(ts.get("val_only_images"));
                if (!trainOnlyNames.isEmpty() || !valOnlyNames.isEmpty()) {
                    // Defer until the image list is fully populated (mirrors the
                    // frozen-layers restore above).
                    Platform.runLater(() -> {
                        if (imageSelectionList == null) return;
                        int restored = 0;
                        for (ImageSelectionItem item : imageSelectionList.getItems()) {
                            String name = item.entry.getImageName();
                            SplitRole role;
                            if (trainOnlyNames.contains(name)) {
                                role = SplitRole.TRAIN_ONLY;
                            } else if (valOnlyNames.contains(name)) {
                                role = SplitRole.VAL_ONLY;
                            } else {
                                role = SplitRole.BOTH;
                            }
                            item.splitRole.set(role);
                            if (role != SplitRole.BOTH) {
                                restored++;
                            }
                        }
                        logger.info("Restored {} per-image train/val role(s) from model metadata", restored);
                    });
                }

                // Line stroke width
                if (ts.containsKey("line_stroke_width")) {
                    lineStrokeWidthSpinner
                            .getValueFactory()
                            .setValue(((Number) ts.get("line_stroke_width")).intValue());
                }

                // Sliver-tile filter thresholds (stored as fractions, displayed as %)
                if (ts.containsKey("min_annotation_coverage") && minAnnotationCoveragePctSpinner != null) {
                    double frac = ((Number) ts.get("min_annotation_coverage")).doubleValue();
                    minAnnotationCoveragePctSpinner.getValueFactory().setValue(frac * 100.0);
                }
                if (ts.containsKey("min_tile_label_fraction") && minTileLabelFractionPctSpinner != null) {
                    double frac = ((Number) ts.get("min_tile_label_fraction")).doubleValue();
                    minTileLabelFractionPctSpinner.getValueFactory().setValue(frac * 100.0);
                }

                // Reproducibility: previously these fields were not round-tripped
                // (scientist persona M-6). Restore them so "Load Settings From
                // Model" actually reproduces the original training conditions.
                if (ts.containsKey("seed") && seedSpinner != null) {
                    Object seedVal = ts.get("seed");
                    if (seedVal instanceof Number n) {
                        seedSpinner.getValueFactory().setValue(n.intValue());
                    }
                }
                if (ts.containsKey("discriminative_lr_ratio") && discriminativeLrSpinner != null) {
                    discriminativeLrSpinner
                            .getValueFactory()
                            .setValue(((Number) ts.get("discriminative_lr_ratio")).doubleValue());
                }
                if (ts.containsKey("weight_decay") && weightDecaySpinner != null) {
                    weightDecaySpinner.getValueFactory().setValue(((Number) ts.get("weight_decay")).doubleValue());
                }
                if (ts.containsKey("use_lr_finder") && useLrFinderCheck != null) {
                    useLrFinderCheck.setSelected(Boolean.TRUE.equals(ts.get("use_lr_finder")));
                }
                if (ts.containsKey("fused_optimizer") && fusedOptimizerCheck != null) {
                    fusedOptimizerCheck.setSelected(Boolean.TRUE.equals(ts.get("fused_optimizer")));
                }
                if (ts.containsKey("gpu_augmentation") && gpuAugmentationCheck != null) {
                    gpuAugmentationCheck.setSelected(Boolean.TRUE.equals(ts.get("gpu_augmentation")));
                }
                if (ts.containsKey("use_torch_compile")
                        && useTorchCompileCheck != null
                        && !useTorchCompileCheck.isDisable()) {
                    useTorchCompileCheck.setSelected(Boolean.TRUE.equals(ts.get("use_torch_compile")));
                }
                if (ts.containsKey("in_memory_dataset") && inMemoryDatasetCombo != null) {
                    String mode = String.valueOf(ts.get("in_memory_dataset"));
                    if (inMemoryDatasetCombo.getItems().contains(mode)) {
                        inMemoryDatasetCombo.setValue(mode);
                    }
                }
                if (ts.containsKey("data_loader_workers") && dataLoaderWorkersSpinner != null) {
                    int workers = Math.max(0, Math.min(8, ((Number) ts.get("data_loader_workers")).intValue()));
                    dataLoaderWorkersSpinner.getValueFactory().setValue(workers);
                }

                // Pretrained weights -> weight init radio
                if (ts.containsKey("use_pretrained_weights") && Boolean.TRUE.equals(ts.get("use_pretrained_weights"))) {
                    selectWeightInitStrategy(ClassifierHandler.WeightInitStrategy.BACKBONE_PRETRAINED);
                }

                // Frozen layers -> restore freeze panel state
                if (ts.containsKey("frozen_layers") && layerFreezePanel != null) {
                    Object fl = ts.get("frozen_layers");
                    if (fl instanceof List<?> frozenList) {
                        List<String> frozenNames = new ArrayList<>();
                        for (Object item : frozenList) {
                            frozenNames.add(String.valueOf(item));
                        }
                        // Defer until layer panel is populated (may be loading async)
                        Platform.runLater(() -> {
                            if (layerFreezePanel != null) {
                                layerFreezePanel.setFrozenLayerNames(frozenNames);
                            }
                        });
                    }
                }

                // Scheduler
                if (ts.containsKey("scheduler_type")) {
                    schedulerCombo.setValue(mapSchedulerToDisplay((String) ts.get("scheduler_type")));
                }

                // Loss function
                if (ts.containsKey("loss_function")) {
                    lossFunctionCombo.setValue(mapLossFunctionToDisplay((String) ts.get("loss_function")));
                }
                if (ts.containsKey("focal_gamma")) {
                    focalGammaSpinner.getValueFactory().setValue(((Number) ts.get("focal_gamma")).doubleValue());
                }
                if (ts.containsKey("boundary_sigma")) {
                    boundarySigmaSpinner.getValueFactory().setValue(((Number) ts.get("boundary_sigma")).doubleValue());
                }
                if (ts.containsKey("boundary_w_min")) {
                    boundaryWMinSpinner.getValueFactory().setValue(((Number) ts.get("boundary_w_min")).doubleValue());
                }
                if (ts.containsKey("ohem_hard_ratio")) {
                    ohemSpinner.getValueFactory().setValue((int)
                            Math.round(((Number) ts.get("ohem_hard_ratio")).doubleValue() * 100));
                }
                if (ts.containsKey("ohem_hard_ratio_start")) {
                    ohemStartSpinner.getValueFactory().setValue((int)
                            Math.round(((Number) ts.get("ohem_hard_ratio_start")).doubleValue() * 100));
                } else if (ts.containsKey("ohem_schedule")) {
                    // Back-compat: derive start from the old schedule field.
                    // "anneal" used to mean start at 100%, "fixed" meant start == end.
                    String sched = String.valueOf(ts.get("ohem_schedule"));
                    ohemStartSpinner.getValueFactory().setValue("anneal".equals(sched) ? 100 : ohemSpinner.getValue());
                }
                if (ts.containsKey("ohem_adaptive_floor")) {
                    ohemAdaptiveFloorCheck.setSelected(Boolean.TRUE.equals(ts.get("ohem_adaptive_floor")));
                }

                // Early stopping: respect the user's explicit choice if they
                // touched these controls already in this session, so loading
                // a previous model can no longer silently flip Early Stop
                // Metric back to Mean IoU after the user picked Disabled.
                // Otherwise apply the loaded value, suppressing the listener
                // so it doesn't re-stamp the preference and mark this as a
                // user edit.
                if (ts.containsKey("early_stopping_metric") && !esMetricUserEdited) {
                    String loadedMetric = (String) ts.get("early_stopping_metric");
                    boolean loadedEnabled = !"disabled".equals(loadedMetric);
                    suppressEsEnabledListener = true;
                    try {
                        if (!esEnabledUserEdited) {
                            earlyStoppingEnabledCheck.setSelected(loadedEnabled);
                        }
                    } finally {
                        suppressEsEnabledListener = false;
                    }
                    suppressEsMetricListener = true;
                    try {
                        String displayValue =
                                loadedEnabled ? mapEarlyStoppingMetricToDisplay(loadedMetric) : "Mean IoU";
                        if ("Disabled".equals(displayValue)) displayValue = "Mean IoU";
                        earlyStoppingMetricCombo.setValue(displayValue);
                    } finally {
                        suppressEsMetricListener = false;
                    }
                }
                if (ts.containsKey("early_stopping_patience") && !esPatienceUserEdited) {
                    suppressEsPatienceListener = true;
                    try {
                        earlyStoppingPatienceSpinner
                                .getValueFactory()
                                .setValue(((Number) ts.get("early_stopping_patience")).intValue());
                    } finally {
                        suppressEsPatienceListener = false;
                    }
                }
                // Marginal-improvement exit. A profile or model saved before
                // this setting existed carries none of these keys, and each
                // control keeps whatever it already had.
                if (ts.containsKey("marginal_stop_enabled") && marginalStopCheckBox != null) {
                    marginalStopCheckBox.setSelected(Boolean.TRUE.equals(ts.get("marginal_stop_enabled")));
                }
                if (ts.get("marginal_stop_min_improvement") instanceof Number msMin
                        && marginalStopMinImprovementSpinner != null) {
                    marginalStopMinImprovementSpinner.getValueFactory().setValue(msMin.doubleValue());
                }
                if (ts.get("marginal_stop_window") instanceof Number msWin && marginalStopWindowSpinner != null) {
                    marginalStopWindowSpinner.getValueFactory().setValue(msWin.intValue());
                }

                // Mixed precision
                if (ts.containsKey("mixed_precision")) {
                    mixedPrecisionCheck.setSelected((Boolean) ts.get("mixed_precision"));
                }

                // Focus class
                if (ts.containsKey("focus_class")) {
                    Object fc = ts.get("focus_class");
                    if (fc != null) {
                        String focusClassName = String.valueOf(fc);
                        // Defer to after classes are loaded if combo not yet populated
                        if (focusClassCombo.getItems().contains(focusClassName)) {
                            focusClassCombo.setValue(focusClassName);
                        } else {
                            // Will be set when classes are loaded via updateFocusClassCombo
                            // Store temporarily for post-load matching
                            Platform.runLater(() -> {
                                if (focusClassCombo.getItems().contains(focusClassName)) {
                                    focusClassCombo.setValue(focusClassName);
                                }
                            });
                        }
                    }
                }
                if (ts.containsKey("focus_class_min_iou")) {
                    focusClassMinIoUSpinner
                            .getValueFactory()
                            .setValue(((Number) ts.get("focus_class_min_iou")).doubleValue());
                }

                // Class weight multipliers. Parse into pendingClassWeightMultipliers
                // and apply now if classes are already loaded; otherwise the
                // Load Classes flow re-applies them after building the list,
                // since populating the list rebuilds ClassItems from scratch
                // (default multiplier 1.0) and would clobber a now-set value.
                if (ts.containsKey("class_weight_multipliers")) {
                    Object raw = ts.get("class_weight_multipliers");
                    if (raw instanceof Map<?, ?> map) {
                        pendingClassWeightMultipliers.clear();
                        for (var e : map.entrySet()) {
                            if (e.getKey() instanceof String name && e.getValue() instanceof Number n) {
                                pendingClassWeightMultipliers.put(name, n.doubleValue());
                            }
                        }
                        applyPendingClassWeightMultipliers();
                    }
                }

                // Augmentation config
                if (ts.containsKey("augmentation_config")) {
                    Object augObj = ts.get("augmentation_config");
                    if (augObj instanceof Map<?, ?> rawAugMap) {
                        @SuppressWarnings("unchecked")
                        Map<String, Object> augConfig = (Map<String, Object>) rawAugMap;
                        if (augConfig.containsKey("flip_horizontal"))
                            flipHorizontalCheck.setSelected(Boolean.TRUE.equals(augConfig.get("flip_horizontal")));
                        if (augConfig.containsKey("flip_vertical"))
                            flipVerticalCheck.setSelected(Boolean.TRUE.equals(augConfig.get("flip_vertical")));
                        if (augConfig.containsKey("rotation_90"))
                            rotationCheck.setSelected(Boolean.TRUE.equals(augConfig.get("rotation_90")));
                        // Legacy color_jitter -> map to brightfield intensity mode
                        if (augConfig.containsKey("color_jitter")
                                && Boolean.TRUE.equals(augConfig.get("color_jitter"))) {
                            intensityAugCombo.setValue("Brightfield (color jitter)");
                        }
                        if (augConfig.containsKey("elastic_deformation"))
                            elasticCheck.setSelected(Boolean.TRUE.equals(augConfig.get("elastic_deformation")));
                    }
                }

                // New intensity_aug_mode field (overrides legacy color_jitter if present)
                if (ts.containsKey("intensity_aug_mode")) {
                    String mode = String.valueOf(ts.get("intensity_aug_mode"));
                    intensityAugCombo.setValue(mapIntensityModeToDisplay(mode));
                }

                // Whole-image mode
                if (ts.containsKey("whole_image")) {
                    wholeImageCheck.setSelected(Boolean.TRUE.equals(ts.get("whole_image")));
                }

                // Gradient accumulation
                if (ts.containsKey("gradient_accumulation_steps")) {
                    gradientAccumulationSpinner
                            .getValueFactory()
                            .setValue(((Number) ts.get("gradient_accumulation_steps")).intValue());
                }

                // Progressive resize
                if (ts.containsKey("progressive_resize")) {
                    progressiveResizeCheck.setSelected(Boolean.TRUE.equals(ts.get("progressive_resize")));
                }

                // Handler-specific parameters (e.g., MuViT model_config, patch_size,
                // level_scales, rope_mode). Apply to the handler UI after architecture
                // is set so the correct handler UI exists.
                if (ts.containsKey("handler_parameters")) {
                    Object hp = ts.get("handler_parameters");
                    if (hp instanceof Map<?, ?> rawHpMap && currentHandlerUI != null) {
                        @SuppressWarnings("unchecked")
                        Map<String, Object> handlerParams = (Map<String, Object>) rawHpMap;
                        Platform.runLater(() -> {
                            if (currentHandlerUI != null) {
                                currentHandlerUI.applyParameters(handlerParams);
                            }
                        });
                    }
                }
            }

            // --- Classifier name and description ---
            // Use the original classifier name if it looks like a user-specified name
            // (not the generic "UNET Classifier" etc.). Otherwise prefix with "Retrain_".
            String originalName = metadata.getName();
            String timestamp = java.time.LocalDate.now().toString().replace("-", "");
            if (originalName != null
                    && !originalName.isEmpty()
                    && !originalName.toUpperCase(Locale.ROOT).endsWith(" CLASSIFIER")) {
                classifierNameField.setText(originalName);
            } else {
                classifierNameField.setText("Retrain_" + originalName + "_" + timestamp);
            }
            descriptionField.setText("Retrained from: " + originalName);

            // Store source model's class list for auto-matching after class loading
            sourceModelClassNames = metadata.getClassNames();

            // Resolve the model's .pt file path for continue-training
            ModelManager modelManager2 = new ModelManager();
            pretrainedModelPtPath = null;
            pretrainedModelArchitecture = metadata.getModelType();
            pretrainedModelBackbone = metadata.getBackbone();
            modelManager2.getModelPath(metadata.getId()).ifPresent(modelPath -> {
                // getModelPath prefers ONNX; we need the .pt file specifically
                java.nio.file.Path ptPath = modelPath.getParent().resolve("model.pt");
                if (java.nio.file.Files.exists(ptPath)) {
                    pretrainedModelPtPath = ptPath.toString();
                }
            });
            if (pretrainedModelPtPath == null) {
                logger.warn("No model.pt found for '{}' -- continue training not available", metadata.getName());
                loadedModelLabel.setText("No model.pt found for: " + metadata.getName());
                loadedModelLabel.setStyle("-fx-text-fill: " + ThemeColors.WARNING + "; -fx-font-style: italic;");
            } else {
                // Auto-select continue training since user picked a model
                selectWeightInitStrategy(ClassifierHandler.WeightInitStrategy.CONTINUE_TRAINING);
                loadedModelLabel.setText("Loaded from: " + metadata.getName());
                loadedModelLabel.setStyle("-fx-text-fill: " + ThemeColors.MUTED + "; -fx-font-style: italic;");
                // Defer compatibility check -- backbone combo is set via
                // Platform.runLater (line ~994) and hasn't updated yet.
                Platform.runLater(() -> {
                    validatePretrainedModelCompatibility();
                    updateValidation();
                });
            }

            logger.info(
                    "Settings loaded from model '{}'. {} training settings fields applied.",
                    metadata.getName(),
                    ts != null ? ts.size() : 0);
        }

        /**
         * Checks if the current architecture/backbone selection matches the pretrained model.
         * Disables and unchecks the "Initialize weights" checkbox if they don't match,
         * since loading weights from an incompatible architecture would fail or produce
         * garbage results.
         */
        private void validatePretrainedModelCompatibility() {
            if (pretrainedModelPtPath == null || continueTrainingRadio == null) {
                return;
            }

            String currentArch = architectureCombo.getValue();
            String currentBackbone = backboneCombo.getValue();

            boolean archMatch = Objects.equals(currentArch, pretrainedModelArchitecture);
            boolean backboneMatch = Objects.equals(currentBackbone, pretrainedModelBackbone);

            if (!archMatch || !backboneMatch) {
                // Warn but don't disable -- let updateValidation() handle blocking
                loadedModelLabel.setText(String.format(
                        "Loaded: %s (architecture mismatch: %s/%s)",
                        loadedModelLabel.getText().replace("Loaded from: ", ""), currentArch, currentBackbone));
                loadedModelLabel.setStyle("-fx-text-fill: " + ThemeColors.WARNING + "; -fx-font-style: italic;");
                // Clear the path so validation blocks training
                pretrainedModelPtPath = null;
                if (getSelectedWeightInitStrategy() == ClassifierHandler.WeightInitStrategy.CONTINUE_TRAINING) {
                    logger.info(
                            "Architecture/backbone changed from {}/{} to {}/{} "
                                    + "-- continue training model invalidated",
                            pretrainedModelArchitecture,
                            pretrainedModelBackbone,
                            currentArch,
                            currentBackbone);
                }
            }
            updateValidation();
        }

        private TitledPane createBasicInfoSection() {
            GridPane grid = new GridPane();
            grid.setHgap(10);
            grid.setVgap(8);
            grid.setPadding(new Insets(10));

            ColumnConstraints labelCol = new ColumnConstraints();
            labelCol.setMinWidth(180);
            labelCol.setPrefWidth(210);
            ColumnConstraints fieldCol = new ColumnConstraints();
            fieldCol.setHgrow(Priority.ALWAYS);
            grid.getColumnConstraints().addAll(labelCol, fieldCol);

            int row = 0;

            // Classifier name
            classifierNameField = new TextField();
            classifierNameField.setPromptText("e.g., Collagen_Classifier_v1");
            classifierNameField.setPrefWidth(300);
            classifierNameField.textProperty().addListener((obs, old, newVal) -> validateClassifierName(newVal));

            Label nameLabel = new Label("Classifier Name:");
            TooltipHelper.install(
                    "The name shown in menus and saved with the model.\n"
                            + "The model folder is derived from it, so < > : \" / \\ | ? * are not allowed;\n"
                            + "spaces, periods and parentheses are fine.",
                    nameLabel,
                    classifierNameField);

            grid.add(nameLabel, 0, row);
            grid.add(classifierNameField, 1, row);
            row++;

            // Description
            descriptionField = new TextArea();
            descriptionField.setPromptText("Optional description of what this classifier detects...");
            descriptionField.setStyle("-fx-prompt-text-fill: " + ThemeColors.MUTED + " !important;");
            descriptionField.setPrefRowCount(2);
            descriptionField.setWrapText(true);

            Label descLabel = new Label("Description:");
            TooltipHelper.install(
                    "Optional free-text description of what this classifier detects.\n"
                            + "Stored in classifier metadata for documentation.\n"
                            + "Example: 'Collagen vs. epithelium in H&E stained liver sections'",
                    descLabel,
                    descriptionField);

            // Description: advanced-only
            descLabel.visibleProperty().bind(advancedMode);
            descLabel.managedProperty().bind(advancedMode);
            descriptionField.visibleProperty().bind(advancedMode);
            descriptionField.managedProperty().bind(advancedMode);

            grid.add(descLabel, 0, row);
            grid.add(descriptionField, 1, row);

            TitledPane pane = new TitledPane("Name Your Classifier", grid);
            pane.setExpanded(true);
            pane.setStyle("-fx-font-weight: bold;");
            pane.setTooltip(TooltipHelper.create("Name and describe your classifier.\n"
                    + "Positioned after training settings so you can name based on your chosen parameters."));
            return pane;
        }

        private TitledPane createImageSourceSection() {
            VBox content = new VBox(8);
            content.setPadding(new Insets(10));

            Label info = new Label("Select project images to include in training:");
            info.setStyle("-fx-text-fill: " + ThemeColors.MUTED + ";");

            imageSelectionList = new ListView<>();
            imageSelectionList.setCellFactory(lv -> new ImageSelectionCell(advancedMode));
            imageSelectionList.setPrefHeight(150);
            TooltipHelper.install(
                    imageSelectionList,
                    "Check the project images to include in training.\n"
                            + "Only images with classified annotations are shown.\n"
                            + "Patches from all selected images are combined into one training set.");

            // Populate project images that have classified annotations.
            //
            // Heavy work avoided here: a previous version called entry.readImageData()
            // for every image to read annotations + width/height, which opened the
            // full ImageServer per entry and made the dialog slow to appear on
            // projects with many slides. We now use readHierarchy() (lighter) for
            // the annotation count, try the ServerBuilder's cached metadata for
            // dimensions, and defer any genuine ImageServer open to a background
            // thread that fills in dimensions per item as they arrive.
            Project<BufferedImage> project = QuPathGUI.getInstance().getProject();
            List<ImageSelectionItem> needsDimensions = new ArrayList<>();
            if (project != null) {
                for (ProjectImageEntry<BufferedImage> entry : project.getImageList()) {
                    try {
                        var hierarchy = entry.readHierarchy();
                        long annotationCount = hierarchy.getAnnotationObjects().stream()
                                .filter(a -> a.getPathClass() != null)
                                .count();
                        if (annotationCount == 0) continue;

                        int imgW = 0;
                        int imgH = 0;
                        try {
                            var metaOpt = entry.getServerBuilder().getMetadata();
                            if (metaOpt.isPresent()) {
                                imgW = metaOpt.get().getWidth();
                                imgH = metaOpt.get().getHeight();
                            }
                        } catch (Exception ignored) {
                            // ServerBuilder may not have cached metadata; fetch in background below.
                        }

                        ImageSelectionItem item = new ImageSelectionItem(entry, annotationCount, imgW, imgH);
                        // When image selection changes, update button state, mark classes
                        // stale, and recheck whole-image size warning
                        item.selected.addListener((obs, old, newVal) -> {
                            updateLoadClassesButtonState();
                            if (classesLoaded) {
                                markClassesStale();
                            }
                            updateWholeImageInfoLabel();
                            updateValidationSplitSpinnerState();
                            updateBasicSplitStatusLabel();
                            hudInputsChanged();
                        });
                        item.splitRole.addListener((obs, old, newVal) -> {
                            updateValidationSplitSpinnerState();
                            updateBasicSplitStatusLabel();
                            hudInputsChanged();
                            // Any manual override clears the auto-distribute
                            // highlight; auto-distribute itself runs inside
                            // its own guard so it doesn't trip this.
                            if (!inAutoDistribute) {
                                applyAutoDistributeHighlight(false);
                            }
                        });
                        imageSelectionList.getItems().add(item);
                        if (imgW == 0 || imgH == 0) {
                            needsDimensions.add(item);
                        }
                    } catch (Exception e) {
                        logger.debug("Could not read image '{}': {}", entry.getImageName(), e.getMessage());
                    }
                }
                warnIfOpenImageHasUnsavedAnnotations(project);
            }

            // Background fill-in for images whose ServerBuilder didn't expose
            // cached metadata. Runs off the FX thread so the dialog appears
            // immediately; dimensions show up in the whole-image warning as
            // soon as each server is queried.
            if (!needsDimensions.isEmpty()) {
                List<ImageSelectionItem> pending = new ArrayList<>(needsDimensions);
                Thread loader = new Thread(
                        () -> {
                            for (ImageSelectionItem item : pending) {
                                try (var server = item.entry.getServerBuilder().build()) {
                                    int w = server.getWidth();
                                    int h = server.getHeight();
                                    Platform.runLater(() -> {
                                        item.imageWidth = w;
                                        item.imageHeight = h;
                                        updateWholeImageInfoLabel();
                                    });
                                } catch (Exception e) {
                                    logger.debug(
                                            "Could not load dimensions for '{}': {}",
                                            item.entry.getImageName(),
                                            e.getMessage());
                                }
                            }
                        },
                        "dl-classifier-image-dims");
                loader.setDaemon(true);
                loader.start();
            }

            // Select All / Select None buttons
            Button selectAllImagesBtn = new Button("Select All");
            TooltipHelper.install(selectAllImagesBtn, "Select all project images for training");
            selectAllImagesBtn.setOnAction(e -> imageSelectionList.getItems().forEach(item -> item.selected.set(true)));

            Button selectNoneImagesBtn = new Button("Select None");
            TooltipHelper.install(selectNoneImagesBtn, "Deselect all project images");
            selectNoneImagesBtn.setOnAction(
                    e -> imageSelectionList.getItems().forEach(item -> item.selected.set(false)));

            autoDistributeBtn = new Button("Auto-Distribute");
            TooltipHelper.install(
                    autoDistributeBtn,
                    "Assign selected images to Training or Validation using the current\n"
                            + "split percentage. Similar images -- same dimensions, channel count,\n"
                            + "and filename prefix -- are bucketed together so related images\n"
                            + "aren't clumped on one side of the split.\n\n"
                            + "Auto-distribute runs once when the dialog opens (highlighted while\n"
                            + "active). Click again to reshuffle with a new random seed, or use the\n"
                            + "per-image Train/Val dropdowns to override individual assignments.");
            autoDistributeBtn.setOnAction(e -> autoDistributeSelectedImages());
            // Per-image Train/Val dropdowns are only rendered in advanced mode,
            // so the button that manipulates them follows the same visibility.
            autoDistributeBtn.visibleProperty().bind(advancedMode);
            autoDistributeBtn.managedProperty().bind(advancedMode);
            // Apply highlight style now -- the initial auto-distribute happens
            // shortly after image-list population, so showing the highlight
            // from the start matches the active state the user will see.
            applyAutoDistributeHighlight(true);

            // "All Both" button: assign every selected image to BOTH so the
            // model trains on every patch and validation runs on every patch.
            // Useful when the project is small enough that splitting train/val
            // strands rare classes -- the user accepts the overfitting risk
            // in exchange for using all available data. Most often paired
            // with the limited-data warning from Auto-Distribute.
            Button allBothBtn = new Button("All Both");
            TooltipHelper.install(
                    allBothBtn,
                    "Set every selected image to Both (used for both training\n"
                            + "and validation).\n\n"
                            + "Use this when there are too few images to set some aside\n"
                            + "for validation without leaving a rare class out of training.\n\n"
                            + "The model then trains on every patch, and validation checks\n"
                            + "it on regions of the same images. That is too easy a test:\n"
                            + "the validation score will look better than the model really\n"
                            + "does on images it has not seen. For an honest score, set at\n"
                            + "least one image to Validation with its dropdown.");
            allBothBtn.setOnAction(e -> assignAllSelectedToBoth());
            allBothBtn.visibleProperty().bind(advancedMode);
            allBothBtn.managedProperty().bind(advancedMode);

            // Load Classes button
            loadClassesButton = new Button("Load Classes from Selected Images");
            loadClassesButton.setStyle("-fx-font-weight: bold;");
            loadClassesButton.setMaxWidth(Double.MAX_VALUE);
            TooltipHelper.install(
                    loadClassesButton,
                    "Read annotations from the selected images and populate\n"
                            + "the class list with the union of all classes found.\n"
                            + "Also initializes channel configuration from the first image.");
            loadClassesButton.setOnAction(e -> loadClassesFromSelectedImages());

            HBox imageButtonBox = new HBox(10, selectAllImagesBtn, selectNoneImagesBtn, autoDistributeBtn, allBothBtn);

            tileEstimateLabel = new Label("Tile count will appear after 'Load Classes from Selected Images'.");
            tileEstimateLabel.setWrapText(true);
            tileEstimateLabel.setStyle(
                    "-fx-text-fill: " + ThemeColors.MUTED + "; -fx-font-size: 11px; -fx-font-style: italic;");
            // Visible from the start as a placeholder; updateTileEstimateLabel()
            // overrides with the real estimate once classes load.
            tileEstimateLabel.setVisible(true);
            tileEstimateLabel.setManaged(true);

            // Basic-mode-only summary of the auto-assigned train/val/both split.
            // The per-image Train/Val dropdowns and the Auto-Distribute /
            // All-Both buttons are advanced-only, so a basic user otherwise
            // never sees that the split was assigned for them on dialog open.
            basicSplitStatusLabel = new Label();
            basicSplitStatusLabel.setStyle("-fx-text-fill: " + ThemeColors.INFO + "; -fx-font-size: 11px;");
            basicSplitStatusLabel.setWrapText(true);
            Button basicSplitChangeBtn = new Button("Change...");
            basicSplitChangeBtn.setOnAction(e -> {
                // Flip to advanced and focus the Validation Split spinner so
                // the user lands on the percentage they came to change (W2-N3).
                advancedMode.set(true);
                if (validationSplitSpinner != null) {
                    Platform.runLater(() -> validationSplitSpinner.requestFocus());
                }
            });
            TooltipHelper.install(
                    basicSplitChangeBtn,
                    "Switch to Advanced mode to override per-image roles,\n"
                            + "re-run Auto-Distribute, change the validation split %,\n"
                            + "or use All Both.");
            HBox basicSplitBox = new HBox(8, basicSplitStatusLabel, basicSplitChangeBtn);
            basicSplitBox.setAlignment(Pos.CENTER_LEFT);
            basicSplitBox.visibleProperty().bind(advancedMode.not());
            basicSplitBox.managedProperty().bind(advancedMode.not());

            content.getChildren()
                    .addAll(
                            info,
                            imageSelectionList,
                            imageButtonBox,
                            basicSplitBox,
                            loadClassesButton,
                            tileEstimateLabel);

            // Show a message if no annotated images found
            if (imageSelectionList.getItems().isEmpty()) {
                Label noImagesLabel = new Label("No project images with classified annotations found.");
                noImagesLabel.setStyle("-fx-text-fill: " + ThemeColors.WARNING + "; -fx-font-style: italic;");
                content.getChildren().add(1, noImagesLabel);
            }

            // Initialize button state
            updateLoadClassesButtonState();

            // Run Auto-Distribute once on open so a sensible per-image train/val
            // split is in place before the user touches anything. New items
            // default to selected=true and splitRole=BOTH, so this never
            // overwrites a user choice -- it only seeds the initial state.
            // Deferred to runLater so listeners and validation-split spinner
            // are fully wired before splitRole writes fire their callbacks.
            Platform.runLater(() -> {
                if (imageSelectionList.getItems().size() >= 2) {
                    autoDistributeSelectedImages();
                }
                updateBasicSplitStatusLabel();
            });

            TitledPane pane = new TitledPane("Training Data Source", content);
            pane.setExpanded(true);
            pane.setStyle("-fx-font-weight: bold;");
            pane.setTooltip(TooltipHelper.create("Select project images and load classes for training"));
            return pane;
        }

        /**
         * Returns a lowercased grouping key for image "similarity", used to
         * avoid putting all related images on one side of the train/val split.
         * Takes the filename stem up to the first '_', '-', or ' '.
         */
        private String filenamePrefix(String imageName) {
            if (imageName == null || imageName.isEmpty()) return "";
            int dot = imageName.lastIndexOf('.');
            String stem = (dot > 0) ? imageName.substring(0, dot) : imageName;
            int cut = stem.length();
            for (char sep : new char[] {'_', '-', ' '}) {
                int idx = stem.indexOf(sep);
                if (idx > 0 && idx < cut) cut = idx;
            }
            return stem.substring(0, cut).toLowerCase(Locale.ROOT);
        }

        /**
         * Auto-Distribute button handler. Bucket selected images by
         * (dimensions, channel count, filename prefix), shuffle each bucket,
         * and assign the first {@code ceil(bucket.size * valPct)} items to
         * VAL_ONLY and the rest to TRAIN_ONLY. Unselected items are never
         * touched. If any selected item already has a non-BOTH role, a
         * confirmation dialog is shown before anything is overwritten.
         */
        /**
         * Set every selected image's split role to BOTH. Sibling of
         * {@link #autoDistributeSelectedImages} -- clears the auto-distribute
         * highlight so the user knows the split was overridden manually.
         */
        private void assignAllSelectedToBoth() {
            List<ImageSelectionItem> selected = imageSelectionList.getItems().stream()
                    .filter(item -> item.selected.get())
                    .collect(Collectors.toList());
            if (selected.isEmpty()) {
                Dialogs.showInfoNotification("All Both", "Select at least one image first.");
                return;
            }
            long nonBoth = selected.stream()
                    .filter(item -> item.splitRole.get() != SplitRole.BOTH)
                    .count();
            // Confirmation: a single click silently invalidates val IoU as a
            // generalization signal across every selected slide. Make sure
            // the user actually intends to do that.
            boolean proceed = Dialogs.showConfirmDialog(
                    "Set every selected image to Both?",
                    String.format(
                            "This will overwrite the Train/Val role of %d selected image(s)%s.\n\n"
                                    + "Validation will then check the model on the same images it trained on, "
                                    + "so the validation score will look better than the model really does "
                                    + "on images it has not seen.\n\n"
                                    + "Continue?",
                            selected.size(), nonBoth > 0 ? " (" + nonBoth + " currently train/val-only)" : ""));
            if (!proceed) return;
            inAutoDistribute = true;
            try {
                for (ImageSelectionItem item : selected) {
                    item.splitRole.set(SplitRole.BOTH);
                }
            } finally {
                inAutoDistribute = false;
            }
            applyAutoDistributeHighlight(false);
            logger.info("All {} selected images assigned to Both", selected.size());
            Dialogs.showInfoNotification(
                    "All Both",
                    String.format(
                            "%d image(s) set to Both. The validation score now checks the model on "
                                    + "images it trained on, so it will look better than the model "
                                    + "really does on images it has not seen.",
                            selected.size()));
        }

        private void autoDistributeSelectedImages() {
            List<ImageSelectionItem> selected = imageSelectionList.getItems().stream()
                    .filter(item -> item.selected.get())
                    .collect(Collectors.toList());
            if (selected.size() < 2) {
                Dialogs.showInfoNotification("Auto-Distribute", "Select at least two images before auto-distributing.");
                return;
            }
            // Guard against the splitRole listener clearing the highlight
            // while we're mid-distribution.
            inAutoDistribute = true;
            try {

                long fixedCount = selected.stream()
                        .filter(item -> item.splitRole.get() != SplitRole.BOTH)
                        .count();
                if (fixedCount > 0) {
                    boolean proceed = Dialogs.showConfirmDialog(
                            "Auto-Distribute",
                            fixedCount + " of " + selected.size() + " selected images "
                                    + "already have a fixed Train/Val role. "
                                    + "Auto-Distribute will overwrite them. Continue?");
                    if (!proceed) return;
                }

                int splitPct = (validationSplitSpinner != null)
                        ? validationSplitSpinner.getValue()
                        : DLClassifierPreferences.getValidationSplit();
                double valFraction = splitPct / 100.0;
                long seed = System.currentTimeMillis();

                // Read per-image class areas so the splitter can keep every class
                // represented on both sides. Falls back to a random split (with
                // the same singleton-pool guard) when class data can't be read --
                // e.g. an unreadable hierarchy, or no classified annotations on
                // any image -- so the button still does something sensible.
                final int strokeWidth = lineStrokeWidthSpinner.getValue();
                List<ImageClassCoverageSplitter.ImageInput<ImageSelectionItem>> inputs =
                        readClassAreasForSplit(selected, strokeWidth);

                boolean haveClassData =
                        inputs.stream().anyMatch(input -> !input.classAreas().isEmpty());

                if (haveClassData) {
                    ImageClassCoverageSplitter.SplitResult<ImageSelectionItem> result =
                            ImageClassCoverageSplitter.split(inputs, valFraction, seed);

                    // Slides carrying a "limited-data" class (fewer than
                    // LIMITED_DATA_SLIDE_FLOOR source slides in the whole
                    // project) are defaulted to BOTH instead of being
                    // routed exclusively to train or val. With only 2-3
                    // source slides, a clean train/val split sacrifices
                    // ~1/3 of the available data for that class to val,
                    // and the val signal is a single-slide noise reading
                    // anyway. BOTH lets the model see every patch and
                    // makes the user aware of the data ceiling. Val IoU
                    // for limited-data classes then reflects train-set
                    // performance -- optimistic, but more useful as a
                    // smoke test than the single-slide noise it was.
                    Set<String> limitedClasses = result.limitedDataClasses();
                    Set<ImageSelectionItem> bothSlides = new HashSet<>();
                    if (!limitedClasses.isEmpty()) {
                        for (ImageClassCoverageSplitter.ImageInput<ImageSelectionItem> input : inputs) {
                            Map<String, Double> areas = input.classAreas();
                            if (areas == null) continue;
                            for (String cls : areas.keySet()) {
                                if (limitedClasses.contains(cls)) {
                                    bothSlides.add(input.handle());
                                    break;
                                }
                            }
                        }
                    }

                    int nTrain = 0;
                    int nVal = 0;
                    int nBoth = 0;
                    for (ImageClassCoverageSplitter.ImageAssignment<ImageSelectionItem> a : result.assignments()) {
                        ImageSelectionItem item = a.handle();
                        if (bothSlides.contains(item)) {
                            item.splitRole.set(SplitRole.BOTH);
                            nBoth++;
                        } else if (a.role() == ImageClassCoverageSplitter.Role.VAL) {
                            item.splitRole.set(SplitRole.VAL_ONLY);
                            nVal++;
                        } else {
                            item.splitRole.set(SplitRole.TRAIN_ONLY);
                            nTrain++;
                        }
                    }

                    logger.info(
                            "Auto-distribute (class-aware, seed={}): {} train / {} val / {} both from {} images",
                            seed,
                            nTrain,
                            nVal,
                            nBoth,
                            selected.size());
                    surfaceCoverageWarnings(result, nBoth);
                } else {
                    logger.info(
                            "Auto-distribute (seed={}): no class data available, " + "falling back to random split",
                            seed);
                    randomSplitFallback(selected, valFraction, seed);
                }
                // The splitRole listeners installed when items were added will
                // fire updateValidationSplitSpinnerState() for us.

                // Highlight the button so the user can see the assignment came
                // from auto-distribute (vs. a manual or saved choice).
                applyAutoDistributeHighlight(true);
            } finally {
                inAutoDistribute = false;
            }
        }

        /**
         * Reads each selected image's hierarchy and accumulates effective pixel
         * coverage per class (line ROIs use {@code length * strokeWidth}, area
         * ROIs use {@code getArea()}). Uses {@code readHierarchy()} so the image
         * server isn't opened. Returns one entry per input image, with an empty
         * map for any image whose hierarchy could not be read.
         */
        private List<ImageClassCoverageSplitter.ImageInput<ImageSelectionItem>> readClassAreasForSplit(
                List<ImageSelectionItem> selected, int strokeWidth) {
            List<ImageClassCoverageSplitter.ImageInput<ImageSelectionItem>> out = new ArrayList<>(selected.size());
            for (ImageSelectionItem item : selected) {
                Map<String, Double> areas = new LinkedHashMap<>();
                try {
                    var hierarchy = item.entry.readHierarchy();
                    for (PathObject ann : hierarchy.getAnnotationObjects()) {
                        PathClass pc = ann.getPathClass();
                        if (pc == null || pc.isDerivedClass()) continue;
                        var roi = ann.getROI();
                        if (roi == null) continue;
                        double coverage = roi.isLine() ? roi.getLength() * strokeWidth : roi.getArea();
                        if (coverage <= 0) continue;
                        areas.merge(pc.getName(), coverage, Double::sum);
                    }
                } catch (Exception e) {
                    logger.debug(
                            "Could not read hierarchy for class-aware split of '{}': {}",
                            item.entry.getImageName(),
                            e.getMessage());
                }
                out.add(new ImageClassCoverageSplitter.ImageInput<>(item, areas));
            }
            return out;
        }

        /**
         * Shows a non-blocking notification for any coverage warnings emitted by
         * the splitter -- typically classes that exist in only one image and
         * therefore can't appear in both train and val.
         */
        private void surfaceCoverageWarnings(
                ImageClassCoverageSplitter.SplitResult<ImageSelectionItem> result, int nBoth) {
            if (result.warnings().isEmpty() && nBoth == 0) {
                int coverable = (int) result.coverage().values().stream()
                        .filter(cc -> cc.imagesContaining() >= 2)
                        .count();
                Dialogs.showInfoNotification(
                        "Auto-Distribute",
                        String.format(
                                "Class-aware split: %d/%d coverable classes present in both train and val.",
                                coverable, coverable));
                return;
            }
            StringBuilder msg = new StringBuilder();
            if (nBoth > 0) {
                Set<String> limited = result.limitedDataClasses();
                msg.append(String.format(
                                "%d image(s) were set to Both because they hold class(es) found on too few "
                                        + "images to split between training and validation (%s). The model "
                                        + "trains on every patch from these images, so the validation score for "
                                        + "those classes checks it on images it trained on and will look better "
                                        + "than the model really does on new images. Change an image's role "
                                        + "with its dropdown if you want a different split.",
                                nBoth, String.join(", ", limited)))
                        .append("\n\n");
            }
            if (!result.warnings().isEmpty()) {
                msg.append("Class coverage warnings:\n");
                int shown = 0;
                for (String w : result.warnings()) {
                    if (shown >= 6) {
                        msg.append("... and ")
                                .append(result.warnings().size() - shown)
                                .append(" more (see log)\n");
                        break;
                    }
                    msg.append("  - ").append(w).append('\n');
                    shown++;
                }
            }
            Dialogs.showMessageDialog("Auto-Distribute - Coverage Warnings", msg.toString());
        }

        /**
         * Used when no class data could be read for any selected image: fall
         * back to dimension-bucketed shuffling so that tile collections sharing
         * a parent scan stay grouped, with singletons pooled into one bucket so
         * a set of unique-dimensional whole slides isn't sent all to one side.
         */
        private void randomSplitFallback(List<ImageSelectionItem> selected, double valFraction, long seed) {
            int numChannels = -1;
            try {
                if (channelPanel != null && channelPanel.isValid()) {
                    numChannels = channelPanel.getChannelConfiguration().getNumChannels();
                }
            } catch (Exception ignored) {
                // channel config not loaded yet
            }
            Map<String, List<ImageSelectionItem>> buckets = new LinkedHashMap<>();
            for (ImageSelectionItem item : selected) {
                String key = item.imageWidth + "x" + item.imageHeight
                        + "|" + (numChannels > 0 ? String.valueOf(numChannels) : "?")
                        + "|" + filenamePrefix(item.entry.getImageName());
                buckets.computeIfAbsent(key, k -> new ArrayList<>()).add(item);
            }
            List<ImageSelectionItem> singletonPool = new ArrayList<>();
            Map<String, List<ImageSelectionItem>> multiBuckets = new LinkedHashMap<>();
            for (Map.Entry<String, List<ImageSelectionItem>> e : buckets.entrySet()) {
                if (e.getValue().size() == 1) singletonPool.add(e.getValue().get(0));
                else multiBuckets.put(e.getKey(), e.getValue());
            }
            if (!singletonPool.isEmpty()) {
                multiBuckets.put("singletons(" + singletonPool.size() + ")", singletonPool);
            }
            Random rng = new Random(seed);
            int nTrain = 0;
            int nVal = 0;
            for (Map.Entry<String, List<ImageSelectionItem>> e : multiBuckets.entrySet()) {
                List<ImageSelectionItem> bucket = e.getValue();
                Collections.shuffle(bucket, rng);
                // The outer guard rejects selected.size() < 2 and singletons are
                // pooled into one bucket above, so every bucket here has size >= 2.
                // Keep at least 1 train and 1 val per bucket so each group
                // contributes to both sides.
                int bucketVal = Math.max(1, Math.min(bucket.size() - 1, (int) Math.round(bucket.size() * valFraction)));
                for (int i = 0; i < bucket.size(); i++) {
                    ImageSelectionItem item = bucket.get(i);
                    if (i < bucketVal) {
                        item.splitRole.set(SplitRole.VAL_ONLY);
                        nVal++;
                    } else {
                        item.splitRole.set(SplitRole.TRAIN_ONLY);
                        nTrain++;
                    }
                }
            }
            logger.info(
                    "Auto-distribute fallback (seed={}): {} train / {} val across {} bucket(s)",
                    seed,
                    nTrain,
                    nVal,
                    multiBuckets.size());
        }

        /**
         * Rebuild the basic-mode split summary ("Validation: N train / M val / K both").
         * Hidden in advanced mode because the per-image dropdowns convey the same.
         */
        private void updateBasicSplitStatusLabel() {
            if (basicSplitStatusLabel == null || imageSelectionList == null) return;
            int trainOnly = 0;
            int valOnly = 0;
            int both = 0;
            for (ImageSelectionItem item : imageSelectionList.getItems()) {
                if (!item.selected.get()) continue;
                switch (item.splitRole.get()) {
                    case TRAIN_ONLY -> trainOnly++;
                    case VAL_ONLY -> valOnly++;
                    case BOTH -> both++;
                }
            }
            int totalSelected = trainOnly + valOnly + both;
            if (totalSelected == 0) {
                basicSplitStatusLabel.setText("No images selected.");
                return;
            }
            // Single-image case: auto-distribute didn't actually run for the
            // user (we early-return when fewer than 2 images are selected),
            // so don't claim a split was assigned (grad-student W2-N2).
            if (totalSelected == 1) {
                basicSplitStatusLabel.setText(
                        "1 image selected -- too few to split, used for both training and validation.");
                return;
            }
            // Auto-distribute already ran; basic-mode users never saw the
            // verb. Surface what the Change button does instead of leaving
            // "auto-assigned" as the only signal (grad-student W2-N1).
            int splitPct = (validationSplitSpinner != null)
                    ? validationSplitSpinner.getValue()
                    : DLClassifierPreferences.getValidationSplit();
            StringBuilder sb = new StringBuilder();
            sb.append("Auto-assigned: ")
                    .append(trainOnly)
                    .append(" train, ")
                    .append(valOnly)
                    .append(" val");
            if (both > 0) {
                sb.append(", ").append(both).append(" both");
            }
            sb.append(" (~").append(splitPct).append("% val). Click Change... to override.");
            basicSplitStatusLabel.setText(sb.toString());
        }

        /**
         * Toggle the visual highlight on the Auto-Distribute button. Highlighted
         * = "this distribution is from auto-distribute, click to reshuffle".
         * Cleared once the user makes any manual per-image role change.
         */
        private void applyAutoDistributeHighlight(boolean active) {
            if (autoDistributeBtn == null) return;
            if (active) {
                autoDistributeBtn.setStyle("-fx-background-color: " + ThemeColors.WARNING_BG + "; "
                        + "-fx-border-color: " + ThemeColors.WARNING_BORDER + "; "
                        + "-fx-border-width: 2; "
                        + "-fx-border-radius: 3; "
                        + "-fx-background-radius: 3; "
                        + "-fx-font-weight: bold;");
            } else {
                autoDistributeBtn.setStyle("");
            }
        }

        /**
         * Sync the Validation Split (%) spinner with the current per-image
         * role assignments. Three states:
         * <ul>
         *   <li>No fixed roles (all BOTH): spinner editable, observed label hidden.</li>
         *   <li>Some fixed roles, some BOTH: spinner editable, observed label shows
         *       how many images are fixed train/val.</li>
         *   <li>All selected images have fixed roles (no BOTH): spinner is disabled,
         *       shows the observed percentage, and the user's last manually-typed
         *       value is stashed so it can be restored when a BOTH image reappears.</li>
         * </ul>
         */
        private void updateValidationSplitSpinnerState() {
            if (validationSplitSpinner == null || imageSelectionList == null) return;

            int nTrain = 0;
            int nVal = 0;
            int nBoth = 0;
            for (ImageSelectionItem item : imageSelectionList.getItems()) {
                if (!item.selected.get()) continue;
                SplitRole r = item.splitRole.get();
                if (r == SplitRole.TRAIN_ONLY) nTrain++;
                else if (r == SplitRole.VAL_ONLY) nVal++;
                else nBoth++;
            }
            int fixedTotal = nTrain + nVal;

            if (allBothBadgeLabel != null) {
                // Badge visible whenever every selected slide is BOTH (and
                // there's at least one), regardless of basic/advanced mode.
                boolean allBoth = nBoth > 0 && fixedTotal == 0;
                allBothBadgeLabel.setVisible(allBoth);
                allBothBadgeLabel.setManaged(allBoth);
            }

            if (nBoth == 0 && fixedTotal >= 2) {
                // Fully-manual mode: disable spinner, show observed.
                if (lastUserValidationSplitPct == null) {
                    lastUserValidationSplitPct = validationSplitSpinner.getValue();
                }
                int observedPct = (int) Math.round(100.0 * nVal / fixedTotal);
                updatingSpinnerProgrammatically = true;
                try {
                    validationSplitSpinner.getValueFactory().setValue(observedPct);
                } finally {
                    updatingSpinnerProgrammatically = false;
                }
                validationSplitSpinner.setDisable(true);
                if (validationSplitObservedLabel != null) {
                    validationSplitObservedLabel.setText(String.format(
                            "Disabled: all selected images have fixed roles "
                                    + "(%d train / %d val = %d%%). Change a "
                                    + "dropdown to 'Both' to re-enable.",
                            nTrain, nVal, observedPct));
                }
            } else {
                // Mixed or no fixed roles: spinner editable.
                if (validationSplitSpinner.isDisable() && lastUserValidationSplitPct != null) {
                    updatingSpinnerProgrammatically = true;
                    try {
                        validationSplitSpinner.getValueFactory().setValue(lastUserValidationSplitPct);
                    } finally {
                        updatingSpinnerProgrammatically = false;
                    }
                    lastUserValidationSplitPct = null;
                }
                validationSplitSpinner.setDisable(false);
                if (validationSplitObservedLabel != null) {
                    if (fixedTotal > 0) {
                        validationSplitObservedLabel.setText(String.format(
                                "Plus %d image(s) fixed to Train, %d fixed to Val " + "from manual assignments.",
                                nTrain, nVal));
                    } else {
                        validationSplitObservedLabel.setText("");
                    }
                }
            }
        }

        private TitledPane createModelSection() {
            GridPane grid = new GridPane();
            grid.setHgap(10);
            grid.setVgap(8);
            grid.setPadding(new Insets(10));

            ColumnConstraints labelCol = new ColumnConstraints();
            labelCol.setMinWidth(180);
            labelCol.setPrefWidth(210);
            ColumnConstraints fieldCol = new ColumnConstraints();
            fieldCol.setHgrow(Priority.ALWAYS);
            grid.getColumnConstraints().addAll(labelCol, fieldCol);

            int row = 0;

            // Architecture selection
            List<String> architectures = architectureChoices(DLClassifierPreferences.isPretrainedArchitecturesOnly());
            architectureCombo = new ComboBox<>(FXCollections.observableArrayList(architectures));
            architectureCombo.setMaxWidth(Double.MAX_VALUE);
            // Restore last used architecture from preferences, falling back to first in list
            String savedArchitecture = DLClassifierPreferences.getLastArchitecture();
            if (architectures.contains(savedArchitecture)) {
                architectureCombo.setValue(savedArchitecture);
            } else {
                architectureCombo.setValue(architectures.isEmpty() ? "unet" : architectures.get(0));
            }
            Label archLabel = new Label("Architecture:");
            TooltipHelper.installWithLink(
                    "Segmentation architecture:\n\n" + "UNet: Encoder-decoder with skip connections.\n"
                            + "  Best general-purpose choice. Good default for most tasks.\n\n"
                            + "Tiny UNet: Minimal UNet, no pretrained weights.\n"
                            + "  Fast experiments, any channel count, low VRAM.\n\n"
                            + "Fast Pretrained: UNet with mobile encoders.\n"
                            + "  Quick training with lightweight ImageNet weights.\n\n"
                            + "MuViT (Transformer): Multi-resolution Vision Transformer.\n"
                            + "  Multi-scale fusion. Supports MAE pretraining.\n\n"
                            + "Custom ONNX: Import externally trained models.\n"
                            + "  Inference only. UNTESTED -- expect rough edges.\n\n"
                            + "Click '?' for detailed guide with references.",
                    "https://arxiv.org/abs/1505.04597",
                    archLabel,
                    architectureCombo);
            architectureCombo.valueProperty().addListener((obs, old, newVal) -> {
                updateBackboneOptions(newVal);
                // What counts as "from scratch" depends on the architecture.
                updateEpochAdvisory();
            });

            Button archHelpBtn = new Button("?");
            archHelpBtn.setStyle("-fx-font-size: 10; -fx-padding: 1 6 1 6; -fx-min-width: 22;");
            archHelpBtn.setTooltip(new Tooltip("Model architecture guide"));
            archHelpBtn.setOnAction(e -> showArchitectureGuide());

            // Architecture row: hidden in basic mode (fixed to unet)
            archLabel.visibleProperty().bind(advancedMode);
            archLabel.managedProperty().bind(advancedMode);
            architectureCombo.visibleProperty().bind(advancedMode);
            architectureCombo.managedProperty().bind(advancedMode);
            archHelpBtn.visibleProperty().bind(advancedMode);
            archHelpBtn.managedProperty().bind(advancedMode);
            grid.add(archLabel, 0, row);
            grid.add(architectureCombo, 1, row);
            grid.add(archHelpBtn, 2, row);
            row++;

            // "Small and fast" and "starts from pretrained weights" are easy to
            // confuse in a list of names, and picking a scratch-only
            // architecture without enough labelled tiles is the expensive
            // mistake. This hides that whole class rather than explaining it.
            pretrainedOnlyCheck = new CheckBox("Only architectures with pretrained weights");
            pretrainedOnlyCheck.setSelected(DLClassifierPreferences.isPretrainedArchitecturesOnly());
            TooltipHelper.install(
                    pretrainedOnlyCheck,
                    "Hides architectures that always train from scratch.\n\n"
                            + "A pretrained architecture starts from weights learned on a large\n"
                            + "image set, so it reaches usable quality from far fewer labeled\n"
                            + "tiles. Scratch-only architectures can still win on fluorescence or\n"
                            + "multi-channel data, where those weights do not transfer.");
            pretrainedOnlyCheck
                    .selectedProperty()
                    .addListener((obs, was, now) -> applyPretrainedArchitectureFilter(now));
            grid.add(pretrainedOnlyCheck, 1, row);
            pretrainedOnlyCheck.visibleProperty().bind(advancedMode);
            pretrainedOnlyCheck.managedProperty().bind(advancedMode);
            row++;

            // Backbone selection
            backboneCombo = new ComboBox<>();
            backboneCombo.setMaxWidth(Double.MAX_VALUE);
            // Tooltip installed after backboneLabel is created below
            updateBackboneOptions(architectureCombo.getValue());

            // When architecture or backbone changes, invalidate pretrained weight loading
            // if the new selection doesn't match the source model
            architectureCombo.valueProperty().addListener((obs, old, newVal) -> validatePretrainedModelCompatibility());
            backboneCombo.valueProperty().addListener((obs, old, newVal) -> validatePretrainedModelCompatibility());
            backboneCombo.valueProperty().addListener((obs, old, newVal) -> updateLayerFreezePanel());

            // In basic mode the dropdown shows Small/Medium/Large -- the row
            // label should match that vocabulary, not the advanced-mode
            // "encoder/backbone" jargon (grad-student W2-N4).
            backboneLabel = new Label();
            backboneLabel
                    .textProperty()
                    .bind(javafx.beans.binding.Bindings.when(advancedMode)
                            .then("Encoder:")
                            .otherwise("Model size:"));
            TooltipHelper.installWithLink(
                    "Encoder (backbone) that extracts image features.\n"
                            + "Options depend on the selected architecture.\n\n"
                            + "--- UNet: Standard (ImageNet) ---\n"
                            + "resnet34: Best default. Good balance of speed and accuracy.\n"
                            + "resnet50: More capacity for larger datasets.\n"
                            + "efficientnet-b0: Lightweight, fast inference.\n"
                            + "mobilenet_v2: Fastest inference, smallest model.\n\n"
                            + "--- UNet: Histology-pretrained ---\n"
                            + "Lunit, Kather100K, TCGA-BRCA: Trained on H&E tissue\n"
                            + "at 20x. Best for H&E brightfield. ~100MB download.\n\n"
                            + "--- UNet: Foundation Models ---\n"
                            + "H-optimus-0, Virchow, Hibou, Midnight, DINOv2:\n"
                            + "Large-scale models (86M-1.1B params). ~200MB-2GB download.\n"
                            + "Gated models need HF_TOKEN env var.\n\n"
                            + "--- Tiny UNet ---\n"
                            + "Size presets (Nano/Tiny/Compact/Small). No pretrained\n"
                            + "weights -- trains from scratch, any channel count.\n\n"
                            + "--- Fast Pretrained ---\n"
                            + "EfficientNet-Lite0 or MobileNetV3-Small. Lightweight\n"
                            + "ImageNet encoders for fast training.\n\n"
                            + "Click '?' on the Architecture row for a detailed guide.",
                    "https://github.com/uw-loci/qupath-extension-dl-pixel-classifier/blob/main/docs/BEST_PRACTICES.md#backbone-selection",
                    backboneLabel,
                    backboneCombo);
            // The basic view shows model sizes, not encoders, so its tooltip
            // must not list encoder families the user cannot pick there.
            Tooltip backboneTip = backboneLabel.getTooltip();
            String advancedBackboneTip = backboneTip.getText();
            String basicBackboneTip = "Fast: a tiny network for simple, obvious classes\n"
                    + "(background / tissue / artifact).\n"
                    + "Small, Medium, Large: the same network at growing size.\n"
                    + "Bigger can learn more, but needs more annotations, more time\n"
                    + "and more GPU memory. Medium is a good start.";
            backboneTip
                    .textProperty()
                    .bind(javafx.beans.binding.Bindings.when(advancedMode)
                            .then(advancedBackboneTip)
                            .otherwise(basicBackboneTip));
            grid.add(backboneLabel, 0, row);
            grid.add(backboneCombo, 1, row);
            row++;

            // Basic mode guidance (hidden in advanced)
            Label basicModelHint = new Label("Fast: tiny network for simple, obvious classes "
                    + "(background/tissue/artifact). Auto-uses a pretrained encoder for RGB images "
                    + "or a small from-scratch net for multi-channel data.\n"
                    + "Small: Fast training, low VRAM. Good general starting point.\n"
                    + "Medium: Best balance of speed and accuracy (recommended).\n"
                    + "Large: Most capacity, needs more data and VRAM.");
            basicModelHint.setWrapText(true);
            basicModelHint.setStyle("-fx-text-fill: " + ThemeColors.MUTED + "; -fx-font-size: 11px;");
            basicModelHint.visibleProperty().bind(advancedMode.not());
            basicModelHint.managedProperty().bind(advancedMode.not());
            grid.add(basicModelHint, 0, row, 2, 1);

            // Help button for basic mode (hidden in advanced)
            Button basicHelpBtn = new Button("?");
            basicHelpBtn.setStyle("-fx-font-size: 10; -fx-padding: 1 6 1 6; -fx-min-width: 22;");
            basicHelpBtn.setTooltip(new Tooltip("Learn about model sizes"));
            basicHelpBtn.setOnAction(e -> showBasicArchitectureGuide());
            basicHelpBtn.visibleProperty().bind(advancedMode.not());
            basicHelpBtn.managedProperty().bind(advancedMode.not());
            grid.add(basicHelpBtn, 2, row);

            // Dynamic handler-specific UI (e.g., MuViT transformer parameters)
            handlerUIContainer = new javafx.scene.layout.VBox();
            handlerUIContainer.visibleProperty().bind(advancedMode);
            handlerUIContainer.managedProperty().bind(advancedMode);
            architectureCombo.valueProperty().addListener((obs, old, newVal) -> {
                updateHandlerUI(newVal);
                updateSectionsForArchitecture(newVal);
            });
            updateHandlerUI(architectureCombo.getValue());

            // In basic mode, force unet architecture and re-filter backbone options
            advancedMode.addListener((obs, old, isAdv) -> {
                if (!isAdv && !"unet".equals(architectureCombo.getValue())) {
                    String oldArch = architectureCombo.getValue();
                    // Setting the value triggers the combo's listener which calls updateBackboneOptions
                    architectureCombo.setValue("unet");
                    showTemporaryNotification(String.format(
                            "Architecture changed from %s to UNet (basic mode only supports UNet).", oldArch));
                } else {
                    updateBackboneOptions(architectureCombo.getValue());
                }
            });

            javafx.scene.layout.VBox modelContent = new javafx.scene.layout.VBox(5, grid, handlerUIContainer);
            TitledPane pane = new TitledPane("Model Architecture", modelContent);
            pane.setExpanded(true);
            pane.setStyle("-fx-font-weight: bold;");
            TooltipHelper.install(
                    pane,
                    "Pick a model size. The basic view offers Fast (a tiny network\n"
                            + "for simple tasks) and Small, Medium, Large (ResNet18/34/50).\n"
                            + "Show All Settings lists every architecture and encoder.");
            return pane;
        }

        /**
         * Builds a TrainingConfig from the current dialog state.
         * Used by both buildResult() and copyTrainingScript() to avoid duplication.
         */
        /**
         * Shows or hides the from-scratch epoch advisory.
         * <p>
         * Advice only. Nothing here changes the configuration -- the Epochs
         * spinner is always what trains. The thresholds are the same constants
         * that used to be enforced as floors.
         */
        private void updateEpochAdvisory() {
            if (epochAdvisoryLabel == null || epochsSpinner == null) {
                return;
            }
            boolean show = false;
            String text = "";
            try {
                // Ask the config that would actually be built, so the advisory
                // cannot disagree with the run about what "from scratch" means
                // -- the basic-mode Fast preset resolves to different networks
                // by channel count.
                TrainingConfig preview = buildTrainingConfig();
                boolean fromScratch = "tiny-unet".equals(preview.getModelType()) || !preview.isUsePretrainedWeights();
                int epochs = epochsSpinner.getValue();
                if (fromScratch && epochs < FROM_SCRATCH_MIN_EPOCHS) {
                    show = true;
                    text = String.format(
                            "This model trains from scratch, which usually needs %d or more epochs "
                                    + "to converge. %d may underfit. Training will use %d.",
                            FROM_SCRATCH_MIN_EPOCHS, epochs, epochs);
                }
            } catch (Exception e) {
                // An incomplete dialog cannot be previewed yet. Say nothing
                // rather than guess.
                logger.debug("Could not evaluate the epoch advisory: {}", e.getMessage());
            }
            epochAdvisoryLabel.setText(text);
            epochAdvisoryLabel.setVisible(show);
            epochAdvisoryLabel.setManaged(show);
        }

        private TrainingConfig buildTrainingConfig() {
            ClassifierHandler.WeightInitStrategy strategy = getSelectedWeightInitStrategy();
            if (strategy == null) {
                strategy = ClassifierHandler.WeightInitStrategy.SCRATCH;
            }

            boolean usePretrained = (strategy == ClassifierHandler.WeightInitStrategy.BACKBONE_PRETRAINED);
            String pretrainedPath = null;
            List<String> frozenLayers = new ArrayList<>();

            switch (strategy) {
                case BACKBONE_PRETRAINED:
                    if (layerFreezePanel != null) {
                        frozenLayers = layerFreezePanel.getFrozenLayerNames();
                    }
                    break;
                case MAE_ENCODER:
                    String maePath = maeEncoderPathField.getText();
                    if (maePath != null && !maePath.isEmpty()) {
                        pretrainedPath = maePath;
                    }
                    // Treat an MAE-pretrained encoder as "pretrained" so the Python
                    // optimizer setup applies discriminative LRs (encoder gets
                    // 0.1x lr, head gets full lr). Without this, AdamW trains every
                    // parameter at the same aggressive supervised LR and the MAE
                    // features are destroyed in a handful of epochs -- the classic
                    // "fine-tuning catastrophic forgetting" failure.
                    usePretrained = true;
                    break;
                case SSL_ENCODER:
                    String sslPath = sslEncoderPathField.getText();
                    if (sslPath != null && !sslPath.isEmpty()) {
                        pretrainedPath = sslPath;
                    }
                    // Same discriminative LR reasoning as MAE_ENCODER above.
                    usePretrained = true;
                    break;
                case CONTINUE_TRAINING:
                    pretrainedPath = pretrainedModelPtPath;
                    // Continue training should use discriminative LRs (encoder gets
                    // lower LR to preserve learned features, decoder/head get full LR
                    // to adapt to new/changed annotations). Also apply frozen layers
                    // if the user selected any.
                    usePretrained = true;
                    if (layerFreezePanel != null) {
                        frozenLayers = layerFreezePanel.getFrozenLayerNames();
                    }
                    break;
                default:
                    break;
            }

            // Basic-mode "Fast (simple tasks)" preset: translate the sentinel tier into a concrete
            // small network chosen by channel count. 3-channel (RGB) -> Fast Pretrained (pretrained
            // mobile encoder); 1-7 channels -> Tiny UNet (from scratch). Both small nets cap at 7
            // channels, so anything outside that falls back to the standard Small UNet (resnet18).
            String effectiveType = architectureCombo.getValue();
            String effectiveBackbone = backboneCombo.getValue();
            boolean effectiveUsePretrained = usePretrained;
            if (!advancedMode.get() && BASIC_FAST_PRESET.equals(effectiveBackbone)) {
                int numCh = (channelPanel != null && channelPanel.isValid())
                        ? channelPanel.getChannelConfiguration().getNumChannels()
                        : 0;
                if (numCh == 3) {
                    effectiveType = "fast-pretrained";
                    effectiveBackbone = "timm-tf_efficientnet_lite0";
                    effectiveUsePretrained = true;
                } else if (numCh >= 1 && numCh <= 7) {
                    effectiveType = "tiny-unet";
                    effectiveBackbone = "tiny-16x4";
                    effectiveUsePretrained = false;
                } else {
                    // >7 channels (or unknown): the small nets cap at 7 channels.
                    effectiveType = "unet";
                    effectiveBackbone = "resnet18";
                    effectiveUsePretrained = true;
                }
            }

            // The number on screen is the number that runs.
            //
            // These used to be raised to from-scratch floors whenever a flag
            // said the user had not "edited" them. That flag could not tell an
            // accepted default from a deliberate choice, so it was wrong in
            // both directions: leaving Epochs at its default of 10 silently
            // trained 100, and setting it to 80 on purpose still trained 100
            // because re-selecting a value a Spinner already holds fires no
            // change event. The advice offered to escape it -- "edit the value
            // to keep it" -- was impossible when the value was already right.
            //
            // FROM_SCRATCH_MIN_EPOCHS / _PATIENCE survive as the thresholds for
            // the advisory shown beneath the Epochs spinner. They recommend;
            // they no longer override.
            int effectiveEpochs = epochsSpinner.getValue();
            int effectivePatience = earlyStoppingPatienceSpinner != null ? earlyStoppingPatienceSpinner.getValue() : 15;

            return TrainingConfig.builder()
                    .classifierType(effectiveType)
                    .backbone(effectiveBackbone)
                    .epochs(effectiveEpochs)
                    .batchSize(batchSizeSpinner.getValue())
                    .learningRate(learningRateSpinner.getValue())
                    .weightDecay(weightDecaySpinner.getValue())
                    .discriminativeLrRatio(discriminativeLrSpinner.getValue())
                    .seed(seedSpinner.getValue() == 0 ? null : seedSpinner.getValue())
                    .validationSplit(validationSplitSpinner.getValue() / 100.0)
                    .tileSize(tileSizeSpinner.getValue())
                    .trainingPixelSizeMicrons(nativePixelSizeMicrons)
                    // overlapSpinner is a percentage (0-50); TrainingConfig.overlap
                    // is in output-resolution tile pixels (stride = tileSize - overlap).
                    // Convert here so "10%" means 10% of the tile, not 10 pixels.
                    .overlap((int) Math.round(tileSizeSpinner.getValue() * overlapSpinner.getValue() / 100.0))
                    .downsample(parseDownsample(downsampleCombo.getValue()))
                    .contextScale(parseContextScale(contextScaleCombo.getValue()))
                    .augmentation(buildAugmentationConfig())
                    .augmentationParams(AdvancedAugmentationDialog.buildParamsFromPreferences())
                    .intensityAugMode(mapIntensityModeFromDisplay(intensityAugCombo.getValue()))
                    .usePretrainedWeights(effectiveUsePretrained)
                    .frozenLayers(frozenLayers)
                    .lineStrokeWidth(lineStrokeWidthSpinner.getValue())
                    .minAnnotationCoverage(minAnnotationCoveragePctSpinner.getValue() / 100.0)
                    .minTileLabelFraction(minTileLabelFractionPctSpinner.getValue() / 100.0)
                    .classWeightMultipliers(getClassWeightMultipliers())
                    .schedulerType(mapSchedulerFromDisplay(schedulerCombo.getValue()))
                    .lossFunction(mapLossFunctionFromDisplay(lossFunctionCombo.getValue()))
                    .focalGamma(focalGammaSpinner.getValue())
                    .boundarySigma(boundarySigmaSpinner.getValue())
                    .boundaryWMin(boundaryWMinSpinner.getValue())
                    .hasPerImageSplitRoles(computeHasPerImageSplitRoles())
                    .ohemHardRatio(ohemSpinner.getValue() / 100.0)
                    .ohemHardRatioStart(ohemStartSpinner.getValue() / 100.0)
                    .ohemSchedule(ohemStartSpinner.getValue() > ohemSpinner.getValue() ? "anneal" : "fixed")
                    .ohemAdaptiveFloor(ohemAdaptiveFloorCheck.isSelected())
                    .inMemoryDataset(
                            inMemoryDatasetCombo != null && inMemoryDatasetCombo.getValue() != null
                                    ? inMemoryDatasetCombo.getValue()
                                    : DLClassifierPreferences.getDefaultInMemoryDataset())
                    .dataLoaderWorkers(
                            dataLoaderWorkersSpinner != null
                                    ? dataLoaderWorkersSpinner.getValue()
                                    : DLClassifierPreferences.getDefaultDataLoaderWorkers())
                    .earlyStoppingMetric(currentEarlyStoppingMetricValue())
                    .earlyStoppingPatience(effectivePatience)
                    .marginalStopEnabled(marginalStopCheckBox != null && marginalStopCheckBox.isSelected())
                    .marginalStopMinImprovement(
                            marginalStopMinImprovementSpinner != null
                                    ? marginalStopMinImprovementSpinner.getValue()
                                    : 0.01)
                    .marginalStopWindow(marginalStopWindowSpinner != null ? marginalStopWindowSpinner.getValue() : 20)
                    .mixedPrecision(mixedPrecisionCheck.isSelected())
                    .fusedOptimizer(fusedOptimizerCheck != null ? fusedOptimizerCheck.isSelected() : true)
                    .useLrFinder(useLrFinderCheck != null ? useLrFinderCheck.isSelected() : true)
                    .gpuAugmentation(gpuAugmentationCheck != null && gpuAugmentationCheck.isSelected())
                    .useTorchCompile(useTorchCompileCheck != null && useTorchCompileCheck.isSelected())
                    .gradientAccumulationSteps(gradientAccumulationSpinner.getValue())
                    .progressiveResize(progressiveResizeCheck.isSelected())
                    .focusClass(mapFocusClassFromDisplay(focusClassCombo.getValue()))
                    .focusClassMinIoU(focusClassMinIoUSpinner.getValue())
                    .pretrainedModelPath(pretrainedPath)
                    .wholeImage(wholeImageCheck.isSelected())
                    .handlerParameters(currentHandlerUI != null ? currentHandlerUI.getParameters() : Map.of())
                    .build();
        }

        /**
         * @return true iff at least one selected image has an explicit
         *     TRAIN_ONLY or VAL_ONLY role. Used by
         *     TileOverlapSplitWatcher to detect the overlap+leakage
         *     situation (only per-image roles prevent leakage).
         */
        private boolean computeHasPerImageSplitRoles() {
            if (imageSelectionList == null) return false;
            for (ImageSelectionItem item : imageSelectionList.getItems()) {
                if (!item.selected.get()) continue;
                SplitRole role = item.splitRole.get();
                if (role == SplitRole.TRAIN_ONLY || role == SplitRole.VAL_ONLY) {
                    return true;
                }
            }
            return false;
        }

        /**
         * Extracts class weight multipliers from the class list view.
         */
        /**
         * Apply any pending class-weight multipliers (parsed from a loaded
         * model's training settings) to the current class list. No-ops if
         * the class list is empty -- the Load Classes flow re-calls this
         * after populating ClassItems. Clears the buffer when applied so a
         * later Load Classes click doesn't silently re-stamp old values.
         */
        private void applyPendingClassWeightMultipliers() {
            if (classListView == null || pendingClassWeightMultipliers.isEmpty()) return;
            if (classListView.getItems().isEmpty()) return;
            int applied = 0;
            for (ClassItem item : classListView.getItems()) {
                Double m = pendingClassWeightMultipliers.get(item.name());
                if (m != null) {
                    item.weightMultiplier().set(m);
                    applied++;
                }
            }
            if (applied > 0) {
                logger.info(
                        "Restored {} class-weight multiplier(s) from loaded model: {}",
                        applied,
                        pendingClassWeightMultipliers);
            }
            pendingClassWeightMultipliers.clear();
        }

        private Map<String, Double> getClassWeightMultipliers() {
            Map<String, Double> multipliers = new LinkedHashMap<>();
            for (ClassItem item : classListView.getItems()) {
                if (item.selected().get()) {
                    double multiplier = item.weightMultiplier().get();
                    if (multiplier != 1.0) {
                        multipliers.put(item.name(), multiplier);
                    }
                }
            }
            return multipliers;
        }

        /**
         * Updates the LR info label based on the selected scheduler.
         * When OneCycleLR is selected, warns that the LR finder will
         * override the user's learning rate.
         */
        private void updateLrInfoLabel() {
            if (lrInfoLabel == null || schedulerCombo == null) return;
            String sched = schedulerCombo.getValue();
            if ("One Cycle".equals(sched)) {
                lrInfoLabel.setText("OneCycleLR: LR Finder will auto-adjust peak lr "
                        + "(capped at 10x this value). This value sets the "
                        + "base for discriminative LR ratios.");
                lrInfoLabel.setStyle("-fx-text-fill: " + ThemeColors.WARNING_ON_BG + "; -fx-font-size: 0.85em; "
                        + "-fx-background-color: " + ThemeColors.WARNING_BG + "; -fx-padding: 4 6; "
                        + "-fx-background-radius: 3;");
            } else if ("None".equals(sched)) {
                lrInfoLabel.setText("Constant lr throughout training.");
                lrInfoLabel.setStyle("-fx-text-fill: " + ThemeColors.MUTED + "; -fx-font-size: 0.85em;");
            } else {
                lrInfoLabel.setText("Starting lr -- scheduler adjusts during training.");
                lrInfoLabel.setStyle("-fx-text-fill: " + ThemeColors.MUTED + "; -fx-font-size: 0.85em;");
            }
            // Visibility controlled by advancedMode binding -- do not set here
        }

        private void updateEffectiveLrLabel() {
            if (effectiveLrLabel == null || learningRateSpinner == null || discriminativeLrSpinner == null) return;

            ClassifierHandler.WeightInitStrategy strategy = getSelectedWeightInitStrategy();
            boolean isPretrained = strategy != null && strategy != ClassifierHandler.WeightInitStrategy.SCRATCH;

            if (!isPretrained) {
                effectiveLrLabel.setText("");
                return;
            }

            double lr = learningRateSpinner.getValue();
            double ratio = discriminativeLrSpinner.getValue();
            double encoderLr = lr * ratio;

            String text = String.format("Encoder: %.6f | Decoder: %.6f | Head: %.6f", encoderLr, lr, lr);

            if (schedulerCombo != null && "One Cycle".equals(schedulerCombo.getValue())) {
                text += " (peak LRs auto-found by LR finder)";
            }

            effectiveLrLabel.setText(text);
        }

        private void updateBackboneInfoText(String backbone, Label backboneInfo) {
            if (backbone == null || backboneInfo == null) return;

            // Basic mode: simplified language for non-ML users
            // One name in every mode: the encoder's own weights are "provided", whatever
            // they were trained on, and the line beneath says what that is. The name used
            // to switch between "histology" and "pretrained backbone" and guessed wrong.
            if (!advancedMode.get()) {
                backbonePretrainedRadio.setText(
                        ClassifierHandler.WeightInitStrategy.BACKBONE_PRETRAINED.getDisplayName() + " (recommended)");
                if (BASIC_FAST_PRESET.equals(backbone)) {
                    // Fast becomes Tiny UNet, trained from scratch, on any image that is not RGB
                    // (see the Fast preset in buildTrainingConfig), whatever this radio says.
                    backboneInfo.setText("Fast starts from small pretrained weights on RGB images only. "
                            + "On other images with up to 7 channels it trains a small network from "
                            + "scratch, because no pretrained weights exist for it, so it needs more "
                            + "annotations than Small or Medium.");
                    return;
                }
                backboneInfo.setText("The model starts from weights already trained on a large set of images, "
                        + "and training adapts them to your annotations, so it needs far less of your data.");
                return;
            }
            backbonePretrainedRadio.setText(ClassifierHandler.WeightInitStrategy.BACKBONE_PRETRAINED.getDisplayName());

            if (isFoundationModel(backbone)) {
                backboneInfo.setText("Starts from a foundation model's weights (downloaded on first use from "
                        + "HuggingFace) and trains them further on your annotations. Some of these models need "
                        + "an HF_TOKEN environment variable. Integration inspired by LazySlide (Zheng et al. "
                        + "2026, Nature Methods).");
            } else if (UNetHandler.isHistologyBackbone(backbone)) {
                backboneInfo.setText("Starts from weights trained on H&E tissue patches at 20x (3-channel RGB) "
                        + "and trains them further on your annotations. Best for H&E brightfield; for "
                        + "fluorescence or multi-channel images, pick an ImageNet encoder instead. About 100 MB "
                        + "to download the first time.");
            } else {
                backboneInfo.setText("Starts from ImageNet weights (learned from about a million everyday "
                        + "photos) and trains them further on your annotations. This is the usual way to "
                        + "train from pretrained weights, and it works for most images, including fluorescence "
                        + "and multi-channel. The freezing options below set how much of the ImageNet weights "
                        + "to keep unchanged.");
            }
        }

        /**
         * Effective early-stopping metric for the backend: "disabled" when the
         * enable checkbox is off, otherwise the metric the user picked.
         */
        private String currentEarlyStoppingMetricValue() {
            if (earlyStoppingEnabledCheck != null && !earlyStoppingEnabledCheck.isSelected()) {
                return "disabled";
            }
            return earlyStoppingMetricCombo != null
                    ? mapEarlyStoppingMetricFromDisplay(earlyStoppingMetricCombo.getValue())
                    : "mean_iou";
        }

        private void updateEarlyStoppingStatusLabel() {
            if (earlyStoppingStatusLabel == null) return;
            String metric = currentEarlyStoppingMetricValue();
            if ("disabled".equals(metric)) {
                earlyStoppingStatusLabel.setText("Early stopping disabled (will train all configured epochs)");
                return;
            }
            int patience = earlyStoppingPatienceSpinner != null ? earlyStoppingPatienceSpinner.getValue() : 15;
            String metricDisplay = "mean_iou".equals(metric) ? "Mean IoU" : "Validation Loss";
            earlyStoppingStatusLabel.setText(
                    String.format("Early stopping enabled (patience: %d, metric: %s)", patience, metricDisplay));
        }

        private void updateLayerFreezeInfoLabel(ClassifierHandler.WeightInitStrategy selected) {
            if (layerFreezeInfoLabel == null) return;
            if (selected == ClassifierHandler.WeightInitStrategy.CONTINUE_TRAINING) {
                // Strong warning: changing freeze settings here can either help the
                // model adapt to a new data distribution or destroy features that
                // took the original training run to learn. Spell out both directions.
                layerFreezeInfoLabel.setStyle("-fx-text-fill: " + ThemeColors.WARNING_ON_BG + "; "
                        + "-fx-background-color: " + ThemeColors.WARNING_BG + "; -fx-padding: 6 8; "
                        + "-fx-background-radius: 3; -fx-font-size: 11px;");
                layerFreezeInfoLabel.setText("Continuing training inherits the freeze list from the loaded "
                        + "model. Changing it has real consequences:\n"
                        + "  - UNFREEZING early encoder layers (conv1, layer1, layer2) "
                        + "lets the model adapt low-level features (color, scale, "
                        + "texture) to a new data distribution, but with too high a "
                        + "learning rate it can wash out features the original run "
                        + "learned. Pair with a low encoder LR (discriminative LRs).\n"
                        + "  - FREEZING more layers preserves the existing model but "
                        + "prevents it from learning anything new in those layers -- "
                        + "useful only if your new data is very similar to the "
                        + "original training set.\n"
                        + "If your new data comes from a different microscope, "
                        + "stain, or downsample, prefer unfreezing the encoder.");
            } else if (selected == ClassifierHandler.WeightInitStrategy.BACKBONE_PRETRAINED) {
                layerFreezeInfoLabel.setStyle("-fx-text-fill: " + ThemeColors.MUTED + "; -fx-font-size: 11px;");
                layerFreezeInfoLabel.setText("Freezing early encoder layers preserves ImageNet/MAE features "
                        + "and trains faster, but limits how much the model can adapt "
                        + "to your data. Unfreeze more layers if your images differ "
                        + "strongly from the pretrained domain.");
            } else {
                layerFreezeInfoLabel.setText("");
            }
        }

        private void updateLayerFreezePanel() {
            if (layerFreezePanel == null) return;
            ClassifierHandler.WeightInitStrategy strat = getSelectedWeightInitStrategy();
            if (strat != ClassifierHandler.WeightInitStrategy.BACKBONE_PRETRAINED
                    && strat != ClassifierHandler.WeightInitStrategy.CONTINUE_TRAINING) {
                return;
            }

            String architecture = architectureCombo.getValue();
            String encoder = backboneCombo.getValue();

            // The Fast tier sentinel is not a real encoder; skip the per-layer load.
            if (BASIC_FAST_PRESET.equals(encoder)) return;

            if (architecture != null && encoder != null && channelPanel != null) {
                // Guard: channel panel may not have channels selected yet during init
                if (!channelPanel.isValid()) return;

                try {
                    int numChannels = channelPanel.getChannelConfiguration().getNumChannels();
                    int numClasses = (int) classListView.getItems().stream()
                            .filter(item -> item.selected().get())
                            .count();
                    if (numClasses < 2) numClasses = 2;

                    // Load layers asynchronously to avoid blocking the FX thread on HTTP call
                    final int ch = numChannels;
                    final int cls = numClasses;
                    final int ctxScale =
                            contextScaleCombo != null ? parseContextScale(contextScaleCombo.getValue()) : 1;
                    CompletableFuture.runAsync(() -> {
                        layerFreezePanel.loadLayers(architecture, encoder, ch, cls, ctxScale);
                    });
                } catch (Exception e) {
                    logger.warn("Could not update layer freeze panel: {}", e.getMessage());
                }
            }
        }

        /**
         * Standard two-column GridPane used by every training-related section
         * (label column ~210px, field column grows). 210px accommodates the
         * longest labels in use ("Min Annotation Coverage (%):",
         * "Min Tile Label Fraction (%):", "Gradient Accumulation:",
         * "Validation Split (%):", "Early Stop Patience:") without truncation
         * at default fonts. Earlier value was 150px which silently cut these
         * off as "Min Annotation COvera..." regardless of dialog width.
         */
        private GridPane newParamGrid() {
            GridPane grid = new GridPane();
            grid.setHgap(10);
            grid.setVgap(8);
            grid.setPadding(new Insets(10));
            ColumnConstraints labelCol = new ColumnConstraints();
            labelCol.setMinWidth(180);
            labelCol.setPrefWidth(210);
            ColumnConstraints fieldCol = new ColumnConstraints();
            fieldCol.setHgrow(Priority.ALWAYS);
            grid.getColumnConstraints().addAll(labelCol, fieldCol);
            return grid;
        }

        private TitledPane createDurationSection() {
            GridPane grid = newParamGrid();
            int row = 0;

            // Epochs
            epochsSpinner = new Spinner<>(1, 1000, DLClassifierPreferences.getDefaultEpochs(), 10);
            epochsSpinner.setEditable(true);
            epochsSpinner.setPrefWidth(100);

            Label epochsLabel = new Label("Epochs:");
            TooltipHelper.install(
                    "Number of complete passes through the training data.\n"
                            + "More epochs let the model learn more, but too many can make it\n"
                            + "memorize your training tiles instead of learning the classes.\n\n"
                            + "Typical range: 50-200 for small datasets, 20-100 for large.\n"
                            + "Early stopping will halt training automatically if the model\n"
                            + "stops improving, so it is safe to set a high value.",
                    epochsLabel,
                    epochsSpinner);

            grid.add(epochsLabel, 0, row);
            grid.add(epochsSpinner, 1, row);
            row++;

            // Epochs hint (basic mode only)
            Label epochsHint = new Label("Training passes over all data. Early stopping halts if no improvement.");
            epochsHint.setWrapText(true);
            epochsHint.setStyle("-fx-text-fill: " + ThemeColors.MUTED + "; -fx-font-size: 11px;");
            epochsHint.visibleProperty().bind(advancedMode.not());
            epochsHint.managedProperty().bind(advancedMode.not());
            // Reactive hint: text flips based on whether ES is enabled. Wired
            // up below where earlyStoppingEnabledCheck is constructed.
            this.epochsHintLabel = epochsHint;
            grid.add(epochsHint, 0, row, 2, 1);
            row++;

            // From-scratch epoch advisory. Visible in BOTH modes -- an advanced
            // user who deliberately sets 80 should still see why 100 is the
            // usual recommendation, and is equally free to ignore it.
            epochAdvisoryLabel = new Label();
            epochAdvisoryLabel.setWrapText(true);
            epochAdvisoryLabel.setStyle("-fx-text-fill: " + ThemeColors.WARNING + "; -fx-font-size: 11px;");
            epochAdvisoryLabel.setVisible(false);
            epochAdvisoryLabel.setManaged(false);
            grid.add(epochAdvisoryLabel, 0, row, 2, 1);
            row++;

            // Early stopping status (basic mode only). Initialised lazily after
            // construction so the first paint matches the user's stored prefs
            // instead of a hard-coded "patience: 15, metric: Mean IoU".
            earlyStoppingStatusLabel = new Label();
            earlyStoppingStatusLabel.setWrapText(true);
            earlyStoppingStatusLabel.setStyle("-fx-text-fill: " + ThemeColors.SUCCESS + "; -fx-font-size: 11px;");
            earlyStoppingStatusLabel.visibleProperty().bind(advancedMode.not());
            earlyStoppingStatusLabel.managedProperty().bind(advancedMode.not());
            grid.add(earlyStoppingStatusLabel, 0, row, 2, 1);
            row++;

            // Validation split (advanced only)
            validationSplitSpinner = new Spinner<>(5, 50, DLClassifierPreferences.getValidationSplit(), 5);
            validationSplitSpinner.setEditable(true);
            validationSplitSpinner.setPrefWidth(100);
            Label valSplitLabel = new Label("Validation Split (%):");
            TooltipHelper.install(
                    "Percentage of annotated tiles held out for validation.\n"
                            + "Used to monitor overfitting and select the best model.\n"
                            + "Higher values give more reliable validation metrics\n"
                            + "but leave less data for training.\n\n"
                            + "15-25% is typical. Use 10% for very small datasets\n"
                            + "(fewer than ~50 annotations). Use 25-30% for large\n"
                            + "datasets where you can afford it.\n\n"
                            + "Important: if you use a Focus Class, ensure it has\n"
                            + "enough annotations that some end up in the validation\n"
                            + "split. A focus class with 0 validation samples will\n"
                            + "always show 0.0 IoU, preventing meaningful model selection.",
                    valSplitLabel, validationSplitSpinner);
            valSplitLabel.visibleProperty().bind(advancedMode);
            valSplitLabel.managedProperty().bind(advancedMode);
            validationSplitSpinner.visibleProperty().bind(advancedMode);
            validationSplitSpinner.managedProperty().bind(advancedMode);

            grid.add(valSplitLabel, 0, row);
            grid.add(validationSplitSpinner, 1, row);
            row++;

            // Record user-typed values so we can restore them if an
            // Auto-Distribute or manual role assignment later forces the
            // spinner to show an observed value and disable it.
            validationSplitSpinner.valueProperty().addListener((obs, oldVal, newVal) -> {
                if (!updatingSpinnerProgrammatically && newVal != null) {
                    lastUserValidationSplitPct = newVal;
                }
            });

            // Companion label that shows train/val counts derived from
            // per-image roles, and explains why the spinner is disabled
            // when all selected images have fixed roles.
            validationSplitObservedLabel = new Label();
            validationSplitObservedLabel.setStyle("-fx-text-fill: " + ThemeColors.MUTED + "; -fx-font-size: 11px;");
            validationSplitObservedLabel.setWrapText(true);
            validationSplitObservedLabel.setMaxWidth(280);
            validationSplitObservedLabel.setVisible(false);
            validationSplitObservedLabel.setManaged(false);
            validationSplitObservedLabel
                    .visibleProperty()
                    .bind(advancedMode.and(
                            validationSplitObservedLabel.textProperty().isNotEmpty()));
            validationSplitObservedLabel
                    .managedProperty()
                    .bind(advancedMode.and(
                            validationSplitObservedLabel.textProperty().isNotEmpty()));
            grid.add(validationSplitObservedLabel, 1, row, 2, 1);
            row++;

            allBothBadgeLabel = new Label("Every image is used for both training and validation, so the validation "
                    + "score checks the model on the same images it learned from. Expect it to look "
                    + "better than the model really does on images it has not seen.");
            allBothBadgeLabel.setWrapText(true);
            allBothBadgeLabel.setMaxWidth(360);
            allBothBadgeLabel.setStyle("-fx-text-fill: " + ThemeColors.WARNING_ON_BG + "; -fx-background-color: "
                    + ThemeColors.WARNING_BG + "; "
                    + "-fx-padding: 4 8; -fx-border-color: " + ThemeColors.WARNING_BORDER + "; "
                    + "-fx-border-width: 0 0 0 4; -fx-font-size: 11px;");
            allBothBadgeLabel.setVisible(false);
            allBothBadgeLabel.setManaged(false);
            grid.add(allBothBadgeLabel, 0, row, 3, 1);
            row++;

            // Early stopping enable + metric. The checkbox lets users toggle
            // early stopping cleanly without having to pick "Disabled" from
            // the metric combo (which conflated "what metric" with "is it on").
            String storedMetric = DLClassifierPreferences.getDefaultEarlyStoppingMetric();
            boolean storedEnabled = !"disabled".equals(storedMetric);
            earlyStoppingEnabledCheck = new CheckBox("Enable early stopping");
            suppressEsEnabledListener = true;
            try {
                earlyStoppingEnabledCheck.setSelected(storedEnabled);
            } finally {
                suppressEsEnabledListener = false;
            }
            TooltipHelper.install(
                    earlyStoppingEnabledCheck,
                    "When on, training stops automatically once the chosen metric\n"
                            + "stops improving for the given patience. When off, training\n"
                            + "runs for the full epoch count regardless of metric progress\n"
                            + "(best-model selection still applies).");
            earlyStoppingEnabledCheck.visibleProperty().bind(advancedMode);
            earlyStoppingEnabledCheck.managedProperty().bind(advancedMode);
            grid.add(earlyStoppingEnabledCheck, 0, row, 2, 1);
            row++;

            earlyStoppingMetricCombo = new ComboBox<>(FXCollections.observableArrayList("Mean IoU", "Validation Loss"));
            earlyStoppingMetricCombo.setMaxWidth(Double.MAX_VALUE);
            // Suppress the listener: initial preference load is not a user
            // edit, so it must not flip esMetricUserEdited (which would then
            // block legitimate model-load overwrites later) and must not
            // re-write the same value back to the preference.
            suppressEsMetricListener = true;
            try {
                String displayValue = storedEnabled ? mapEarlyStoppingMetricToDisplay(storedMetric) : "Mean IoU";
                if ("Disabled".equals(displayValue)) displayValue = "Mean IoU";
                earlyStoppingMetricCombo.setValue(displayValue);
            } finally {
                suppressEsMetricListener = false;
            }
            Label esMetricLabel = new Label("Early Stop Metric:");
            TooltipHelper.install(
                    "Which metric decides WHEN TO STOP training.\n"
                            + "Independent of Focus Class: Focus Class drives 'best\n"
                            + "model' checkpoint selection, while this metric drives\n"
                            + "early stopping and the plateau LR scheduler.\n\n"
                            + "Mean IoU (recommended): Intersection-over-union averaged\n"
                            + "  across all classes. Directly measures segmentation\n"
                            + "  quality. Stops when overall accuracy plateaus.\n\n"
                            + "Validation Loss: Combined loss on held-out data.\n"
                            + "  Can oscillate while IoU still improves, so Mean IoU\n"
                            + "  is generally more reliable.\n\n"
                            + "To train for the full epoch count, untick\n"
                            + "Enable early stopping above.",
                    esMetricLabel,
                    earlyStoppingMetricCombo);
            esMetricLabel.visibleProperty().bind(advancedMode);
            esMetricLabel.managedProperty().bind(advancedMode);
            earlyStoppingMetricCombo.visibleProperty().bind(advancedMode);
            earlyStoppingMetricCombo.managedProperty().bind(advancedMode);

            grid.add(esMetricLabel, 0, row);
            grid.add(earlyStoppingMetricCombo, 1, row);
            row++;

            // Early stopping patience
            earlyStoppingPatienceSpinner =
                    new Spinner<>(3, 50, DLClassifierPreferences.getDefaultEarlyStoppingPatience(), 1);
            earlyStoppingPatienceSpinner.setEditable(true);
            earlyStoppingPatienceSpinner.setPrefWidth(100);
            Label esPatienceLabel = new Label("Early Stop Patience:");
            TooltipHelper.install(
                    "How many consecutive epochs without improvement before stopping.\n\n"
                            + "After each epoch, if the early stop metric hasn't improved in\n"
                            + "this many epochs, training stops and the best model is saved.\n\n"
                            + "10-15: Good default for most runs.\n"
                            + "20-30: Use with cosine annealing or noisy loss curves.\n"
                            + "3-5: For quick experiments.\n\n"
                            + "It is safe to set a high epoch count (e.g. 200) and rely on\n"
                            + "patience to stop training -- you won't waste GPU time.",
                    esPatienceLabel,
                    earlyStoppingPatienceSpinner);
            esPatienceLabel.visibleProperty().bind(advancedMode);
            esPatienceLabel.managedProperty().bind(advancedMode);
            earlyStoppingPatienceSpinner.visibleProperty().bind(advancedMode);
            earlyStoppingPatienceSpinner.managedProperty().bind(advancedMode);

            grid.add(esPatienceLabel, 0, row);
            grid.add(earlyStoppingPatienceSpinner, 1, row);
            row++;

            // Marginal-improvement exit. Early Stop Patience above fires when
            // the model stops setting records; this fires when the records it
            // still sets are too small to pay for more epochs. A converged run
            // keeps improving in the fourth decimal, which resets patience
            // forever -- one real run spent 50 epochs gaining 0.0037 mean IoU.
            marginalStopCheckBox = new CheckBox("Stop on marginal improvement");
            marginalStopCheckBox.setSelected(false);
            TooltipHelper.install(
                    "Ends a run that is still improving, but only barely.\n\n"
                            + "After each epoch, if the Early Stop Metric's BEST score has\n"
                            + "improved by less than the threshold across the window below,\n"
                            + "training stops and the best model is saved.\n\n"
                            + "This is a different question from Early Stop Patience, which\n"
                            + "asks whether the model has stopped setting records at all. A\n"
                            + "converged run keeps setting them by tiny amounts, so patience\n"
                            + "never fires; this does.\n\n"
                            + "Off by default: whether a 0.004 gain is worth fifty more\n"
                            + "epochs depends on what an epoch costs you.",
                    marginalStopCheckBox);
            marginalStopCheckBox.visibleProperty().bind(advancedMode);
            marginalStopCheckBox.managedProperty().bind(advancedMode);
            grid.add(marginalStopCheckBox, 0, row, 2, 1);
            row++;

            marginalStopMinImprovementSpinner =
                    new Spinner<>(new SpinnerValueFactory.DoubleSpinnerValueFactory(0.0001, 0.5, 0.01, 0.005));
            marginalStopMinImprovementSpinner.setEditable(true);
            marginalStopMinImprovementSpinner.setPrefWidth(100);
            Label marginalMinLabel = new Label("Min Improvement:");
            TooltipHelper.install(
                    "How much the Early Stop Metric's best score must gain across\n"
                            + "the window for training to continue.\n\n"
                            + "0.01 (default): stop once the run is only gaining a point\n"
                            + "  of mean IoU per window. Good when epochs are expensive.\n"
                            + "0.005: keep going for smaller gains.\n"
                            + "0.001: nearly always runs to the epoch limit.\n\n"
                            + "The units are the metric's own, so this means mean IoU\n"
                            + "when the Early Stop Metric is Mean IoU, and loss when it\n"
                            + "is Validation Loss.",
                    marginalMinLabel,
                    marginalStopMinImprovementSpinner);
            marginalMinLabel.visibleProperty().bind(advancedMode.and(marginalStopCheckBox.selectedProperty()));
            marginalMinLabel.managedProperty().bind(marginalMinLabel.visibleProperty());
            marginalStopMinImprovementSpinner.visibleProperty().bind(marginalMinLabel.visibleProperty());
            marginalStopMinImprovementSpinner.managedProperty().bind(marginalMinLabel.visibleProperty());
            grid.add(marginalMinLabel, 0, row);
            grid.add(marginalStopMinImprovementSpinner, 1, row);
            row++;

            marginalStopWindowSpinner = new Spinner<>(2, 100, 20, 5);
            marginalStopWindowSpinner.setEditable(true);
            marginalStopWindowSpinner.setPrefWidth(100);
            Label marginalWindowLabel = new Label("Over Epochs:");
            TooltipHelper.install(
                    "How many epochs the improvement is measured across.\n\n"
                            + "Training stops when the best score gained less than the\n"
                            + "Min Improvement over this many epochs.\n\n"
                            + "20 (default): a reasonable read on whether a run has\n"
                            + "  arrived, without reacting to a few noisy epochs.\n"
                            + "10: stops sooner, more sensitive to noise.\n"
                            + "30-50: for runs whose metric moves in long slow steps.\n\n"
                            + "No decision is made until this many epochs have elapsed.",
                    marginalWindowLabel,
                    marginalStopWindowSpinner);
            marginalWindowLabel.visibleProperty().bind(marginalMinLabel.visibleProperty());
            marginalWindowLabel.managedProperty().bind(marginalMinLabel.visibleProperty());
            marginalStopWindowSpinner.visibleProperty().bind(marginalMinLabel.visibleProperty());
            marginalStopWindowSpinner.managedProperty().bind(marginalMinLabel.visibleProperty());
            grid.add(marginalWindowLabel, 0, row);
            grid.add(marginalStopWindowSpinner, 1, row);
            row++;

            // Focus class
            focusClassCombo = new ComboBox<>(FXCollections.observableArrayList("None (use Mean IoU)"));
            focusClassCombo.setMaxWidth(Double.MAX_VALUE);
            focusClassCombo.setValue("None (use Mean IoU)");
            Label focusClassLabel = new Label("Focus Class:");
            TooltipHelper.install(
                    "Optionally select a class to focus on for BEST-MODEL\n" + "checkpoint selection.\n\n"
                            + "When set, the focus class's per-class IoU decides which\n"
                            + "epoch's weights are saved as the final model. The Early\n"
                            + "Stop Metric (above) is INDEPENDENT -- it controls when\n"
                            + "training stops based on its own metric (Mean IoU or\n"
                            + "Validation Loss).\n\n"
                            + "Combine them: e.g., Focus Class = 'vein' + Early Stop\n"
                            + "Metric = 'Mean IoU' saves the best vein model but lets\n"
                            + "training run until overall mean IoU plateaus.\n\n"
                            + "Use this when you care more about one class than the\n"
                            + "others. For example, if detecting 'Hinge' is critical,\n"
                            + "set it as the focus class so the best model is the one\n"
                            + "with the best Hinge IoU, not the best average across\n"
                            + "all classes.",
                    focusClassLabel,
                    focusClassCombo);
            focusClassLabel.visibleProperty().bind(advancedMode);
            focusClassLabel.managedProperty().bind(advancedMode);
            focusClassCombo.visibleProperty().bind(advancedMode);
            focusClassCombo.managedProperty().bind(advancedMode);

            focusClassCombo.valueProperty().addListener((obs, old, newVal) -> {
                boolean hasFocusClass = newVal != null && !newVal.startsWith("None");
                // Show/hide min IoU row
                focusClassMinIoUSpinner.setVisible(hasFocusClass);
                focusClassMinIoUSpinner.setManaged(hasFocusClass);
                focusClassMinIoULabel.setVisible(hasFocusClass);
                focusClassMinIoULabel.setManaged(hasFocusClass);
                // Focus Class and Early Stop Metric are independent: focus
                // class drives best-model selection; ES metric drives when
                // training stops. Both can be set without conflict.
            });

            grid.add(focusClassLabel, 0, row);
            grid.add(focusClassCombo, 1, row);
            row++;

            // Focus class min IoU threshold (hidden by default)
            focusClassMinIoULabel = new Label("Min Focus IoU:");
            double savedMinIoU = DLClassifierPreferences.getDefaultFocusClassMinIoU();
            focusClassMinIoUSpinner = new Spinner<>(0.0, 1.0, savedMinIoU, 0.05);
            focusClassMinIoUSpinner.setEditable(true);
            focusClassMinIoUSpinner.setPrefWidth(100);
            var minIoUFactory =
                    (SpinnerValueFactory.DoubleSpinnerValueFactory) focusClassMinIoUSpinner.getValueFactory();
            minIoUFactory.setConverter(new javafx.util.StringConverter<Double>() {
                @Override
                public String toString(Double value) {
                    return value == null ? "" : String.format(Locale.ROOT, "%.2f", value);
                }

                @Override
                public Double fromString(String string) {
                    try {
                        return Double.parseDouble(string.trim());
                    } catch (NumberFormatException e) {
                        return minIoUFactory.getValue();
                    }
                }
            });
            TooltipHelper.install(
                    "Minimum IoU threshold for the focus class.\n\n"
                            + "Training will not stop early until the focus class\n"
                            + "reaches this IoU, regardless of patience.\n\n"
                            + "0.00: No minimum -- early stopping works normally.\n"
                            + "0.30: Training continues until focus class IoU >= 0.30,\n"
                            + "  then patience-based stopping resumes.\n\n"
                            + "Set this to prevent the model from stopping before the\n"
                            + "focus class has had a chance to learn.\n\n"
                            + "Default 0.50. A value of 0.00 is not remembered: the dialog\n"
                            + "shows 0.50 again the next time it opens.",
                    focusClassMinIoULabel,
                    focusClassMinIoUSpinner);

            // Hidden by default
            focusClassMinIoUSpinner.setVisible(false);
            focusClassMinIoUSpinner.setManaged(false);
            focusClassMinIoULabel.setVisible(false);
            focusClassMinIoULabel.setManaged(false);

            grid.add(focusClassMinIoULabel, 0, row);
            grid.add(focusClassMinIoUSpinner, 1, row);
            row++;

            // Reproducibility seed (advanced only)
            seedSpinner = new Spinner<>(0, 999999, DLClassifierPreferences.getLastSeed(), 1);
            seedSpinner.setEditable(true);
            seedSpinner.setPrefWidth(100);
            Label seedLabel = new Label("Random Seed:");
            TooltipHelper.install(
                    "Set a fixed seed for reproducible training results.\n\n"
                            + "0 (default): Non-deterministic -- results vary between runs.\n"
                            + "Any positive value: Deterministic -- same results given same\n"
                            + "  data and settings. Useful for ablation studies.\n\n"
                            + "Note: Deterministic mode may reduce training speed by 10-20%\n"
                            + "due to cuDNN deterministic algorithms.",
                    seedLabel, seedSpinner);
            seedLabel.visibleProperty().bind(advancedMode);
            seedLabel.managedProperty().bind(advancedMode);
            seedSpinner.visibleProperty().bind(advancedMode);
            seedSpinner.managedProperty().bind(advancedMode);
            Label seedRandomHint = new Label("(non-deterministic)");
            seedRandomHint.setStyle("-fx-text-fill: " + ThemeColors.MUTED + "; -fx-font-size: 11px;");
            Runnable updateSeedHint = () -> {
                Integer v = seedSpinner.getValue();
                boolean show = v != null && v == 0 && advancedMode.get();
                seedRandomHint.setVisible(show);
                seedRandomHint.setManaged(show);
            };
            seedSpinner.valueProperty().addListener((obs, o, n) -> updateSeedHint.run());
            advancedMode.addListener((obs, o, n) -> updateSeedHint.run());
            updateSeedHint.run();
            HBox seedBox = new HBox(8, seedSpinner, seedRandomHint);
            seedBox.setAlignment(Pos.CENTER_LEFT);
            grid.add(seedLabel, 0, row);
            grid.add(seedBox, 1, row);
            row++;

            // Update the basic-mode early stopping status label when these controls change,
            // and grey out the metric + patience controls when early stopping is disabled.
            Runnable applyEarlyStoppingDisableState = () -> {
                boolean disabled = !earlyStoppingEnabledCheck.isSelected();
                earlyStoppingMetricCombo.setDisable(disabled);
                esMetricLabel.setDisable(disabled);
                earlyStoppingPatienceSpinner.setDisable(disabled);
                esPatienceLabel.setDisable(disabled);
                if (epochsHintLabel != null) {
                    epochsHintLabel.setText(
                            disabled
                                    ? "Training passes over all data. Trains the full epoch count (early stopping disabled)."
                                    : "Training passes over all data. Early stopping halts if no improvement.");
                }
            };
            // Reactive preference save: change to the combo immediately
            // persists, instead of waiting for a Train click. Suppression
            // flags exclude programmatic setValue calls (init from prefs,
            // load from model) so they don't masquerade as user edits and
            // overwrite a value the user has explicitly chosen this session.
            earlyStoppingMetricCombo.valueProperty().addListener((obs, o, n) -> {
                updateEarlyStoppingStatusLabel();
                applyEarlyStoppingDisableState.run();
                if (n != null && !suppressEsMetricListener && earlyStoppingEnabledCheck.isSelected()) {
                    DLClassifierPreferences.setDefaultEarlyStoppingMetric(mapEarlyStoppingMetricFromDisplay(n));
                    esMetricUserEdited = true;
                }
            });
            earlyStoppingPatienceSpinner.valueProperty().addListener((obs, o, n) -> {
                updateEarlyStoppingStatusLabel();
                if (n != null && !suppressEsPatienceListener) {
                    DLClassifierPreferences.setDefaultEarlyStoppingPatience(n);
                    esPatienceUserEdited = true;
                }
            });
            earlyStoppingEnabledCheck.selectedProperty().addListener((obs, o, n) -> {
                updateEarlyStoppingStatusLabel();
                applyEarlyStoppingDisableState.run();
                if (n != null && !suppressEsEnabledListener) {
                    if (n) {
                        DLClassifierPreferences.setDefaultEarlyStoppingMetric(
                                mapEarlyStoppingMetricFromDisplay(earlyStoppingMetricCombo.getValue()));
                    } else {
                        DLClassifierPreferences.setDefaultEarlyStoppingMetric("disabled");
                    }
                    esEnabledUserEdited = true;
                    esMetricUserEdited = true;
                }
            });
            applyEarlyStoppingDisableState.run();
            updateEarlyStoppingStatusLabel();

            TitledPane pane = new TitledPane("Duration & Stopping", grid);
            pane.setExpanded(true);
            pane.setStyle("-fx-font-weight: bold;");
            pane.setTooltip(TooltipHelper.create("How long to train and when to stop: epochs, validation split, "
                    + "early stopping, focus class, and seed."));
            return pane;
        }

        private TitledPane createBatchMemorySection() {
            GridPane grid = newParamGrid();
            int row = 0;

            // Batch size
            batchSizeSpinner = new Spinner<>(1, 128, DLClassifierPreferences.getDefaultBatchSize(), 4);
            batchSizeSpinner.setEditable(true);
            batchSizeSpinner.setPrefWidth(100);

            Label batchLabel = new Label("Batch Size:");
            TooltipHelper.install(
                    "Number of tiles processed together in each training step.\n"
                            + "Larger batches give more stable gradients but use more GPU memory.\n"
                            + "Reduce if you get CUDA out-of-memory errors.\n\n"
                            + "Typical: 4-16 depending on tile size and GPU VRAM.\n"
                            + "With 512px tiles: 4-8 for 8GB VRAM, 8-16 for 12+ GB VRAM.\n"
                            + "With 256px tiles: double the above batch sizes.",
                    batchLabel,
                    batchSizeSpinner);

            grid.add(batchLabel, 0, row);
            grid.add(batchSizeSpinner, 1, row);
            row++;

            // Batch size hint (basic mode only)
            Label batchHint = new Label("Tiles processed at once. Larger is faster per epoch but uses more GPU memory, "
                    + "and gives fewer weight updates per epoch.");
            batchHint.setWrapText(true);
            batchHint.setStyle("-fx-text-fill: " + ThemeColors.MUTED + "; -fx-font-size: 11px;");
            batchHint.visibleProperty().bind(advancedMode.not());
            batchHint.managedProperty().bind(advancedMode.not());
            grid.add(batchHint, 0, row, 2, 1);
            row++;

            // Gradient accumulation (advanced only)
            gradientAccumulationSpinner =
                    new Spinner<>(1, 8, DLClassifierPreferences.getDefaultGradientAccumulation(), 1);
            gradientAccumulationSpinner.setEditable(true);
            gradientAccumulationSpinner.setPrefWidth(100);
            Label gradAccLabel = new Label("Gradient Accumulation:");
            TooltipHelper.install(
                    "Accumulate gradients over N batches before updating weights.\n\n"
                            + "Effective batch size = Batch Size x Accumulation Steps.\n"
                            + "Use this when GPU memory is too limited for large batches.\n\n"
                            + "1: Normal training (no accumulation).\n"
                            + "2-4: Simulates 2-4x larger batch without extra memory.\n"
                            + "8: Maximum accumulation; very stable but slower per epoch.",
                    gradAccLabel,
                    gradientAccumulationSpinner);
            gradAccLabel.visibleProperty().bind(advancedMode);
            gradAccLabel.managedProperty().bind(advancedMode);
            gradientAccumulationSpinner.visibleProperty().bind(advancedMode);
            gradientAccumulationSpinner.managedProperty().bind(advancedMode);

            grid.add(gradAccLabel, 0, row);
            grid.add(gradientAccumulationSpinner, 1, row);
            row++;

            // Live VRAM estimate (updated when architecture/batch/tile/etc. change)
            vramEstimateLabel = new Label();
            vramEstimateLabel.setWrapText(true);
            vramEstimateLabel.setStyle("-fx-font-size: 11px;");
            grid.add(vramEstimateLabel, 0, row, 3, 1);
            row++;

            // Mixed precision (advanced only)
            mixedPrecisionCheck = new CheckBox("Enable mixed precision (AMP)");
            mixedPrecisionCheck.setSelected(DLClassifierPreferences.isDefaultMixedPrecision());
            TooltipHelper.installWithLink(
                    mixedPrecisionCheck,
                    "Uses 16-bit math where it is safe (BF16 on newer NVIDIA GPUs,\n"
                            + "FP16 on older ones). Usually faster and uses less GPU memory.\n"
                            + "Only active when training on NVIDIA GPUs; ignored on CPU/MPS.\n\n"
                            + "Safe to leave enabled -- PyTorch automatically manages which\n"
                            + "operations use FP16 vs FP32 for numerical stability.",
                    "https://pytorch.org/docs/stable/amp.html");
            mixedPrecisionCheck.visibleProperty().bind(advancedMode);
            mixedPrecisionCheck.managedProperty().bind(advancedMode);

            grid.add(mixedPrecisionCheck, 0, row, 2, 1);
            row++;

            // Wire VRAM estimation listeners for inputs in this section and earlier sections.
            // batchSize/mixedPrecision live here. architecture/backbone come from createModelSection.
            // Tile-size, downsample, context, overlap listeners are registered later in
            // createTilesResolutionSection.
            batchSizeSpinner.valueProperty().addListener((obs, old, newVal) -> updateVramEstimate());
            mixedPrecisionCheck.selectedProperty().addListener((obs, old, newVal) -> updateVramEstimate());
            architectureCombo.valueProperty().addListener((obs, old, newVal) -> updateVramEstimate());
            backboneCombo.valueProperty().addListener((obs, old, newVal) -> updateVramEstimate());

            // Tile/time estimate refresh when batch size changes -- batch is the
            // only widget owned by this section that affects the per-epoch
            // time estimate.
            batchSizeSpinner.valueProperty().addListener((obs, o, n) -> {
                if (lastLoadedClassCount > 0) updateTileEstimateLabel(lastLoadedClassCount, lastLoadedImageCount);
            });

            TitledPane pane = new TitledPane("Batch Size & Memory", grid);
            pane.setExpanded(true);
            pane.setStyle("-fx-font-weight: bold;");
            pane.setTooltip(TooltipHelper.create(
                    "Batch size, gradient accumulation, mixed precision, and live VRAM estimate."));
            return pane;
        }

        private TitledPane createTilesResolutionSection() {
            GridPane grid = newParamGrid();
            int row = 0;

            // Tile size
            tileSizeSpinner = new Spinner<>(64, 1024, DLClassifierPreferences.getTileSize(), 64);
            tileSizeSpinner.setEditable(true);
            tileSizeSpinner.setPrefWidth(100);
            Label tileSizeLabel = new Label("Tile Size:");
            TooltipHelper.install(
                    "Size of square patches extracted from annotations for training.\n"
                            + "Must be divisible by 32 (encoder downsampling requirement).\n"
                            + "Larger tiles capture more context but use more memory.\n\n"
                            + "256: Good for cell-level features. Faster training.\n"
                            + "512: Good balance of context and memory. Recommended default.\n"
                            + "1024: Maximum context but requires large GPU VRAM.",
                    tileSizeLabel,
                    tileSizeSpinner);
            Label tileSizeRecommendedHint = new Label("(recommended: 512)");
            tileSizeRecommendedHint.setStyle("-fx-text-fill: " + ThemeColors.MUTED + "; -fx-font-size: 11px;");
            Runnable updateTileSizeHint = () -> {
                Integer v = tileSizeSpinner.getValue();
                boolean show = v != null && v != 512;
                tileSizeRecommendedHint.setVisible(show);
                tileSizeRecommendedHint.setManaged(show);
            };
            tileSizeSpinner.valueProperty().addListener((obs, o, n) -> updateTileSizeHint.run());
            updateTileSizeHint.run();

            // Whole-image checkbox
            wholeImageCheck = new CheckBox("Whole image\n(small images only)");
            wholeImageCheck.setWrapText(true);
            wholeImageCheck.setStyle("-fx-text-fill: " + ThemeColors.WARNING + "; -fx-font-weight: bold;");
            TooltipHelper.install(
                    wholeImageCheck,
                    "Use the entire image as a single training tile.\n"
                            + "Disables tile size, overlap, and context scale controls --\n"
                            + "each image becomes one training sample.\n"
                            + "Downsample remains unlocked so you can adjust resolution\n"
                            + "to fit within the architecture's max tile size.\n\n"
                            + "Use only for small images where tiling is unnecessary.\n"
                            + "The effective tile size is computed from image dimensions\n"
                            + "at export time and rounded to a multiple of 32.\n\n"
                            + "For multi-image training, the largest image dimensions\n"
                            + "across all selected images are used (smaller images are\n"
                            + "padded with unlabeled=255).");
            wholeImageCheck.selectedProperty().addListener((obs, old, checked) -> {
                // Keep controls locked if continuing from saved model
                boolean continuing =
                        getSelectedWeightInitStrategy() == ClassifierHandler.WeightInitStrategy.CONTINUE_TRAINING;
                tileSizeSpinner.setDisable(checked || continuing);
                overlapSpinner.setDisable(checked);
                // Downsample stays enabled in whole-image mode -- the user may
                // need to increase it so the downsampled image fits within the
                // architecture's max tile size.
                downsampleCombo.setDisable(continuing);
                contextScaleCombo.setDisable(checked || continuing);
                if (checked) {
                    contextScaleCombo.setValue("None (single scale)");
                }
                updateWholeImageInfoLabel();
            });

            // Info label shown when whole-image mode is checked and architecture
            // has a tile size cap (ViT models)
            wholeImageInfoLabel = new Label();
            wholeImageInfoLabel.setStyle("-fx-text-fill: " + ThemeColors.WARNING + "; -fx-font-size: 11px;");
            wholeImageInfoLabel.setWrapText(true);
            wholeImageInfoLabel.setVisible(false);
            wholeImageInfoLabel.setManaged(false);

            // Whole image checkbox: advanced only
            wholeImageCheck.visibleProperty().bind(advancedMode);
            wholeImageCheck.managedProperty().bind(advancedMode);

            grid.add(tileSizeLabel, 0, row);
            HBox tileSizeBox = new HBox(8, tileSizeSpinner, tileSizeRecommendedHint);
            tileSizeBox.setAlignment(Pos.CENTER_LEFT);
            grid.add(tileSizeBox, 1, row);
            grid.add(wholeImageCheck, 2, row);
            row++;
            grid.add(wholeImageInfoLabel, 0, row, 3, 1);
            row++;

            // Tile size hint (basic mode only)
            Label tileHint = new Label("Pixel size of patches the model learns from.");
            tileHint.setWrapText(true);
            tileHint.setStyle("-fx-text-fill: " + ThemeColors.MUTED + "; -fx-font-size: 11px;");
            tileHint.visibleProperty().bind(advancedMode.not());
            tileHint.managedProperty().bind(advancedMode.not());
            grid.add(tileHint, 0, row, 2, 1);
            row++;

            // Downsample
            downsampleCombo = new ComboBox<>(FXCollections.observableArrayList(
                    "1x (Full resolution)",
                    "2x (Half resolution)",
                    "4x (Quarter resolution)",
                    "8x (1/8 resolution)",
                    "16x (1/16 resolution)"));
            downsampleCombo.setMaxWidth(Double.MAX_VALUE);
            downsampleCombo.setValue(mapDownsampleToDisplay(DLClassifierPreferences.getDefaultDownsample()));
            Label resLabel = new Label("Resolution:");
            TooltipHelper.install(
                    "Controls image resolution for training.\n"
                            + "Higher downsample = more spatial context per tile but less detail.\n\n"
                            + "1x: Full resolution -- best for cell-level features.\n"
                            + "2x: Half resolution -- good for tissue structures.\n"
                            + "4x: Quarter resolution -- each 512px tile covers 2048px of tissue.\n"
                            + "8x: Low resolution -- for large-scale region classification.\n"
                            + "16x: Very low resolution -- for whole-slide macro features.\n\n"
                            + "Locked when continuing training from a saved model.\n\n"
                            + "Tip: If your data is higher resolution than the model was\n"
                            + "trained on, consider downsampling to match. For example,\n"
                            + "use 2x for 40x data when the model was trained on 20x data,\n"
                            + "so the model sees features at the expected physical scale.\n\n"
                            + "Use the Preview button to see what the model will see\n"
                            + "at the selected downsample level.\n\n"
                            + "Applying the classifier later uses this same resolution\n"
                            + "automatically.",
                    resLabel,
                    downsampleCombo);

            Button previewBtn = new Button("Preview");
            previewBtn.setMinWidth(Region.USE_PREF_SIZE);
            previewBtn.setOnAction(e -> {
                QuPathViewer viewer = QuPathGUI.getInstance().getViewer();
                if (viewer == null || viewer.getImageData() == null) {
                    Dialogs.showWarningNotification("Preview", "No image is currently open.");
                    return;
                }
                double ds = parseDownsample(downsampleCombo.getValue());
                previewManager = MiniViewers.createManager(viewer);
                previewManager.setDownsample(ds);

                previewStage = new Stage();
                previewStage.initOwner(QuPathGUI.getInstance().getStage());
                previewStage.setAlwaysOnTop(true);
                previewStage.setTitle(String.format("Resolution Preview (%.0fx downsample)", ds));
                Scene scene = new Scene(previewManager.getPane(), 400, 400);
                previewStage.setScene(scene);
                previewStage.setOnHiding(ev -> {
                    unlinkPreviewStages();
                    previewManager = null;
                    this.previewStage = null;
                });
                previewStage.show();
                // Position next to context preview if it's already open
                if (contextPreviewStage != null && contextPreviewStage.isShowing()) {
                    previewStage.setX(contextPreviewStage.getX() - previewStage.getWidth() - 5);
                    previewStage.setY(contextPreviewStage.getY());
                }
                linkPreviewStages();
            });
            TooltipHelper.install(
                    previewBtn,
                    "Open a preview window showing the image at the\n"
                            + "selected downsample level. This is what the model\n"
                            + "will see during training.");

            Label resRecommendedHint = new Label("(recommended)");
            resRecommendedHint.setStyle("-fx-text-fill: " + ThemeColors.MUTED + "; -fx-font-size: 11px;");
            Runnable updateResHint = () -> {
                String v = downsampleCombo.getValue();
                boolean show = v != null && v.startsWith("1x");
                resRecommendedHint.setVisible(show);
                resRecommendedHint.setManaged(show);
            };
            downsampleCombo.valueProperty().addListener((obs, o, n) -> updateResHint.run());
            updateResHint.run();

            grid.add(resLabel, 0, row);
            HBox dsBox = new HBox(8, downsampleCombo, previewBtn, resRecommendedHint);
            dsBox.setAlignment(Pos.CENTER_LEFT);
            grid.add(dsBox, 1, row);
            row++;

            // Resolution info label
            resolutionInfoLabel = new Label();
            resolutionInfoLabel.setStyle("-fx-text-fill: " + ThemeColors.MUTED + "; -fx-font-size: 11px;");
            resolutionInfoLabel.setWrapText(true);
            grid.add(resolutionInfoLabel, 0, row, 2, 1);
            row++;

            // Context scale
            contextScaleCombo = new ComboBox<>(FXCollections.observableArrayList(
                    "None (single scale)", "2x context", "4x context", "8x context", "16x context"));
            contextScaleCombo.setMaxWidth(Double.MAX_VALUE);
            contextScaleCombo.setValue(mapContextScaleToDisplay(DLClassifierPreferences.getDefaultContextScale()));
            contextScaleLabel = new Label("Surrounding context:");
            TooltipHelper.install(
                    "Not sure? Leave at None (the default) for your first run. Try 4x\n"
                            + "if classification depends on surrounding tissue structure\n"
                            + "(e.g., tumor vs. stroma).\n\n"
                            + "Multi-scale context feeds the model two views of each location:\n"
                            + "the full-resolution tile for detail, plus a larger surrounding\n"
                            + "region (downsampled to the same pixel size) for spatial context.\n\n"
                            + "None: Single-scale input (default).\n"
                            + "2x: Context covers 2x the area. Moderate additional context.\n"
                            + "4x: Context covers 4x the area. Good for tissue-level patterns.\n"
                            + "8x: Context covers 8x the area. For large-scale classification.\n"
                            + "16x: Context covers 16x the area. Maximum spatial context.\n\n"
                            + "When to use: classification depends on what surrounds a region,\n"
                            + "not just the region itself. For example, distinguishing tumor\n"
                            + "from stroma may require seeing the tissue architecture around\n"
                            + "each tile. Not needed when local texture is sufficient (e.g.,\n"
                            + "collagen vs. epithelium in H&E).\n\n"
                            + "The model gets a second, wider view of each spot, which uses\n"
                            + "a little more memory (about 5-10%). Not available for MuViT,\n"
                            + "which sees several scales on its own.",
                    contextScaleLabel, contextScaleCombo);

            Button contextPreviewBtn = new Button("Preview");
            contextPreviewBtn.setMinWidth(Region.USE_PREF_SIZE);
            contextPreviewBtn.setOnAction(e -> {
                QuPathViewer viewer = QuPathGUI.getInstance().getViewer();
                if (viewer == null || viewer.getImageData() == null) {
                    Dialogs.showWarningNotification("Context Preview", "No image is currently open.");
                    return;
                }
                int ctxScale = parseContextScale(contextScaleCombo.getValue());
                if (ctxScale <= 1) {
                    Dialogs.showWarningNotification(
                            "Context Preview", "Context scale is set to None. Select a context scale first.");
                    return;
                }
                double ds = parseDownsample(downsampleCombo.getValue()) * ctxScale;
                contextPreviewManager = MiniViewers.createManager(viewer);
                contextPreviewManager.setDownsample(ds);

                contextPreviewStage = new Stage();
                contextPreviewStage.initOwner(QuPathGUI.getInstance().getStage());
                contextPreviewStage.setAlwaysOnTop(true);
                contextPreviewStage.setTitle(
                        String.format("Context Preview (%dx context at %.0fx downsample)", ctxScale, ds));
                Scene ctxScene = new Scene(contextPreviewManager.getPane(), 400, 400);
                contextPreviewStage.setScene(ctxScene);
                contextPreviewStage.setOnHiding(ev -> {
                    unlinkPreviewStages();
                    contextPreviewManager = null;
                    contextPreviewStage = null;
                });
                contextPreviewStage.show();
                // Position next to resolution preview if it's already open
                if (previewStage != null && previewStage.isShowing()) {
                    contextPreviewStage.setX(previewStage.getX() + previewStage.getWidth() + 5);
                    contextPreviewStage.setY(previewStage.getY());
                }
                linkPreviewStages();
            });
            TooltipHelper.install(
                    contextPreviewBtn,
                    "Open a preview window showing what the context\n"
                            + "channel sees -- the same location but covering a\n"
                            + "wider area, downsampled to the same tile size.\n"
                            + "Compare with the Resolution Preview to see how\n"
                            + "the model receives both detail and context.");

            grid.add(contextScaleLabel, 0, row);
            HBox ctxBox = new HBox(8, contextScaleCombo, contextPreviewBtn);
            ctxBox.setAlignment(Pos.CENTER_LEFT);
            grid.add(ctxBox, 1, row);
            row++;

            // Context info label
            contextInfoLabel = new Label();
            contextInfoLabel.setStyle("-fx-text-fill: " + ThemeColors.MUTED + "; -fx-font-size: 11px;");
            contextInfoLabel.setWrapText(true);
            grid.add(contextInfoLabel, 0, row, 2, 1);
            row++;

            // Wire up listeners to update spatial info when any relevant value changes
            tileSizeSpinner.valueProperty().addListener((obs, old, newVal) -> updateSpatialInfoLabels());
            downsampleCombo.valueProperty().addListener((obs, old, newVal) -> {
                updateSpatialInfoLabels();
                updateWholeImageInfoLabel();
                if (previewManager != null) {
                    double ds = parseDownsample(newVal);
                    previewManager.setDownsample(ds);
                    if (previewStage != null) {
                        previewStage.setTitle(String.format("Resolution Preview (%.0fx downsample)", ds));
                    }
                }
                updateContextPreview();
            });
            contextScaleCombo.valueProperty().addListener((obs, old, newVal) -> {
                updateSpatialInfoLabels();
                updateContextPreview();
                updateLayerFreezePanel();
            });
            // Initial update (will show pixel-only info until image is loaded)
            updateSpatialInfoLabels();

            // Wire VRAM estimation listeners for the parameters owned by this section.
            // batch/mixedPrecision/architecture/backbone listeners are registered in
            // createBatchMemorySection (which runs before this one).
            tileSizeSpinner.valueProperty().addListener((obs, old, newVal) -> {
                updateVramEstimate();
                updateTileAdvisory();
            });
            contextScaleCombo.valueProperty().addListener((obs, old, newVal) -> updateVramEstimate());
            // overlapSpinner listener wired after construction below

            // Wire tile/time estimate listeners -- refresh when relevant parameters change.
            // batchSize listener is registered in createBatchMemorySection.
            tileSizeSpinner.valueProperty().addListener((obs, o, n) -> {
                if (lastLoadedClassCount > 0) updateTileEstimateLabel(lastLoadedClassCount, lastLoadedImageCount);
            });
            downsampleCombo.valueProperty().addListener((obs, o, n) -> {
                if (lastLoadedClassCount > 0) updateTileEstimateLabel(lastLoadedClassCount, lastLoadedImageCount);
            });
            epochsSpinner.valueProperty().addListener((obs, o, n) -> {
                updateEpochAdvisory();
                if (lastLoadedClassCount > 0) updateTileEstimateLabel(lastLoadedClassCount, lastLoadedImageCount);
            });
            backboneCombo.valueProperty().addListener((obs, o, n) -> {
                updateEpochAdvisory();
                if (lastLoadedClassCount > 0) updateTileEstimateLabel(lastLoadedClassCount, lastLoadedImageCount);
            });
            // Context scale affects the in-memory cache estimate (2x storage
            // when > 1) -- refresh the tile/cache label when it changes.
            contextScaleCombo.valueProperty().addListener((obs, o, n) -> {
                if (lastLoadedClassCount > 0) updateTileEstimateLabel(lastLoadedClassCount, lastLoadedImageCount);
            });
            DLClassifierPreferences.defaultInMemoryDatasetProperty().addListener((obs, o, n) -> {
                if (lastLoadedClassCount > 0) updateTileEstimateLabel(lastLoadedClassCount, lastLoadedImageCount);
            });

            // Overlap (advanced only). Spinner holds a PERCENTAGE (0-50) and
            // persists via the percent pref; the pixel-valued getTileOverlap()
            // pref is reserved for scripting and inference, which use pixels.
            overlapSpinner = new Spinner<>(0, 50, (int) Math.round(DLClassifierPreferences.getTileOverlapPercent()), 5);
            overlapSpinner.setEditable(true);
            overlapSpinner.setPrefWidth(100);
            Label overlapLabel = new Label("Tile Overlap (%):");
            TooltipHelper.install(
                    "Overlap between adjacent training tiles as a percentage.\n"
                            + "Higher overlap generates more training patches from\n"
                            + "the same annotations but increases extraction time.\n\n"
                            + "0%: No overlap -- fastest extraction, fewer tiles.\n"
                            + "10-25%: Typical range -- good balance of diversity and speed.\n"
                            + "Higher overlap is most beneficial with limited annotations.",
                    overlapLabel, overlapSpinner);
            overlapLabel.visibleProperty().bind(advancedMode);
            overlapLabel.managedProperty().bind(advancedMode);
            overlapSpinner.visibleProperty().bind(advancedMode);
            overlapSpinner.managedProperty().bind(advancedMode);

            grid.add(overlapLabel, 0, row);
            grid.add(overlapSpinner, 1, row);
            row++;

            overlapSpinner.valueProperty().addListener((obs, old, newVal) -> updateTileAdvisory());

            // Tile settings advisory -- updated on tileSize / overlap change.
            // Green when in the sensible range, orange when likely suboptimal,
            // red when the requested overlap would force stride<=0. This is
            // advice; the dialog still allows the user to proceed.
            tileAdvisoryLabel = new Label();
            tileAdvisoryLabel.setWrapText(true);
            tileAdvisoryLabel.setStyle("-fx-font-size: 11px;");
            tileAdvisoryLabel.setVisible(false);
            tileAdvisoryLabel.setManaged(false);
            grid.add(tileAdvisoryLabel, 0, row, 3, 1);
            row++;

            // Line stroke width - restore from preferences, or fall back to QuPath's stroke thickness
            // In basic mode: only shown when line annotations are detected in selected images.
            // In advanced mode: always shown.
            int savedStroke = DLClassifierPreferences.getLastLineStrokeWidth();
            if (savedStroke <= 0) {
                try {
                    savedStroke = (int) Math.max(
                            1, PathPrefs.annotationStrokeThicknessProperty().get());
                } catch (Exception e) {
                    savedStroke = 5;
                    logger.debug("Could not read QuPath annotation stroke thickness, using default");
                }
            }
            lineStrokeWidthSpinner = new Spinner<>(1, 50, savedStroke, 1);
            lineStrokeWidthSpinner.setEditable(true);
            lineStrokeWidthSpinner.setPrefWidth(100);
            lineStrokeLabel = new Label("Line Stroke Width:");
            TooltipHelper.install(
                    "Width in pixels for rendering line and polyline\n"
                            + "annotations as training masks.\n"
                            + "Pre-filled from QuPath's annotation stroke thickness.\n\n"
                            + "Thin strokes (<5px) produce sparse training signal from polyline\n"
                            + "annotations -- consider increasing for better training.\n"
                            + "Only affects line/polyline annotations; area annotations are\n"
                            + "filled completely regardless of this setting.",
                    lineStrokeLabel,
                    lineStrokeWidthSpinner);

            grid.add(lineStrokeLabel, 0, row);
            grid.add(lineStrokeWidthSpinner, 1, row);
            row++;

            // Sliver-tile filter (advanced only). Two thresholds connected
            // by an OR: a tile is dropped only when BOTH per-annotation
            // coverage and per-tile labelled fraction fall below their
            // values. Spinner values are percentages -- converted to
            // fractions before being applied to TrainingConfig.
            minAnnotationCoveragePctSpinner =
                    new Spinner<>(0.0, 25.0, DLClassifierPreferences.getDefaultMinAnnotationCoveragePct(), 0.5);
            minAnnotationCoveragePctSpinner.setEditable(true);
            minAnnotationCoveragePctSpinner.setPrefWidth(100);
            minAnnotationCoveragePctSpinner.valueProperty().addListener((obs, o, n) -> {
                if (n != null) DLClassifierPreferences.setDefaultMinAnnotationCoveragePct(n);
            });
            Label minAnnCovLabel = new Label("Min Annotation Coverage (%):");
            TooltipHelper.install(
                    "Drops 'corner sliver' tiles where only a tiny fraction of any\n"
                            + "source annotation lies inside the tile.\n\n"
                            + "Default 5%. Raise this if the disagreement heatmap still shows\n"
                            + "tiles that catch only a few pixels of an annotation; lower it\n"
                            + "(or set to 0) if the filter is rejecting too many tiles.\n\n"
                            + "A tile is dropped only when BOTH this threshold AND the\n"
                            + "Min Tile Label Fraction threshold fail, so tiles deep inside\n"
                            + "huge polygons (low per-annotation coverage but full of label)\n"
                            + "are kept.",
                    minAnnCovLabel, minAnnotationCoveragePctSpinner);
            minAnnCovLabel.visibleProperty().bind(advancedMode);
            minAnnCovLabel.managedProperty().bind(advancedMode);
            minAnnotationCoveragePctSpinner.visibleProperty().bind(advancedMode);
            minAnnotationCoveragePctSpinner.managedProperty().bind(advancedMode);
            grid.add(minAnnCovLabel, 0, row);
            grid.add(minAnnotationCoveragePctSpinner, 1, row);
            row++;

            minTileLabelFractionPctSpinner =
                    new Spinner<>(0.0, 100.0, DLClassifierPreferences.getDefaultMinTileLabelFractionPct(), 5.0);
            minTileLabelFractionPctSpinner.setEditable(true);
            minTileLabelFractionPctSpinner.setPrefWidth(100);
            minTileLabelFractionPctSpinner.valueProperty().addListener((obs, o, n) -> {
                if (n != null) DLClassifierPreferences.setDefaultMinTileLabelFractionPct(n);
            });
            Label minTileLabelFracLabel = new Label("Min Tile Label Fraction (%):");
            TooltipHelper.install(
                    "OR escape for the sliver-tile filter: tiles whose labeled pixels\n"
                            + "cover at least this fraction of the tile are always kept,\n"
                            + "even if their per-annotation coverage is below the threshold\n"
                            + "above.\n\n"
                            + "Default 25%. The clause is meant to protect tiles that sit\n"
                            + "fully inside a huge polygon (per-annotation coverage tiny but\n"
                            + "the tile is mostly labeled). At lower values it would protect\n"
                            + "small slivers too -- 0.5% in a 512px tile is only ~1300\n"
                            + "labeled pixels.\n\n"
                            + "Set to 0 to disable this side of the rule and rely purely on\n"
                            + "Min Annotation Coverage (strictest; may over-filter tiles\n"
                            + "deep inside huge annotations).",
                    minTileLabelFracLabel, minTileLabelFractionPctSpinner);
            minTileLabelFracLabel.visibleProperty().bind(advancedMode);
            minTileLabelFracLabel.managedProperty().bind(advancedMode);
            minTileLabelFractionPctSpinner.visibleProperty().bind(advancedMode);
            minTileLabelFractionPctSpinner.managedProperty().bind(advancedMode);
            grid.add(minTileLabelFracLabel, 0, row);
            grid.add(minTileLabelFractionPctSpinner, 1, row);

            TitledPane pane = new TitledPane("Tiles & Resolution", grid);
            pane.setExpanded(true);
            pane.setStyle("-fx-font-weight: bold;");
            pane.setTooltip(TooltipHelper.create(
                    "Tile size, downsample, surrounding context, overlap, and line stroke width."));
            return pane;
        }

        private TitledPane createLearningRateSection() {
            GridPane grid = newParamGrid();
            int row = 0;

            // Learning rate (advanced only)
            learningRateSpinner = new Spinner<>(0.00001, 1.0, DLClassifierPreferences.getDefaultLearningRate(), 0.0001);
            learningRateSpinner.setEditable(true);
            learningRateSpinner.setPrefWidth(100);
            // Default StringConverter rounds 0.001 to "0.0" - use enough decimal places
            var lrFactory = (SpinnerValueFactory.DoubleSpinnerValueFactory) learningRateSpinner.getValueFactory();
            lrFactory.setConverter(new javafx.util.StringConverter<Double>() {
                @Override
                public String toString(Double value) {
                    return value == null ? "" : String.format(Locale.ROOT, "%.5f", value);
                }

                @Override
                public Double fromString(String string) {
                    try {
                        return Double.parseDouble(string.trim());
                    } catch (NumberFormatException e) {
                        return lrFactory.getValue();
                    }
                }
            });
            Label lrLabel = new Label("Learning Rate:");
            TooltipHelper.install(
                    "Controls the step size during gradient descent.\n"
                            + "Too high: training oscillates or diverges. Too low: training stalls.\n\n"
                            + "Recommended: 1e-4 (0.0001) -- stable for both fresh training and\n"
                            + "continue-training. With discriminative LRs, the encoder gets 1/10th\n"
                            + "this rate (1e-5) and decoder/head get the full rate.\n\n"
                            + "Only increase to 1e-3 if training is very slow to converge and you\n"
                            + "are using OneCycleLR (which auto-finds the optimal max LR).\n\n"
                            + "The LR scheduler will further adjust the rate during training.",
                    lrLabel,
                    learningRateSpinner);
            lrLabel.visibleProperty().bind(advancedMode);
            lrLabel.managedProperty().bind(advancedMode);
            learningRateSpinner.visibleProperty().bind(advancedMode);
            learningRateSpinner.managedProperty().bind(advancedMode);

            grid.add(lrLabel, 0, row);
            grid.add(learningRateSpinner, 1, row);
            row++;

            // LR info label -- updates based on scheduler selection (advanced only)
            lrInfoLabel = new Label();
            lrInfoLabel.setWrapText(true);
            lrInfoLabel.setMaxWidth(Double.MAX_VALUE);
            lrInfoLabel.setStyle("-fx-text-fill: " + ThemeColors.MUTED + "; -fx-font-size: 0.85em;");
            lrInfoLabel.visibleProperty().bind(advancedMode);
            lrInfoLabel.managedProperty().bind(advancedMode);
            grid.add(lrInfoLabel, 0, row, 2, 1);
            row++;

            // Discriminative LR ratio (advanced only)
            discriminativeLrSpinner =
                    new Spinner<>(0.01, 1.0, DLClassifierPreferences.getDefaultDiscriminativeLrRatio(), 0.05);
            discriminativeLrSpinner.setEditable(true);
            discriminativeLrSpinner.setPrefWidth(100);
            var discLrFactory =
                    (SpinnerValueFactory.DoubleSpinnerValueFactory) discriminativeLrSpinner.getValueFactory();
            discLrFactory.setConverter(new javafx.util.StringConverter<Double>() {
                @Override
                public String toString(Double value) {
                    return value == null ? "" : String.format(Locale.ROOT, "%.2f", value);
                }

                @Override
                public Double fromString(String string) {
                    try {
                        return Double.parseDouble(string.trim());
                    } catch (NumberFormatException e) {
                        return discLrFactory.getValue();
                    }
                }
            });
            discLrLabel = new Label("Encoder LR Factor:");
            TooltipHelper.install(
                    "Ratio applied to the base learning rate for encoder layers.\n\n"
                            + "0.1 (default): Encoder trains at 1/10th the decoder LR.\n"
                            + "  Good for ImageNet-pretrained backbones on new domains.\n\n"
                            + "0.3 - 0.5: For histology-pretrained backbones on histology data.\n"
                            + "  The pretrained features are already domain-relevant.\n\n"
                            + "1.0: Same LR for all layers (no discriminative LRs).\n\n"
                            + "Lower values preserve pretrained features more aggressively.\n"
                            + "Only applies when using pretrained weights (not from scratch).",
                    discLrLabel,
                    discriminativeLrSpinner);
            discLrLabel.visibleProperty().bind(advancedMode);
            discLrLabel.managedProperty().bind(advancedMode);
            discriminativeLrSpinner.visibleProperty().bind(advancedMode);
            discriminativeLrSpinner.managedProperty().bind(advancedMode);
            discLrNotApplicableHint = new Label("(N/A from scratch)");
            discLrNotApplicableHint.setStyle("-fx-text-fill: " + ThemeColors.MUTED + "; -fx-font-size: 11px;");
            discLrNotApplicableHint.setVisible(false);
            discLrNotApplicableHint.setManaged(false);
            HBox discLrBox = new HBox(8, discriminativeLrSpinner, discLrNotApplicableHint);
            discLrBox.setAlignment(Pos.CENTER_LEFT);
            grid.add(discLrLabel, 0, row);
            grid.add(discLrBox, 1, row);
            row++;
            updateEncoderLrApplicability();

            // Effective per-group LR display (advanced only)
            effectiveLrLabel = new Label();
            effectiveLrLabel.setWrapText(true);
            effectiveLrLabel.setStyle("-fx-text-fill: " + ThemeColors.MUTED + "; -fx-font-size: 11px;");
            effectiveLrLabel.visibleProperty().bind(advancedMode);
            effectiveLrLabel.managedProperty().bind(advancedMode);
            grid.add(effectiveLrLabel, 0, row, 2, 1);
            row++;

            // Update effective LR display when inputs change
            learningRateSpinner.valueProperty().addListener((obs, o, n) -> updateEffectiveLrLabel());
            discriminativeLrSpinner.valueProperty().addListener((obs, o, n) -> updateEffectiveLrLabel());
            updateEffectiveLrLabel();

            // Weight decay (advanced only)
            weightDecaySpinner = new Spinner<>(0.0, 0.5, DLClassifierPreferences.getDefaultWeightDecay(), 0.005);
            weightDecaySpinner.setEditable(true);
            weightDecaySpinner.setPrefWidth(100);
            var wdFactory = (SpinnerValueFactory.DoubleSpinnerValueFactory) weightDecaySpinner.getValueFactory();
            wdFactory.setConverter(new javafx.util.StringConverter<Double>() {
                @Override
                public String toString(Double value) {
                    return value == null ? "" : String.format(Locale.ROOT, "%.3f", value);
                }

                @Override
                public Double fromString(String string) {
                    try {
                        return Double.parseDouble(string.trim());
                    } catch (NumberFormatException e) {
                        return wdFactory.getValue();
                    }
                }
            });
            Label wdLabel = new Label("Weight Decay:");
            TooltipHelper.install(
                    "L2 regularization strength (AdamW). Penalizes large weights\n" + "to prevent overfitting.\n\n"
                            + "0.01 (default): Good for most training runs.\n"
                            + "0.05 - 0.1: Increase for very small datasets.\n"
                            + "0.001: Decrease for large datasets or from-scratch training.\n"
                            + "0: Disable weight decay entirely.",
                    wdLabel,
                    weightDecaySpinner);
            wdLabel.visibleProperty().bind(advancedMode);
            wdLabel.managedProperty().bind(advancedMode);
            weightDecaySpinner.visibleProperty().bind(advancedMode);
            weightDecaySpinner.managedProperty().bind(advancedMode);
            grid.add(wdLabel, 0, row);
            grid.add(weightDecaySpinner, 1, row);
            row++;

            // LR Scheduler
            schedulerCombo = new ComboBox<>(FXCollections.observableArrayList(
                    "One Cycle", "Cosine Annealing", "Reduce on Plateau", "Step Decay", "None"));
            schedulerCombo.setMaxWidth(Double.MAX_VALUE);
            schedulerCombo.setValue(mapSchedulerToDisplay(DLClassifierPreferences.getDefaultScheduler()));
            Label schedulerLabel = new Label("LR Scheduler:");
            TooltipHelper.installWithLink(
                    "Learning rate schedule during training:\n\n"
                            + "One Cycle (recommended): Smooth ramp-up then decay.\n"
                            + "  Auto-runs LR finder to choose max learning rate.\n\n"
                            + "Cosine Annealing: Periodic warm restarts.\n"
                            + "  Can escape local minima but may cause LR spikes.\n\n"
                            + "Reduce on Plateau: Halves LR when metric stops improving.\n"
                            + "  Adapts to training dynamics. Good for long runs.\n\n"
                            + "Step Decay: Reduce LR by factor every N epochs.\n"
                            + "  Predictable but requires manual tuning of step schedule.\n\n"
                            + "None: Constant learning rate throughout training.",
                    "https://pytorch.org/docs/stable/optim.html",
                    schedulerLabel,
                    schedulerCombo);

            grid.add(schedulerLabel, 0, row);
            grid.add(schedulerCombo, 1, row);
            row++;

            // Scheduler behavior description -- updates when selection changes
            Label schedulerDesc = new Label();
            schedulerDesc.setWrapText(true);
            schedulerDesc.setStyle("-fx-text-fill: " + ThemeColors.MUTED + "; -fx-font-size: 0.9em;");
            schedulerDesc.setMaxWidth(Double.MAX_VALUE);
            Runnable updateSchedulerDesc = () -> {
                String sel = schedulerCombo.getValue();
                if (sel == null) sel = "";
                int epochs = epochsSpinner.getValue();
                int peakEpoch = Math.max(1, (int) (epochs * 0.3));
                switch (sel) {
                    case "One Cycle" ->
                        schedulerDesc.setText(String.format(
                                "LR ramps up to a peak (auto-found) at ~epoch %d of %d, "
                                        + "then cosine-decays to near zero. Expect validation "
                                        + "volatility during ramp-up (epochs 1-%d). Best "
                                        + "results emerge during the decay phase (epochs %d-%d).",
                                peakEpoch, epochs, peakEpoch, peakEpoch, epochs));
                    case "Reduce on Plateau" ->
                        schedulerDesc.setText(String.format(
                                "Starts at your set learning rate and halves it when "
                                        + "validation stops improving. Stable from epoch 1 -- "
                                        + "no ramp-up volatility. May converge to a slightly "
                                        + "worse optimum than One Cycle. With %d epochs, "
                                        + "expect 3-5 LR reductions.",
                                epochs));
                    case "Cosine Annealing" ->
                        schedulerDesc.setText("Periodically decays LR to zero then warm-restarts. "
                                + "Can help escape local minima but causes periodic "
                                + "LR spikes that may destabilize minority classes.");
                    case "Step Decay" ->
                        schedulerDesc.setText("Reduces LR by a fixed factor every N epochs. "
                                + "Predictable but requires manual tuning of the "
                                + "step schedule.");
                    case "None" ->
                        schedulerDesc.setText("Constant learning rate throughout training. Only "
                                + "useful for short experiments or debugging.");
                    default -> schedulerDesc.setText("");
                }
            };
            schedulerCombo.valueProperty().addListener((obs, old, val) -> {
                updateSchedulerDesc.run();
                updateLrInfoLabel();
            });
            // epochsSpinner lives in createDurationSection; this listener is
            // registered here because updateSchedulerDesc is defined here.
            epochsSpinner.valueProperty().addListener((obs, old, val) -> updateSchedulerDesc.run());
            updateSchedulerDesc.run();
            grid.add(schedulerDesc, 0, row, 2, 1);
            row++;

            // Auto-find learning rate (LR Finder presweep toggle)
            useLrFinderCheck = new CheckBox("Auto-find learning rate (LR Finder)");
            useLrFinderCheck.setSelected(DLClassifierPreferences.isDefaultUseLrFinder());
            TooltipHelper.install(
                    useLrFinderCheck,
                    "Run a 100-iteration LR Finder presweep before training to pick\n"
                            + "a good OneCycleLR peak learning rate.\n\n"
                            + "When to disable:\n"
                            + "- Training a tiny model where the presweep is a big fraction of\n"
                            + "  total training time\n"
                            + "- You already know a good learning rate for this task\n\n"
                            + "When disabled, max_lr = base_lr * sqrt(batch_size / 8) is used.\n"
                            + "Only affects training when the scheduler is OneCycleLR.");
            // Disable when the scheduler isn't OneCycleLR -- the backend
            // ignores the toggle elsewhere, so a stuck-on checkbox misleads.
            Runnable updateLrFinderApplicability = () -> {
                String sched = schedulerCombo.getValue();
                boolean applicable = "One Cycle".equals(sched);
                useLrFinderCheck.setDisable(!applicable);
            };
            schedulerCombo.valueProperty().addListener((obs, o, n) -> updateLrFinderApplicability.run());
            updateLrFinderApplicability.run();
            grid.add(useLrFinderCheck, 0, row, 2, 1);
            row++;

            TitledPane pane = new TitledPane("Learning Rate & Optimizer", grid);
            pane.setExpanded(false);
            pane.setStyle("-fx-font-weight: bold;");
            pane.setTooltip(
                    TooltipHelper.create("Learning rate, encoder LR factor, weight decay, scheduler, and LR Finder."));
            return pane;
        }

        private TitledPane createLossSection() {
            GridPane grid = newParamGrid();
            int row = 0;

            // Loss function
            lossFunctionCombo = new ComboBox<>(FXCollections.observableArrayList(
                    "Cross Entropy + Dice", "Cross Entropy",
                    "Focal + Dice", "Focal",
                    "Boundary-softened CE", "Boundary-softened CE + Dice",
                    "Lovasz-Softmax", "CE + Lovasz-Softmax"));
            lossFunctionCombo.setMaxWidth(Double.MAX_VALUE);
            lossFunctionCombo.setValue(mapLossFunctionToDisplay(DLClassifierPreferences.getDefaultLossFunction()));
            Label lossLabel = new Label("Loss Function:");
            TooltipHelper.installWithLink(
                    "Loss function for training:\n\n"
                            + "CE + Dice (recommended): Combines per-pixel Cross Entropy with\n"
                            + "  region overlap Dice loss. Modern standard for segmentation.\n\n"
                            + "Cross Entropy: Per-pixel classification loss only.\n\n"
                            + "Focal + Dice: Focal loss down-weights easy pixels via\n"
                            + "  (1-p)^gamma, combined with Dice. Best when some regions\n"
                            + "  are much harder than others (e.g., small structures).\n\n"
                            + "Focal: Focal loss only (no Dice component).\n\n"
                            + "Boundary-softened CE: CE with per-pixel distance-transform\n"
                            + "  weighting. Down-weights pixels near class boundaries in\n"
                            + "  the annotation. Use when manual annotations have noisy /\n"
                            + "  imprecise edges. Reference: inverse of Ronneberger 2015\n"
                            + "  boundary weighting.\n\n"
                            + "Boundary-softened CE + Dice: combines the above with Dice,\n"
                            + "  recommended when edge noise is the main error source.\n\n"
                            + "Lovasz-Softmax: directly optimizes mean IoU. Best used\n"
                            + "  after a CE warmup (or as CE + Lovasz). No hyperparameters.\n"
                            + "  Berman et al., CVPR 2018 (arXiv:1705.08790).\n\n"
                            + "CE + Lovasz-Softmax: CE provides stable early gradient,\n"
                            + "  Lovasz pushes directly toward IoU. OHEM is disabled\n"
                            + "  for the two Lovasz variants (Lovasz is a sorted-\n"
                            + "  errors surrogate, not a per-pixel loss).\n\n"
                            + "OHEM composes with all other variants:\n"
                            + "- With CE / CE+Dice: top-K of the per-pixel CE.\n"
                            + "- With Focal / Focal+Dice: the focal modulation\n"
                            + "  (1-p_t)^gamma is applied BEFORE the top-K sort\n"
                            + "  (OHEMFocalLoss), so focal_gamma is preserved.\n"
                            + "- With Boundary-softened CE: the boundary weight\n"
                            + "  map is applied BEFORE top-K, pushing edge\n"
                            + "  annotation noise out of the hard set and\n"
                            + "  focusing OHEM capacity on interior errors.\n\n"
                            + "Class weights apply everywhere: CE, Focal, Boundary-\n"
                            + "softened CE, and Lovasz-Softmax (all variants).",
                    "https://smp.readthedocs.io/en/latest/losses.html",
                    lossLabel,
                    lossFunctionCombo);

            Label lossRecommendedHint = new Label("(recommended)");
            lossRecommendedHint.setStyle("-fx-text-fill: " + ThemeColors.MUTED + "; -fx-font-size: 11px;");
            Runnable updateLossHint = () -> {
                String v = lossFunctionCombo.getValue();
                boolean show = "Cross Entropy + Dice".equals(v);
                lossRecommendedHint.setVisible(show);
                lossRecommendedHint.setManaged(show);
            };
            lossFunctionCombo.valueProperty().addListener((obs, o, n) -> updateLossHint.run());
            updateLossHint.run();

            grid.add(lossLabel, 0, row);
            HBox lossBox = new HBox(8, lossFunctionCombo, lossRecommendedHint);
            lossBox.setAlignment(Pos.CENTER_LEFT);
            grid.add(lossBox, 1, row);
            row++;

            // Focal gamma (visible only when focal variant selected)
            focalGammaLabel = new Label("Focal Gamma:");
            focalGammaSpinner = new Spinner<>(new SpinnerValueFactory.DoubleSpinnerValueFactory(
                    0.5, 5.0, DLClassifierPreferences.getDefaultFocalGamma(), 0.5));
            focalGammaSpinner.setEditable(true);
            TooltipHelper.install(
                    "Focal loss focusing parameter (gamma). Down-weights\n"
                            + "easy pixels so the model pays more attention to mistakes.\n\n"
                            + "  gamma=0: equivalent to standard Cross Entropy\n"
                            + "  gamma=1: mild focusing\n"
                            + "  gamma=2: standard (recommended)\n"
                            + "  gamma=3-5: aggressive focusing for very hard regions\n\n"
                            + "When to use: your classes have very different difficulty\n"
                            + "levels (e.g., small structures surrounded by large easy\n"
                            + "regions). Unlike OHEM, focal loss keeps ALL pixels but\n"
                            + "gradually reduces the weight of confident predictions.\n"
                            + "Good first step before trying the more aggressive OHEM.",
                    focalGammaLabel,
                    focalGammaSpinner);
            boolean focalSelected = isFocalLossSelected(lossFunctionCombo.getValue());
            focalGammaLabel.setVisible(focalSelected);
            focalGammaLabel.setManaged(focalSelected);
            focalGammaSpinner.setVisible(focalSelected);
            focalGammaSpinner.setManaged(focalSelected);
            grid.add(focalGammaLabel, 0, row);
            grid.add(focalGammaSpinner, 1, row);
            row++;

            // Boundary-softening params (visible only when a boundary_ce*
            // variant is selected). sigma controls the EDT falloff length;
            // w_min is the floor weight applied at exact boundaries.
            boundarySigmaLabel = new Label("Boundary Sigma (px):");
            boundarySigmaSpinner = new Spinner<>(new SpinnerValueFactory.DoubleSpinnerValueFactory(
                    0.5, 32.0, DLClassifierPreferences.getDefaultBoundarySigma(), 0.5));
            boundarySigmaSpinner.setEditable(true);
            TooltipHelper.install(
                    "Boundary-softening falloff length in pixels.\n\n" + "Each pixel's CE loss is weighted by\n"
                            + "  w = w_min + (1 - w_min) * (1 - exp(-d / sigma))\n"
                            + "where d is the Euclidean distance to the nearest\n"
                            + "annotation boundary. Larger sigma = wider soft band.\n\n"
                            + "  sigma=1-2 px: very tight band (strict).\n"
                            + "  sigma=3 px (default): matches typical annotator\n"
                            + "    jitter on 256-px tiles.\n"
                            + "  sigma=5-10 px: aggressive softening; try when edge\n"
                            + "    noise is severe (e.g. polygon-traced annotations).\n\n"
                            + "Tile size divided by 2^depth (for Tiny UNet depth=4, that's\n"
                            + "16 px) is a reasonable upper bound -- beyond that most\n"
                            + "pixels are 'near' a boundary and the weighting does nothing.",
                    boundarySigmaLabel,
                    boundarySigmaSpinner);

            boundaryWMinLabel = new Label("Boundary Floor Weight:");
            boundaryWMinSpinner = new Spinner<>(new SpinnerValueFactory.DoubleSpinnerValueFactory(
                    0.0, 1.0, DLClassifierPreferences.getDefaultBoundaryWMin(), 0.05));
            boundaryWMinSpinner.setEditable(true);
            TooltipHelper.install(
                    "Minimum weight applied at an exact annotation boundary.\n\n"
                            + "  w_min=0.0: edges contribute no gradient at all\n"
                            + "    (equivalent to setting the annotation boundary\n"
                            + "    as an ignore band).\n"
                            + "  w_min=0.1 (default): edges contribute 10% of\n"
                            + "    interior gradient. Safe starting point.\n"
                            + "  w_min=1.0: no softening (equivalent to plain CE).\n\n"
                            + "Pair with sigma to shape the curve: (sigma=3, w_min=0.1)\n"
                            + "means boundary pixels get 10% weight, recovering to ~63%\n"
                            + "at distance = sigma and ~95% at distance = 3 * sigma.",
                    boundaryWMinLabel, boundaryWMinSpinner);

            boolean boundarySelected = isBoundaryLossSelected(lossFunctionCombo.getValue());
            boundarySigmaLabel.setVisible(boundarySelected);
            boundarySigmaLabel.setManaged(boundarySelected);
            boundarySigmaSpinner.setVisible(boundarySelected);
            boundarySigmaSpinner.setManaged(boundarySelected);
            boundaryWMinLabel.setVisible(boundarySelected);
            boundaryWMinLabel.setManaged(boundarySelected);
            boundaryWMinSpinner.setVisible(boundarySelected);
            boundaryWMinSpinner.setManaged(boundarySelected);
            grid.add(boundarySigmaLabel, 0, row);
            grid.add(boundarySigmaSpinner, 1, row);
            row++;
            grid.add(boundaryWMinLabel, 0, row);
            grid.add(boundaryWMinSpinner, 1, row);
            row++;

            // Single listener handles both conditional parameter groups.
            lossFunctionCombo.valueProperty().addListener((obs, oldVal, newVal) -> {
                boolean showFocal = isFocalLossSelected(newVal);
                focalGammaLabel.setVisible(showFocal);
                focalGammaLabel.setManaged(showFocal);
                focalGammaSpinner.setVisible(showFocal);
                focalGammaSpinner.setManaged(showFocal);
                boolean showBoundary = isBoundaryLossSelected(newVal);
                boundarySigmaLabel.setVisible(showBoundary);
                boundarySigmaLabel.setManaged(showBoundary);
                boundarySigmaSpinner.setVisible(showBoundary);
                boundarySigmaSpinner.setManaged(showBoundary);
                boundaryWMinLabel.setVisible(showBoundary);
                boundaryWMinLabel.setManaged(showBoundary);
                boundaryWMinSpinner.setVisible(showBoundary);
                boundaryWMinSpinner.setManaged(showBoundary);
            });

            // OHEM hard pixel % (END / target value).
            // Minimum is 5% to match the tooltip's "5% = very aggressive"
            // guidance; the previous 10% floor blocked the tooltip's own
            // recommendation.
            ohemSpinner = new Spinner<>(new SpinnerValueFactory.IntegerSpinnerValueFactory(
                    5, 100, DLClassifierPreferences.getDefaultOhemHardPixelPct(), 5));
            ohemSpinner.setEditable(true);
            Label ohemLabel = new Label("Hard Pixel End %:");
            TooltipHelper.install(
                    "Online Hard Example Mining (OHEM): each batch, keep only the\n"
                            + "hardest N% of pixels and ignore the rest. Resets every batch\n"
                            + "(not cumulative across epochs).\n\n"
                            + "This value is the END / target ratio training converges to.\n"
                            + "Combined with Hard Pixel Start %, you can anneal from a\n"
                            + "wide start to a narrow end, or just hold a fixed ratio.\n\n"
                            + "100% = all pixels (no OHEM).\n"
                            + "25% = keep only the hardest quarter -- aggressive.\n"
                            + "5% = very aggressive, focuses almost entirely on mistakes.\n\n"
                            + "When to use: your images have large uniform regions (e.g.,\n"
                            + "background, empty glass) that the model learns quickly. Without\n"
                            + "OHEM, easy pixels dominate training and the model spends most\n"
                            + "of its time on regions it already classifies correctly. With\n"
                            + "OHEM, training focuses on boundaries and confusing regions\n"
                            + "where accuracy actually needs improvement.\n\n"
                            + "Tip: try Focal loss first as a softer alternative -- it\n"
                            + "down-weights easy pixels rather than completely ignoring them.\n"
                            + "Note: only affects the pixel-loss component; Dice loss still\n"
                            + "uses all pixels so the model doesn't forget easy classes.",
                    ohemLabel, ohemSpinner);
            grid.add(ohemLabel, 0, row);
            grid.add(ohemSpinner, 1, row);
            row++;

            // OHEM hard pixel % (START value). Visible only when OHEM is active.
            // When start > end, the ratio anneals linearly from start to end
            // over the first 75% of epochs. When start == end, the ratio is
            // constant.
            int defaultStartPct = DLClassifierPreferences.getDefaultOhemHardPixelStartPct();
            // Guard: start must be >= end. If the saved preference is below
            // the current end, clamp it up so the spinner is valid.
            if (defaultStartPct < ohemSpinner.getValue()) {
                defaultStartPct = ohemSpinner.getValue();
            }
            ohemStartSpinner =
                    new Spinner<>(new SpinnerValueFactory.IntegerSpinnerValueFactory(5, 100, defaultStartPct, 5));
            ohemStartSpinner.setEditable(true);
            Label ohemStartLabel = new Label("Hard Pixel Start %:");
            TooltipHelper.install(
                    "Hard Pixel % used at the start of training. Combined with\n"
                            + "Hard Pixel End %, controls whether OHEM anneals or stays fixed.\n\n"
                            + "Start > End: Linearly anneal from Start to End over the first\n"
                            + "  75% of epochs. Lets the model learn basic class distributions\n"
                            + "  from all pixels early, then gradually shift focus to hard\n"
                            + "  cases (boundaries, confusing regions).\n\n"
                            + "Start == End: Fixed at that value throughout training.\n"
                            + "  Use this when continuing training from an existing model\n"
                            + "  that has already learned the easy pixels -- skip the warm-up\n"
                            + "  and go straight to mining hard examples.\n\n"
                            + "Must be >= Hard Pixel End %.",
                    ohemStartLabel, ohemStartSpinner);
            // Hide the schedule combo -- behavior is now derived from start vs end.
            ohemScheduleLabel = new Label("Hard Pixel Schedule:");
            ohemScheduleCombo = new ComboBox<>(FXCollections.observableArrayList("Fixed", "Anneal"));
            ohemScheduleLabel.setVisible(false);
            ohemScheduleLabel.setManaged(false);
            ohemScheduleCombo.setVisible(false);
            ohemScheduleCombo.setManaged(false);

            boolean ohemActive = ohemSpinner.getValue() < 100;
            // Disable rather than hide so the row doesn't reflow as the user
            // tunes the Hard Pixel spinner. Visibility-flipping yanked the
            // controls out of the layout completely, which the persona pass
            // flagged as "looks like a rendering bug" (audit item 12).
            ohemStartLabel.setDisable(!ohemActive);
            ohemStartSpinner.setDisable(!ohemActive);
            ohemSpinner.valueProperty().addListener((obs, old, val) -> {
                boolean active = val != null && val < 100;
                ohemStartLabel.setDisable(!active);
                ohemStartSpinner.setDisable(!active);
                // Enforce start >= end whenever end changes.
                if (val != null && ohemStartSpinner.getValue() < val) {
                    ohemStartSpinner.getValueFactory().setValue(val);
                }
            });
            ohemStartSpinner.valueProperty().addListener((obs, old, val) -> {
                // Enforce start >= end whenever start changes.
                if (val != null && val < ohemSpinner.getValue()) {
                    ohemStartSpinner.getValueFactory().setValue(ohemSpinner.getValue());
                }
            });
            grid.add(ohemStartLabel, 0, row);
            grid.add(ohemStartSpinner, 1, row);
            row++;

            // OHEM pixel-selection strategy. Visible only when OHEM is active.
            ohemAdaptiveFloorCheck = new CheckBox("Adaptive per-class floor");
            ohemAdaptiveFloorCheck.setSelected(DLClassifierPreferences.isDefaultOhemAdaptiveFloor());
            TooltipHelper.install(
                    "Which pixels OHEM keeps when selecting the hardest N%.\n\n"
                            + "UNCHECKED (legacy, per-class proportional):\n"
                            + "  For each class, keep the hardest (hard_ratio * class_count)\n"
                            + "  pixels. The rare class's share of the selected loss matches\n"
                            + "  its natural fraction of the batch -- so if rare is 5% of\n"
                            + "  pixels it stays 5% of the loss. Simple and stable, but\n"
                            + "  weak when class imbalance is extreme.\n\n"
                            + "CHECKED (adaptive, global topk + per-class floor):\n"
                            + "  1. Select the hardest N% globally, ignoring class.\n"
                            + "  2. For every class present in the batch, top it up to at\n"
                            + "     least floor = min(class_count, max(32, k / (2 * num_classes)))\n"
                            + "     with that class's hardest remaining pixels.\n"
                            + "  Lets hard pixels naturally concentrate on whichever class\n"
                            + "  the model is currently failing (usually the minority),\n"
                            + "  while guaranteeing no present class drops to zero pixels.\n\n"
                            + "Try this when rare classes stagnate while majority classes\n"
                            + "are already near IoU 1.0 and OHEM doesn't seem to help.",
                    ohemAdaptiveFloorCheck);

            boolean ohemActiveNow = ohemSpinner.getValue() < 100;
            ohemAdaptiveFloorCheck.setDisable(!ohemActiveNow);
            ohemSpinner.valueProperty().addListener((obs, old, val) -> {
                boolean active = val != null && val < 100;
                ohemAdaptiveFloorCheck.setDisable(!active);
            });
            grid.add(ohemAdaptiveFloorCheck, 0, row, 2, 1);
            row++;

            TitledPane pane = new TitledPane("Loss Function", grid);
            pane.setExpanded(false);
            pane.setStyle("-fx-font-weight: bold;");
            pane.setTooltip(TooltipHelper.create(
                    "Loss function selection plus focal, boundary-softening, and OHEM parameters."));
            return pane;
        }

        private TitledPane createPerformanceSection() {
            GridPane grid = newParamGrid();
            int row = 0;

            // Fused optimizer: one-kernel AdamW update, saves 2-5 ms/step on tiny models.
            fusedOptimizerCheck = new CheckBox("Fused optimizer (CUDA only)");
            fusedOptimizerCheck.setSelected(DLClassifierPreferences.isDefaultFusedOptimizer());
            TooltipHelper.install(
                    fusedOptimizerCheck,
                    "Use PyTorch's fused AdamW implementation on NVIDIA GPUs.\n\n" + "Benefits:\n"
                            + "- Single CUDA kernel for the full param update (2-5 ms/step saved)\n"
                            + "- No accuracy change; same math as the standard implementation\n\n"
                            + "Safe to leave enabled. Ignored on CPU, MPS, and older PyTorch (<2.0).\n"
                            + "Disable only if you hit a CUDA kernel error that mentions 'fused'.");
            grid.add(fusedOptimizerCheck, 0, row, 2, 1);
            row++;

            // Progressive resizing
            progressiveResizeCheck = new CheckBox("Progressive resizing");
            progressiveResizeCheck.setSelected(DLClassifierPreferences.isDefaultProgressiveResize());
            TooltipHelper.install(
                    progressiveResizeCheck,
                    "Train at half tile resolution for the first 40% of epochs,\n"
                            + "then switch to full resolution.\n\n"
                            + "Benefits:\n"
                            + "- Faster early training (4x fewer pixels)\n"
                            + "- Acts as regularization (prevents overfitting)\n"
                            + "- Helps model learn coarse features first\n\n"
                            + "When to use: you have limited training data and the model\n"
                            + "overfits before learning good features. Also helpful for\n"
                            + "long training runs where you want faster initial epochs.\n"
                            + "Leave unchecked for standard training or when you have\n"
                            + "plenty of annotated data.");

            grid.add(progressiveResizeCheck, 0, row, 2, 1);
            row++;

            // GPU augmentation via kornia (experimental, opt-in).
            gpuAugmentationCheck = new CheckBox("GPU augmentation (experimental, CUDA only)");
            gpuAugmentationCheck.setSelected(DLClassifierPreferences.isDefaultGpuAugmentation());
            TooltipHelper.installWithLink(
                    gpuAugmentationCheck,
                    "Run data augmentation on the GPU via kornia instead of on\n"
                            + "the CPU via albumentations. When the in-memory dataset\n"
                            + "preload is active, CPU augmentation is the dominant cost\n"
                            + "per batch; moving it to the GPU can speed up an epoch\n"
                            + "10-20x on small models.\n\n"
                            + "Covered augmentations:\n"
                            + "- Horizontal / vertical flip, 90 deg rotation\n"
                            + "- Color jitter (brightfield) or brightness/contrast (other)\n"
                            + "- Low-probability Gaussian noise and blur\n\n"
                            + "Skipped on the GPU path (still available via CPU):\n"
                            + "- Elastic transform, grid distortion, arbitrary-angle rotation\n\n"
                            + "Safe to leave off. Silently falls back to CPU albumentations\n"
                            + "when kornia is not installed or the device is not CUDA.",
                    "https://kornia.readthedocs.io/en/latest/augmentation.html");
            grid.add(gpuAugmentationCheck, 0, row, 2, 1);
            row++;

            // torch.compile at training (experimental, Linux+CUDA only).
            // Disable the checkbox on non-Linux hosts: triton is the Inductor
            // backend for GPU kernel generation and does not install cleanly on
            // Windows or macOS today, so even if the user toggled it the Python
            // side would log "torch.compile is Linux-gated" and fall back. Grey
            // the box + append a hint so that gate is visible in the UI.
            boolean isLinux =
                    System.getProperty("os.name", "").toLowerCase(Locale.ROOT).contains("linux");
            String compileLabel = isLinux
                    ? "torch.compile (experimental, Linux+CUDA)"
                    : "torch.compile (Linux-only, disabled on this OS)";
            useTorchCompileCheck = new CheckBox(compileLabel);
            useTorchCompileCheck.setSelected(isLinux && DLClassifierPreferences.isDefaultUseTorchCompile());
            useTorchCompileCheck.setDisable(!isLinux);
            TooltipHelper.installWithLink(
                    useTorchCompileCheck,
                    "Wrap the training model with torch.compile(mode=\"reduce-overhead\")\n"
                            + "for kernel fusion and CUDA graph capture. On tiny models this is\n"
                            + "usually a 1.4-2x steady-state speedup after the compile cost\n"
                            + "(~15-40 s on the first iteration).\n\n"
                            + "Requirements auto-checked at runtime:\n"
                            + "- Linux host (triton does not install cleanly on Windows yet)\n"
                            + "- CUDA GPU with compute capability 7.0+ (Volta or newer)\n"
                            + "- triton importable in the Python environment\n\n"
                            + "Known caveat: BatchRenorm's in-place buffer updates can trigger\n"
                            + "graph breaks that limit the speedup. For maximum benefit, pair\n"
                            + "with Tiny UNet + norm=gn instead of the default norm=brn.\n\n"
                            + "Safe to leave off. Silently falls back to eager mode on any\n"
                            + "failure; check the training log for the actual outcome.",
                    "https://pytorch.org/docs/stable/generated/torch.compile.html");
            grid.add(useTorchCompileCheck, 0, row, 2, 1);
            row++;

            // In-memory dataset cache mode. Mirrors the global preference but
            // lets the user override per-run from inside the dialog without
            // round-tripping through Preferences.
            inMemoryDatasetCombo = new ComboBox<>(FXCollections.observableArrayList("auto", "on", "off", "bounded"));
            inMemoryDatasetCombo.setValue(DLClassifierPreferences.getDefaultInMemoryDataset());
            inMemoryDatasetCombo.setPrefWidth(140);
            Label inMemLabel = new Label("In-memory dataset:");
            TooltipHelper.install(
                    "Preload training patches into RAM to skip per-batch disk I/O\n"
                            + "and TIFF decode. Picks the dominant per-epoch cost on small\n"
                            + "models trained from local SSD.\n\n"
                            + "auto: preload when the dataset fits in about half of the\n"
                            + "    free RAM; otherwise read from disk.\n"
                            + "on: always preload (may exhaust memory on huge datasets).\n"
                            + "bounded: cap preload at the bounded-cache fraction set in\n"
                            + "    Preferences (default 40% of available RAM).\n"
                            + "off: always stream from disk (legacy behavior).",
                    inMemLabel, inMemoryDatasetCombo);
            grid.add(inMemLabel, 0, row);
            grid.add(inMemoryDatasetCombo, 1, row);
            row++;

            // Refresh the per-epoch / RAM estimate when the user flips this
            // dropdown so the change is visible immediately.
            inMemoryDatasetCombo.valueProperty().addListener((obs, o, n) -> {
                if (lastLoadedClassCount > 0) updateTileEstimateLabel(lastLoadedClassCount, lastLoadedImageCount);
            });

            // DataLoader worker count. 0 = main-thread loading (the safest
            // default; no IPC overhead). >0 forks worker processes that
            // parallelize disk read + CPU augmentation. Helps when the
            // dataset doesn't fit in the in-memory cache and disk is the
            // bottleneck. Capped at 8 (TrainingConfig.Builder clamps too).
            dataLoaderWorkersSpinner = new Spinner<>(0, 8, DLClassifierPreferences.getDefaultDataLoaderWorkers(), 1);
            dataLoaderWorkersSpinner.setEditable(true);
            dataLoaderWorkersSpinner.setPrefWidth(100);
            Label dlwLabel = new Label("DataLoader workers:");
            TooltipHelper.install(
                    "Number of background worker processes the PyTorch DataLoader\n"
                            + "spawns for parallel patch loading and CPU augmentation.\n\n"
                            + "Ignored (set to 0) while In-memory dataset is auto or on;\n"
                            + "set it to off or bounded to use workers.\n\n"
                            + "0: load on the main thread (default; no IPC overhead).\n"
                            + "1-2: helpful when disk I/O dominates and the in-memory\n"
                            + "     cache is off or bounded below the dataset size.\n"
                            + "4-8: only useful on workstations with fast NVMe + many cores.\n\n"
                            + "Above 0 the Python worker restarts once, to move Appose's\n"
                            + "protocol off the streams those workers would inherit.\n"
                            + "Without that, training hangs before the first batch\n"
                            + "(appose#31). If it does hang, set this back to 0.\n\n"
                            + "Note: on Windows each worker re-imports the Python module\n"
                            + "and can leak ~200 MB; start small and only raise if disk\n"
                            + "throughput is clearly the bottleneck in training logs.",
                    dlwLabel,
                    dataLoaderWorkersSpinner);
            grid.add(dlwLabel, 0, row);
            grid.add(dataLoaderWorkersSpinner, 1, row);

            TitledPane pane = new TitledPane("Performance", grid);
            pane.setExpanded(false);
            pane.setStyle("-fx-font-weight: bold;");
            pane.setTooltip(
                    TooltipHelper.create("Optional speed/accuracy trade-offs: fused optimizer, progressive resize, "
                            + "GPU augmentation, torch.compile, in-memory cache, DataLoader workers."));
            return pane;
        }

        private TitledPane createChannelSection() {
            channelPanel = new ChannelSelectionPanel();
            channelPanel.validProperty().addListener((obs, old, valid) -> {
                updateValidation();
                // Channel count affects model layer structure - reload layers when channels become valid
                if (valid) {
                    updateLayerFreezePanel();
                }
            });

            TitledPane pane = new TitledPane("Channel Configuration", channelPanel);
            pane.setExpanded(true);
            pane.setStyle("-fx-font-weight: bold;");
            pane.setTooltip(TooltipHelper.create("Select and order image channels for model input"));
            return pane;
        }

        private TitledPane createClassSection() {
            VBox content = new VBox(10);
            content.setPadding(new Insets(10));

            Label infoLabel = new Label("Select annotation classes to use for training:");
            infoLabel.setStyle("-fx-text-fill: " + ThemeColors.MUTED + ";");

            // Pie chart showing per-class annotation area distribution
            classDistributionChart = new PieChart();
            classDistributionChart.setLegendVisible(false);
            classDistributionChart.setLabelsVisible(true);
            classDistributionChart.setLabelLineLength(10);
            classDistributionChart.setPrefHeight(180);
            classDistributionChart.setMaxHeight(180);
            classDistributionChart.setVisible(false);
            classDistributionChart.setManaged(false);

            classListView = new ListView<>();
            classListView.setCellFactory(lv -> new ClassListCell(advancedMode));
            classListView.setPrefHeight(120);
            TooltipHelper.install(
                    classListView,
                    "Annotation classes found in the selected images.\n"
                            + "At least 2 classes must be selected for training.\n"
                            + "Each class should have representative annotations.\n\n"
                            + "Tip: Line/polyline annotations are recommended over area\n"
                            + "annotations. Lines focus training on class boundaries\n"
                            + "where accuracy matters most, and avoid overtraining on\n"
                            + "easy central regions.\n\n"
                            + "In Show All Settings, a weight spinner beside each class can\n"
                            + "give a rare class more influence (e.g. 2.0).");

            // Add select all / none / rebalance buttons
            Button selectAllBtn = new Button("Select All");
            TooltipHelper.install(selectAllBtn, "Select all annotation classes for training");
            selectAllBtn.setOnAction(e ->
                    classListView.getItems().forEach(item -> item.selected().set(true)));

            Button selectNoneBtn = new Button("Select None");
            TooltipHelper.install(selectNoneBtn, "Deselect all annotation classes");
            selectNoneBtn.setOnAction(e ->
                    classListView.getItems().forEach(item -> item.selected().set(false)));

            Button rebalanceBtn = new Button("Rebalance Classes");
            TooltipHelper.install(
                    rebalanceBtn,
                    "Auto-set weight multipliers to compensate for class imbalance.\n\n"
                            + "Classes with fewer annotated pixels receive higher weights so the\n"
                            + "model pays equal attention to all classes during training.\n\n"
                            + "Works with both area and line annotations. For lines, pixel\n"
                            + "coverage is estimated from line length x stroke width.\n\n"
                            + "Note: Rebalancing weights helps but does NOT replace having\n"
                            + "sufficient training data. Adding more annotations for under-\n"
                            + "represented classes will produce better results than relying\n"
                            + "on weight compensation alone.");
            rebalanceBtn.setOnAction(e -> rebalanceClassWeights());

            rebalanceByDefaultCheck = new CheckBox("Rebalance by default");
            rebalanceByDefaultCheck.setSelected(DLClassifierPreferences.isRebalanceByDefault());
            rebalanceByDefaultCheck
                    .selectedProperty()
                    .addListener((obs, old, newVal) -> DLClassifierPreferences.setRebalanceByDefault(newVal));
            TooltipHelper.install(
                    rebalanceByDefaultCheck,
                    "Automatically rebalance class weights when classes are loaded.\n\n"
                            + "When checked, class weights are auto-set each time you load\n"
                            + "classes, so underrepresented classes receive higher weights.\n"
                            + "You can still manually adjust weights after loading.");

            // Rebalance controls: advanced-only
            rebalanceBtn.visibleProperty().bind(advancedMode);
            rebalanceBtn.managedProperty().bind(advancedMode);
            rebalanceByDefaultCheck.visibleProperty().bind(advancedMode);
            rebalanceByDefaultCheck.managedProperty().bind(advancedMode);

            // Refresh chart visibility when toggling modes
            advancedMode.addListener((obs, old, newVal) -> refreshPieChart());

            HBox buttonBox = new HBox(10, selectAllBtn, selectNoneBtn, rebalanceBtn);

            content.getChildren()
                    .addAll(infoLabel, classDistributionChart, classListView, rebalanceByDefaultCheck, buttonBox);

            TitledPane pane = new TitledPane("Annotation Classes", content);
            pane.setExpanded(true);
            pane.setStyle("-fx-font-weight: bold;");
            pane.setTooltip(TooltipHelper.create("Select which annotation classes to include in training"));
            return pane;
        }

        private TitledPane createAugmentationSection() {
            VBox content = new VBox(8);
            content.setPadding(new Insets(10));

            flipHorizontalCheck = new CheckBox("Horizontal flip");
            flipHorizontalCheck.setSelected(DLClassifierPreferences.isAugFlipHorizontal());
            TooltipHelper.install(
                    flipHorizontalCheck,
                    "Randomly mirror tiles left-right during training.\n"
                            + "Effective for tissue where orientation is arbitrary.\n"
                            + "Almost always beneficial; disable only if horizontal\n"
                            + "orientation carries meaning in your images.");

            flipVerticalCheck = new CheckBox("Vertical flip");
            flipVerticalCheck.setSelected(DLClassifierPreferences.isAugFlipVertical());
            TooltipHelper.install(
                    flipVerticalCheck,
                    "Randomly mirror tiles top-bottom during training.\n" + "Same rationale as horizontal flip.\n"
                            + "Safe to enable for most histopathology images.");

            rotationCheck = new CheckBox("Random rotation (90 deg)");
            rotationCheck.setSelected(DLClassifierPreferences.isAugRotation());
            TooltipHelper.install(
                    rotationCheck,
                    "Randomly rotate tiles by 0/90/180/270 degrees.\n"
                            + "Preserves pixel alignment (no interpolation artifacts).\n"
                            + "Beneficial when tissue structures have no preferred\n"
                            + "orientation. Combines well with flips for 8x augmentation.");

            // Intensity augmentation mode (replaces color jitter checkbox)
            Label intensityLabel = new Label("Intensity augmentation:");
            intensityAugCombo = new ComboBox<>(FXCollections.observableArrayList(
                    "None", "Brightfield (color jitter)", "Fluorescence (per-channel)"));
            intensityAugCombo.setValue(mapIntensityModeToDisplay(DLClassifierPreferences.getAugIntensityMode()));
            intensityAugCombo.setMaxWidth(Double.MAX_VALUE);
            // Track manual user changes so auto-detection doesn't override
            intensityAugCombo.setOnAction(e -> intensityAugUserModified = true);
            TooltipHelper.install(
                    "Intensity augmentation mode.\n\n" + "None: No intensity/color transforms.\n\n"
                            + "Brightfield: Correlated brightness, contrast, and gamma\n"
                            + "  across all channels. Recommended for H&E stained images.\n\n"
                            + "Fluorescence: Independent random intensity scaling per channel.\n"
                            + "  Recommended for fluorescence or multi-spectral images where\n"
                            + "  each channel is an independent signal.",
                    intensityLabel,
                    intensityAugCombo);
            HBox intensityRow = new HBox(10, intensityLabel, intensityAugCombo);
            intensityRow.setAlignment(Pos.CENTER_LEFT);

            elasticCheck = new CheckBox("Elastic deformation");
            elasticCheck.setSelected(DLClassifierPreferences.isAugElasticDeform());
            TooltipHelper.installWithLink(
                    elasticCheck,
                    "Apply smooth random spatial deformations to tiles.\n"
                            + "Simulates tissue distortion and cutting artifacts.\n"
                            + "Computationally expensive but effective for histopathology.\n"
                            + "May reduce training speed by ~30%.\n\n"
                            + "Most beneficial when training data is limited and the\n"
                            + "model needs to handle shape variations in the tissue.",
                    "https://albumentations.ai/docs/");

            // Advanced augmentation button -- opens a popup for strength/probability tuning.
            // Visible only in advanced mode; bound below via advancedMode binding.
            Button advancedAugButton = new Button("Advanced augmentation settings...");
            TooltipHelper.install(
                    advancedAugButton,
                    "Fine-tune augmentation strengths and probabilities:\n"
                            + "brightness/contrast/gamma limits, elastic alpha/sigma,\n"
                            + "noise std, and per-augmentation probabilities.\n\n"
                            + "Defaults match the built-in augmentation pipeline --\n"
                            + "changes here override those defaults for all future training runs.");
            advancedAugButton.setOnAction(e -> {
                AdvancedAugmentationDialog dialog = new AdvancedAugmentationDialog(
                        advancedAugButton.getScene() != null
                                ? advancedAugButton.getScene().getWindow()
                                : null);
                dialog.showAndWait();
            });
            advancedAugButton.visibleProperty().bind(advancedMode);
            advancedAugButton.managedProperty().bind(advancedMode);

            content.getChildren()
                    .addAll(
                            flipHorizontalCheck,
                            flipVerticalCheck,
                            rotationCheck,
                            intensityRow,
                            elasticCheck,
                            advancedAugButton);

            TitledPane pane = new TitledPane("Data Augmentation", content);
            pane.setExpanded(false); // Collapsed by default
            pane.setStyle("-fx-font-weight: bold;");
            pane.setTooltip(TooltipHelper.create("Configure data augmentation to improve model generalization"));
            return pane;
        }

        private VBox createErrorSummaryPanel() {
            errorSummaryPanel = new VBox(5);
            errorSummaryPanel.setStyle("-fx-background-color: " + ThemeColors.WARNING_BG + "; " + "-fx-border-color: "
                    + ThemeColors.WARNING_BORDER + "; "
                    + "-fx-border-width: 1px; "
                    + "-fx-padding: 10px;");
            errorSummaryPanel.setVisible(false);
            errorSummaryPanel.setManaged(false);

            Label errorTitle = new Label("Please fix the following errors:");
            errorTitle.setStyle("-fx-font-weight: bold; -fx-text-fill: " + ThemeColors.WARNING + ";");

            errorListBox = new VBox(3);

            errorSummaryPanel.getChildren().addAll(errorTitle, errorListBox);
            return errorSummaryPanel;
        }

        /**
         * Loads classes from all selected project images as a union.
         * Runs image reading on a background thread to avoid blocking the FX thread.
         */
        private void loadClassesFromSelectedImages() {
            List<ImageSelectionItem> selectedItems = imageSelectionList.getItems().stream()
                    .filter(item -> item.selected.get())
                    .collect(Collectors.toList());

            if (selectedItems.isEmpty()) {
                return;
            }

            loadClassesButton.setDisable(true);
            loadClassesButton.setText("Loading classes...");

            // Capture stroke width on FX thread before async work -- used to
            // estimate pixel coverage for line/polyline annotations
            final int strokeWidth = lineStrokeWidthSpinner.getValue();

            CompletableFuture.runAsync(() -> {
                // Accumulate classes and effective pixel coverage across all selected images.
                // For area annotations, coverage = ROI area.
                // For line annotations, coverage = path length * stroke width.
                // This allows rebalancing to work with line annotations, which are
                // the recommended annotation style for boundary-focused training.
                Map<String, PathClass> classMap = new TreeMap<>();
                Map<String, Double> classAreas = new LinkedHashMap<>();
                ImageData<BufferedImage> firstImageData = null;
                boolean foundLineAnnotations = false;

                // Collect pixel sizes from all selected images for spatial info display
                Set<Double> pixelSizes = new LinkedHashSet<>();
                // Annotation geometry per image, so patch counts can be
                // recomputed live by the exporter's own sampler
                List<HudImage> captured = new ArrayList<>();

                for (ImageSelectionItem selItem : selectedItems) {
                    try {
                        ImageData<BufferedImage> data = selItem.entry.readImageData();
                        List<PatchCountEstimator.ClassedRoi> rois = new ArrayList<>();

                        // Keep the first image's data for channel initialization
                        if (firstImageData == null) {
                            firstImageData = data;
                        }

                        // Collect pixel size from each image
                        try {
                            double ps = data.getServer().getPixelCalibration().getAveragedPixelSizeMicrons();
                            if (!Double.isNaN(ps) && ps > 0) {
                                // Round to 4 decimal places for comparison
                                pixelSizes.add(Math.round(ps * 10000.0) / 10000.0);
                            }
                        } catch (Exception e) {
                            logger.debug(
                                    "Could not read pixel size from '{}': {}",
                                    selItem.entry.getImageName(),
                                    e.getMessage());
                        }

                        for (PathObject annotation : data.getHierarchy().getAnnotationObjects()) {
                            PathClass pathClass = annotation.getPathClass();
                            if (pathClass != null && !pathClass.isDerivedClass()) {
                                classMap.putIfAbsent(pathClass.getName(), pathClass);
                                rois.add(new PatchCountEstimator.ClassedRoi(pathClass.getName(), annotation.getROI()));

                                // Estimate effective pixel coverage:
                                // - Line/polyline ROIs have getArea()=0, so use
                                //   path length * stroke width as the pixel count
                                // - Area ROIs use geometric area directly
                                // - Mixed annotations (some lines, some areas) sum naturally
                                var roi = annotation.getROI();
                                double coverage;
                                if (roi.isLine()) {
                                    coverage = roi.getLength() * strokeWidth;
                                    foundLineAnnotations = true;
                                } else {
                                    coverage = roi.getArea();
                                }
                                classAreas.merge(pathClass.getName(), coverage, Double::sum);
                            }
                        }
                        captured.add(new HudImage(
                                selItem,
                                new PatchCountEstimator.ImageAnnotations(
                                        selItem.entry.getImageName(),
                                        data.getServer().getWidth(),
                                        data.getServer().getHeight(),
                                        rois)));

                        // The first image is kept open until the channel panel has been filled from it.
                        if (data != firstImageData) {
                            try {
                                data.getServer().close();
                            } catch (Exception e) {
                                logger.debug("Error closing image server: {}", e.getMessage());
                            }
                        }
                    } catch (Exception e) {
                        logger.warn("Could not read image '{}': {}", selItem.entry.getImageName(), e.getMessage());
                    }
                }

                final ImageData<BufferedImage> channelImageData = firstImageData;
                final Map<String, PathClass> finalClassMap = classMap;
                final Map<String, Double> finalClassAreas = classAreas;
                final Set<Double> finalPixelSizes = new LinkedHashSet<>(pixelSizes);
                final boolean finalHasLineAnnotations = foundLineAnnotations;
                final List<HudImage> finalCaptured = List.copyOf(captured);

                Platform.runLater(() -> {
                    // Track whether selected images contain line annotations
                    // (used to conditionally show line stroke width in basic mode)
                    hasLineAnnotations = finalHasLineAnnotations;
                    updateLineStrokeVisibility();

                    // Update native pixel size for spatial info labels
                    if (finalPixelSizes.size() == 1) {
                        nativePixelSizeMicrons = finalPixelSizes.iterator().next();
                    } else {
                        // Mixed or missing pixel sizes -- can't show physical units
                        nativePixelSizeMicrons = Double.NaN;
                    }
                    updateSpatialInfoLabels();

                    // Initialize channel panel from first image
                    if (channelImageData != null) {
                        channelPanel.setImageData(channelImageData);
                        channelPanel.autoConfigureForImageType(
                                channelImageData.getImageType(),
                                channelImageData.getServer().nChannels());

                        // Auto-select appropriate intensity mode based on image type,
                        // but only if the user hasn't manually changed it
                        if (!intensityAugUserModified) {
                            if (!isBrightfield(channelImageData)) {
                                intensityAugCombo.setValue("Fluorescence (per-channel)");
                            } else {
                                intensityAugCombo.setValue("Brightfield (color jitter)");
                            }
                            // Reset flag so programmatic change isn't treated as manual
                            intensityAugUserModified = false;
                        }
                        // Store image type for backbone compatibility check
                        lastImageIsBrightfield = isBrightfield(channelImageData);
                        checkBackboneImageCompatibility();
                        try {
                            channelImageData.getServer().close();
                        } catch (Exception e) {
                            logger.debug("Error closing image server: {}", e.getMessage());
                        }
                    }

                    // Populate class list with union of all classes
                    classListView.getItems().clear();
                    for (Map.Entry<String, PathClass> entry : finalClassMap.entrySet()) {
                        PathClass pathClass = entry.getValue();
                        double area = finalClassAreas.getOrDefault(entry.getKey(), 0.0);
                        ClassItem classItem = new ClassItem(pathClass.getName(), pathClass.getColor(), true, area);
                        classItem.selected().addListener((obs, old, newVal) -> {
                            refreshPieChart();
                            updateValidation();
                            hudInputsChanged();
                        });
                        classListView.getItems().add(classItem);
                    }

                    hudImages = finalCaptured;
                    lastLoadedClassCount = finalClassMap.size();
                    lastLoadedImageCount = selectedItems.size();
                    updateTileEstimateLabel(finalClassMap.size(), selectedItems.size());
                    hudDataLoaded();

                    refreshPieChart();

                    // Populate focus class combo with loaded class names
                    updateFocusClassCombo();

                    // Auto-rebalance class weights if preference is set
                    if (rebalanceByDefaultCheck.isSelected()) {
                        rebalanceClassWeights();
                    }

                    // Restore user-saved class-weight multipliers from a loaded
                    // model AFTER any auto-rebalance, so explicit user choices
                    // take precedence over the rebalance heuristic.
                    applyPendingClassWeightMultipliers();

                    // Enable gated sections
                    classesLoaded = true;
                    setGatedSectionsEnabled(true);

                    // Auto-match classes from source model if one was loaded
                    if (sourceModelClassNames != null && !sourceModelClassNames.isEmpty()) {
                        autoMatchModelClasses();
                    }

                    // Reset button state
                    loadClassesButton.setText("Load Classes from Selected Images");
                    updateLoadClassesButtonState();
                    updateValidation();

                    logger.info("Loaded {} classes from {} images", finalClassMap.size(), selectedItems.size());
                });
            });
        }

        /** Enables/disables the Load Classes button based on whether any images are checked. */
        private void updateLoadClassesButtonState() {
            boolean anySelected = imageSelectionList.getItems().stream().anyMatch(item -> item.selected.get());
            loadClassesButton.setDisable(!anySelected);
        }

        /** Updates the tile estimate label shown after classes are loaded. */
        private void updateTileEstimateLabel(int classCount, int imageCount) {
            if (tileEstimateLabel == null || hudImages.isEmpty()) return;
            int est = estimateTileCount();
            StringBuilder sb = new StringBuilder();
            sb.append(String.format(
                    "Loaded %d classes from %d images. Estimated ~%,d training tiles.", classCount, imageCount, est));
            // Reset placeholder italic styling now that the real estimate is
            // shown -- BEFORE the cache estimate, which sets orange or red when
            // the cache will be declined or overflow RAM. This used to run
            // after it, so the warning colour was always painted over green.
            tileEstimateLabel.setStyle("-fx-text-fill: " + ThemeColors.SUCCESS + "; -fx-font-size: 11px;");
            appendInMemoryCacheEstimate(sb, est);
            tileEstimateLabel.setText(sb.toString());
            tileEstimateLabel.setVisible(true);
            tileEstimateLabel.setManaged(true);
        }

        /**
         * Appends an in-memory dataset cache estimate to the tile-estimate
         * label so the user sees RAM requirements at selection time (not
         * post-mortem during training). Mirrors the Python-side decision
         * (50% ceiling for "auto"; warns if "on" exceeds free RAM).
         */
        private void appendInMemoryCacheEstimate(StringBuilder sb, int tileEst) {
            String mode = inMemoryDatasetCombo != null && inMemoryDatasetCombo.getValue() != null
                    ? inMemoryDatasetCombo.getValue()
                    : DLClassifierPreferences.getDefaultInMemoryDataset();
            if ("off".equals(mode)) {
                sb.append(" In-memory cache: off.");
                tileEstimateLabel.setStyle("-fx-text-fill: " + ThemeColors.SUCCESS + "; -fx-font-size: 11px;");
                return;
            }
            int tile = tileSizeSpinner != null ? tileSizeSpinner.getValue() : 512;
            int chs = 3;
            int bitDepth = 8;
            try {
                if (channelPanel != null && channelPanel.isValid()) {
                    ChannelConfiguration cc = channelPanel.getChannelConfiguration();
                    chs = Math.max(1, cc.getNumChannels());
                    bitDepth = cc.getBitDepth();
                }
            } catch (Exception ignored) {
                // Pre-selection: fall back to RGB 8-bit defaults
            }
            int ctxScale = contextScaleCombo != null ? parseContextScale(contextScaleCombo.getValue()) : 1;
            long totalBytes = PatchCountEstimator.cacheBytes(tileEst, tile, chs, bitDepth, ctxScale > 1);
            double estGb = totalBytes / 1e9;

            long availableBytes = freeRamBytes();

            if (availableBytes <= 0) {
                sb.append(String.format(" In-memory cache: ~%.2f GB (mode=%s).", estGb, mode));
                tileEstimateLabel.setStyle("-fx-text-fill: " + ThemeColors.SUCCESS + "; -fx-font-size: 11px;");
                return;
            }
            double availGb = availableBytes / 1e9;

            String color = ThemeColors.SUCCESS.toString();
            String verdict;
            // Thresholds are the training script's own, shared with the HUD.
            // This label said 25% for the auto ceiling after train.py moved to
            // 50%, so it warned of a declined cache that would in fact load.
            double autoPct = PatchCountEstimator.AUTO_CACHE_FRACTION * 100;
            double boundedPct = PatchCountEstimator.BOUNDED_CACHE_FRACTION * 100;
            if ("auto".equals(mode)) {
                if (totalBytes < PatchCountEstimator.AUTO_CACHE_FRACTION * availableBytes) {
                    verdict = "auto -> will enable";
                } else {
                    verdict = String.format("auto -> will decline (>=%.0f%% of free); set to 'on' to force", autoPct);
                    color = ThemeColors.WARNING.toString();
                }
            } else if ("bounded".equals(mode)) {
                if (totalBytes <= PatchCountEstimator.BOUNDED_CACHE_FRACTION * availableBytes) {
                    verdict = "bounded -> whole dataset fits";
                } else {
                    verdict = String.format("bounded -> caches %.0f%% of free RAM and trains on a subset", boundedPct);
                    color = ThemeColors.WARNING.toString();
                }
            } else { // "on"
                if (totalBytes > availableBytes) {
                    verdict = "on -> FORCED over free RAM; preload may OOM";
                    color = ThemeColors.ERROR.toString();
                } else if (totalBytes > 0.5 * availableBytes) {
                    verdict = "on -> forced (>50% of free RAM; tight)";
                    color = ThemeColors.WARNING.toString();
                } else {
                    verdict = "on -> forced";
                }
            }
            sb.append(String.format(" In-memory cache: ~%.2f GB of %.2f GB free RAM (%s).", estGb, availGb, verdict));
            tileEstimateLabel.setStyle("-fx-text-fill: " + color + "; -fx-font-size: 11px;");
        }

        // ---- Training HUD ------------------------------------------------
        // See claude-reports/design/2026-10-19_dl-classifier-training-hud.md.
        // The HUD reads a snapshot of these controls; it never writes them.

        /** How long the inputs must be still before an edit counts as one change. */
        private static final long HUD_SETTLE_MS = 350;

        private ChangeTracker hudTracker;
        private TrainingHudWindow hudWindow;
        private ToggleButton hudToggle;
        // Free RAM is read once per data load, not per snapshot: it drifts by
        // itself, and a gauge that twitches while nobody touched anything
        // would teach the user to ignore it.
        private long hudFreeRamBytes = -1L;

        /** Registers one listener per control the HUD reads. Call once all sections exist. */
        private void wireHudInputListeners() {
            List<javafx.beans.Observable> inputs = new ArrayList<>(List.of(
                    architectureCombo.valueProperty(),
                    backboneCombo.valueProperty(),
                    tileSizeSpinner.valueProperty(),
                    overlapSpinner.valueProperty(),
                    wholeImageCheck.selectedProperty(),
                    downsampleCombo.valueProperty(),
                    contextScaleCombo.valueProperty(),
                    batchSizeSpinner.valueProperty(),
                    gradientAccumulationSpinner.valueProperty(),
                    epochsSpinner.valueProperty(),
                    mixedPrecisionCheck.selectedProperty(),
                    validationSplitSpinner.valueProperty(),
                    earlyStoppingEnabledCheck.selectedProperty()));
            if (inMemoryDatasetCombo != null) {
                inputs.add(inMemoryDatasetCombo.valueProperty());
            }
            for (javafx.beans.Observable o : inputs) {
                o.addListener(obs -> hudInputsChanged());
            }
        }

        /**
         * Opens or closes the HUD. The tracker exists only while the panel is
         * open, so a closed HUD costs nothing on each edit; reopening starts
         * at rest rather than replaying a change made while nobody watched.
         */
        private void setHudVisible(boolean visible) {
            if (!visible) {
                hudTracker = null;
                if (hudWindow != null && hudWindow.isShowing()) {
                    hudWindow.hide();
                }
                return;
            }
            if (hudWindow == null) {
                hudWindow = new TrainingHudWindow(dialog);
                hudWindow.setOnHidden(() -> hudToggle.setSelected(false));
            }
            TrainingHudView view = hudWindow.view();
            ChangeTracker.Scheduler fxClock = (task, delayMs) -> {
                PauseTransition wait = new PauseTransition(Duration.millis(delayMs));
                wait.setOnFinished(e -> task.run());
                wait.play();
                return wait::stop;
            };
            if (hudFreeRamBytes <= 0) {
                hudFreeRamBytes = freeRamBytes();
            }
            hudTracker = new ChangeTracker(
                    this::snapshotHudInputs, fxClock, HUD_SETTLE_MS, TrainingHudView.MIN_POSITION_STEP, view::show);
            ChangeTracker tracker = hudTracker;
            view.setOnCompareTo(tracker::compareTo);
            view.setOnPinCurrent(tracker::pinCurrent);
            view.setOnRemoveBaseline(tracker::removeBaseline);
            hudWindow.show();
        }

        private void hudInputsChanged() {
            if (hudTracker != null) {
                hudTracker.inputsChanged();
            }
        }

        /** Classes (re)loaded or the GPU size arrived: every gauge may move, and the user did not move it. */
        private void hudDataLoaded() {
            hudFreeRamBytes = freeRamBytes();
            if (hudTracker != null) {
                hudTracker.reset();
            }
            if (hudFreeRamBytes <= 0) {
                SystemMemory.probe(bytes -> Platform.runLater(() -> onFreeRamResolved(bytes)));
            }
        }

        /**
         * The OS answered the free-RAM query. Nothing the user did caused this, so the
         * HUD is shown at rest with the RAM gauge filled in, and the cache verdict on the
         * tile-estimate label is painted for the first time. A value the dialog already
         * holds is a no-op, so a synchronous answer costs nothing.
         */
        private void onFreeRamResolved(long bytes) {
            if (bytes <= 0 || bytes == hudFreeRamBytes) {
                return;
            }
            hudFreeRamBytes = bytes;
            if (lastLoadedClassCount > 0) {
                updateTileEstimateLabel(lastLoadedClassCount, lastLoadedImageCount);
            }
            if (hudTracker != null) {
                hudTracker.reset();
            }
        }

        /** The dialog's current settings, as the HUD reads them. */
        private HudInputs snapshotHudInputs() {
            PatchCountEstimator.Counts counts = estimatePatchCounts();
            int channels = 3;
            int bitDepth = 8;
            try {
                if (channelPanel != null && channelPanel.isValid()) {
                    ChannelConfiguration cc = channelPanel.getChannelConfiguration();
                    channels = Math.max(1, cc.getNumChannels());
                    bitDepth = cc.getBitDepth();
                }
            } catch (Exception e) {
                // Pre-selection: the same RGB 8-bit default the cache estimate uses
            }
            String cacheMode = inMemoryDatasetCombo != null && inMemoryDatasetCombo.getValue() != null
                    ? inMemoryDatasetCombo.getValue()
                    : DLClassifierPreferences.getDefaultInMemoryDataset();
            return new HudInputs(
                    architectureCombo.getValue(),
                    backboneCombo.getValue(),
                    tileSizeSpinner.getValue(),
                    overlapSpinner.getValue(),
                    wholeImageCheck.isSelected(),
                    parseDownsample(downsampleCombo.getValue()),
                    parseContextScale(contextScaleCombo.getValue()),
                    batchSizeSpinner.getValue(),
                    gradientAccumulationSpinner.getValue(),
                    epochsSpinner.getValue(),
                    mixedPrecisionCheck.isSelected(),
                    validationSplitSpinner.getValue(),
                    earlyStoppingEnabledCheck.isSelected(),
                    cacheMode,
                    channels,
                    bitDepth,
                    hudDataSelectionKey(),
                    !hudImages.isEmpty(),
                    counts.train(),
                    counts.val(),
                    gpuTotalMb,
                    hudFreeRamBytes);
        }

        /** Selected classes and selected images with their roles, as one comparable string. */
        private String hudDataSelectionKey() {
            String classes = classListView.getItems().stream()
                    .filter(c -> c.selected().get())
                    .map(ClassItem::name)
                    .collect(Collectors.joining(","));
            String images = hudImages.stream()
                    .filter(h -> h.item().selected.get())
                    .map(h -> h.item().entry.getImageName() + ":"
                            + h.item().splitRole.get())
                    .collect(Collectors.joining(","));
            return classes + "|" + images;
        }

        /** Candidate patches for the current settings; see {@link #estimatePatchCounts()}. */
        private int estimateTileCount() {
            return estimatePatchCounts().total();
        }

        /**
         * Candidate train and validation patches for the current settings,
         * from the exporter's own {@link PatchSampler} run on the loaded
         * annotation geometry. Moves with tile size, resolution, overlap,
         * class selection, image roles and the validation split exactly as
         * the export will; reads high by the patches the export's coverage
         * filters later drop.
         */
        private PatchCountEstimator.Counts estimatePatchCounts() {
            if (hudImages.isEmpty() || tileSizeSpinner == null || downsampleCombo == null) {
                return new PatchCountEstimator.Counts(0, 0);
            }
            int tile = tileSizeSpinner.getValue();
            int overlapPct = overlapSpinner != null ? overlapSpinner.getValue() : 0;
            // Same rounding buildTrainingConfig uses, so the sampler
            // sees the overlap the export will.
            int overlapPx = (int) Math.round(tile * overlapPct / 100.0);
            Set<String> classes = classListView.getItems().stream()
                    .filter(c -> c.selected().get())
                    .map(ClassItem::name)
                    .collect(Collectors.toSet());
            List<PatchCountEstimator.RoledImage> images = hudImages.stream()
                    .filter(h -> h.item().selected.get())
                    .map(h -> new PatchCountEstimator.RoledImage(
                            h.annotations(), estimatorRole(h.item().splitRole.get())))
                    .toList();
            double split = validationSplitSpinner != null ? validationSplitSpinner.getValue() / 100.0 : 0.2;
            boolean whole = wholeImageCheck != null && wholeImageCheck.isSelected();
            return PatchCountEstimator.count(
                    images, classes, tile, overlapPx, parseDownsample(downsampleCombo.getValue()), split, whole);
        }

        private static PatchCountEstimator.Role estimatorRole(SplitRole role) {
            if (role == null) return PatchCountEstimator.Role.BOTH;
            return switch (role) {
                case TRAIN_ONLY -> PatchCountEstimator.Role.TRAIN;
                case VAL_ONLY -> PatchCountEstimator.Role.VAL;
                case BOTH -> PatchCountEstimator.Role.BOTH;
            };
        }

        /** Visual indicator when images change after classes were already loaded. */
        private void markClassesStale() {
            loadClassesButton.setText("Reload Classes (images changed)");
            loadClassesButton.setStyle("-fx-font-weight: bold; -fx-text-fill: " + ThemeColors.WARNING + ";");
        }

        /**
         * Auto-selects annotation classes that match the source model's class names.
         * Deselects classes not in the source model.
         * Shows an info notification if some model classes were not found.
         */
        private void autoMatchModelClasses() {
            Set<String> modelClasses = new HashSet<>(sourceModelClassNames);
            List<String> matched = new ArrayList<>();
            List<String> notFound = new ArrayList<>();

            for (ClassItem item : classListView.getItems()) {
                if (modelClasses.contains(item.name())) {
                    item.selected().set(true);
                    matched.add(item.name());
                } else {
                    item.selected().set(false);
                }
            }

            // Check which model classes were not found in annotations
            Set<String> annotationClassNames =
                    classListView.getItems().stream().map(ClassItem::name).collect(Collectors.toSet());
            for (String modelClass : sourceModelClassNames) {
                if (!annotationClassNames.contains(modelClass)) {
                    notFound.add(modelClass);
                }
            }

            refreshPieChart();
            updateValidation();

            if (!notFound.isEmpty()) {
                Dialogs.showInfoNotification(
                        "Class Auto-Match",
                        "Matched " + matched.size() + " of " + sourceModelClassNames.size()
                                + " model classes.\nNot found in annotations: "
                                + String.join(", ", notFound));
                logger.info(
                        "Class auto-match: {} matched, {} not found: {}", matched.size(), notFound.size(), notFound);
            } else {
                logger.info("Class auto-match: all {} model classes matched", matched.size());
            }
        }

        /** Enables or disables all gated sections (everything except image source). */
        private void setGatedSectionsEnabled(boolean enabled) {
            for (TitledPane pane : gatedSections) {
                pane.setDisable(!enabled);
                if (!enabled) {
                    pane.setExpanded(false);
                }
            }
            if (gatedSectionsHint != null) {
                gatedSectionsHint.setVisible(!enabled);
                gatedSectionsHint.setManaged(!enabled);
            }
        }

        /** Updates the focus class combo with current class names from classListView. */
        private void updateFocusClassCombo() {
            String currentSelection = focusClassCombo.getValue();
            List<String> items = new ArrayList<>();
            items.add("None (use Mean IoU)");
            for (ClassItem item : classListView.getItems()) {
                items.add(item.name());
            }
            focusClassCombo.setItems(FXCollections.observableArrayList(items));
            // Restore previous selection if still valid, otherwise try saved preference
            if (currentSelection != null && items.contains(currentSelection)) {
                focusClassCombo.setValue(currentSelection);
            } else {
                String savedFocus = DLClassifierPreferences.getDefaultFocusClass();
                if (savedFocus != null && !savedFocus.isEmpty() && items.contains(savedFocus)) {
                    focusClassCombo.setValue(savedFocus);
                    focusClassMinIoUSpinner
                            .getValueFactory()
                            .setValue(DLClassifierPreferences.getDefaultFocusClassMinIoU());
                } else {
                    focusClassCombo.setValue("None (use Mean IoU)");
                }
            }
        }

        /** Maps focus class combo display value to config value (null for "None"). */
        private static String mapFocusClassFromDisplay(String display) {
            if (display == null || display.startsWith("None")) return null;
            return display;
        }

        private static String mapOhemScheduleFromDisplay(String display) {
            if (display != null && display.startsWith("Anneal")) return "anneal";
            return "fixed";
        }

        /**
         * Updates the resolution and context info labels based on current
         * tile size, downsample, context scale, and native pixel size.
         * <p>
         * Handles three pixel calibration states:
         * - Single consistent pixel size across all images -> show physical units (um)
         * - Mixed pixel sizes across images -> warn user, show pixels only
         * - No pixel calibration -> note unavailability, show pixels only
         */
        /**
         * Shows/hides line stroke width controls based on mode and annotation type.
         * In advanced mode: always visible. In basic mode: only when line annotations detected.
         */
        private void updateLineStrokeVisibility() {
            boolean show = advancedMode.get() || hasLineAnnotations;
            if (lineStrokeLabel != null) {
                lineStrokeLabel.setVisible(show);
                lineStrokeLabel.setManaged(show);
            }
            if (lineStrokeWidthSpinner != null) {
                lineStrokeWidthSpinner.setVisible(show);
                lineStrokeWidthSpinner.setManaged(show);
            }
        }

        private void updateSpatialInfoLabels() {
            int tileSize = tileSizeSpinner.getValue();
            double downsample = parseDownsample(downsampleCombo.getValue());
            int contextScale = parseContextScale(contextScaleCombo.getValue());

            // Detail tile covers tileSize * downsample native pixels
            int detailCoveragePixels = (int) (tileSize * downsample);
            boolean hasCalibration = !Double.isNaN(nativePixelSizeMicrons) && nativePixelSizeMicrons > 0;

            if (hasCalibration) {
                double effectivePixelSize = nativePixelSizeMicrons * downsample;
                double detailCoverageUm = detailCoveragePixels * nativePixelSizeMicrons;
                resolutionInfoLabel.setText(String.format(
                        "Detail tile: %dpx x %dpx = %.0f x %.0fum (%.3f um/px effective)",
                        tileSize, tileSize, detailCoverageUm, detailCoverageUm, effectivePixelSize));
            } else if (classesLoaded) {
                // Classes loaded but no calibration -- tell the user why
                resolutionInfoLabel.setText(String.format(
                        "Detail tile: %dpx x %dpx covers %d x %d native pixels "
                                + "(pixel size not available -- images lack calibration or have mixed pixel sizes)",
                        tileSize, tileSize, detailCoveragePixels, detailCoveragePixels));
            } else {
                resolutionInfoLabel.setText(String.format(
                        "Detail tile: %dpx x %dpx covers %d x %d native pixels "
                                + "(load classes to show physical dimensions)",
                        tileSize, tileSize, detailCoveragePixels, detailCoveragePixels));
            }

            if (contextScale <= 1) {
                contextInfoLabel.setText("No context -- model sees only the detail tile.");
            } else {
                int contextCoveragePixels = detailCoveragePixels * contextScale;
                if (hasCalibration) {
                    double contextCoverageUm = contextCoveragePixels * nativePixelSizeMicrons;
                    contextInfoLabel.setText(String.format(
                            "Context window: %.0f x %.0fum (%dx the detail tile area, " + "downsampled to %dpx x %dpx)",
                            contextCoverageUm, contextCoverageUm, contextScale * contextScale, tileSize, tileSize));
                } else {
                    contextInfoLabel.setText(String.format(
                            "Context window: %d x %d native pixels (%dx the detail tile area, "
                                    + "downsampled to %dpx x %dpx)",
                            contextCoveragePixels,
                            contextCoveragePixels,
                            contextScale * contextScale,
                            tileSize,
                            tileSize));
                }
            }
        }

        /**
         * Updates the context preview window downsample when the context scale
         * or downsample changes. No-op if the context preview window is not open.
         */
        private void updateContextPreview() {
            if (contextPreviewManager != null) {
                int ctxScale = parseContextScale(contextScaleCombo.getValue());
                double ds = parseDownsample(downsampleCombo.getValue()) * ctxScale;
                contextPreviewManager.setDownsample(ds);
                if (contextPreviewStage != null) {
                    contextPreviewStage.setTitle(
                            String.format("Context Preview (%dx context at %.0fx downsample)", ctxScale, ds));
                }
            }
        }

        /**
         * Links the resolution and context preview stages so they move together.
         * Called after either preview is shown when both are open.
         */
        private void linkPreviewStages() {
            // Only link when both stages exist and are showing
            if (previewStage == null
                    || contextPreviewStage == null
                    || !previewStage.isShowing()
                    || !contextPreviewStage.isShowing()) {
                return;
            }

            // Remove any existing listeners first
            unlinkPreviewStages();

            // Compute the initial offset (context relative to resolution)
            final double[] offsetX = {contextPreviewStage.getX() - previewStage.getX()};
            final double[] offsetY = {contextPreviewStage.getY() - previewStage.getY()};

            // Resolution stage drives context stage
            resPosXListener = (obs, old, newX) -> {
                if (!syncingPreviews && contextPreviewStage != null) {
                    syncingPreviews = true;
                    contextPreviewStage.setX(newX.doubleValue() + offsetX[0]);
                    syncingPreviews = false;
                }
            };
            resPosYListener = (obs, old, newY) -> {
                if (!syncingPreviews && contextPreviewStage != null) {
                    syncingPreviews = true;
                    contextPreviewStage.setY(newY.doubleValue() + offsetY[0]);
                    syncingPreviews = false;
                }
            };

            // Context stage drives resolution stage
            ctxPosXListener = (obs, old, newX) -> {
                if (!syncingPreviews && previewStage != null) {
                    syncingPreviews = true;
                    previewStage.setX(newX.doubleValue() - offsetX[0]);
                    syncingPreviews = false;
                }
            };
            ctxPosYListener = (obs, old, newY) -> {
                if (!syncingPreviews && previewStage != null) {
                    syncingPreviews = true;
                    previewStage.setY(newY.doubleValue() - offsetY[0]);
                    syncingPreviews = false;
                }
            };

            previewStage.xProperty().addListener(resPosXListener);
            previewStage.yProperty().addListener(resPosYListener);
            contextPreviewStage.xProperty().addListener(ctxPosXListener);
            contextPreviewStage.yProperty().addListener(ctxPosYListener);
        }

        /**
         * Removes position-sync listeners from preview stages.
         */
        private void unlinkPreviewStages() {
            if (previewStage != null && resPosXListener != null) {
                previewStage.xProperty().removeListener(resPosXListener);
                previewStage.yProperty().removeListener(resPosYListener);
            }
            if (contextPreviewStage != null && ctxPosXListener != null) {
                contextPreviewStage.xProperty().removeListener(ctxPosXListener);
                contextPreviewStage.yProperty().removeListener(ctxPosYListener);
            }
            resPosXListener = null;
            resPosYListener = null;
            ctxPosXListener = null;
            ctxPosYListener = null;
        }

        private boolean isBrightfield(ImageData<BufferedImage> imageData) {
            ImageData.ImageType type = imageData.getImageType();
            return type == ImageData.ImageType.BRIGHTFIELD_H_E
                    || type == ImageData.ImageType.BRIGHTFIELD_H_DAB
                    || type == ImageData.ImageType.BRIGHTFIELD_OTHER;
        }

        /**
         * Checks if a backbone name refers to a foundation model encoder.
         * Foundation models are downloaded on-demand from HuggingFace.
         */
        private static boolean isFoundationModel(String backbone) {
            return backbone != null
                    && (backbone.equals("h-optimus-0")
                            || backbone.equals("virchow")
                            || backbone.startsWith("hibou-")
                            || backbone.equals("midnight")
                            || backbone.startsWith("dinov2-"));
        }

        /**
         * Updates the handler-specific UI section when the architecture changes.
         * Handlers can provide custom UI controls (e.g., MuViT patch size, levels, MAE pretraining).
         */
        private void updateHandlerUI(String architecture) {
            handlerUIContainer.getChildren().clear();
            currentHandlerUI = null;

            ClassifierHandler handler =
                    ClassifierRegistry.getHandler(architecture).orElse(null);
            if (handler == null) return;

            handler.createTrainingUI().ifPresent(ui -> {
                currentHandlerUI = ui;
                handlerUIContainer.getChildren().add(ui.getNode());
            });
        }

        /**
         * Hides or shows dialog sections that don't apply to certain architectures.
         * MuViT handles multi-scale internally and doesn't use ImageNet backbones,
         * so the Transfer Learning and Context Scale sections are hidden.
         */
        private void updateSectionsForArchitecture(String architecture) {
            boolean isMuViT = "muvit".equals(architecture);

            // Update weight initialization radio buttons for this architecture
            updateWeightInitOptions(architecture);

            // Backbone/Encoder row: MuViT shows model size in its handler UI instead
            if (backboneLabel != null) {
                boolean showBackbone = !isMuViT;
                backboneLabel.setVisible(showBackbone);
                backboneLabel.setManaged(showBackbone);
                backboneCombo.setVisible(showBackbone);
                backboneCombo.setManaged(showBackbone);
            }

            // Context Scale: MuViT handles multi-resolution internally via level_scales
            if (contextScaleCombo != null) {
                boolean showContextScale = !isMuViT;
                contextScaleCombo.setVisible(showContextScale);
                contextScaleCombo.setManaged(showContextScale);
                if (contextScaleLabel != null) {
                    contextScaleLabel.setVisible(showContextScale);
                    contextScaleLabel.setManaged(showContextScale);
                }
                if (contextInfoLabel != null) {
                    contextInfoLabel.setVisible(showContextScale);
                    contextInfoLabel.setManaged(showContextScale);
                }
                if (isMuViT) {
                    contextScaleCombo.setValue("None (single scale)");
                }
            }

            // Update whole-image info label for ViT tile size cap
            updateWholeImageInfoLabel();
        }

        /**
         * Warns when the open image holds classified annotations the project
         * has not been told about.
         * <p>
         * This list is built from {@code entry.readHierarchy()} -- what the
         * PROJECT has stored for each image -- not from the open viewer. Import
         * a GeoJSON, or draw annotations, and they are plainly visible on
         * screen while being invisible here until File &gt; Save writes them to
         * the entry. The dialog then reports no classes and nothing to train
         * on, which reads as a broken extension rather than an unsaved file.
         *
         * @param project the current project, never null here
         */
        private void warnIfOpenImageHasUnsavedAnnotations(Project<BufferedImage> project) {
            try {
                var gui = QuPathGUI.getInstance();
                if (gui == null || gui.getImageData() == null) {
                    return;
                }
                ImageData<BufferedImage> open = gui.getImageData();
                ProjectImageEntry<BufferedImage> entry = project.getEntry(open);
                if (entry == null) {
                    return;
                }
                long live = open.getHierarchy().getAnnotationObjects().stream()
                        .filter(a -> a.getPathClass() != null)
                        .count();
                long stored = entry.readHierarchy().getAnnotationObjects().stream()
                        .filter(a -> a.getPathClass() != null)
                        .count();
                if (live <= stored) {
                    return;
                }
                String name = entry.getImageName();
                logger.warn(
                        "Open image '{}' has {} classified annotations but the project has {} saved; "
                                + "training reads the saved copy",
                        name,
                        live,
                        stored);
                Platform.runLater(() -> Dialogs.showWarningNotification(
                        "Unsaved annotations",
                        "'" + name + "' has " + live + " classified annotations on screen but "
                                + stored + " saved in the project. Training reads the saved copy, so "
                                + "use File > Save first."));
            } catch (Exception e) {
                // A warning must never stop the dialog opening.
                logger.debug("Unsaved-annotation check failed: {}", e.getMessage());
            }
        }

        /**
         * Shows or hides the whole-image info label based on architecture, downsample,
         * and actual selected image dimensions.
         * <p>
         * Orange text = informational warning (images fit at current downsample).
         * Red text = images WILL be tiled instead of processed whole at this downsample.
         */
        private void updateWholeImageInfoLabel() {
            if (wholeImageInfoLabel == null) return;

            if (wholeImageCheck == null || !wholeImageCheck.isSelected()) {
                wholeImageInfoLabel.setVisible(false);
                wholeImageInfoLabel.setManaged(false);
                return;
            }

            String arch = architectureCombo.getValue();
            ClassifierHandler handler =
                    ClassifierRegistry.getHandler(arch).orElse(ClassifierRegistry.getDefaultHandler());
            List<Integer> sizes = handler.getSupportedTileSizes();
            int maxTile = sizes.isEmpty()
                    ? Integer.MAX_VALUE
                    : sizes.stream().mapToInt(Integer::intValue).max().orElse(Integer.MAX_VALUE);

            if (maxTile > 1024) {
                wholeImageInfoLabel.setVisible(false);
                wholeImageInfoLabel.setManaged(false);
                return;
            }

            // Compute the largest selected image dimension at the current downsample
            double downsample = parseDownsample(downsampleCombo.getValue());
            int maxDimAtDs = 0;
            String largestImageName = null;
            if (imageSelectionList != null) {
                for (ImageSelectionItem item : imageSelectionList.getItems()) {
                    if (!item.selected.get()) continue;
                    int dim = (int) Math.ceil(Math.max(item.imageWidth, item.imageHeight) / downsample);
                    if (dim > maxDimAtDs) {
                        maxDimAtDs = dim;
                        largestImageName = item.entry.getImageName();
                    }
                }
            }

            boolean willBeTiled = maxDimAtDs > maxTile;

            if (willBeTiled) {
                // RED: images exceed max tile size -- whole-image mode will be ignored
                wholeImageInfoLabel.setStyle(
                        "-fx-text-fill: " + ThemeColors.ERROR + "; -fx-font-size: 11px; -fx-font-weight: bold;");
                wholeImageInfoLabel.setText(String.format(
                        "WARNING: \"%s\" is %dpx at %.0fx downsample, exceeding the %dpx max. "
                                + "This image WILL BE TILED, not processed whole. "
                                + "Increase downsample to fit within %dpx.",
                        largestImageName, maxDimAtDs, downsample, maxTile, maxTile));
            } else {
                // ORANGE: informational -- images fit, but there is a cap
                wholeImageInfoLabel.setStyle(
                        "-fx-text-fill: " + ThemeColors.WARNING + "; -fx-font-size: 11px; -fx-font-weight: normal;");
                if (maxDimAtDs > 0) {
                    wholeImageInfoLabel.setText(String.format(
                            "%s limits tiles to %dpx max. Your largest selected image is "
                                    + "%dpx at %.0fx downsample -- fits within the limit.",
                            handler.getDisplayName(), maxTile, maxDimAtDs, downsample));
                } else {
                    wholeImageInfoLabel.setText(String.format(
                            "%s limits tiles to %dpx max. If your image exceeds %dpx "
                                    + "at the selected downsample, it will be tiled automatically.",
                            handler.getDisplayName(), maxTile, maxTile));
                }
            }
            wholeImageInfoLabel.setVisible(true);
            wholeImageInfoLabel.setManaged(true);
        }

        /** Backbones shown in basic mode (simple ResNets only). */
        private static final List<String> BASIC_BACKBONES = List.of("resnet18", "resnet34", "resnet50");

        /**
         * Sentinel "Model size" value for the basic-mode Fast tier. Not a real backbone -- at
         * config-build time it is translated to a small network (Fast Pretrained for RGB, Tiny UNet
         * for multi-channel) chosen by channel count. See {@code buildTrainingConfig}.
         */
        private static final String BASIC_FAST_PRESET = "__fast_simple__";

        /** From-scratch training needs more runway than fine-tuning: epoch / patience floors. */
        private static final int FROM_SCRATCH_MIN_EPOCHS = 100;

        private static final int FROM_SCRATCH_MIN_PATIENCE = 20;

        /** User-friendly labels for basic mode backbone selection. */
        private static String getBasicModeBackboneLabel(String backbone) {
            return switch (backbone) {
                case BASIC_FAST_PRESET -> "Fast -- tiny network for simple tasks (background/tissue/artifact)";
                case "resnet18" -> "Small -- ResNet18 (good general starting point)";
                case "resnet34" -> "Medium -- ResNet34 (recommended)";
                case "resnet50" -> "Large -- ResNet50 (best accuracy, needs more data)";
                default -> backbone;
            };
        }

        private void updateBackboneOptions(String architecture) {
            ClassifierHandler handler =
                    ClassifierRegistry.getHandler(architecture).orElse(ClassifierRegistry.getDefaultHandler());

            Map<String, Object> params = handler.getArchitectureParams(null);
            Object backbones = params.get("available_backbones");

            List<String> backboneList = new ArrayList<>();
            if (backbones instanceof List<?>) {
                for (Object b : (List<?>) backbones) {
                    backboneList.add(b.toString());
                }
            } else {
                backboneList.addAll(List.of("resnet34", "resnet50", "efficientnet-b0"));
            }

            // In basic mode, show only the simple ResNets, plus the Fast tier at the top.
            if (!advancedMode.get()) {
                backboneList.retainAll(BASIC_BACKBONES);
                if (backboneList.isEmpty()) {
                    // Fallback if handler has none of the basic backbones
                    backboneList.addAll(BASIC_BACKBONES);
                }
                // Fast (simple tasks) tier -- a small network auto-picked by channel count.
                backboneList.add(0, BASIC_FAST_PRESET);
            }

            backboneCombo.setItems(FXCollections.observableArrayList(backboneList));

            // Show display names via custom cell factory (handler-specific lookup).
            // In basic mode, show user-friendly size labels instead of raw model names.
            backboneCombo.setCellFactory(lv -> new ListCell<>() {
                @Override
                protected void updateItem(String item, boolean empty) {
                    super.updateItem(item, empty);
                    if (empty || item == null) {
                        setText(null);
                    } else if (!advancedMode.get()) {
                        setText(getBasicModeBackboneLabel(item));
                    } else {
                        setText(handler.getBackboneDisplayName(item));
                    }
                }
            });
            backboneCombo.setButtonCell(new ListCell<>() {
                @Override
                protected void updateItem(String item, boolean empty) {
                    super.updateItem(item, empty);
                    if (empty || item == null) {
                        setText(null);
                    } else if (!advancedMode.get()) {
                        setText(getBasicModeBackboneLabel(item));
                    } else {
                        setText(handler.getBackboneDisplayName(item));
                    }
                }
            });

            // Restore the last-used model tier from preferences when it is
            // available for this architecture. In basic mode the Fast sentinel
            // is a valid choice, so restore it too (the user's pick should
            // stick). In advanced mode backboneList never contains the sentinel,
            // so the contains() check falls through to a real encoder there.
            // When nothing is restorable, default to the first real backbone
            // (skip the sentinel so Fast is never auto-selected for someone who
            // didn't choose it).
            String savedBackbone = DLClassifierPreferences.getLastBackbone();
            if (savedBackbone != null && backboneList.contains(savedBackbone)) {
                backboneCombo.setValue(savedBackbone);
            } else {
                backboneList.stream()
                        .filter(b -> !BASIC_FAST_PRESET.equals(b))
                        .findFirst()
                        .ifPresent(backboneCombo::setValue);
            }
        }

        /** Checks backbone-image type compatibility and shows/hides a non-blocking warning. */
        private void checkBackboneImageCompatibility() {
            if (backboneCompatWarning == null) return;
            String backbone = backboneCombo.getValue();
            if (backbone == null) {
                backboneCompatWarning.setVisible(false);
                backboneCompatWarning.setManaged(false);
                return;
            }
            boolean isHistologyBackbone = UNetHandler.isHistologyBackbone(backbone);
            if (isHistologyBackbone && !lastImageIsBrightfield) {
                backboneCompatWarning.setText("Histology backbone selected but images appear to be fluorescence. "
                        + "Consider a standard backbone (resnet34, resnet50) for best results.");
                backboneCompatWarning.setVisible(true);
                backboneCompatWarning.setManaged(true);
            } else {
                backboneCompatWarning.setVisible(false);
                backboneCompatWarning.setManaged(false);
            }
        }

        /**
         * Re-applies every preference-backed control to its
         * DLClassifierPreferences default. Does NOT touch image selection,
         * class selection, per-image roles, weight init choice, or
         * classifier name. Scientist W2 m-5.
         */
        private void resetTrainingControlsToDefaults() {
            // Tiles & resolution
            if (tileSizeSpinner != null) {
                tileSizeSpinner.getValueFactory().setValue(DLClassifierPreferences.getTileSize());
            }
            if (overlapSpinner != null) {
                overlapSpinner.getValueFactory().setValue((int)
                        Math.round(DLClassifierPreferences.getTileOverlapPercent()));
            }
            if (downsampleCombo != null) {
                downsampleCombo.setValue(mapDownsampleToDisplay(DLClassifierPreferences.getDefaultDownsample()));
            }
            if (contextScaleCombo != null) {
                contextScaleCombo.setValue(mapContextScaleToDisplay(DLClassifierPreferences.getDefaultContextScale()));
            }
            if (minAnnotationCoveragePctSpinner != null) {
                minAnnotationCoveragePctSpinner
                        .getValueFactory()
                        .setValue(DLClassifierPreferences.getDefaultMinAnnotationCoveragePct());
            }
            if (minTileLabelFractionPctSpinner != null) {
                minTileLabelFractionPctSpinner
                        .getValueFactory()
                        .setValue(DLClassifierPreferences.getDefaultMinTileLabelFractionPct());
            }
            // Duration & stopping
            if (epochsSpinner != null) {
                epochsSpinner.getValueFactory().setValue(DLClassifierPreferences.getDefaultEpochs());
            }
            if (validationSplitSpinner != null) {
                validationSplitSpinner.getValueFactory().setValue(DLClassifierPreferences.getValidationSplit());
            }
            String metric = DLClassifierPreferences.getDefaultEarlyStoppingMetric();
            boolean esEnabled = !"disabled".equals(metric);
            if (earlyStoppingEnabledCheck != null) earlyStoppingEnabledCheck.setSelected(esEnabled);
            if (earlyStoppingMetricCombo != null) {
                String display = esEnabled ? mapEarlyStoppingMetricToDisplay(metric) : "Mean IoU";
                if ("Disabled".equals(display)) display = "Mean IoU";
                earlyStoppingMetricCombo.setValue(display);
            }
            if (earlyStoppingPatienceSpinner != null) {
                earlyStoppingPatienceSpinner
                        .getValueFactory()
                        .setValue(DLClassifierPreferences.getDefaultEarlyStoppingPatience());
            }
            if (marginalStopCheckBox != null) marginalStopCheckBox.setSelected(false);
            if (marginalStopMinImprovementSpinner != null) {
                marginalStopMinImprovementSpinner.getValueFactory().setValue(0.01);
            }
            if (marginalStopWindowSpinner != null) {
                marginalStopWindowSpinner.getValueFactory().setValue(20);
            }
            if (seedSpinner != null) {
                seedSpinner.getValueFactory().setValue(DLClassifierPreferences.getLastSeed());
            }
            // Batch / memory
            if (batchSizeSpinner != null) {
                batchSizeSpinner.getValueFactory().setValue(DLClassifierPreferences.getDefaultBatchSize());
            }
            if (gradientAccumulationSpinner != null) {
                gradientAccumulationSpinner
                        .getValueFactory()
                        .setValue(DLClassifierPreferences.getDefaultGradientAccumulation());
            }
            if (mixedPrecisionCheck != null) {
                mixedPrecisionCheck.setSelected(DLClassifierPreferences.isDefaultMixedPrecision());
            }
            // Learning rate
            if (learningRateSpinner != null) {
                learningRateSpinner.getValueFactory().setValue(DLClassifierPreferences.getDefaultLearningRate());
            }
            if (weightDecaySpinner != null) {
                weightDecaySpinner.getValueFactory().setValue(DLClassifierPreferences.getDefaultWeightDecay());
            }
            if (schedulerCombo != null) {
                schedulerCombo.setValue(mapSchedulerToDisplay(DLClassifierPreferences.getDefaultScheduler()));
            }
            // Loss + OHEM + boundary
            if (lossFunctionCombo != null) {
                lossFunctionCombo.setValue(mapLossFunctionToDisplay(DLClassifierPreferences.getDefaultLossFunction()));
            }
            if (focalGammaSpinner != null) {
                focalGammaSpinner.getValueFactory().setValue(DLClassifierPreferences.getDefaultFocalGamma());
            }
            if (boundarySigmaSpinner != null) {
                boundarySigmaSpinner.getValueFactory().setValue(DLClassifierPreferences.getDefaultBoundarySigma());
            }
            if (boundaryWMinSpinner != null) {
                boundaryWMinSpinner.getValueFactory().setValue(DLClassifierPreferences.getDefaultBoundaryWMin());
            }
            if (ohemSpinner != null) {
                ohemSpinner.getValueFactory().setValue(DLClassifierPreferences.getDefaultOhemHardPixelPct());
            }
            if (ohemStartSpinner != null) {
                ohemStartSpinner.getValueFactory().setValue(DLClassifierPreferences.getDefaultOhemHardPixelStartPct());
            }
            if (ohemAdaptiveFloorCheck != null) {
                ohemAdaptiveFloorCheck.setSelected(DLClassifierPreferences.isDefaultOhemAdaptiveFloor());
            }
            // Performance toggles (the four added in wave 1)
            if (useLrFinderCheck != null) {
                useLrFinderCheck.setSelected(DLClassifierPreferences.isDefaultUseLrFinder());
            }
            if (fusedOptimizerCheck != null) {
                fusedOptimizerCheck.setSelected(DLClassifierPreferences.isDefaultFusedOptimizer());
            }
            if (gpuAugmentationCheck != null) {
                gpuAugmentationCheck.setSelected(DLClassifierPreferences.isDefaultGpuAugmentation());
            }
            if (useTorchCompileCheck != null && !useTorchCompileCheck.isDisable()) {
                useTorchCompileCheck.setSelected(DLClassifierPreferences.isDefaultUseTorchCompile());
            }
            if (progressiveResizeCheck != null) {
                progressiveResizeCheck.setSelected(DLClassifierPreferences.isDefaultProgressiveResize());
            }
            if (inMemoryDatasetCombo != null) {
                String mode = DLClassifierPreferences.getDefaultInMemoryDataset();
                if (inMemoryDatasetCombo.getItems().contains(mode)) {
                    inMemoryDatasetCombo.setValue(mode);
                }
            }
            if (dataLoaderWorkersSpinner != null) {
                dataLoaderWorkersSpinner
                        .getValueFactory()
                        .setValue(DLClassifierPreferences.getDefaultDataLoaderWorkers());
            }
            // Focus class min IoU (the focus-class combo itself stays put --
            // it depends on loaded class names which we don't touch).
            if (focusClassMinIoUSpinner != null) {
                focusClassMinIoUSpinner
                        .getValueFactory()
                        .setValue(DLClassifierPreferences.getDefaultFocusClassMinIoU());
            }
            logger.info("Training dialog controls reset to preference defaults");
        }

        /** Checks if any Training Strategy or Augmentation settings differ from defaults. */
        private boolean checkAdvancedSettingsDiffer() {
            // Training strategy
            if (schedulerCombo != null && !"One Cycle".equals(schedulerCombo.getValue())) return true;
            if (lossFunctionCombo != null && !"Cross Entropy + Dice".equals(lossFunctionCombo.getValue())) return true;
            if (earlyStoppingPatienceSpinner != null && earlyStoppingPatienceSpinner.getValue() != 15) return true;
            if (marginalStopCheckBox != null && marginalStopCheckBox.isSelected()) return true;
            if (earlyStoppingEnabledCheck != null && !earlyStoppingEnabledCheck.isSelected()) return true;
            if (mixedPrecisionCheck != null && !mixedPrecisionCheck.isSelected()) return true;
            if (gradientAccumulationSpinner != null && gradientAccumulationSpinner.getValue() != 1) return true;
            if (progressiveResizeCheck != null && progressiveResizeCheck.isSelected()) return true;
            // Augmentation
            if (flipHorizontalCheck != null && !flipHorizontalCheck.isSelected()) return true;
            if (flipVerticalCheck != null && !flipVerticalCheck.isSelected()) return true;
            if (rotationCheck != null && !rotationCheck.isSelected()) return true;
            if (elasticCheck != null && elasticCheck.isSelected()) return true;
            return false;
        }

        /** Shows a temporary amber notification that auto-dismisses after 5 seconds. */
        private void showTemporaryNotification(String message) {
            Label note = new Label(message);
            note.setWrapText(true);
            note.setStyle(
                    "-fx-text-fill: " + ThemeColors.WARNING_ON_BG + "; -fx-background-color: " + ThemeColors.WARNING_BG
                            + "; " + "-fx-padding: 4 8; -fx-background-radius: 3; -fx-font-size: 11px;");
            // Insert before the error summary panel (which is near the bottom)
            VBox dialogContent = (VBox) errorSummaryPanel.getParent();
            if (dialogContent != null) {
                int idx = dialogContent.getChildren().indexOf(errorSummaryPanel);
                if (idx >= 0) {
                    dialogContent.getChildren().add(idx, note);
                }
            }
            PauseTransition pause = new PauseTransition(Duration.seconds(5));
            pause.setOnFinished(e -> {
                if (dialogContent != null) {
                    dialogContent.getChildren().remove(note);
                }
            });
            pause.play();
        }

        private void validateClassifierName(String name) {
            // A display name: the model folder is derived from it by TrainingWorkflow, so
            // only the characters a file name cannot hold are refused (ClassifierNames).
            String problem = ClassifierNames.problemWith(name);
            if (problem != null) {
                validationErrors.put("name", problem);
            } else {
                validationErrors.remove("name");
            }
            updateErrorSummary();
        }

        private void updateValidation() {
            // Check that classes have been loaded
            if (!classesLoaded) {
                validationErrors.put("classesLoaded", "Select images and click 'Load Classes from Selected Images'");
                // Clear channel/class errors since they are not relevant yet
                validationErrors.remove("channels");
                validationErrors.remove("classes");
                validationErrors.remove("images");
                updateErrorSummary();
                return;
            }
            validationErrors.remove("classesLoaded");

            // Check at least 1 image is selected
            long selectedImageCount = imageSelectionList.getItems().stream()
                    .filter(item -> item.selected.get())
                    .count();
            if (selectedImageCount < 1) {
                validationErrors.put("images", "At least 1 image must be selected for training");
            } else {
                validationErrors.remove("images");
            }

            // Check channels
            if (!channelPanel.isValid()) {
                validationErrors.put("channels", "Invalid channel configuration");
            } else {
                validationErrors.remove("channels");
            }

            // Check classes
            long selectedClasses = classListView.getItems().stream()
                    .filter(item -> item.selected().get())
                    .count();
            if (selectedClasses < 2) {
                validationErrors.put("classes", "At least 2 classes must be selected for training");
            } else {
                validationErrors.remove("classes");
            }

            // Check weight init: CONTINUE_TRAINING requires a loaded model
            ClassifierHandler.WeightInitStrategy weightStrategy = getSelectedWeightInitStrategy();
            boolean continueMissingModel = weightStrategy == ClassifierHandler.WeightInitStrategy.CONTINUE_TRAINING
                    && (pretrainedModelPtPath == null || pretrainedModelPtPath.isEmpty());
            if (continueMissingModel) {
                validationErrors.put(
                        "weightInit",
                        "Continue training requires a model -- click 'Select model...' or 'Load checkpoint...'");
            } else if (weightStrategy == ClassifierHandler.WeightInitStrategy.MAE_ENCODER
                    && (maeEncoderPathField.getText() == null
                            || maeEncoderPathField.getText().isEmpty())) {
                validationErrors.put(
                        "weightInit", "MAE encoder requires a .pt file -- click 'Browse...' to select one");
            } else {
                validationErrors.remove("weightInit");
            }
            if (continueRequiresModelLabel != null) {
                continueRequiresModelLabel.setVisible(continueMissingModel);
                continueRequiresModelLabel.setManaged(continueMissingModel);
            }

            updateErrorSummary();
        }

        private void updateErrorSummary() {
            if (errorListBox == null || errorSummaryPanel == null) return;
            if (validationErrors.isEmpty()) {
                errorSummaryPanel.setVisible(false);
                errorSummaryPanel.setManaged(false);
                okButton.setDisable(false);
            } else {
                errorListBox.getChildren().clear();
                validationErrors.forEach((fieldId, errorMsg) -> {
                    Label errorLabel = new Label("- " + errorMsg);
                    errorLabel.setStyle("-fx-text-fill: " + ThemeColors.WARNING + ";");
                    errorListBox.getChildren().add(errorLabel);
                });

                errorSummaryPanel.setVisible(true);
                errorSummaryPanel.setManaged(true);
                okButton.setDisable(true);
            }
        }

        private void refreshPieChart() {
            if (classDistributionChart == null) return;
            classDistributionChart.getData().clear();

            double totalArea = 0;
            List<ClassItem> selectedItems = new ArrayList<>();
            for (ClassItem item : classListView.getItems()) {
                if (item.selected().get() && item.annotationArea() > 0) {
                    selectedItems.add(item);
                    totalArea += item.annotationArea();
                }
            }

            if (totalArea == 0 || selectedItems.isEmpty() || !advancedMode.get()) {
                classDistributionChart.setVisible(false);
                classDistributionChart.setManaged(false);
                return;
            }

            classDistributionChart.setVisible(true);
            classDistributionChart.setManaged(true);

            for (ClassItem item : selectedItems) {
                double pct = (item.annotationArea() / totalArea) * 100.0;
                String label = String.format("%s (%.1f%%)", item.name(), pct);
                PieChart.Data data = new PieChart.Data(label, item.annotationArea());
                classDistributionChart.getData().add(data);
            }

            // Apply QuPath class colors to pie slices
            for (int i = 0; i < selectedItems.size(); i++) {
                ClassItem item = selectedItems.get(i);
                PieChart.Data data = classDistributionChart.getData().get(i);
                if (item.color() != null) {
                    int r = (item.color() >> 16) & 0xFF;
                    int g = (item.color() >> 8) & 0xFF;
                    int b = item.color() & 0xFF;
                    String style = "-fx-pie-color: rgb(" + r + "," + g + "," + b + ");";
                    // Node may not exist yet if chart hasn't been laid out
                    if (data.getNode() != null) {
                        data.getNode().setStyle(style);
                    }
                    data.nodeProperty().addListener((obs, oldNode, newNode) -> {
                        if (newNode != null) newNode.setStyle(style);
                    });
                }
            }
        }

        private void rebalanceClassWeights() {
            List<ClassItem> allItems = classListView.getItems();
            logger.info("Rebalance: classListView has {} items", allItems.size());

            if (allItems.isEmpty()) {
                Dialogs.showWarningNotification(
                        "Rebalance", "No classes loaded. Click 'Load Classes from Selected Images' first.");
                return;
            }

            List<ClassItem> selected =
                    allItems.stream().filter(item -> item.selected().get()).collect(Collectors.toList());

            if (selected.isEmpty()) {
                Dialogs.showWarningNotification(
                        "Rebalance", "No classes are selected. Check at least 2 classes to rebalance.");
                logger.warn("Rebalance: no selected classes");
                return;
            }

            // Log per-class areas for diagnostics
            for (ClassItem item : selected) {
                logger.info("Rebalance: class '{}' annotationArea={}", item.name(), item.annotationArea());
            }

            // Collect non-zero areas and sort for median calculation
            List<Double> areas = selected.stream()
                    .map(ClassItem::annotationArea)
                    .filter(a -> a > 0)
                    .sorted()
                    .collect(Collectors.toList());

            if (areas.isEmpty()) {
                Dialogs.showWarningNotification(
                        "Rebalance",
                        "All selected classes have zero estimated pixel coverage.\n"
                                + "Try reloading classes (coverage is estimated from annotation\n"
                                + "area or line length x stroke width).");
                logger.warn("Rebalance: all selected classes have zero coverage -- cannot compute weights. "
                        + "Are annotations point ROIs? Line/area annotations are required.");
                return;
            }

            // Compute median area
            double median;
            int n = areas.size();
            if (n % 2 == 0) {
                median = (areas.get(n / 2 - 1) + areas.get(n / 2)) / 2.0;
            } else {
                median = areas.get(n / 2);
            }
            logger.info("Rebalance: median area = {}", median);

            // Set inverse-frequency weights clamped to spinner range [0.1, 10.0]
            // The property->spinner listener in ClassListCell updates spinners automatically
            for (ClassItem item : selected) {
                double area = item.annotationArea();
                double weight;
                if (area > 0) {
                    weight = Math.max(0.1, Math.min(10.0, median / area));
                } else {
                    weight = 1.0;
                }
                item.weightMultiplier().set(weight);
            }

            // Build user-visible summary
            StringBuilder sb = new StringBuilder();
            for (ClassItem item : selected) {
                if (sb.length() > 0) sb.append(", ");
                sb.append(item.name())
                        .append("=")
                        .append(String.format("%.2f", item.weightMultiplier().get()));
            }
            String summary = sb.toString();
            logger.info("Rebalanced class weights: {}", summary);
            Dialogs.showInfoNotification("Rebalance", "Weights updated: " + summary);
        }

        private TrainingDialogResult buildResult() {
            // Save dialog settings to preferences for next session
            DLClassifierPreferences.setLastArchitecture(architectureCombo.getValue());
            // Persist the selected model tier, INCLUDING the Fast sentinel, so
            // basic mode remembers it next session. The sentinel is an internal
            // key; advanced mode never lists it, so updateBackboneOptions falls
            // back to a real encoder there.
            if (backboneCombo.getValue() != null) {
                DLClassifierPreferences.setLastBackbone(backboneCombo.getValue());
            }
            DLClassifierPreferences.setDefaultEpochs(epochsSpinner.getValue());
            DLClassifierPreferences.setDefaultBatchSize(batchSizeSpinner.getValue());
            // Persist the worker count like every other control here. Without
            // this the spinner read the preference at construction and never
            // wrote back, so it silently returned to 0 every time the dialog
            // opened -- whether the previous run finished, failed or was
            // cancelled -- and a run configured with workers quietly trained
            // without them.
            if (dataLoaderWorkersSpinner != null) {
                DLClassifierPreferences.setDefaultDataLoaderWorkers(dataLoaderWorkersSpinner.getValue());
            }
            DLClassifierPreferences.setDefaultLearningRate(learningRateSpinner.getValue());
            DLClassifierPreferences.setDefaultWeightDecay(weightDecaySpinner.getValue());
            DLClassifierPreferences.setDefaultDiscriminativeLrRatio(discriminativeLrSpinner.getValue());
            DLClassifierPreferences.setLastSeed(seedSpinner.getValue());
            DLClassifierPreferences.setValidationSplit(validationSplitSpinner.getValue());
            DLClassifierPreferences.setTileSize(tileSizeSpinner.getValue());
            DLClassifierPreferences.setTileOverlapPercent(overlapSpinner.getValue());
            DLClassifierPreferences.setDefaultDownsample(parseDownsample(downsampleCombo.getValue()));
            DLClassifierPreferences.setDefaultContextScale(parseContextScale(contextScaleCombo.getValue()));
            DLClassifierPreferences.setLastLineStrokeWidth(lineStrokeWidthSpinner.getValue());
            DLClassifierPreferences.setUsePretrainedWeights(
                    getSelectedWeightInitStrategy() == ClassifierHandler.WeightInitStrategy.BACKBONE_PRETRAINED);
            DLClassifierPreferences.setAugFlipHorizontal(flipHorizontalCheck.isSelected());
            DLClassifierPreferences.setAugFlipVertical(flipVerticalCheck.isSelected());
            DLClassifierPreferences.setAugRotation(rotationCheck.isSelected());
            DLClassifierPreferences.setAugIntensityMode(mapIntensityModeFromDisplay(intensityAugCombo.getValue()));
            DLClassifierPreferences.setAugElasticDeform(elasticCheck.isSelected());

            // Save training strategy preferences
            DLClassifierPreferences.setDefaultScheduler(mapSchedulerFromDisplay(schedulerCombo.getValue()));
            DLClassifierPreferences.setDefaultLossFunction(mapLossFunctionFromDisplay(lossFunctionCombo.getValue()));
            DLClassifierPreferences.setDefaultEarlyStoppingMetric(currentEarlyStoppingMetricValue());
            DLClassifierPreferences.setDefaultEarlyStoppingPatience(earlyStoppingPatienceSpinner.getValue());
            DLClassifierPreferences.setDefaultMixedPrecision(mixedPrecisionCheck.isSelected());
            DLClassifierPreferences.setDefaultGradientAccumulation(gradientAccumulationSpinner.getValue());
            DLClassifierPreferences.setDefaultOhemHardPixelPct(ohemSpinner.getValue());
            DLClassifierPreferences.setDefaultOhemHardPixelStartPct(ohemStartSpinner.getValue());
            DLClassifierPreferences.setDefaultOhemSchedule(
                    ohemStartSpinner.getValue() > ohemSpinner.getValue() ? "anneal" : "fixed");
            DLClassifierPreferences.setDefaultOhemAdaptiveFloor(ohemAdaptiveFloorCheck.isSelected());
            DLClassifierPreferences.setDefaultFocalGamma(focalGammaSpinner.getValue());
            DLClassifierPreferences.setDefaultBoundarySigma(boundarySigmaSpinner.getValue());
            DLClassifierPreferences.setDefaultBoundaryWMin(boundaryWMinSpinner.getValue());
            DLClassifierPreferences.setDefaultProgressiveResize(progressiveResizeCheck.isSelected());
            DLClassifierPreferences.setDefaultFocusClass(mapFocusClassFromDisplay(focusClassCombo.getValue()));
            DLClassifierPreferences.setDefaultFocusClassMinIoU(focusClassMinIoUSpinner.getValue());
            if (useLrFinderCheck != null) {
                DLClassifierPreferences.setDefaultUseLrFinder(useLrFinderCheck.isSelected());
            }
            if (fusedOptimizerCheck != null) {
                DLClassifierPreferences.setDefaultFusedOptimizer(fusedOptimizerCheck.isSelected());
            }
            if (gpuAugmentationCheck != null) {
                DLClassifierPreferences.setDefaultGpuAugmentation(gpuAugmentationCheck.isSelected());
            }
            if (useTorchCompileCheck != null) {
                DLClassifierPreferences.setDefaultUseTorchCompile(useTorchCompileCheck.isSelected());
            }

            // Build training config from unified weight init strategy
            TrainingConfig trainingConfig = buildTrainingConfig();

            // Surface which small network the basic-mode Fast tier resolved to, so the user knows
            // what is being trained (the auto-pick is by channel count).
            if (!advancedMode.get() && BASIC_FAST_PRESET.equals(backboneCombo.getValue())) {
                String resolved =
                        switch (trainingConfig.getModelType()) {
                            case "fast-pretrained" ->
                                "Fast Pretrained (small, pretrained encoder) for 3-channel (RGB) data";
                            case "tiny-unet" -> "Tiny UNet (small, trained from scratch) for multi-channel data";
                            default -> "Small UNet -- the Fast tiny networks need 7 or fewer channels";
                        };
                showTemporaryNotification("Fast preset: training " + resolved + ".");
            }

            // The from-scratch floors are reported by the confirmation above,
            // which knows exactly which values it raised and from what.
            //
            // A notification used to be shown here as well. It fired when
            // EITHER epochs or patience had been raised, then named both
            // effective values as though both had changed -- so a run with
            // epochs already at 120 (above the 100 floor, untouched) and
            // patience at the default 15 (below the 20 floor, raised)
            // announced "raised epochs to 120", which was simply untrue. It
            // also fired when early stopping was switched off, where raising
            // patience changes nothing at all.

            // Run pairwise interaction checks against the built config.
            // BLOCKING watchers (e.g. overlap + no-per-image-split-roles)
            // return the user to the dialog if they pick Cancel; INFO/WARN
            // watchers show a single popup they can dismiss or suppress
            // per-warning.
            var interactionWarnings =
                    qupath.ext.dlclassifier.service.warnings.InteractionWarningService.evaluate(trainingConfig);
            var visibleInteractionWarnings =
                    qupath.ext.dlclassifier.service.warnings.InteractionWarningService.filterVisible(
                            interactionWarnings);
            if (!visibleInteractionWarnings.isEmpty()) {
                boolean proceed = qupath.ext.dlclassifier.service.warnings.InteractionWarningService.showIfAny(
                        visibleInteractionWarnings,
                        dialog,
                        qupath.ext.dlclassifier.service.warnings.InteractionWarningService.Scope.TRAINING);
                if (!proceed) {
                    return null;
                }
            }

            // Get channel config
            ChannelConfiguration channelConfig = channelPanel.getChannelConfiguration();

            // Validate channel count against MAE encoder requirement
            if (maeEncoderInputChannels > 0
                    && getSelectedWeightInitStrategy() == ClassifierHandler.WeightInitStrategy.MAE_ENCODER) {
                int selectedChannels = channelConfig.getNumChannels();
                if (selectedChannels != maeEncoderInputChannels) {
                    UserErrors.show(
                            logger,
                            "Channel Mismatch",
                            String.format(
                                    "The MAE encoder was pretrained with %d channels "
                                            + "but %d channels are currently selected.\n\n"
                                            + "Change the channel selection to match, or choose "
                                            + "a different weight initialization strategy.",
                                    maeEncoderInputChannels, selectedChannels));
                    return null;
                }
            }

            // Pre-flight: small-network + many-classes nudge. The tiny / Fast
            // networks target simple 2-5 class tasks; with many classes they
            // tend to underfit. Suggest a larger model, but let the user proceed.
            String mt = trainingConfig.getModelType();
            boolean smallNet = "tiny-unet".equals(mt) || "fast-pretrained".equals(mt);
            long selectedClassCount = classListView.getItems().stream()
                    .filter(item -> item.selected().get())
                    .count();
            if (smallNet && selectedClassCount > 5 && !DLClassifierPreferences.isTinyNetManyClassesNoticeDismissed()) {
                if (!showTinyNetManyClassesNotice((int) selectedClassCount, mt)) {
                    return null; // back to settings
                }
            }

            // Pre-flight: bounded-cache notice. If the user picked
            // "bounded" they're opting in to training on a SUBSET, not
            // their full dataset. This is high-impact behavior so we
            // confirm before launching, with a "don't show again"
            // checkbox for power users. The notice describes the
            // gotchas in user-facing UI rather than burying them in
            // the training log.
            if ("bounded".equalsIgnoreCase(trainingConfig.getInMemoryDataset())
                    && !DLClassifierPreferences.isBoundedCacheNoticeDismissed()) {
                if (!showBoundedCacheNotice()) {
                    return null; // user cancelled; keep dialog open
                }
            }

            // Pre-flight VRAM estimation: warn INSIDE the dialog so the user can
            // adjust settings (tile size, batch, downsample) without losing their work.
            try {
                ApposeService appose = ApposeService.getInstance();
                if (appose.isAvailable() && "cuda".equals(appose.getGpuType())) {
                    var gpuTask = appose.runTask("health_check", java.util.Map.of());
                    int totalMb = ((Number) gpuTask.outputs.get("gpu_memory_mb")).intValue();
                    if (totalMb > 0) {
                        String modelType = trainingConfig.getModelType();
                        String backbone = trainingConfig.getBackbone();
                        int tileSize = trainingConfig.getTileSize();
                        int batchSize = trainingConfig.getBatchSize();
                        int gradAccum = trainingConfig.getGradientAccumulationSteps();
                        boolean mixedPrec = trainingConfig.isMixedPrecision();
                        int contextScale = trainingConfig.getContextScale();

                        // Same estimator as the live dialog label, on the PADDED
                        // tile. TrainingConfig.getOverlap() is already pixels.
                        int effectiveTile = VramEstimator.paddedTileSize(
                                tileSize, trainingConfig.getOverlap(), trainingConfig.isWholeImage());
                        double estimatedMb = VramEstimator.estimateMb(
                                        modelType, backbone, effectiveTile, batchSize, mixedPrec, contextScale)
                                .totalMb();
                        double budgetMb = totalMb * 0.85;

                        if (VramEstimator.classify(estimatedMb, totalMb) == VramEstimator.Fit.EXCEEDS) {
                            int maxBatchAtTile = VramEstimator.maxBatchWithin(
                                    budgetMb, modelType, backbone, effectiveTile, mixedPrec, contextScale, batchSize);

                            int effectiveBatch = batchSize * gradAccum;
                            StringBuilder suggestions = new StringBuilder();
                            suggestions.append(String.format(
                                    "Estimated VRAM: %.0f MB (GPU has %d MB, ~%.0f MB usable).\n"
                                            + "Current: %s (%s), %dx%d tiles, batch %d"
                                            + (gradAccum > 1 ? " (x%d accum = %d effective)" : "")
                                            + ".\n\n",
                                    estimatedMb,
                                    totalMb,
                                    budgetMb,
                                    modelType,
                                    backbone,
                                    tileSize,
                                    tileSize,
                                    batchSize,
                                    gradAccum,
                                    effectiveBatch));

                            if (maxBatchAtTile > 0) {
                                // Can fit at current tile size with smaller batch
                                int suggestedAccum =
                                        Math.max(1, (int) Math.ceil((double) effectiveBatch / maxBatchAtTile));
                                double estFit = VramEstimator.estimateMb(
                                                modelType,
                                                backbone,
                                                effectiveTile,
                                                maxBatchAtTile,
                                                mixedPrec,
                                                contextScale)
                                        .totalMb();
                                suggestions.append("Suggested settings that fit in VRAM:\n");
                                suggestions.append(String.format(
                                        "  - Batch size %d with gradient accumulation %d "
                                                + "(effective batch %d, ~%.0f MB)\n",
                                        maxBatchAtTile, suggestedAccum, maxBatchAtTile * suggestedAccum, estFit));
                            } else {
                                // Even batch=1 doesn't fit at this tile size
                                suggestions.append("Even batch size 1 exceeds VRAM at this tile size.\n");
                                suggestions.append("Suggested settings that fit in VRAM:\n");
                            }

                            // Suggest smaller tile sizes if needed
                            // Overlap is a PERCENTAGE of the tile, so a smaller
                            // candidate tile carries proportionally less padding.
                            int overlapPct =
                                    tileSize > 0 ? (int) Math.round(100.0 * trainingConfig.getOverlap() / tileSize) : 0;
                            for (int candidate : new int[] {512, 384, 256, 128}) {
                                if (candidate >= tileSize) continue;
                                int candEffective = VramEstimator.paddedTileSizeFromPercent(
                                        candidate, overlapPct, trainingConfig.isWholeImage());
                                int candMaxBatch = VramEstimator.maxBatchWithin(
                                        budgetMb,
                                        modelType,
                                        backbone,
                                        candEffective,
                                        mixedPrec,
                                        contextScale,
                                        batchSize);
                                if (candMaxBatch > 0) {
                                    int candAccum =
                                            Math.max(1, (int) Math.ceil((double) effectiveBatch / candMaxBatch));
                                    double candEst = VramEstimator.estimateMb(
                                                    modelType,
                                                    backbone,
                                                    candEffective,
                                                    candMaxBatch,
                                                    mixedPrec,
                                                    contextScale)
                                            .totalMb();
                                    suggestions.append(String.format(
                                            "  - %dpx tiles, batch %d x%d accum " + "(effective %d, ~%.0f MB)\n",
                                            candidate, candMaxBatch, candAccum, candMaxBatch * candAccum, candEst));
                                    break; // Show best fitting alternative
                                }
                            }

                            // Note about MAE pretraining tile size if applicable
                            if (maeEncoderTileSize > 0 && tileSize != maeEncoderTileSize) {
                                suggestions.append(String.format(
                                        "\nNote: MAE encoder was pretrained at %dpx -- "
                                                + "using the same tile size\ngives best weight transfer.\n",
                                        maeEncoderTileSize));
                            }

                            suggestions.append("\nGradient accumulation simulates larger batches "
                                    + "without extra VRAM.\n"
                                    + "Increase downsample to compensate for smaller tiles.\n\n"
                                    + "Go back and adjust settings?");

                            boolean goBack = Dialogs.showConfirmDialog("VRAM Warning", suggestions.toString());
                            if (goBack) {
                                return null; // Stay in dialog so user can adjust
                            }
                        }
                    }
                }
            } catch (Exception e) {
                logger.debug("Could not estimate VRAM usage: {}", e.getMessage());
            }

            // Get selected classes
            List<String> selectedClasses = classListView.getItems().stream()
                    .filter(item -> item.selected().get())
                    .map(ClassItem::name)
                    .collect(Collectors.toList());

            // Always collect selected images from the list
            List<ProjectImageEntry<BufferedImage>> selectedImages = imageSelectionList.getItems().stream()
                    .filter(item -> item.selected.get())
                    .map(item -> item.entry)
                    .collect(Collectors.toList());

            // Collect image-level split role assignments (advanced mode feature).
            // Train-only and val-only images bypass the stratified splitter.
            Set<String> trainOnlyImages = new LinkedHashSet<>();
            Set<String> valOnlyImages = new LinkedHashSet<>();
            for (ImageSelectionItem item : imageSelectionList.getItems()) {
                if (!item.selected.get()) continue;
                SplitRole role = item.splitRole.get();
                if (role == SplitRole.TRAIN_ONLY) {
                    trainOnlyImages.add(item.entry.getImageName());
                } else if (role == SplitRole.VAL_ONLY) {
                    valOnlyImages.add(item.entry.getImageName());
                }
            }

            // Warn if ALL selected images are val-only (no training data)
            if (!valOnlyImages.isEmpty()
                    && trainOnlyImages.size() + (selectedImages.size() - trainOnlyImages.size() - valOnlyImages.size())
                            == 0) {
                // Every non-val image is train-only or there are no "Both" images;
                // but more critically, if ALL are val-only there is nothing to train on.
                long bothCount = imageSelectionList.getItems().stream()
                        .filter(i -> i.selected.get() && i.splitRole.get() == SplitRole.BOTH)
                        .count();
                if (bothCount == 0 && trainOnlyImages.isEmpty()) {
                    Dialogs.showWarningNotification(
                            "Split Role Warning",
                            "All selected images are set to 'Val'. "
                                    + "There will be no training data. "
                                    + "Please set at least one image to 'Train' or 'Both'.");
                    return null;
                }
            }

            // Collect handler-specific parameters (e.g., MuViT architecture config)
            Map<String, Object> handlerParams = currentHandlerUI != null ? currentHandlerUI.getParameters() : Map.of();

            // Extract class colors from selected class items
            Map<String, Integer> classColors = new LinkedHashMap<>();
            for (ClassItem item : classListView.getItems()) {
                if (item.selected().get() && item.color() != null) {
                    classColors.put(item.name(), item.color());
                }
            }

            return new TrainingDialogResult(
                    classifierNameField.getText().trim(),
                    descriptionField.getText().trim(),
                    trainingConfig,
                    channelConfig,
                    selectedClasses,
                    selectedImages,
                    classColors,
                    handlerParams,
                    trainOnlyImages,
                    valOnlyImages);
        }

        private Map<String, Boolean> buildAugmentationConfig() {
            Map<String, Boolean> config = new LinkedHashMap<>();
            config.put("flip_horizontal", flipHorizontalCheck.isSelected());
            config.put("flip_vertical", flipVerticalCheck.isSelected());
            config.put("rotation_90", rotationCheck.isSelected());
            config.put("elastic_deformation", elasticCheck.isSelected());
            return config;
        }

        /**
         * Pre-flight notice for the 'bounded' in-memory cache mode.
         * <p>
         * The user has opted in to training on a fixed random subset of
         * the dataset. This dialog spells out exactly what that means in
         * user-facing terms (not just a log line) so the user can back
         * out before patches are exported. Returns true to proceed,
         * false to cancel and keep the training dialog open.
         */
        private boolean showBoundedCacheNotice() {
            double frac = DLClassifierPreferences.getCacheBoundedFraction();
            Alert alert = new Alert(Alert.AlertType.CONFIRMATION);
            alert.setTitle("Bounded cache mode");
            alert.setHeaderText("Training will use a SUBSET of your dataset, " + "not the full data");

            Label message = new Label("You have selected 'bounded' for the in-memory dataset "
                    + "cache.\n\n"
                    + "What this does:\n"
                    + "  - At training start, a stratified random "
                    + "subset of patches that fits in "
                    + String.format("%.0f%%", frac * 100)
                    + " of available RAM is loaded into memory.\n"
                    + "  - Every epoch trains on the SAME subset. "
                    + "Patches outside the subset are NOT seen by "
                    + "the model in this run.\n"
                    + "  - Each class is guaranteed at least one "
                    + "patch in the subset (rare-class floor).\n\n"
                    + "Implications:\n"
                    + "  - Total gradient steps = epochs x "
                    + "subset_size, not epochs x full_dataset_size.\n"
                    + "  - If the subset is small, the model may "
                    + "overfit it. Validation IoU on the full set "
                    + "is the correct quality signal.\n"
                    + "  - This is intended for cases where disk "
                    + "streaming is too slow and you accept training "
                    + "on a subset. For full-dataset training, set "
                    + "the cache mode to 'auto' or 'off'.\n\n"
                    + "The subset size and coverage will be reported "
                    + "in the progress monitor once training starts.");
            message.setWrapText(true);
            message.setMaxWidth(520);

            CheckBox dontShowAgain = new CheckBox("Do not show this notice again on this machine");

            VBox content = new VBox(10, message, dontShowAgain);
            content.setPadding(new Insets(10, 0, 0, 0));
            alert.getDialogPane().setContent(content);
            alert.getButtonTypes().setAll(ButtonType.OK, ButtonType.CANCEL);
            ((Button) alert.getDialogPane().lookupButton(ButtonType.OK)).setText("Proceed with bounded training");
            if (dialog != null) {
                alert.initOwner(dialog);
            }

            var result = alert.showAndWait();
            if (dontShowAgain.isSelected()) {
                DLClassifierPreferences.setBoundedCacheNoticeDismissed(true);
            }
            return result.isPresent() && result.get() == ButtonType.OK;
        }

        /**
         * Nudge shown when a small/Fast network is selected for many classes.
         * Returns true to proceed, false to return to the dialog and change settings.
         */
        private boolean showTinyNetManyClassesNotice(int numClasses, String modelType) {
            String netName = "fast-pretrained".equals(modelType) ? "Fast Pretrained" : "Tiny UNet";
            Alert alert = new Alert(Alert.AlertType.CONFIRMATION);
            alert.setTitle("Small network, many classes");
            alert.setHeaderText(netName + " is a small network meant for simple tasks");

            Label message = new Label(String.format(
                    "You are training %s on %d classes.\n\n"
                            + "The small / Fast networks are designed for simple, visually-obvious "
                            + "segmentation (2-5 classes such as background / tissue / artifact). With "
                            + "many or subtle classes they tend to underfit, and several classes may "
                            + "never be learned.\n\n"
                            + "For a task like this, consider switching to a Small or Medium UNet "
                            + "(pretrained) in the model selector. You can also proceed with the small "
                            + "network if you are just iterating quickly.",
                    netName, numClasses));
            message.setWrapText(true);
            message.setMaxWidth(520);

            CheckBox dontShowAgain = new CheckBox("Do not show this notice again on this machine");

            VBox content = new VBox(10, message, dontShowAgain);
            content.setPadding(new Insets(10, 0, 0, 0));
            alert.getDialogPane().setContent(content);
            alert.getButtonTypes().setAll(ButtonType.OK, ButtonType.CANCEL);
            ((Button) alert.getDialogPane().lookupButton(ButtonType.OK)).setText("Train anyway");
            ((Button) alert.getDialogPane().lookupButton(ButtonType.CANCEL)).setText("Back to Settings");
            if (dialog != null) {
                alert.initOwner(dialog);
            }

            var result = alert.showAndWait();
            if (dontShowAgain.isSelected()) {
                DLClassifierPreferences.setTinyNetManyClassesNoticeDismissed(true);
            }
            return result.isPresent() && result.get() == ButtonType.OK;
        }

        /**
         * Maps intensity augmentation mode from display string to config value.
         */
        private static String mapIntensityModeFromDisplay(String display) {
            if (display == null) return "none";
            if (display.startsWith("Brightfield")) return "brightfield";
            if (display.startsWith("Fluorescence")) return "fluorescence";
            return "none";
        }

        /**
         * Maps intensity augmentation mode from config value to display string.
         */
        private static String mapIntensityModeToDisplay(String mode) {
            if (mode == null) return "None";
            return switch (mode) {
                case "brightfield" -> "Brightfield (color jitter)";
                case "fluorescence" -> "Fluorescence (per-channel)";
                default -> "None";
            };
        }

        /**
         * Parses downsample value from ComboBox display string.
         */
        private static double parseDownsample(String displayValue) {
            if (displayValue == null) return 1.0;
            if (displayValue.startsWith("16x")) return 16.0;
            if (displayValue.startsWith("8x")) return 8.0;
            if (displayValue.startsWith("4x")) return 4.0;
            if (displayValue.startsWith("2x")) return 2.0;
            return 1.0;
        }

        /**
         * Parses context scale value from ComboBox display string.
         */
        private static int parseContextScale(String displayValue) {
            if (displayValue == null) return 1;
            if (displayValue.startsWith("16x")) return 16;
            if (displayValue.startsWith("8x")) return 8;
            if (displayValue.startsWith("4x")) return 4;
            if (displayValue.startsWith("2x")) return 2;
            return 1;
        }

        // ==================== VRAM Estimation ====================

        /**
         * Caches the GPU total memory from the Appose health check.
         * Runs on a background thread to avoid blocking the FX thread,
         * then updates the VRAM estimate label when done.
         */
        private void cacheGpuMemory() {
            try {
                ApposeService appose = ApposeService.getInstance();
                if (appose.isAvailable() && "cuda".equals(appose.getGpuType())) {
                    // Use cached GPU memory from the combined verification/health
                    // task that ran during initialize() -- no separate task needed.
                    gpuTotalMb = appose.getLastGpuMemoryMb();
                } else if (appose.isAvailable() && mixedPrecisionCheck != null) {
                    // Mixed precision only works on CUDA GPUs -- disable the
                    // checkbox so the user doesn't configure a setting that
                    // will be silently ignored at training time.
                    String device = appose.getGpuType();
                    Platform.runLater(() -> {
                        mixedPrecisionCheck.setSelected(false);
                        mixedPrecisionCheck.setDisable(true);
                        TooltipHelper.install(
                                mixedPrecisionCheck,
                                "Mixed precision requires an NVIDIA CUDA GPU.\n" + "Current device: " + device
                                        + " -- this setting has no effect.");
                    });
                }
            } catch (Exception e) {
                logger.debug("Could not cache GPU memory: {}", e.getMessage());
            }
        }

        /**
         * Updates the tile-settings advisory label based on current tile
         * size and overlap. Uses the training-specific advisory (small
         * tile, stride=0, high-overlap waste / leakage risk) rather than
         * the inference advisory -- low / zero overlap is fine at training
         * time and intentionally does not warn here. The values are never
         * silently rewritten; this is pure advice, mirroring the VRAM
         * estimate directly above.
         */
        private void updateTileAdvisory() {
            if (tileAdvisoryLabel == null || tileSizeSpinner == null || overlapSpinner == null) return;
            int tileSize = tileSizeSpinner.getValue();
            int overlapPct = overlapSpinner.getValue();
            // Spinner is percentage (0-50); checkTrainingTileSettings expects pixels
            int overlap = (int) Math.round(tileSize * overlapPct / 100.0);
            String advisory = qupath.ext.dlclassifier.model.TrainingConfig.checkTrainingTileSettings(tileSize, overlap);
            if (advisory == null) {
                tileAdvisoryLabel.setVisible(false);
                tileAdvisoryLabel.setManaged(false);
                tileAdvisoryLabel.setText("");
                return;
            }
            String color = overlap >= tileSize / 2
                    ? ThemeColors.ERROR.toString() // stride <= 0
                    : ThemeColors.WARNING.toString(); // suboptimal
            tileAdvisoryLabel.setStyle(
                    "-fx-font-size: 11px; -fx-text-fill: " + color + ";" + " -fx-font-weight: bold;");
            tileAdvisoryLabel.setText(advisory);
            tileAdvisoryLabel.setVisible(true);
            tileAdvisoryLabel.setManaged(true);
        }

        /**
         * Updates the live VRAM estimate label based on current dialog settings.
         * Uses the same estimation formula as the pre-flight check but runs
         * instantly from cached GPU info.
         */
        private void updateVramEstimate() {
            if (vramEstimateLabel == null) return;

            // Hide if no GPU info or controls not yet initialized
            if (gpuTotalMb <= 0
                    || architectureCombo == null
                    || backboneCombo == null
                    || tileSizeSpinner == null
                    || batchSizeSpinner == null) {
                vramEstimateLabel.setText("");
                return;
            }

            try {
                String modelType = architectureCombo.getValue();
                String backbone = backboneCombo.getValue();
                int tileSize = tileSizeSpinner.getValue();
                int batchSize = batchSizeSpinner.getValue();
                boolean mixedPrec = mixedPrecisionCheck != null && mixedPrecisionCheck.isSelected();
                int contextScale = contextScaleCombo != null ? parseContextScale(contextScaleCombo.getValue()) : 1;

                // The model receives the PADDED tile, not the configured one:
                // the exporter surrounds each tile with real image data. A
                // 256 px tile at 20% overlap is really 358 px, and estimating
                // on 256 understated the area by 1.96x.
                boolean wholeImage = wholeImageCheck != null && wholeImageCheck.isSelected();
                int overlapPct = overlapSpinner != null ? overlapSpinner.getValue() : 0;
                int effectiveTile = VramEstimator.paddedTileSizeFromPercent(tileSize, overlapPct, wholeImage);

                VramEstimator.Estimate estimate = VramEstimator.estimateMb(
                        modelType, backbone, effectiveTile, batchSize, mixedPrec, contextScale);
                double estimatedMb = estimate.totalMb();

                double budgetMb = gpuTotalMb * 0.85;

                double pct = (estimatedMb / gpuTotalMb) * 100;

                String tileNote =
                        effectiveTile != tileSize ? String.format(" [%dpx with context padding]", effectiveTile) : "";
                if (!estimate.calibrated()) {
                    // Say so rather than implying a precision we do not have.
                    tileNote += " [rough: not yet calibrated for this architecture]";
                }
                String text = String.format(
                        "Est. VRAM: ~%.0f MB / %,d MB (%.0f%%)%s", estimatedMb, gpuTotalMb, pct, tileNote);

                VramEstimator.Fit fit = VramEstimator.classify(estimatedMb, gpuTotalMb);
                if (fit == VramEstimator.Fit.EXCEEDS) {
                    // Genuinely will not fit -- red
                    vramEstimateLabel.setStyle(
                            "-fx-font-size: 11px; -fx-text-fill: " + ThemeColors.ERROR + "; -fx-font-weight: bold;");
                    // Find max batch that fits by linearly scaling the
                    // activation term.  Both estimators above are linear in
                    // batchSize so divide the "above budget" excess out.
                    int maxBatch = VramEstimator.maxBatchWithin(
                            budgetMb, modelType, backbone, effectiveTile, mixedPrec, contextScale, batchSize);
                    if (maxBatch > 0) {
                        text += String.format("  --  EXCEEDS GPU! Try batch %d or smaller tiles", maxBatch);
                    } else {
                        text += "  --  EXCEEDS GPU! Reduce tile size";
                    }
                } else if (fit == VramEstimator.Fit.TIGHT) {
                    // Fits, but with little room -- orange
                    vramEstimateLabel.setStyle(
                            "-fx-font-size: 11px; -fx-text-fill: " + ThemeColors.WARNING + "; -fx-font-weight: bold;");
                    text += "  --  tight; little headroom for validation or augmentation spikes";
                } else {
                    // OK -- normal color
                    vramEstimateLabel.setStyle("-fx-font-size: 11px; -fx-text-fill: " + ThemeColors.SUCCESS + ";");
                }

                vramEstimateLabel.setText(text);
            } catch (Exception e) {
                vramEstimateLabel.setText("");
                logger.debug("VRAM estimate update failed: {}", e.getMessage());
            }
        }

        /**
         * Estimates model parameter size in MB based on architecture and backbone.
         * These are approximate values for the model weights only -- optimizer state
         * and activations are accounted for by multipliers in the caller.
         */
        /**
         * Base-channel count for a Tiny UNet preset. Activation memory at
         * training time scales linearly with this, so the VRAM estimator
         * reads it directly rather than guessing via param count.
         */

        // ==================== Display/Value Mapping Helpers ====================

        private static String mapSchedulerToDisplay(String value) {
            if (value == null) return "One Cycle";
            return switch (value) {
                case "onecycle" -> "One Cycle";
                case "cosine" -> "Cosine Annealing";
                case "plateau" -> "Reduce on Plateau";
                case "step" -> "Step Decay";
                case "none" -> "None";
                default -> "One Cycle";
            };
        }

        private static String mapSchedulerFromDisplay(String display) {
            if (display == null) return "onecycle";
            return switch (display) {
                case "One Cycle" -> "onecycle";
                case "Cosine Annealing" -> "cosine";
                case "Reduce on Plateau" -> "plateau";
                case "Step Decay" -> "step";
                case "None" -> "none";
                default -> "onecycle";
            };
        }

        private static String mapLossFunctionToDisplay(String value) {
            return switch (value) {
                case "cross_entropy" -> "Cross Entropy";
                case "focal_dice" -> "Focal + Dice";
                case "focal" -> "Focal";
                case "boundary_ce" -> "Boundary-softened CE";
                case "boundary_ce_dice" -> "Boundary-softened CE + Dice";
                case "lovasz" -> "Lovasz-Softmax";
                case "ce_lovasz" -> "CE + Lovasz-Softmax";
                default -> "Cross Entropy + Dice";
            };
        }

        private static String mapLossFunctionFromDisplay(String display) {
            return switch (display) {
                case "Cross Entropy" -> "cross_entropy";
                case "Focal + Dice" -> "focal_dice";
                case "Focal" -> "focal";
                case "Boundary-softened CE" -> "boundary_ce";
                case "Boundary-softened CE + Dice" -> "boundary_ce_dice";
                case "Lovasz-Softmax" -> "lovasz";
                case "CE + Lovasz-Softmax" -> "ce_lovasz";
                default -> "ce_dice";
            };
        }

        private static boolean isFocalLossSelected(String display) {
            return "Focal + Dice".equals(display) || "Focal".equals(display);
        }

        private static boolean isBoundaryLossSelected(String display) {
            return "Boundary-softened CE".equals(display) || "Boundary-softened CE + Dice".equals(display);
        }

        private static String mapEarlyStoppingMetricToDisplay(String value) {
            if ("val_loss".equals(value)) return "Validation Loss";
            if ("disabled".equals(value)) return "Disabled";
            return "Mean IoU";
        }

        private static String mapEarlyStoppingMetricFromDisplay(String display) {
            if ("Validation Loss".equals(display)) return "val_loss";
            if ("Disabled".equals(display)) return "disabled";
            return "mean_iou";
        }

        private static String mapDownsampleToDisplay(double value) {
            if (value >= 16.0) return "16x (1/16 resolution)";
            if (value >= 8.0) return "8x (1/8 resolution)";
            if (value >= 4.0) return "4x (Quarter resolution)";
            if (value >= 2.0) return "2x (Half resolution)";
            return "1x (Full resolution)";
        }

        private static String mapContextScaleToDisplay(int value) {
            return switch (value) {
                case 16 -> "16x context";
                case 8 -> "8x context";
                case 4 -> "4x context";
                case 2 -> "2x context";
                default -> "None (single scale)";
            };
        }

        private void copyTrainingScript(Button sourceButton) {
            // List everything that's still missing so the user fixes it in
            // one pass instead of clicking, fixing one thing, clicking again.
            // Grad-student W2 m-9 -- the old "Enter a classifier name first"
            // toast hid the deeper "you also haven't loaded classes" gap.
            List<String> missing = new ArrayList<>();
            if (classifierNameField.getText().trim().isEmpty()) {
                missing.add("classifier name");
            }
            if (!classesLoaded) {
                missing.add("loaded classes (click 'Load Classes from Selected Images')");
            }
            long selectedClassCount = classListView == null
                    ? 0L
                    : classListView.getItems().stream()
                            .filter(item -> item.selected().get())
                            .count();
            if (classesLoaded && selectedClassCount < 2) {
                missing.add("at least 2 classes checked in the class list");
            }
            if (!missing.isEmpty()) {
                showCopyFeedback(sourceButton, "Need: " + String.join("; ", missing));
                return;
            }

            String name = classifierNameField.getText().trim();
            TrainingConfig config = buildTrainingConfig();
            ChannelConfiguration channelConfig = channelPanel.getChannelConfiguration();

            List<String> selectedClasses = classListView.getItems().stream()
                    .filter(item -> item.selected().get())
                    .map(ClassItem::name)
                    .collect(Collectors.toList());

            // Capture the image-list selection so a multi-image training run
            // round-trips through Copy-as-Script. Without this the script
            // would default to QP.getCurrentImageData() at runtime regardless
            // of how many images the dialog used (scientist W2 M-1 / W2-N5).
            List<String> selectedImageNames = imageSelectionList.getItems().stream()
                    .filter(item -> item.selected.get())
                    .map(item -> item.entry.getImageName())
                    .collect(Collectors.toList());
            Set<String> trainOnlyNames = imageSelectionList.getItems().stream()
                    .filter(item -> item.selected.get() && item.splitRole.get() == SplitRole.TRAIN_ONLY)
                    .map(item -> item.entry.getImageName())
                    .collect(Collectors.toSet());
            Set<String> valOnlyNames = imageSelectionList.getItems().stream()
                    .filter(item -> item.selected.get() && item.splitRole.get() == SplitRole.VAL_ONLY)
                    .map(item -> item.entry.getImageName())
                    .collect(Collectors.toSet());

            String script = ScriptGenerator.generateTrainingScript(
                    name,
                    descriptionField.getText().trim(),
                    config,
                    channelConfig,
                    selectedClasses,
                    selectedImageNames,
                    trainOnlyNames,
                    valOnlyNames);

            Clipboard clipboard = Clipboard.getSystemClipboard();
            ClipboardContent content = new ClipboardContent();
            content.putString(script);
            clipboard.setContent(content);

            showCopyFeedback(sourceButton, "Script copied to clipboard!");
        }

        /**
         * Save the current dialog configuration to a JSON profile file.
         *
         * <p>Captures training settings, channel configuration, selected class
         * names, and the classifier name + description. Image selection is
         * intentionally omitted -- a profile is meant to travel across
         * projects, where image names won't match anyway.
         */
        /**
         * Points a profile chooser at {@code <project>/classifiers/dl}, the
         * directory this project already keeps its trained classifiers in.
         *
         * @param chooser the chooser to configure
         * @param create  create the directory when missing; true when saving
         */
        private void applyProfileChooserDirectory(FileChooser chooser, boolean create) {
            try {
                Path dir = ModelManager.resolveStorageDir();
                if (create && !Files.isDirectory(dir)) {
                    Files.createDirectories(dir);
                }
                if (Files.isDirectory(dir)) {
                    chooser.setInitialDirectory(dir.toFile());
                }
            } catch (Exception e) {
                // A chooser that opens in the wrong place still works. Never
                // let this stop the user saving or loading a profile.
                logger.debug("Could not set the profile chooser directory: {}", e.getMessage());
            }
        }

        private void saveProfileToFile(Button sourceButton) {
            // Build the profile in-memory without running the full
            // buildResult() validation chain -- the user may save a partial
            // profile while still tuning, so accept whatever the dialog can
            // serialize right now.
            TrainingConfig config;
            try {
                config = buildTrainingConfig();
            } catch (Exception e) {
                showCopyFeedback(sourceButton, "Cannot save: " + e.getMessage());
                return;
            }

            Map<String, Object> profile = new LinkedHashMap<>();
            profile.put("schema_version", 1);
            profile.put("name", classifierNameField.getText().trim());
            profile.put("description", descriptionField.getText().trim());
            profile.put("model_type", architectureCombo.getValue());
            profile.put("backbone", backboneCombo.getValue());
            profile.put("input_width", tileSizeSpinner.getValue());
            profile.put("input_height", tileSizeSpinner.getValue());
            profile.put("downsample", parseDownsample(downsampleCombo.getValue()));
            profile.put(
                    "context_scale", contextScaleCombo != null ? parseContextScale(contextScaleCombo.getValue()) : 1);
            profile.put("training_epochs", config.getEpochs());

            profile.put("training_settings", TrainingWorkflow.buildTrainingSettingsMap(config));

            if (classListView != null) {
                List<String> selectedClassNames = classListView.getItems().stream()
                        .filter(ci -> ci.selected().get())
                        .map(ClassItem::name)
                        .collect(Collectors.toList());
                if (!selectedClassNames.isEmpty()) {
                    profile.put("selected_classes", selectedClassNames);
                }
            }

            if (channelPanel != null && channelPanel.isValid()) {
                ChannelConfiguration cc = channelPanel.getChannelConfiguration();
                Map<String, Object> channels = new LinkedHashMap<>();
                channels.put("selected_channels", cc.getSelectedChannels());
                channels.put("channel_names", cc.getChannelNames());
                channels.put("bit_depth", cc.getBitDepth());
                channels.put(
                        "normalization_strategy", cc.getNormalizationStrategy().name());
                profile.put("channel_config", channels);
            }

            FileChooser chooser = new FileChooser();
            chooser.setTitle("Save Training Profile");
            chooser.getExtensionFilters().add(new FileChooser.ExtensionFilter("JSON profile", "*.json"));
            String suggested = classifierNameField.getText().trim();
            if (suggested.isEmpty()) suggested = "training-profile";
            chooser.setInitialFileName(suggested + ".json");
            // Open where the project keeps its DL files, so a profile lands
            // beside the classifiers it describes instead of wherever the OS
            // last left a file chooser. Created on demand: on a project that
            // has never trained anything the directory does not exist yet, and
            // an initial directory that does not exist is silently ignored.
            applyProfileChooserDirectory(chooser, true);
            File out = chooser.showSaveDialog(dialog);
            if (out == null) return;

            try {
                Gson gson = new GsonBuilder()
                        .setPrettyPrinting()
                        .disableHtmlEscaping()
                        .create();
                String json = gson.toJson(profile);
                Files.writeString(out.toPath(), json, StandardCharsets.UTF_8);
                logger.info("Saved training profile to {}", out.getAbsolutePath());
                showCopyFeedback(sourceButton, "Profile saved to " + out.getName());
            } catch (Exception e) {
                logger.error("Failed to save profile to {}", out.getAbsolutePath(), e);
                showCopyFeedback(sourceButton, "Save failed: " + e.getMessage());
            }
        }

        /**
         * Load a previously saved JSON profile and apply it to the dialog.
         *
         * <p>Reuses {@link #loadSettingsFromModel} for the bulk of the work by
         * synthesizing a {@link ClassifierMetadata} from the profile fields.
         * Selected class names and channel normalization strategy are applied
         * separately when present.
         */
        /**
         * A single throwaway class so profile metadata can be built.
         * <p>
         * {@link ClassifierMetadata.Builder#build()} rejects an empty class
         * list, but a profile deliberately carries no classes: those come from
         * the data loaded in the dialog. Only {@code loadSettingsFromModel}
         * sees this, and it reads architecture and training settings without
         * touching classes.
         *
         * @return a one-element list, never empty
         */
        static List<ClassifierMetadata.ClassInfo> placeholderClasses() {
            List<ClassifierMetadata.ClassInfo> stub = new ArrayList<>();
            stub.add(new ClassifierMetadata.ClassInfo(0, "Class 0", "#808080")); // theme-exempt: class color
            return stub;
        }

        private void loadProfileFromFile(Button sourceButton) {
            FileChooser chooser = new FileChooser();
            chooser.setTitle("Load Training Profile");
            chooser.getExtensionFilters().add(new FileChooser.ExtensionFilter("JSON profile", "*.json"));
            // Same directory the save side offers. Not created here -- opening
            // a file is no reason to make a folder.
            applyProfileChooserDirectory(chooser, false);
            File in = chooser.showOpenDialog(dialog);
            if (in == null) return;
            applyProfileFile(in, sourceButton);
        }

        /**
         * Reads a saved training profile and applies its settings to the dialog.
         * Separate from the file chooser so the settings path can be driven
         * without one (the docs' walkthrough figures are rendered this way).
         *
         * @param in           the profile file
         * @param sourceButton the button to anchor feedback on, or null for none
         */
        private void applyProfileFile(File in, Button sourceButton) {
            Map<String, Object> profile;
            try {
                String json = Files.readString(in.toPath(), StandardCharsets.UTF_8);
                Gson gson = new Gson();
                profile = gson.fromJson(json, new TypeToken<Map<String, Object>>() {}.getType());
            } catch (Exception e) {
                logger.error("Failed to read profile from {}", in.getAbsolutePath(), e);
                showCopyFeedback(sourceButton, "Load failed: " + e.getMessage());
                return;
            }
            if (profile == null) {
                showCopyFeedback(sourceButton, "Profile file was empty");
                return;
            }

            try {
                ClassifierMetadata.Builder mb = ClassifierMetadata.builder();
                mb.id("profile-stub");
                Object nameVal = profile.get("name");
                if (nameVal != null) mb.name(String.valueOf(nameVal));
                Object descVal = profile.get("description");
                if (descVal != null) mb.description(String.valueOf(descVal));
                Object mtype = profile.get("model_type");
                if (mtype != null) mb.modelType(String.valueOf(mtype));
                Object bb = profile.get("backbone");
                if (bb != null) mb.backbone(String.valueOf(bb));
                Object iw = profile.get("input_width");
                Object ih = profile.get("input_height");
                if (iw instanceof Number wn && ih instanceof Number hn) {
                    mb.inputSize(wn.intValue(), hn.intValue());
                } else if (iw instanceof Number wn) {
                    mb.inputSize(wn.intValue(), wn.intValue());
                }
                Object ds = profile.get("downsample");
                if (ds instanceof Number dsn) mb.downsample(dsn.doubleValue());
                Object cs = profile.get("context_scale");
                if (cs instanceof Number csn) mb.contextScale(csn.intValue());
                Object te = profile.get("training_epochs");
                if (te instanceof Number ten) mb.trainingEpochs(ten.intValue());

                Object tsObj = profile.get("training_settings");
                if (tsObj instanceof Map<?, ?> tsMap) {
                    Map<String, Object> ts = new LinkedHashMap<>();
                    for (Map.Entry<?, ?> e : tsMap.entrySet()) {
                        ts.put(String.valueOf(e.getKey()), e.getValue());
                    }
                    mb.trainingSettings(ts);
                }

                Object channelsObj = profile.get("channel_config");
                if (channelsObj instanceof Map<?, ?> cmap) {
                    Object normName = cmap.get("normalization_strategy");
                    if (normName != null) {
                        try {
                            mb.normalizationStrategy(
                                    ChannelConfiguration.NormalizationStrategy.valueOf(String.valueOf(normName)));
                        } catch (IllegalArgumentException ignored) {
                            // Unknown normalization in profile -- skip
                        }
                    }
                }

                // A profile carries SETTINGS, not classes. The classes always
                // come from the data currently loaded in the dialog, and are
                // left exactly as they are here.
                //
                // Profiles outlive the annotations they were saved against:
                // classes get renamed, added, dropped, or the profile is reused
                // on a different project entirely. Applying a saved selection
                // would silently tick the wrong boxes -- or, when no name
                // matched, untick every one and leave a dialog that looks
                // configured but would train on nothing.
                //
                // The stub below exists only because ClassifierMetadata refuses
                // to build without at least one class. loadSettingsFromModel
                // reads architecture and training settings and never looks at
                // it. This used to be built before the profile's class names
                // were read, with no classes passed at all, so every load threw
                // "At least one class must be defined" and the feature never
                // worked for anyone.
                mb.classes(placeholderClasses());

                loadSettingsFromModel(mb.build());

                logger.info("Loaded training profile from {}", in.getAbsolutePath());
                showCopyFeedback(sourceButton, "Profile loaded from " + in.getName());
            } catch (Exception e) {
                logger.error("Failed to apply profile from {}", in.getAbsolutePath(), e);
                showCopyFeedback(sourceButton, "Apply failed: " + e.getMessage());
            }
        }

        private void showCopyFeedback(Button button, String message) {
            if (button == null || button.getScene() == null) {
                return;
            }
            Tooltip tooltip = new Tooltip(message);
            tooltip.setAutoHide(true);
            tooltip.show(
                    button,
                    button.localToScreen(button.getBoundsInLocal()).getMinX(),
                    button.localToScreen(button.getBoundsInLocal()).getMinY() - 30);
            PauseTransition pause = new PauseTransition(Duration.seconds(2));
            pause.setOnFinished(e -> tooltip.hide());
            pause.play();
        }

        /**
         * Shows a simplified guide for basic mode users explaining just the
         * three ResNet size options and general guidance.
         */
        private void showBasicArchitectureGuide() {
            Dialog<Void> dialog = new Dialog<>();
            dialog.setTitle("Choosing a Model Size");
            dialog.setHeaderText("Which model size should I pick?");
            dialog.getDialogPane().getButtonTypes().add(ButtonType.CLOSE);
            dialog.setResizable(true);

            VBox content = new VBox(12);
            content.setPadding(new Insets(10));
            content.setPrefWidth(480);

            Label intro = new Label("In basic mode, you pick a model size. Small, Medium, and Large "
                    + "use the same proven UNet architecture and differ only in capacity (how much "
                    + "the model can learn). Fast is a separate, much smaller network for simple "
                    + "tasks -- it trains in seconds to minutes.");
            intro.setWrapText(true);
            content.getChildren().add(intro);

            content.getChildren()
                    .add(createModelEntry(
                            "Fast (simple tasks)",
                            "A tiny network for simple, visually-obvious classes such as background "
                                    + "vs tissue vs artifact. Trains fastest and uses the least GPU "
                                    + "memory. The dialog picks the right small net automatically: a "
                                    + "pretrained mobile encoder for 3-channel (RGB) images, or a "
                                    + "from-scratch Tiny UNet for multi-channel data. For simple "
                                    + "class separation, pretraining is not needed -- a small "
                                    + "from-scratch model learns the task quickly. Best for 2-5 "
                                    + "obvious classes; step up to Small/Medium for subtler tasks.",
                            null,
                            null));

            content.getChildren()
                    .add(createModelEntry(
                            "Small (ResNet-18)",
                            "Fastest training and inference. Uses the least GPU memory (~2-3 GB). "
                                    + "Good starting point when you have a small dataset (< 50 training "
                                    + "tiles) or want quick iterations to test your annotations. "
                                    + "May underperform on complex tasks with many classes.",
                            null,
                            null));

            content.getChildren()
                    .add(createModelEntry(
                            "Medium (ResNet-34) -- Recommended",
                            "Best balance of speed and accuracy for most tasks. Moderate GPU "
                                    + "memory (~3-5 GB). This is the default and works well for "
                                    + "most histology segmentation tasks. Start here unless you "
                                    + "have a reason to choose otherwise.",
                            null,
                            null));

            content.getChildren()
                    .add(createModelEntry(
                            "Large (ResNet-50)",
                            "Most learning capacity. Needs more GPU memory (~5-8 GB) and "
                                    + "benefits from larger datasets (100+ training tiles). "
                                    + "Choose this when Medium is not capturing enough detail, "
                                    + "or for complex tasks with many tissue classes.",
                            null,
                            null));

            content.getChildren().add(createSectionHeader("Tips"));
            Label tips = new Label("- Start with Medium. Only switch if results are unsatisfactory.\n"
                    + "- More training data generally matters more than a larger model.\n"
                    + "- If training is very slow, try Small first to verify your "
                    + "annotations are correct, then retrain with Medium.\n"
                    + "- Switch to 'All Settings' mode for access to histology-pretrained "
                    + "encoders, foundation models, and additional architectures.");
            tips.setWrapText(true);
            content.getChildren().add(tips);

            ScrollPane scrollPane = new ScrollPane(content);
            scrollPane.setFitToWidth(true);
            scrollPane.setPrefHeight(400);
            dialog.getDialogPane().setContent(scrollPane);
            dialog.getDialogPane().setPrefWidth(520);
            if (TrainingDialogBuilder.this.dialog != null) {
                dialog.initOwner(TrainingDialogBuilder.this.dialog);
            }
            dialog.showAndWait();
        }

        /**
         * Shows a guide dialog explaining available model architectures and
         * encoders with links to their associated papers.
         */
        private void showArchitectureGuide() {
            Dialog<Void> dialog = new Dialog<>();
            dialog.setTitle("Model Architecture Guide");
            dialog.setHeaderText("Choosing an architecture and encoder for your task");
            dialog.getDialogPane().getButtonTypes().add(ButtonType.CLOSE);
            dialog.setResizable(true);

            VBox content = new VBox(12);
            content.setPadding(new Insets(10));
            content.setPrefWidth(560);

            // --- Architectures ---
            content.getChildren().add(createSectionHeader("Segmentation Architectures"));

            content.getChildren()
                    .add(createModelEntry(
                            "UNet (Recommended Default)",
                            "Symmetric encoder-decoder with skip connections. The most widely used "
                                    + "architecture for biomedical image segmentation. Works well for most "
                                    + "tasks including H&E gland segmentation, cell detection, and tissue "
                                    + "classification. Choose this unless you have a specific reason not to.",
                            "Ronneberger et al. 2015",
                            "https://arxiv.org/abs/1505.04597"));

            content.getChildren()
                    .add(createModelEntry(
                            "MuViT (Multi-resolution Vision Transformer)",
                            "Transformer-based architecture with multi-scale feature fusion. "
                                    + "Supports self-supervised MAE pretraining on your own unlabeled data. "
                                    + "May outperform UNet on tasks requiring long-range context, but "
                                    + "requires more VRAM and training time.",
                            null,
                            null));

            content.getChildren()
                    .add(createModelEntry(
                            "Tiny UNet (Lightweight, No Pretrained Weights)",
                            "A minimal UNet variant with configurable depth and width. "
                                    + "Trains from scratch (no pretrained encoder) so it works with any "
                                    + "number of input channels. Four size presets: Nano (~10K params, "
                                    + "for simple 2-class tasks), Tiny (~138K, default), Compact (~36K), "
                                    + "and Small (~305K). Good for quick experiments or when standard "
                                    + "encoders are too large for your GPU.",
                            null,
                            null));

            content.getChildren()
                    .add(createModelEntry(
                            "Fast Pretrained (Small RGB Models)",
                            "Lightweight UNet with mobile-optimized ImageNet encoders. "
                                    + "Designed for fast training and inference with small GPU memory "
                                    + "footprint. Two encoder options: EfficientNet-Lite0 (~4.2M params, "
                                    + "recommended) and MobileNetV3-Small (~2.0M params, fastest). "
                                    + "Good middle ground between Tiny UNet (no pretraining) and full "
                                    + "UNet (heavier encoders).",
                            null,
                            null));

            // --- Standard Encoders ---
            content.getChildren().add(createSectionHeader("Standard Encoders (ImageNet-pretrained)"));

            content.getChildren()
                    .add(createModelEntry(
                            "ResNet-34 (Recommended Default)",
                            "Good balance of speed, accuracy, and memory usage. The best starting "
                                    + "point for most tasks. 21.8M parameters.",
                            "He et al. 2016",
                            "https://arxiv.org/abs/1512.03385"));

            content.getChildren()
                    .add(createModelEntry(
                            "ResNet-50 / ResNet-101",
                            "More capacity than ResNet-34. Use for larger datasets or complex "
                                    + "tasks where ResNet-34 plateaus. 25.6M / 44.5M parameters.",
                            "He et al. 2016",
                            "https://arxiv.org/abs/1512.03385"));

            content.getChildren()
                    .add(createModelEntry(
                            "EfficientNet-B0 / B1 / B2",
                            "Compound-scaled networks, lighter than ResNets. Good for "
                                    + "low-VRAM GPUs or when inference speed is critical. B0 is the "
                                    + "smallest (5.3M params), B2 the largest (9.2M params).",
                            "Tan & Le 2019",
                            "https://arxiv.org/abs/1905.11946"));

            content.getChildren()
                    .add(createModelEntry(
                            "MobileNet-V2",
                            "Very lightweight encoder designed for mobile/edge deployment. "
                                    + "Fastest inference of the standard encoders (~3.5M params). "
                                    + "Good when inference speed is the top priority.",
                            "Sandler et al. 2018",
                            "https://arxiv.org/abs/1801.04381"));

            // --- Histology Encoders ---
            content.getChildren().add(createSectionHeader("Histology-Pretrained Encoders (Best for H&E)"));

            content.getChildren()
                    .add(new Label("These ResNet-50 encoders were self-supervised on millions of H&E "
                            + "tissue patches at 20x magnification. They already understand tissue "
                            + "morphology, which gives a significant head start over ImageNet weights "
                            + "for histopathology tasks."));

            content.getChildren()
                    .add(createModelEntry(
                            "Lunit SwAV / Lunit Barlow Twins",
                            "Trained on 19M H&E patches from TCGA using SwAV or Barlow Twins "
                                    + "self-supervised learning. Non-commercial license (research use only).",
                            "Kang et al. 2023 (CVPR)",
                            "https://openaccess.thecvf.com/content/CVPR2023/papers/"
                                    + "Kang_Benchmarking_Self-Supervised_Learning_on_Diverse_Pathology_"
                                    + "Datasets_CVPR_2023_paper.pdf"));

            content.getChildren()
                    .add(createModelEntry(
                            "Kather100K",
                            "Trained on 100K H&E patches across 9 tissue types from the NCT-CRC "
                                    + "colorectal cancer dataset. Good for colorectal tissue analysis.",
                            "Kather et al. 2019",
                            "https://doi.org/10.1038/s41591-019-0462-y"));

            content.getChildren()
                    .add(createModelEntry(
                            "TCGA-BRCA",
                            "SimCLR self-supervised training on TCGA breast cancer slides. "
                                    + "Specifically tuned for breast tissue morphology.",
                            null,
                            null));

            // --- Foundation Models ---
            content.getChildren().add(createSectionHeader("Foundation Models (Large-Scale, Downloaded On-Demand)"));

            content.getChildren()
                    .add(new Label("Large vision transformers (86M-1.1B parameters) trained on millions "
                            + "of pathology or natural images. Powerful but require more VRAM and "
                            + "download 200MB-2GB on first use. Best when you have limited labeled data."));

            content.getChildren()
                    .add(createModelEntry(
                            "H-optimus-0 (Bioptimus) -- GATED",
                            "ViT-G pathology foundation model trained on 500K+ whole slide images. "
                                    + "1.1B parameters, 1536-dim features. Apache 2.0 license. "
                                    + "Requires HuggingFace token (see below).",
                            "Bioptimus model card (no paper)",
                            "https://huggingface.co/bioptimus/H-optimus-0"));

            content.getChildren()
                    .add(createModelEntry(
                            "Virchow (Paige AI) -- GATED",
                            "ViT-H pathology foundation model trained on 1.5M slides from "
                                    + "diverse tissue types. 632M parameters. Apache 2.0 license. "
                                    + "Requires HuggingFace token (see below).",
                            "Vorontsov et al. 2024",
                            "https://arxiv.org/abs/2309.07778"));

            content.getChildren()
                    .add(createModelEntry(
                            "Hibou-B / Hibou-L (HistAI) -- GATED",
                            "DINOv2-based pathology models. Hibou-B (86M params) is lighter, "
                                    + "Hibou-L (304M params) is more powerful. Apache 2.0 license. "
                                    + "Requires HuggingFace token (see below).",
                            "Nechaev et al. 2024",
                            "https://arxiv.org/abs/2406.05074"));

            content.getChildren()
                    .add(createModelEntry(
                            "Midnight (Kaiko AI) -- ungated",
                            "ViT-G trained on TCGA data only. 1.1B parameters. "
                                    + "MIT license. No authentication required.",
                            null,
                            null));

            content.getChildren()
                    .add(createModelEntry(
                            "DINOv2-Large (Meta) -- ungated",
                            "General-purpose vision transformer, not histology-specific. "
                                    + "Can work for non-H&E or unusual staining. 304M parameters. "
                                    + "Apache 2.0 license. No authentication required.",
                            "Oquab et al. 2024",
                            "https://arxiv.org/abs/2304.07193"));

            // --- Gated Model Access ---
            content.getChildren().add(createSectionHeader("Accessing Gated Models (HuggingFace Token)"));
            Label gatedExplain = new Label("Some foundation models (marked GATED above) require you to accept "
                    + "a license agreement on HuggingFace before downloading. To use them:\n\n"
                    + "1. Create a free account at huggingface.co\n"
                    + "2. Visit the model's page (e.g. bioptimus/H-optimus-0) and click\n"
                    + "   'Agree and access repository' to accept the license\n"
                    + "3. Create an access token at huggingface.co/settings/tokens\n"
                    + "   (select 'Read' permission -- 'Write' is not needed)\n"
                    + "4. Set the HF_TOKEN environment variable so QuPath can find it:\n\n"
                    + "   Windows:\n"
                    + "     Settings > System > About > Advanced system settings >\n"
                    + "     Environment Variables > New (under User variables) >\n"
                    + "     Variable name: HF_TOKEN\n"
                    + "     Variable value: hf_your_token_here\n"
                    + "     Then restart QuPath.\n\n"
                    + "   macOS:\n"
                    + "     Open Terminal and run:\n"
                    + "     echo 'export HF_TOKEN=hf_your_token_here' >> ~/.zshrc\n"
                    + "     Then restart QuPath.\n\n"
                    + "   Linux:\n"
                    + "     Add to ~/.bashrc or ~/.profile:\n"
                    + "     export HF_TOKEN=hf_your_token_here\n"
                    + "     Then restart QuPath.\n\n"
                    + "Ungated models (Midnight, DINOv2) work without any setup.\n"
                    + "Histology-pretrained encoders (Lunit, Kather) are also ungated.");
            gatedExplain.setWrapText(true);
            content.getChildren().add(gatedExplain);

            Hyperlink hfTokenLink = ThemeColors.hyperlink("HuggingFace: Create Access Token");
            hfTokenLink.setOnAction(e -> {
                try {
                    java.awt.Desktop.getDesktop().browse(java.net.URI.create("https://huggingface.co/settings/tokens"));
                } catch (Exception ex) {
                    logger.debug("Could not open HuggingFace URL: {}", ex.getMessage());
                }
            });
            content.getChildren().add(hfTokenLink);

            // --- Recommendation ---
            content.getChildren().add(createSectionHeader("Quick Recommendation"));
            Label recommendation = new Label("For most tasks: UNet + ResNet-34 (start here).\n"
                    + "For H&E histology: UNet + Lunit SwAV or Kather100K encoder.\n"
                    + "For fluorescence/multi-channel: UNet + ResNet-34.\n"
                    + "For limited labeled data: UNet + foundation model (H-optimus-0).\n"
                    + "For fastest training: Fast Pretrained + EfficientNet-Lite0.\n"
                    + "For fastest inference: UNet + EfficientNet-B0 or MobileNet-V2.\n"
                    + "For quick experiments: Tiny UNet (no download, any channel count).");
            recommendation.setWrapText(true);
            recommendation.setStyle("-fx-font-style: italic;");
            content.getChildren().add(recommendation);

            ScrollPane scrollPane = new ScrollPane(content);
            scrollPane.setFitToWidth(true);
            scrollPane.setPrefHeight(500);
            dialog.getDialogPane().setContent(scrollPane);
            dialog.getDialogPane().setPrefWidth(600);
            if (TrainingDialogBuilder.this.dialog != null) {
                dialog.initOwner(TrainingDialogBuilder.this.dialog);
            }
            dialog.showAndWait();
        }

        private Label createSectionHeader(String text) {
            Label header = new Label(text);
            header.setStyle("-fx-font-weight: bold; -fx-font-size: 13; " + "-fx-padding: 8 0 2 0;");
            return header;
        }

        private VBox createModelEntry(String name, String description, String paperRef, String paperUrl) {
            VBox entry = new VBox(2);
            entry.setPadding(new Insets(0, 0, 0, 10));

            Label nameLabel = new Label(name);
            nameLabel.setStyle("-fx-font-weight: bold;");
            entry.getChildren().add(nameLabel);

            Label descLabel = new Label(description);
            descLabel.setWrapText(true);
            entry.getChildren().add(descLabel);

            if (paperRef != null && paperUrl != null) {
                Hyperlink link = ThemeColors.hyperlink("Paper: " + paperRef);
                link.setMnemonicParsing(false);
                link.setOnAction(e -> {
                    try {
                        java.awt.Desktop.getDesktop().browse(java.net.URI.create(paperUrl));
                    } catch (Exception ex) {
                        logger.debug("Could not open URL: {}", ex.getMessage());
                    }
                });
                entry.getChildren().add(link);
            }

            return entry;
        }
    }

    /**
     * A lightweight modal dialog for selecting a trained classifier model.
     * Displays a table of all available classifiers with key metadata.
     */
    private static class ModelPickerDialog {

        static Optional<ClassifierMetadata> show(Window owner, List<ClassifierMetadata> classifiers) {
            return show(owner, classifiers, null);
        }

        /**
         * Shows the picker. When {@code currentArchitecture} is non-null,
         * the list is filtered to classifiers whose modelType matches --
         * Continue Training locks architecture/backbone/tile to the saved
         * model, so showing mismatched rows would silently switch the
         * user's selected architecture. A footer label summarises any
         * hidden rows by their architecture so the user can see what was
         * filtered and change the combo if they want a different one.
         */
        static Optional<ClassifierMetadata> show(
                Window owner, List<ClassifierMetadata> classifiers, String currentArchitecture) {
            Dialog<ClassifierMetadata> dialog = new Dialog<>();
            dialog.initOwner(owner);
            dialog.setTitle("Select Model");
            String header = "Choose a previously trained model to load settings from";
            if (currentArchitecture != null && !currentArchitecture.isBlank()) {
                header += " (filtered to architecture: " + currentArchitecture + ")";
            }
            dialog.setHeaderText(header);
            dialog.setResizable(true);

            ButtonType okType = new ButtonType("OK", ButtonBar.ButtonData.OK_DONE);
            dialog.getDialogPane().getButtonTypes().addAll(okType, ButtonType.CANCEL);

            List<ClassifierMetadata> visible;
            Map<String, Long> hiddenByArch = new LinkedHashMap<>();
            if (currentArchitecture != null && !currentArchitecture.isBlank()) {
                visible = new ArrayList<>();
                for (ClassifierMetadata m : classifiers) {
                    String mt = m.getModelType();
                    if (currentArchitecture.equals(mt)) {
                        visible.add(m);
                    } else {
                        hiddenByArch.merge(mt == null ? "?" : mt, 1L, Long::sum);
                    }
                }
            } else {
                visible = new ArrayList<>(classifiers);
            }

            TableView<ClassifierMetadata> table = new TableView<>();
            table.setPrefHeight(300);
            table.setPrefWidth(600);

            TableColumn<ClassifierMetadata, String> nameCol = new TableColumn<>("Name");
            nameCol.setCellValueFactory(cd ->
                    new javafx.beans.property.SimpleStringProperty(cd.getValue().getName()));
            nameCol.setPrefWidth(180);

            TableColumn<ClassifierMetadata, String> archCol = new TableColumn<>("Architecture");
            archCol.setCellValueFactory(cd -> new javafx.beans.property.SimpleStringProperty(
                    cd.getValue().getModelType() + " / " + cd.getValue().getBackbone()));
            archCol.setPrefWidth(160);

            TableColumn<ClassifierMetadata, String> classesCol = new TableColumn<>("Classes");
            classesCol.setCellValueFactory(cd -> new javafx.beans.property.SimpleStringProperty(
                    String.join(", ", cd.getValue().getClassNames())));
            classesCol.setPrefWidth(150);

            TableColumn<ClassifierMetadata, String> dateCol = new TableColumn<>("Date");
            dateCol.setCellValueFactory(cd -> {
                var dt = cd.getValue().getCreatedAt();
                String text = dt != null ? dt.toLocalDate().toString() : "";
                return new javafx.beans.property.SimpleStringProperty(text);
            });
            dateCol.setPrefWidth(90);

            table.getColumns().addAll(List.of(nameCol, archCol, classesCol, dateCol));
            table.getItems().addAll(visible);

            // Sort by date descending (newest first)
            table.getItems().sort((a, b) -> {
                if (a.getCreatedAt() == null && b.getCreatedAt() == null) return 0;
                if (a.getCreatedAt() == null) return 1;
                if (b.getCreatedAt() == null) return -1;
                return b.getCreatedAt().compareTo(a.getCreatedAt());
            });

            // Select first row by default
            if (!table.getItems().isEmpty()) {
                table.getSelectionModel().select(0);
            }

            // Disable OK until a row is selected
            Button okButton = (Button) dialog.getDialogPane().lookupButton(okType);
            okButton.disableProperty()
                    .bind(table.getSelectionModel().selectedItemProperty().isNull());

            // Double-click to confirm
            table.setOnMouseClicked(event -> {
                if (event.getClickCount() == 2 && table.getSelectionModel().getSelectedItem() != null) {
                    okButton.fire();
                }
            });

            VBox root = new VBox(6, table);
            if (!hiddenByArch.isEmpty()) {
                long hiddenTotal = hiddenByArch.values().stream()
                        .mapToLong(Long::longValue)
                        .sum();
                String breakdown = hiddenByArch.entrySet().stream()
                        .map(en -> en.getValue() + " " + en.getKey())
                        .collect(Collectors.joining(", "));
                Label note = new Label(hiddenTotal + " other model(s) hidden (" + breakdown
                        + "). Change the architecture combo to see them.");
                note.setStyle("-fx-text-fill: " + ThemeColors.MUTED + "; -fx-font-size: 11px;");
                note.setWrapText(true);
                root.getChildren().add(note);
            } else if (visible.isEmpty() && currentArchitecture != null) {
                Label note = new Label("No saved models match architecture '"
                        + currentArchitecture + "'. Change the architecture combo to load "
                        + "a model from a different architecture.");
                note.setStyle("-fx-text-fill: " + ThemeColors.WARNING + "; -fx-font-size: 11px;");
                note.setWrapText(true);
                root.getChildren().add(note);
            }
            dialog.getDialogPane().setContent(root);

            dialog.setResultConverter(button -> {
                if (button == okType) {
                    return table.getSelectionModel().getSelectedItem();
                }
                return null;
            });

            return dialog.showAndWait();
        }
    }

    /**
     * Represents a class item in the list.
     */
    /** One image classes were loaded from: its list row (for the live role) and its annotation geometry. */
    private record HudImage(ImageSelectionItem item, PatchCountEstimator.ImageAnnotations annotations) {}

    /**
     * Free system RAM as the dialog can see it, or -1 when nothing has answered yet.
     * The training script queries the OS itself; this is what the dialog can see. QuPath's
     * bundled runtimes lack the management module that answers at once, so the dialog also
     * asks the OS in the background ({@link SystemMemory#probe}) and re-reads this when it
     * replies.
     */
    static long freeRamBytes() {
        return SystemMemory.freeBytes();
    }

    private record ClassItem(
            String name,
            Integer color,
            javafx.beans.property.BooleanProperty selected,
            javafx.beans.property.DoubleProperty weightMultiplier,
            double annotationArea) {
        public ClassItem(String name, Integer color, boolean selected, double annotationArea) {
            this(
                    name,
                    color,
                    new javafx.beans.property.SimpleBooleanProperty(selected),
                    new javafx.beans.property.SimpleDoubleProperty(1.0),
                    annotationArea);
        }
    }

    /**
     * Custom cell renderer for class items with weight multiplier spinner.
     * Properly manages bidirectional binding between the spinner and the
     * ClassItem's weightMultiplier property, cleaning up on cell reuse.
     */
    private static class ClassListCell extends ListCell<ClassItem> {
        private final HBox content;
        private final CheckBox checkBox;
        private final javafx.scene.shape.Rectangle colorBox;
        private final Label weightLabel;
        private final Spinner<Double> weightSpinner;

        // Track current bindings for cleanup on cell reuse
        private javafx.beans.property.BooleanProperty boundSelectedProperty;
        private javafx.beans.value.ChangeListener<Boolean> itemToCheckboxListener;
        private javafx.beans.value.ChangeListener<Number> weightToSpinnerListener;
        private javafx.beans.value.ChangeListener<Double> spinnerToWeightListener;
        private javafx.beans.property.DoubleProperty boundWeightProperty;

        public ClassListCell(javafx.beans.property.BooleanProperty advancedMode) {
            checkBox = new CheckBox();
            checkBox.setMnemonicParsing(false); // class names may contain "_"
            colorBox = new javafx.scene.shape.Rectangle(16, 16);
            colorBox.setStroke(javafx.scene.paint.Color.BLACK);
            colorBox.setStrokeWidth(1);

            weightLabel = new Label("Weight:");
            weightLabel.setStyle("-fx-text-fill: " + ThemeColors.MUTED + ";");

            weightSpinner = new Spinner<>(0.1, 10.0, 1.0, 0.1);
            weightSpinner.setPrefWidth(80);
            weightSpinner.setEditable(true);
            weightSpinner.setTooltip(TooltipHelper.create("Multiplier applied to auto-computed class weight.\n"
                    + "1.0 = no change. >1.0 emphasizes this class.\n"
                    + "Use to boost underperforming or rare classes.\n\n"
                    + "Example: Set to 2.0 for a class with few annotations\n"
                    + "to give it more influence during training."));

            Region spacer = new Region();
            HBox.setHgrow(spacer, Priority.ALWAYS);

            content = new HBox(8, checkBox, colorBox, spacer, weightLabel, weightSpinner);
            content.setAlignment(Pos.CENTER_LEFT);

            // Hide weight controls in basic mode
            if (advancedMode != null) {
                weightLabel.visibleProperty().bind(advancedMode);
                weightLabel.managedProperty().bind(advancedMode);
                weightSpinner.visibleProperty().bind(advancedMode);
                weightSpinner.managedProperty().bind(advancedMode);
            }
        }

        @Override
        protected void updateItem(ClassItem item, boolean empty) {
            super.updateItem(item, empty);

            // Clean up previous listeners to avoid leaks during cell reuse
            if (boundSelectedProperty != null && itemToCheckboxListener != null) {
                boundSelectedProperty.removeListener(itemToCheckboxListener);
            }
            checkBox.setOnAction(null);
            boundSelectedProperty = null;
            itemToCheckboxListener = null;
            if (boundWeightProperty != null && weightToSpinnerListener != null) {
                boundWeightProperty.removeListener(weightToSpinnerListener);
            }
            if (spinnerToWeightListener != null) {
                weightSpinner.valueProperty().removeListener(spinnerToWeightListener);
            }
            boundWeightProperty = null;
            weightToSpinnerListener = null;
            spinnerToWeightListener = null;

            if (empty || item == null) {
                setGraphic(null);
            } else {
                checkBox.setText(item.name());
                checkBox.setSelected(item.selected().get());
                checkBox.setOnAction(e -> item.selected().set(checkBox.isSelected()));
                boundSelectedProperty = item.selected();
                itemToCheckboxListener = (obs, oldVal, newVal) -> checkBox.setSelected(newVal);
                boundSelectedProperty.addListener(itemToCheckboxListener);

                if (item.color() != null) {
                    int r = (item.color() >> 16) & 0xFF;
                    int g = (item.color() >> 8) & 0xFF;
                    int b = item.color() & 0xFF;
                    colorBox.setFill(javafx.scene.paint.Color.rgb(r, g, b));
                } else {
                    colorBox.setFill(javafx.scene.paint.Color.GRAY);
                }

                // Set initial spinner value
                weightSpinner.getValueFactory().setValue(item.weightMultiplier().get());

                // Property -> spinner: update spinner when weight changes programmatically
                boundWeightProperty = item.weightMultiplier();
                weightToSpinnerListener = (obs, oldVal, newVal) -> {
                    if (newVal != null) {
                        weightSpinner.getValueFactory().setValue(newVal.doubleValue());
                    }
                };
                boundWeightProperty.addListener(weightToSpinnerListener);

                // Spinner -> property: update weight when user changes spinner
                spinnerToWeightListener = (obs, oldVal, newVal) -> {
                    if (newVal != null) {
                        item.weightMultiplier().set(newVal);
                    }
                };
                weightSpinner.valueProperty().addListener(spinnerToWeightListener);

                setGraphic(content);
            }
        }
    }

    /**
     * Designates how an image's tiles participate in the train/validation split.
     * <ul>
     *   <li>{@code BOTH} (default) -- tiles enter the stratified splitter normally</li>
     *   <li>{@code TRAIN_ONLY} -- all tiles go directly to the training set</li>
     *   <li>{@code VAL_ONLY} -- all tiles go directly to the validation set</li>
     * </ul>
     */
    /**
     * Reads a settings value that should be a list of strings into a set,
     * tolerating null / non-list values (returns an empty set). Used to restore
     * the {@code train_only_images} / {@code val_only_images} role lists from a
     * model's training settings.
     */
    private static Set<String> readStringSet(Object value) {
        Set<String> out = new LinkedHashSet<>();
        if (value instanceof List<?> list) {
            for (Object o : list) {
                if (o != null) {
                    out.add(String.valueOf(o));
                }
            }
        }
        return out;
    }

    public enum SplitRole {
        BOTH("Both"),
        TRAIN_ONLY("Train"),
        VAL_ONLY("Val");

        private final String displayName;

        SplitRole(String displayName) {
            this.displayName = displayName;
        }

        @Override
        public String toString() {
            return displayName;
        }
    }

    /**
     * Represents a project image in the selection list.
     */
    private static class ImageSelectionItem {
        final ProjectImageEntry<BufferedImage> entry;
        final String imageName;
        final long annotationCount;
        // Mutable so the dialog's background image-dimension loader can fill
        // these in lazily; only ever written on the FX thread.
        int imageWidth;
        int imageHeight;
        final javafx.beans.property.BooleanProperty selected;
        final javafx.beans.property.ObjectProperty<SplitRole> splitRole;

        ImageSelectionItem(
                ProjectImageEntry<BufferedImage> entry, long annotationCount, int imageWidth, int imageHeight) {
            this.entry = entry;
            this.imageName = entry.getImageName() + " (" + annotationCount + " annotations)";
            this.annotationCount = annotationCount;
            this.imageWidth = imageWidth;
            this.imageHeight = imageHeight;
            this.selected = new javafx.beans.property.SimpleBooleanProperty(true);
            this.splitRole = new javafx.beans.property.SimpleObjectProperty<>(SplitRole.BOTH);
        }
    }

    /**
     * Custom list cell for the image selection list. Shows a checkbox, the image
     * name, and (in advanced mode) a compact ComboBox for Train/Val/Both assignment.
     * <p>
     * Uses explicit listeners instead of bidirectional binding to prevent
     * linked checkbox behavior during ListView cell recycling.
     */
    private static class ImageSelectionCell extends ListCell<ImageSelectionItem> {

        private final javafx.beans.property.BooleanProperty advancedMode;
        private final CheckBox checkBox = new CheckBox();

        {
            // Shows a name the user chose; "_" is not a mnemonic marker here.
            checkBox.setMnemonicParsing(false);
        }

        private final ComboBox<SplitRole> roleCombo =
                new ComboBox<>(FXCollections.observableArrayList(SplitRole.values()));
        private final HBox content = new HBox(6);

        private javafx.beans.property.BooleanProperty boundSelectedProperty;
        private javafx.beans.value.ChangeListener<Boolean> itemToCheckboxListener;
        private javafx.beans.property.ObjectProperty<SplitRole> boundRoleProperty;
        private javafx.beans.value.ChangeListener<SplitRole> itemToComboListener;

        ImageSelectionCell(javafx.beans.property.BooleanProperty advancedMode) {
            this.advancedMode = advancedMode;

            roleCombo.setPrefWidth(70);
            roleCombo.setStyle("-fx-font-size: 10px;");
            roleCombo.visibleProperty().bind(advancedMode);
            roleCombo.managedProperty().bind(advancedMode);

            content.setAlignment(javafx.geometry.Pos.CENTER_LEFT);
        }

        @Override
        protected void updateItem(ImageSelectionItem item, boolean empty) {
            super.updateItem(item, empty);

            // Clean up previous listeners to avoid leaks during cell reuse
            if (boundSelectedProperty != null && itemToCheckboxListener != null) {
                boundSelectedProperty.removeListener(itemToCheckboxListener);
            }
            checkBox.setOnAction(null);
            boundSelectedProperty = null;
            itemToCheckboxListener = null;

            if (boundRoleProperty != null && itemToComboListener != null) {
                boundRoleProperty.removeListener(itemToComboListener);
            }
            roleCombo.setOnAction(null);
            boundRoleProperty = null;
            itemToComboListener = null;

            if (empty || item == null) {
                setGraphic(null);
            } else {
                // Checkbox binding
                checkBox.setText(item.imageName);
                boundSelectedProperty = item.selected;
                checkBox.setSelected(boundSelectedProperty.get());
                checkBox.setOnAction(e -> boundSelectedProperty.set(checkBox.isSelected()));
                itemToCheckboxListener = (obs, oldVal, newVal) -> checkBox.setSelected(newVal);
                boundSelectedProperty.addListener(itemToCheckboxListener);

                // SplitRole combo binding
                boundRoleProperty = item.splitRole;
                roleCombo.setValue(boundRoleProperty.get());
                roleCombo.setOnAction(e -> {
                    if (boundRoleProperty != null) {
                        boundRoleProperty.set(roleCombo.getValue());
                    }
                });
                itemToComboListener = (obs, oldVal, newVal) -> roleCombo.setValue(newVal);
                boundRoleProperty.addListener(itemToComboListener);

                content.getChildren().setAll(checkBox, roleCombo);
                setGraphic(content);
            }
        }
    }

    /**
     * Generic checkbox list cell for items with a selected property.
     * Uses explicit listeners instead of bidirectional binding to prevent
     * linked checkbox behavior during ListView cell recycling.
     */
    private static class CheckBoxListCell<T> extends ListCell<T> {
        private final java.util.function.Function<T, javafx.beans.property.BooleanProperty> selectedExtractor;
        private final java.util.function.Function<T, String> textExtractor;
        private final CheckBox checkBox = new CheckBox();

        {
            // Shows a name the user chose; "_" is not a mnemonic marker here.
            checkBox.setMnemonicParsing(false);
        }

        private javafx.beans.property.BooleanProperty boundSelectedProperty;
        private javafx.beans.value.ChangeListener<Boolean> itemToCheckboxListener;

        CheckBoxListCell(
                java.util.function.Function<T, javafx.beans.property.BooleanProperty> selectedExtractor,
                java.util.function.Function<T, String> textExtractor) {
            this.selectedExtractor = selectedExtractor;
            this.textExtractor = textExtractor;
        }

        @Override
        protected void updateItem(T item, boolean empty) {
            super.updateItem(item, empty);

            // Clean up previous listeners to avoid leaks during cell reuse
            if (boundSelectedProperty != null && itemToCheckboxListener != null) {
                boundSelectedProperty.removeListener(itemToCheckboxListener);
            }
            checkBox.setOnAction(null);
            boundSelectedProperty = null;
            itemToCheckboxListener = null;

            if (empty || item == null) {
                setGraphic(null);
            } else {
                checkBox.setText(textExtractor.apply(item));
                boundSelectedProperty = selectedExtractor.apply(item);
                checkBox.setSelected(boundSelectedProperty.get());
                checkBox.setOnAction(e -> boundSelectedProperty.set(checkBox.isSelected()));
                itemToCheckboxListener = (obs, oldVal, newVal) -> checkBox.setSelected(newVal);
                boundSelectedProperty.addListener(itemToCheckboxListener);
                setGraphic(checkBox);
            }
        }
    }
}
