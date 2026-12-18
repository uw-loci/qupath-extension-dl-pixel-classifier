# DL Pixel Classifier developer glossary

One name per concept in new code, comments and docs. The project-wide rules are in
`agents/extension-team/shared/NAMING_AND_CONCEPTS.md` (QPSC monorepo); this file adds the terms
specific to the DL Pixel Classifier and lists the names that must not change. The *replaces*
column lists spellings still found in the code; rename them only when the file is being changed
for another reason. Nothing in the last section is ever renamed.

## Terms

| Concept | Use | Replaces |
|---|---|---|
| Classifier | a trained model with its `metadata.json`, as the user sees it (`ClassifierMetadata`) | "model" for the saved thing; `model` stays for the network architecture (`modelType`, `backbone`) |
| Handler | the Java description of one architecture family (`ClassifierHandler`: UNet, Tiny UNet, MuViT, Fast Pretrained, Custom ONNX) | "model type class" |
| Backend | the Java side that runs Python tasks (`ClassifierBackend`, `ApposeClassifierBackend`) | "server" in new text; `checkServerHealth` and `isServerAvailable` keep their names |
| Tile | one square the classifier is run on at inference | "patch" |
| Patch | one training sample cut from an annotation | "tile" in training code |
| Tile size / overlap | in classifier pixels (image pixels divided by the downsample); the overlap is what hides seams and is not a tuning knob for speed | |
| Downsample | image pixels per classifier pixel | "scale", "resolution level" |
| Context scale | how much more area the context input covers than the tile | "context downsample" |
| Image pixel size | the calibration of the image, read from QuPath. Unknown stays unknown: um^2 measurements are not written and object output with a um setting is refused | 1 um per pixel |
| Training pixel size | the pixel size of the images a classifier was trained on, stored in its metadata (`training_pixel_size_um`) | "native resolution" |
| Length in um | `Um` suffix (`Um2` for areas) on new identifiers; QuPath API names stay. The existing `...Microns` getters, builders and preference keys are frozen (below) | `...Microns` in new names |
| Output type | `MEASUREMENTS`, `OBJECTS`, `OVERLAY`, `RENDERED_OVERLAY` (`InferenceConfig.OutputType`); scripts use the lowercase words | "mode" |
| Overlay / rendered overlay | live prediction drawn as the viewer is moved / an image rendered once for a region | "preview" |
| Role | whether a project image is used for training, validation or both, per classifier | "split" (the split is the percentage) |
| Normalization contract | the numbered agreement between training and inference about how pixels are scaled; stored in the classifier | "normalization version" |
| Pretraining | self-supervised training of an encoder (MAE, SSL) before a classifier is trained | "pre-fit" |
| Canceled | `canceled` in prose, UI text and new identifiers; existing `cancelled` identifiers stay until their file is rewritten | `cancelled` in text |
| Image identity | the project entry ID. Roles are still keyed by image name (a known defect, DL-13 of the 2026-12-14 review); new code uses the ID | name as a key |

## Look-alikes that stay separate

| Pair | Difference |
|---|---|
| tile / patch | inference / training |
| classifier / handler / backend | the trained thing / the architecture family in Java / what runs Python |
| downsample / context scale | resolution of the tile / extent of the second, wider input |
| overlay / objects / measurements | the three things "apply" can produce; only objects use the size, hole-filling and smoothing settings |
| pause / cancel / complete early | training can be resumed / is stopped and the chosen checkpoint kept or dropped / stops and is finalized as if it had finished |
| image pixel size / training pixel size | of the image being classified / of the images the classifier learned from |

## Never change

These are contracts with saved preferences, projects, classifiers on disk, users' scripts or the
Python side. A rename breaks one of them. Add to them, do not rename or remove.

- **Preference keys**: the 95 `dlclassifier.*` keys created in
  `preferences/DLClassifierPreferences` (including `dlclassifier.minObjectSizeMicrons`,
  `dlclassifier.maxObjectSizeMicrons`, `dlclassifier.holeFillingMicrons`,
  `dlclassifier.smoothing` and the `dlclassifier.env.*` keys), and the per-warning keys
  `dlclassifier.warning.<id>.suppressed` created in
  `service/warnings/InteractionWarningService`. The shared key `appose.gpuDevice` belongs to
  `service/ApposeGpu`.
- **Measurement names** on annotations (`OutputGenerator.addClassPixelMeasurements`):
  `DL: <class> area (um^2)`, `DL: <class> %`, `DL: Total pixels`.
  `DLClassifierScripts.hasClassificationMeasurements` and `clearClassificationMeasurements` find
  them by the `DL: ` prefix.
- **Entry metadata key** `DL role: <classifier name>` (`TrainingWorkflow.ROLE_METADATA_PREFIX`).
- **Classifier files**: `<project>/classifiers/dl/<name>_<millis>/` with `metadata.json`, and
  the keys `service/ModelManager` reads from that file: `id`, `name`, `description`,
  `architecture`, `type`, `backbone`, `input_width`, `input_height`, `input_channels`,
  `effective_input_channels`, `downsample`, `context_scale`, `input_config`, `channel_config`,
  `selected_channels`, `expected_channels`, `normalization`, `normalization_strategy`,
  `normalization_contract`, `normalization_stats`, `per_channel`, `clip_percentile`, `min`,
  `max`, `bit_depth_trained`, `classes`, `index`, `color`, `training`, `epochs`, `final_loss`,
  `final_accuracy`, `training_settings`, `training_pixel_size_um`, `training_tile_size_px`.
  Classifiers trained with any earlier version must keep loading.
- **Scripting API**: every public signature in `scripting/DLClassifierScripts`
  (`loadClassifier`, `listClassifiers`, `retrainClassifier`, `retrainChannels`,
  `retrainSettings`, `classifyRegions`, `classifyProject`, `classifyProjectImages`,
  `hasClassificationMeasurements`, `clearClassificationMeasurements`,
  `clearCurrentImageMeasurements`, `getClassificationSummary`, `getDefaultHandler`,
  `getHandler`, `isServerAvailable`, `getGPUInfo`) with the output-type words `measurements`,
  `objects`, `overlay`, `rendered_overlay`; and the classes generated scripts import
  (`scripting/ScriptGenerator` writes `import qupath.ext.dlclassifier.model.*`,
  `controller.InferenceWorkflow`, `controller.TrainingWorkflow`): the public builders and
  getters of `model/InferenceConfig`, `model/TrainingConfig`, `model/ChannelConfiguration` and
  `model/ClassifierMetadata` (for example `minObjectSizeMicrons(...)`, `minObjectSize(...)`,
  `holeFilling(...)`, `smoothing(...)`, `trainingPixelSizeMicrons(...)`),
  `InferenceWorkflow.builder()` and what a generated script calls on it, and
  `TrainingWorkflow.TrainingResult`. Scripts recorded in the Workflow tab and saved by users
  already call these.
- **Workflow step names**: `DL Pixel Classification (<output>)` and
  `DL Pixel Classifier Training (<name>)`.
- **Appose task inputs and outputs** exchanged with `scripts/*.py` (`train.py`,
  `inference_pixel.py`, `inference_pixel_batch.py`, `pretrain_mae.py`, `pretrain_ssl.py`,
  `finalize_training.py`, `finalize_pretrain.py`, `evaluate_tiles.py`,
  `calibrate_batchnorm.py`, `health_check.py`, `system_info.py`, `list_models.py`,
  `get_model_layers.py`, `get_freeze_recommendations.py`, `clear_gpu.py`, `encoder_cache.py`,
  `init_services.py`) and the `dlclassifier_server` Python package they call. Java and Python
  change together, in one commit; `docs/APPOSE_DEV_GUIDE.md` has the rules.
- **Files other processes look for**: the training lock
  `<tmp>/dl-classifier-training.lock` (a second QuPath reads it), the pause and cancel signal
  files `<tmp>/dl-pause-<jobId>` and `<tmp>/dl-cancel-<jobId>` (Python reads them), the session
  log folder `<project>/logs/dl-pixel-classifier/`.
- **Environment names** `dl-pixel-classifier` and `dl-pixel-classifier-gpu` (a rename orphans a
  2 to 4 GB folder on every user's disk); `pixi.toml`, `pixi-gpu.toml` and their `.lock` files.
- **Bug reporter payload and path scrubber** (`service/BugReportService`): one of three copies;
  the contract is `claude-reports/design/2026-08-19_bug-reporter-architecture.md` in the QPSC
  monorepo.
- **Entry class** `qupath.ext.dlclassifier.DLClassifierExtension`, named in
  `META-INF/services/qupath.lib.gui.extensions.QuPathExtension` (it changes only with that file).
- **Files shared by copy** with the other Appose extensions (`service/ApposeEnvLocation`,
  `ApposeSupport`, `ApposeTaskRunner`, `ApposeArrays`, `ApposeGpu`, `ApposeHostWatcher`,
  `ui/UserErrors`, their tests and the fake worker): changed in every copy at once with
  `tools/check_appose_copies.py`, never here alone.

No other repository imports a DL Pixel Classifier class.
