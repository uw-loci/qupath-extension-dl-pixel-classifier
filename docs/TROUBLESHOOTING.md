# Troubleshooting

Common issues and solutions for the DL Pixel Classifier extension.

## Viewing Logs and Diagnostics

Before diving into specific issues, know where to find diagnostic information:

### QuPath log

**View > Show log** in QuPath displays Java-side messages from the extension, including backend initialization, error messages, and workflow progress.

### Python Console

**Extensions > DL Pixel Classifier > Utilities > Python Console** shows all Python-side output (stderr) in real time:

- GPU initialization messages (e.g., "CUDA available: True")
- Model loading and inference progress
- Python errors and stack traces
- Normalization statistics and processing details

Use **Save to File...** to save the full log for a bug report.

> **Tip:** Keep the Python Console open during training and inference to monitor the Python backend's activity.

### Saved log files

Python worker output is automatically saved to your project directory during training:

```
{project}/logs/dl-pixel-classifier/session_20260328_143052.log
```

Each training session creates a new timestamped log file. These persist after QuPath is closed, so you can review them later for debugging or share them in bug reports. The log contains all Python-side output: model creation, checkpoint loading, per-epoch progress, errors, and warnings.

### System Info

**Extensions > DL Pixel Classifier > Utilities > System Info...** provides a complete diagnostic dump:

- PyTorch version and build info
- CUDA version and GPU details (name, GPU memory, driver version)
- Installed Python package versions
- Backend mode and environment status

Use **Copy to Clipboard** to share the full output when reporting bugs.

## Environment Setup Issues (Appose Mode)

### Setup dialog shows an error

| Symptom | Cause | Fix |
|---------|-------|-----|
| Network error during setup | No internet connection | Connect to the internet and click **Retry** |
| Download stalls or times out | Slow/unstable connection | Cancel and retry; the ~2-4 GB download may take several minutes |
| "Resource not found" | JAR may be corrupted | Re-download the JAR from GitHub Releases and reinstall |

### Setup completes but GPU not detected

Setup installs one of two environments, chosen under **Compute environment** in the setup dialog: **GPU / CUDA (requires an NVIDIA GPU)** or **CPU (works everywhere)**. GPU is preselected only when an NVIDIA card is detected. The completion message says if the CPU environment was installed, including when the GPU environment could not be installed and setup fell back to CPU.

If you ended up with the CPU environment but have an NVIDIA GPU:

1. **Check the Python Console**: look for "CUDA available: False"
2. **Verify NVIDIA drivers are installed**: open a terminal and run `nvidia-smi`. If this fails, install drivers first.
3. **Switch to the GPU environment**: use **Extensions > DL Pixel Classifier > Utilities > Compute Environment (CPU / GPU)...** and choose GPU. (Or use **Utilities > Rebuild DL Environment...** and keep GPU selected.)
4. **Windows-specific**: Install "Game Ready" or "Studio" drivers from [nvidia.com/drivers](https://www.nvidia.com/drivers/)

### Menu items stay grayed out after setup

1. Verify the environment directory exists (`dl-pixel-classifier` for the CPU environment, `dl-pixel-classifier-gpu` for the GPU environment; the default location is shown here, and you can choose another in setup):
   - Windows: `C:\Users\<you>\.local\share\appose\dl-pixel-classifier\.pixi\` or `...\dl-pixel-classifier-gpu\.pixi\`
   - macOS/Linux: `~/.local/share/appose/dl-pixel-classifier/.pixi/` or `~/.local/share/appose/dl-pixel-classifier-gpu/.pixi/`
2. Close and reopen QuPath
3. Check the QuPath log (**View > Show log**) for errors

### "Python environment is out of date"

If a notification says the Python environment is out of date (the Python package version does not match the extension version):

1. This means the Java JAR is a different version than the installed Python environment
2. Training and inference are blocked until the versions match, this prevents silent incompatibilities
3. **Fix:** Go to **Extensions > DL Pixel Classifier > Utilities > Rebuild DL Environment...** to delete and reinstall with the correct Python package version
4. This typically happens when you update the extension JAR without rebuilding the Python environment

### Environment not updating after installing a new JAR

When you install a new version of the extension, the Python environment should update automatically on the next **Setup DL Environment...** run. The extension compares the bundled `pixi.toml` against the on-disk copy and forces a full rebuild if they differ.

If the environment does not update (e.g., still using an old Python version):

1. **Re-run setup**: Go to **Extensions > DL Pixel Classifier > Setup DL Environment...** and click **Begin Setup**. This triggers the automatic update check.
2. **If that does not work**: Use **Utilities > Rebuild DL Environment...** to force a full delete and reinstall.
3. **If rebuild fails** (e.g., Windows file-locking): Close QuPath completely, then manually delete the environment directory:

| OS | Environment path |
|----|-----------------|
| Windows | `C:\Users\<you>\.local\share\appose\dl-pixel-classifier\` (CPU) or `...\dl-pixel-classifier-gpu\` (GPU) |
| macOS / Linux | `~/.local/share/appose/dl-pixel-classifier/` (CPU) or `~/.local/share/appose/dl-pixel-classifier-gpu/` (GPU) |

> **Tip:** These are the default locations; if you chose another location during setup, delete that folder instead. **Utilities > Where Are My Files?** shows where things are.

Then reopen QuPath and run **Setup DL Environment...** again.

> **Why this happens:** The extension manages its own embedded Python environment via pixi. When the bundled `pixi.toml` changes (e.g., Python version bumped from 3.10 to 3.11, new packages added), the extension replaces the on-disk `pixi.toml` and `pixi.lock` with the bundled ones and reinstalls the exact pinned versions (`pixi install --frozen`). On Windows, if the old Python process is still running, file locks can prevent deletion, the extension attempts a rename-fallback, but a full QuPath restart is sometimes needed.

### Environment seems corrupted

Use **Extensions > DL Pixel Classifier > Utilities > Rebuild DL Environment...** to delete the environment and re-run setup.

### Train and Apply are grayed out on first launch

This is normal before the environment has been set up. **Setup DL Environment...** appears at the top of the menu; click it to begin the setup wizard.

## GPU Issues

### GPU not detected

1. Open the **Python Console** (Utilities menu) and look for "CUDA available" or "MPS available"
2. Run **System Info...** (Utilities menu) and check the CUDA/GPU section
3. Verify NVIDIA drivers are installed by running `nvidia-smi` in a terminal
4. If drivers were installed **after** environment setup, or setup installed the CPU environment: use **Utilities > Compute Environment (CPU / GPU)...** and choose GPU
5. If still not detected: check that your NVIDIA driver's CUDA version is >= the PyTorch CUDA version shown in System Info
6. **Apple Silicon:** MPS should be auto-detected. If not, verify you are running macOS 12.3+ and check System Info output

### CUDA out of memory

| Fix | Description |
|-----|-------------|
| Reduce batch size | Try 4, then 2, then 1 |
| Reduce tile size | 256 instead of 512 |
| Use smaller backbone | efficientnet-b0 instead of resnet50 |
| Free GPU memory | Use the "Free GPU Memory" utility menu item |
| Close other GPU programs | Other applications may be using GPU memory |
| Disable mixed precision | Rarely helps, but try if nothing else works |

### GPU memory not freed after training

Use **Extensions > DL Pixel Classifier > Utilities > Free GPU Memory**. It unloads the models cached for inference and releases PyTorch's spare GPU memory. It does not stop a training run.

## Training Issues

> **Automated diagnostics:** The extension automatically monitors training for common problems and logs warnings when issues are detected. These appear in the training log (and saved log file) prefixed with `TRAINING DIAGNOSTIC:`. Diagnostics run every 10 epochs during training and comprehensively at pause or completion. See [Saved log files](#saved-log-files) for where to find the log after training.

### Training fails immediately

| Symptom | Cause | Fix |
|---------|-------|-----|
| "No annotations found" | No classified annotations | Create annotations and assign them to classes |
| "At least 2 classes must be selected for training" | Only one class annotated or selected | Add annotations for a second class, and tick at least two classes |
| "Python environment is out of date" | Extension and Python environment versions differ | **Utilities > Rebuild DL Environment...** |
| Dialog won't open | No image loaded | Open an image first |

### "No valid training patches could be extracted"

The extension exports training patches from the **saved** project file on disk, not from the live QuPath hierarchy. When training fails with "No valid training patches could be extracted from any image," the error message now includes diagnostic counts (images processed, failed, total annotations, unclassified annotations, class name mismatches). Use those counts to pick the matching cause below.

**1. Project not saved.** If you created or edited annotations but never saved, the extractor reads an empty hierarchy from disk. Save first (`File > Save` or `Ctrl+S`) and re-run training. This is the most common cause when the hierarchy looks fine in QuPath but the error says 0 annotations.

**2. Annotations have no class assigned.** The error message reports "Annotations WITHOUT a class." Every annotation needs a class (right-click > Set class, or use the Annotations tab). Unclassified annotations are silently skipped.

**3. Annotation class names do not match selected training classes.** The error message reports unmatched class names and the list of selected classes. Comparison is **exact and case-sensitive**: `Tumor` and `tumor` are different classes, and trailing whitespace also breaks the match. Either rename the annotations or adjust the selected class list in the training dialog.

**4. Images failed to load.** The error message reports a count of images that threw an exception during export, plus the first exception message. Common causes: the image file was moved/deleted after import, a permissions problem, or an OME reader error. Check the QuPath log for full stack traces.

**5. All images marked val-only (or all marked train-only).** If the image-role split assigned every image to the same side, one side has zero images and the extractor produces nothing usable. Ensure at least one image is set to "both" or split roles across images.

**6. Downsample too high for the patch size.** If `patchSize * downsample` exceeds the image dimensions, the patch placement clips to a single location and small annotations can rasterize to zero mask pixels. Try reducing the downsample (e.g. 4 -> 2 -> 1) or increasing the patch size in the training dialog.

**7. Annotations too small at the chosen downsample.** Even with matching classes and saved data, very thin line annotations at a high downsample can produce no labeled pixels once rasterized. Lower the downsample, thicken the stroke (Training dialog > `Line Stroke Width`), or draw larger annotations.

### Training is very slow

| Cause | Fix |
|-------|-----|
| Running on CPU | Open the Python Console and look for "CUDA available: True". If False, install NVIDIA drivers and rebuild the environment. |
| Mixed precision disabled | In **Batch Size & Memory**, tick **Enable mixed precision (AMP)** (NVIDIA GPUs only) |
| Very large tile size | Reduce tile size (256 instead of 512) |
| Very large batch size | Reduce batch size |
| Too much augmentation | Disable elastic deformation (slowest augmentation) |

### Training appears to stall or hang

If training starts but stops making progress (no new epoch updates):

1. **Check the Python Console** for errors, a GPU out-of-memory error may have occurred silently
2. **Check GPU utilization**: run `nvidia-smi` in a terminal to see if GPU memory is fully consumed
3. **Kill QuPath and restart** if the process is deadlocked
4. Try reducing batch size or tile size to lower GPU memory usage

### What can I do if training is interrupted?

If training is interrupted by a crash, a power outage or closing QuPath, your progress is saved automatically. The extension writes a full checkpoint to disk every time a new best epoch is found during training.

#### Automatic crash-recovery checkpoint

During training, the file `best_in_progress_{model_type}.pt` is saved to the checkpoints directory whenever validation metrics improve:

| OS | Checkpoint path |
|----|----------------|
| Windows | `C:\Users\<you>\.dlclassifier\checkpoints\` |
| macOS / Linux | `~/.dlclassifier/checkpoints/` |

This file contains everything needed to either **recover the trained model** or **resume training**:

- Best model weights (from the epoch with the highest validation score)
- Optimizer state (learning rate, momentum, adaptive parameters)
- Scheduler state (learning rate schedule position)
- Early stopping state (patience counter, best score)
- Full training history (per-epoch metrics)
- Model configuration (architecture, backbone, classes, input config)

The checkpoint is saved in the same format as the pause/resume checkpoint, so all recovery methods work identically.

#### Option 1: Recover the best model (no further training needed)

If the model had already converged before the interruption, you can save it as a usable classifier:

1. **Open Extensions > DL Pixel Classifier > Train DL Pixel Classifier...** If an interrupted run left a checkpoint, a banner at the top reads "Unfinished training detected" and lists it.
2. **Click Recover** next to the run. The best epoch it reached is saved as a classifier in this project.

Recovery loads the checkpoint, extracts the best model weights, and saves a complete classifier (model.pt + metadata.json + ONNX export) that you can use for inference.

> **Tip:** Check the QuPath log from your interrupted session, it logs the checkpoint path each time a new best is saved:
> `Best checkpoint saved to disk (epoch 42): C:\Users\you\.dlclassifier\checkpoints\best_in_progress_unet.pt`

#### Option 2: Resume training from the checkpoint

If you want to keep training from the best epoch:

1. **Open Extensions > DL Pixel Classifier > Train DL Pixel Classifier...**
2. Under **Weight Initialization**, choose **Continue training one of your saved models**.
3. **Click Load checkpoint...** and pick `best_in_progress_{model_type}.pt`. The checkpoint is saved as a classifier named `recovered_...`, and its settings are loaded into the dialog.
4. **Click Start Training.** A new run begins from the best epoch's weights.

> **Note:** The new run starts from the weights of the epoch where the best model was saved, not from the epoch where the crash occurred. If the best model was at epoch 30 and the crash happened at epoch 45, the work of epochs 31-45 is lost.

#### Option 3: Use the Pause feature to save progress intentionally

If you anticipate needing to stop training (e.g., end of day, shared workstation):

1. Click **Pause** in the training progress dialog
2. Training saves a full checkpoint and stops
3. You can then:
   - **Resume** to continue training immediately
   - **Complete Training** to finalize the best model without further training
   - **Close** to stop and come back later (checkpoint persists on disk and in memory)

The pause checkpoint is stored both in memory (for immediate resume within the same QuPath session) and on disk (for recovery after restart).

### What carries over when I pause and resume training?

The Resume Training dialog asks only for the number of **Additional Epochs**, learning rate and batch size stay at their original values. The rest of your training configuration is stored alongside the checkpoint and reused as-is on resume, so the resumed run behaves as if training had never been paused.

#### Preserved across pause/resume


- Learning rate and batch size (from the original run)
- OHEM hard-pixel ratio, adaptive per-class floor, and anneal schedule (including anneal start/end values, the anneal picks up at the correct point for the current epoch rather than restarting at the start value)
- Augmentation configuration (flip/rotate probabilities, elastic deformation, intensity mode, noise, etc.)
- Early stopping metric, patience counter, and best score
- Frozen layer configuration and transfer-learning settings
- Mixed precision, gradient accumulation, weight decay
- Class-weight multipliers and validation split
- Optimizer state (momentum, adaptive parameters) and scheduler state

#### Re-exported on resume (to pick up annotation changes)


- Training tiles are re-extracted from the current annotations so any new or modified annotations made while paused are included in the resumed run.

#### Behavior to be aware of when extending a run


- **Learning-rate schedulers that span the full run** (cosine, one-cycle) are re-parameterized over the new total epoch count starting from the current epoch. They do not keep the original curve and tack extra epochs onto the end. If you were relying on a specific final-epoch learning rate, extending the run will change how the learning rate moves.
- **Epoch-indexed schedules** (OHEM anneal) compute their value as a function of the current epoch over the anneal window, so extending the run past the original anneal end leaves the hard-pixel ratio at its final value for the extra epochs (the anneal does not re-run).
- **Training resumes from the last best epoch**, not the epoch where Pause was clicked. If the best was at epoch 30 and you paused at epoch 45, the resumed run starts at epoch 30.

If you need to change learning rate or batch size (e.g. you ran out of GPU memory or want a lower learning rate for fine-tuning), cancel the paused run and start a new training with **Load checkpoint...** (Option 2 above). That route gives you the full training dialog with every setting editable.

#### What is NOT recoverable

| Scenario | Model recovery | Resume training |
|----------|---------------|-----------------|
| Crash after at least one best epoch saved | Yes | Yes (from last best epoch) |
| Crash before any validation epoch completes | No | No |
| Power outage during checkpoint write | Possibly corrupted | Possibly corrupted |
| Pause, then cancel, same QuPath session | Yes | Yes |
| Pause, then cancel, after QuPath restart | Yes (from .pt file) | Yes, as a new run (**Load checkpoint...**) |

> **Tip:** The best-in-progress checkpoint is automatically cleaned up when training completes normally or is canceled with a save. If you see a `best_in_progress_*.pt` file in the checkpoints directory, it means a previous training was interrupted and can be recovered.

### Training produces poor results

See [BEST_PRACTICES.md](BEST_PRACTICES.md) for detailed guidance on improving results.

Quick checklist:
- [ ] Annotations are accurate and consistent
- [ ] At least 2 classes with sufficient annotations
- [ ] Pretrained weights enabled
- [ ] Appropriate backbone for dataset size
- [ ] Augmentation enabled (at least flips and rotation)

### The model predicts one class everywhere

**Symptom:** One class sits at exactly 0.000 IoU epoch after epoch while accuracy holds steady
at a plausible-looking number. Training loss keeps falling the whole time, so the run looks
healthy.

**Cause: the model has collapsed onto the majority class.** It answers with a single class for
every pixel and gets more confident about that one answer. The accuracy is not a sign of partial
success -- it is that class's share of the labeled pixels, which the model scores by predicting
it everywhere. Watch the per-class losses: the collapsed-onto class falls while the missing class
*rises*. That divergence is the signature, and it distinguishes a collapse from a model that is
weak on one class.

Training reports this itself. From epoch 10 the log prints

```
*** Diagnostic (epoch 10) ***
  Model is predicting 'Ignore*' everywhere: the last 10 epochs had every other class
  (Tissue) at zero IoU with accuracy equal to 'Ignore*' IoU (0.586), ...
```

Runs do sometimes escape on their own, occasionally after a hundred epochs, so the warning is not
a verdict. If it persists, work through these in order:

1. **Check the step budget printed at startup.** The line reads `Step budget: 64 train / 16 val
   patches, batch 20, accumulation 1 -> 4 optimizer step(s) per epoch, 600 over 150 epochs`. Too
   few steps per epoch and the model never moves far enough to break out of the collapse,
   whatever else is set. See the next section.
2. **Turn on hard-pixel mining (OHEM)** if it is off. OHEM concentrates the loss on the hardest
   pixels, and in a collapsed model the hardest pixels are exactly the ones being missed.
3. **Raise the class weight** on the missing class.
4. **Lower the learning rate.** A rate that is too high for the model can drive it into the
   constant-output solution early and keep it there.
5. **Confirm the class is actually in the training split.** A class whose annotations all landed
   in validation cannot be learned at all; see the section below on inconsistent per-class IoU.

### "Batch size is not smaller than the training patches"

**Symptom:** A confirmation dialog after export says the run will perform one optimizer step per
epoch, or the training log shows `*** STEP BUDGET ***`.

**Cause:** The data loader splits the training patches into batches of
the configured size. When the batch size is at or above the patch count there is exactly one
batch, so each epoch produces a single gradient update. A 150-epoch run then performs 150
updates in total, which is far too few for any model, and no amount of extra epochs changes it.

Gradient accumulation multiplies the effect: accumulating 4 batches when there are only 4 turns
four steps into one.

#### Fixes, in order of directness


1. **Lower the batch size.** This is the whole fix in most cases.
2. **Lower gradient accumulation** if it is above 1.
3. **Produce more patches** -- annotate more area, lower the downsample, use a smaller tile size,
   or increase tile overlap. Each of these raises the patch count for the same annotations.

The dialog lets you continue anyway, because a deliberately tiny run is a legitimate thing to do
while checking that a pipeline works end to end.

> The same block reports the validation patch count. Below about 20 validation patches, a single
> patch is more than 5% of the reported mean IoU, so the metric swings between epochs for
> measurement reasons alone. With early stopping off, the "best epoch" is then picked from that
> noise, so the saved score looks better than the model is. Raise the validation split or annotate more
> area before comparing runs against each other.

### One class has wildly inconsistent IoU or loss across epochs

**Symptom:** A class oscillates between good IoU (e.g., 0.85) and terrible IoU (0.00 or near-zero) from one epoch to the next, while other classes are stable. The per-class loss for that class may spike to a suspiciously consistent high value on bad epochs.

**Cause: Rare or localized annotations landing entirely in the validation set.** The train/validation split assigns whole annotations to one side or the other. If a class has only one annotation, or one annotation that looks visually distinct from the others, all tiles from that annotation may end up in validation. The model never trains on those tiles but gets penalized for them at every epoch.

This is especially common with:
- **Background/ignore classes** that include both typical regions (e.g., white slide) and atypical regions (e.g., dark debris, ink marks, tissue folds)
- **Rare structures** that only appear on one or two slides
- **Edge cases** where the class looks very different in one region vs. another

**How to identify it:** Look for a suspiciously consistent per-class loss value appearing at many epochs. If the same loss value (e.g., always ~5.0, or always ~12.3) keeps appearing for one class on "bad" epochs, it points to one specific validation tile or region that the model consistently misclassifies.

#### Fixes

1. **Break large annotations into smaller pieces.** The stratified splitter assigns whole annotations to training or validation. One large annotation = all-or-nothing. Three smaller annotations = the splitter is more likely to place some in train and some in val, so the model learns the pattern.

2. **Add annotations of the rare pattern to multiple images.** If dark debris exists on one slide, annotate it on several images. Even small annotations ensure the pattern appears in training tiles across the split.

3. **Consider a separate class for visually distinct patterns.** If "Ignore" includes both white background and black debris, the model must learn that visually opposite things are the same class. A 4th class ("Artifact" or "Debris") lets the model learn each pattern independently. You can merge classes at analysis time.

4. **Check what's in the validation set.** After a short training run (5-10 epochs), use **Review Training Areas** to see which tiles have the highest loss. Double-click to navigate to them. If they're all from one annotation, that annotation is likely in the validation set and underrepresented in training.

> **Note:** The random training/validation split changes each time you start training or resume with re-exported data. A class that's problematic in one run may be fine in the next (different split), which makes this issue intermittent and hard to diagnose without the per-class loss breakdown.

### Validation loss spikes to extreme values

**Symptom:** `val_loss` shows values in the hundreds or thousands, while the individual per-class losses sum to much less than the reported total.

**Cause:** Very large raw model outputs from pretrained or continued-training models produce huge per-pixel losses. Current releases limit those outputs before computing the loss.

**Fix:** This is fixed in current releases. If you see it, use **Utilities > Rebuild DL Environment...** to ensure the Python environment matches the installed extension.

### Validation loss is lower than training loss

**Symptom:** `val_loss` sits below `train_loss`, often crossing over partway through the run: the two curves track together early, then training loss climbs while validation loss stays low or keeps falling.

![Training Progress loss chart: train and validation loss track together for the first ~45 epochs, then after a pause/resume the training-loss curve rises steadily while the validation-loss curve drops below it and stays low, with occasional validation spikes](images/training-loss-ohem-crossover.png)

This looks backwards, validation is supposed to be the harder number, but in this extension it is usually **expected and harmless**. Judge the model by mean IoU and per-class IoU (the overlap scores between predictions and your validation annotations), not by the gap between training and validation loss.

**Primary cause: OHEM (hard-pixel mining).** When the loss includes OHEM (shown in the config summary as `Loss: ... + OHEM (anneal 100% -> 10%, ...)`), the two losses are computed over **different pixels**:

- **Training loss** is averaged over only the hardest top-K pixels each batch (K = the OHEM hard-pixel ratio). Averaging over just the hardest pixels gives a deliberately high number.
- **Validation loss** is averaged over **all** labeled pixels, using the pre-OHEM criterion. Including all the easy, confidently-correct pixels pulls the average down.

So training loss is measured on a smaller, harder subset than validation loss, and `val_loss < train_loss` falls out by design. When the OHEM ratio **anneals** (the default schedule tightens from 100% down to 10% over the first 75% of epochs), the crossover appears partway through training as the hard-pixel selection kicks in, which is exactly what the chart above shows after the resume near epoch 45. A rising training-loss curve here does **not** mean the model is getting worse; it means the loss is being measured on progressively harder pixels while learning rate has also dropped.

#### Secondary causes (present with or without OHEM)


- **Regularization is training-only.** Dropout and weight decay are active during training but not during evaluation, and BatchNorm/BatchRenorm uses noisy batch statistics while training but stable running averages at eval. The model runs at full, quieter capacity during validation.
- **Augmentation is training-only.** Elastic deformation, color jitter, brightness/contrast/gamma, noise, and scale jitter are applied to training patches but not to validation patches, so the validation images are cleaner and easier to classify.
- **Split composition and timing.** Training loss is averaged across the whole epoch (including early batches when the weights were less optimized), while validation loss is measured once at the end with the fully updated weights. If the split also happens to put more easy/background pixels in validation, that widens the gap further.

**When it IS worth a second look:** if OHEM is **disabled** and validation loss is still much lower than training loss (roughly less than half), that can point to a validation split that is too easy or not representative, or data leakage between the train and validation splits (e.g. tiles from the same annotation on both sides). See [One class has wildly inconsistent IoU or loss across epochs](#one-class-has-wildly-inconsistent-iou-or-loss-across-epochs) for the related split-leakage pattern.

> **Automated report:** The training diagnostics detect this pattern and, at pause and at completion, log a `TRAINING DIAGNOSTIC:` line explaining it, reassuring when OHEM is active, or flagging a possible easy-split/leakage issue when it is not. See [Saved log files](#saved-log-files).

### Continue-training produces worse results than original

**Symptom:** Continuing training from a saved model oscillates wildly or diverges instead of improving.

#### Common causes


- **Learning rate too high for continue-training.** Use `0.0001`, not `0.001`. The model is already near a minimum, so a large learning rate pushes it out of the basin.
- **Loading a saved model may also load its old learning rate.** Check that **Learning Rate** shows `0.00010` before you click **Start Training**. If it shows `0.00100`, the old model's value was loaded; change it by hand.
- **Frozen layers, the encoder learning-rate factor, and scheduler settings are preserved** when loading a model in current releases.
- **Version mismatch between the Python package and the extension JAR.** Look for the "Python environment is out of date" notification on startup. If the Python environment is out of date, use **Utilities > Rebuild DL Environment...** to update it.

## Inference Issues

### Apply DL Pixel Classifier produces geometric diamond/triangle shapes

**Symptom:** The overlay looks correct, but **Apply DL Pixel Classifier** (OBJECTS) produces large geometric diamond or triangle shapes instead of following the actual classification boundaries.

**Cause:** The image has no pixel size calibration. When pixel size is unknown (NaN), the boundary smoothing tolerance becomes NaN, causing the geometry simplifier to produce degenerate shapes.

**Fix:** Set the pixel size for your images in QuPath:
- **Single image:** Go to **Image > Set image properties** and enter the pixel width/height in micrometers
- **Entire project:** Run a script in the Script Editor to set pixel size across all project images

Current versions never reach this state: on an image with no pixel size, an OBJECTS run that has a minimum or maximum object size, hole filling or boundary smoothing above 0 stops before it starts and names those settings. Set the pixel size, or set them to 0 to make objects without any size-based clean-up.

### Inference produces blank/uniform results

- The classifier may not have trained well, check training loss curves
- Channel configuration may not match training, verify channel order and count
- Resolution (downsample) may differ from training

### "This annotation is too large for Objects output"

**Symptom:** Apply DL Pixel Classifier with OBJECTS output stops with "This annotation is too large for Objects output: at the model's ...x resolution its classification map is ... x ... pixels and needs ... GB, but QuPath has ... GB of memory free."

**Cause:** OBJECTS builds the whole annotation's class map in memory, at 4 bytes per pixel at the model's resolution, and refuses when that would take more than half of QuPath's free memory. For example, a 40,000 x 40,000 pixel annotation at downsample 1 needs about 6.4 GB.

**Fix:** any one of these:

- Split the annotation into smaller ones.
- Use MEASUREMENTS output, which counts tile by tile and does not need the map.
- Raise QuPath's memory limit (**Edit > Preferences > General > Set max memory %**), then restart QuPath.

### Rectangular blocks of the wrong class, aligned to a grid

A U-Net with a ResNet encoder sees a receptive field wider than a 256-pixel tile, so what the model predicts for a pixel depends on the whole tile that pixel landed in. Two tiles that share a piece of tissue can therefore disagree about it.

The overlay and **Apply DL Pixel Classifier** settle that disagreement by keeping only the center of each tile, so each pixel takes the answer of the tile it sits nearest the center of. That removes the visible *seam* but keeps one tile's answer for the whole region it owns, which is what you see as a block with straight edges on the tile grid. This happens under every Blend Mode; Blend Mode only decides whether the context border is widened (below).

The measurement below shifts the tile grid by half a stride and counts pixels whose class changed (the *shift-invariance* column: lower is better). It needs no reference image, and the pixels it counts are the blocks. Measured on a brightfield ResNet-18 at tile size 256 over a real slide, against what each geometry costs -- tile count goes as 1/stride^2:

| Overlap | Stride | Tiles | Shift-invariance |
|---|---|---|---|
| 12.5% | 192 | 1.0x | 4.37% |
| 20% | 154 | 1.6x | 1.98% |
| **25%** | 128 | **2.2x** | **1.69%** |
| 30% | 102 | 4.0x | 1.37% |
| 37.5% | 64 | 9.0x | 0.79% |

Nearly all the benefit arrives by 25%, and the last stretch is four times the compute for under a point. The extension therefore **raises the overlap to 25% automatically whenever Blend Mode is CENTER_CROP**, and says so in the log and in the dialog. That is the only place it overrides your tiling geometry.

If the overlay is too slow to work with, switch Blend Mode to GAUSSIAN (the default): the overlap then stays as you set it, which means fewer tiles and faster results, at the cost of more of these blocks (see the table).

### A halo of background classified as tissue

Different problem, and tiling will not fix it. If a band of glass around the tissue comes back as tissue, look at the width: it follows the tissue contour rather than the tile grid.

This is the model using tile context. Its receptive field is wider than the tile, so a window centered on glass near tissue is mostly tissue, and the model answers accordingly. Measured across the whole overlap range above, the fraction of glass called tissue moved only between 41.6% and 43.3% -- the geometry is almost irrelevant to it.

Two things do help:

- **Annotate background further out.** The model needs examples of glass that sits near tissue, not only glass in open space. Brush background right up against the tissue edge, and in the gaps between tissue folds.
- **Check the model is actually trained.** A model that ran only a couple of optimizer steps per epoch leans harder on context because it has not learned local appearance. The training log says so directly: "Only N optimizer steps per epoch". If you see that, lower the batch size.

Raising the tile size makes this **worse**, not better: more context per window means more of the glass near tissue looks like tissue. At tile 512 the same model called the entire measured region tissue.

### Tile seams visible in output

Distinct from the blocks above: a *seam* is a thin line at a tile boundary, not a filled rectangle.

The overlay and **Apply DL Pixel Classifier** (OBJECTS) use the same inference pipeline. It reads expanded tile regions from the actual image (real context, not reflection padding), crops back to the tile's center region, and applies Gaussian smoothing.

If seams are visible:

- **Re-train the model**: new models use BatchRenorm and save dataset normalization statistics, giving the best cross-tile consistency. Older models trained with standard BatchNorm are more susceptible to tiling artifacts.
- Increase the **Overlay Prediction Smoothing** sigma in Edit > Preferences > DL Pixel Classifier; higher values smooth noisy per-pixel predictions.
- Raise **Tile Overlap (%)**. Overlap is not clamped to any minimum, so a low value really does mean a small halo. 20-25% is a reasonable range; past that you pay compute for little gain.

### Objects don't match the overlay

The overlay and **Apply DL Pixel Classifier** (OBJECTS) use the exact same classification code. If objects appear different from the overlay:

- **Check application scope**: The overlay covers the entire image. **Apply DL Pixel Classifier** processes only within the selected annotation(s). Make sure the annotation covers the area you expect.
- **Annotation shape clipping**: Objects are clipped to the parent annotation's geometric shape (not just its bounding box). An elliptical annotation will produce elliptically-bounded objects.
- Objects are vectorized from the pixel classification via contour tracing, so very thin features or single-pixel classifications may not produce visible objects. Adjust **Min Object Size** if small features are missing.

### Objects are fragmented or too small

- Increase hole filling threshold
- Decrease min object size threshold
- Increase boundary smoothing
- Consider using a larger tile size for more context

### Inference is very slow

- Enable GPU in processing options
- Reduce tile overlap (but quality may suffer)
- Use a Blend Mode other than CENTER_CROP (CENTER_CROP forces at least a 25% overlap, which means more tiles)
- Process selected annotations first to estimate total time

## Tile Evaluation Issues

### "Review Training Areas..." button doesn't appear

The button only appears when training completes successfully. It will not appear if:
- Training was canceled
- Training failed with an error
- The training data path is no longer available

### Evaluation is slow

Tile evaluation runs the model over every training tile. Time depends on:
- Number of tiles (more annotations = more tiles)
- GPU vs CPU (GPU is much faster)
- Model complexity (larger backbones take longer)

The evaluation progress bar shows which tile is being processed. You can cancel the evaluation at any time.

### "Training tiles are cleaned up when this dialog closes"

This is expected behavior. Training tiles are stored in a temporary directory and are deleted when you close the progress dialog. To review training areas, click the button **before** closing the dialog.

If you need to re-evaluate without retraining, **Save Session...** from the Training Area Issues dialog before closing. The saved session copies the PNG assets under `<classifier_dir>/training_issues_sessions/`, and you can reopen it at any time via **Extensions > DL Pixel Classifier > Utilities > Load Saved Training Area Issues...**. Otherwise, to re-evaluate you must retrain.

### Row navigation doesn't switch the image

- Verify the image is still in the project
- For multi-image training, the dialog attempts to switch to the correct image automatically. If the image was renamed or removed from the project, navigation will fail.
- Check the QuPath log (**View > Show log**) for error messages

### Viewer overlay is invisible when a row is selected

The Training Area Issues dialog shows a yellow warning banner at the top when either of these conditions would hide the overlay:

- **Overlay opacity is below 10%**: raise **View > Overlay opacity** slider in QuPath
- **Pixel classification display is off**: toggle **View > Show pixel classification** in QuPath

If the warning banner is not shown but the overlay still isn't visible, also check:

- The QuPath viewer is centered on the selected tile (it should be, automatically)
- The tile's PNG file exists, look for `<model_dir>/disagreement/train/<stem>_loss.png` or `.../val/<stem>_loss.png`; if it is missing, the Python log may show a `save_loss_heatmap failed` warning for that tile/split
- The production DL prediction overlay is not silently holding the slot, the Training Area Issues dialog normally removes it on entry and restores it on close

### No saved sessions listed for a classifier

**Extensions > ... > Load Saved Training Area Issues...** only lists sessions that exist on disk at `<classifier_dir>/training_issues_sessions/`. If none appear:

- Confirm a session was actually saved (the Save button shows a notification on success)
- Confirm the classifier picker selected the right classifier, sessions live under a specific model directory and do not transfer to other classifiers, even if renamed to match
- If you moved the model, the sessions should have moved with it, check that the `training_issues_sessions/` folder is still next to `model.pt`

### "This session was saved against a different build" warning

Retraining a model in place does not change its classifier ID, so a saved session still nominally matches the classifier. The dialog detects that the model file's size or modification time has changed since the session was saved and flags the session as stale. You can still open the session. The PNGs were rendered against the earlier model, but the visuals no longer reflect current model behavior. Re-run **Review Training Areas** to get a current session.

### Validation-split tiles show metrics but no overlay images

This was a bug prior to 2026-04-17 caused by train/val tile stems colliding in a flat `disagreement/` directory. The evaluation script now writes PNGs into `disagreement/train/` and `disagreement/val/` subdirectories, so there is no collision. If you see this with a model trained on an older version of the extension, retrain or re-run evaluation to regenerate the per-split directories.

### High loss on most tiles

If nearly all tiles show high loss, the model likely did not train well:
- Check training loss curves, did the model converge?
- Verify annotations are correct and consistent
- See [BEST_PRACTICES.md](BEST_PRACTICES.md#interpreting-tile-evaluation-results) for improvement strategies

## Extension Issues

### Menu items are grayed out (visible but disabled)

- **First launch:** **Setup DL Environment...** appears at the top of the menu, and the training and inference items are visible but grayed out until the environment is set up.
- **After setup completes:** **Train DL Pixel Classifier...** needs an open project, and **Apply DL Pixel Classifier...** needs an open image. If they stay grayed out with both open, restart QuPath.

### "No classifiers available"

- Train a classifier first, or check that classifiers are saved in the project's `classifiers/dl/` folder
- Check that the folder is readable

### Preferences not saving

Preferences are saved automatically when you click "Start Training" or "Apply" in the dialogs. They persist across QuPath sessions via QuPath's preference system. If preferences are not saving:
- Check QuPath's preferences directory is writable
- Verify no other QuPath instance is locking the preferences file

## Advanced Diagnostics

### Environment details

The Python environment is a self-contained installation managed by [pixi](https://pixi.prefix.dev/) via [Appose](https://github.com/apposed/appose):

| Item | Location |
|------|----------|
| Environment root | `~/.local/share/appose/dl-pixel-classifier/` (CPU) or `~/.local/share/appose/dl-pixel-classifier-gpu/` (GPU), by default (see OS-specific paths above) |
| pixi.toml | `<env root>/pixi.toml`, defines all Python dependencies |
| pixi.lock | `<env root>/pixi.lock`, resolved dependency versions |
| Python installation | `<env root>/.pixi/envs/default/` |

#### When to rebuild vs fresh install

- **Rebuild** (Utilities > Rebuild DL Environment): Deletes the existing environment and runs setup again. Use when the environment is corrupted or after driver changes.
- **Fresh install**: Manually delete the entire environment directory, then run Setup DL Environment. Use as a last resort if Rebuild does not work.

### Known transient behaviors

- **Brief pause on first inference**: The model loads into GPU memory on the first inference call. Subsequent calls are faster.
- **Occasional *thread death* message in the log while the overlay draws**: QuPath retries on its own. If the overlay appears, ignore it.
- **Large initial memory spike during training**: PyTorch allocates GPU memory aggressively on the first batch, then stabilizes. Monitor GPU memory over several epochs before reducing batch size.

### Reporting bugs

The quickest route is **Extensions > DL Pixel Classifier > Report a Bug...**. It attaches system information and the QuPath log for you, and can include a screenshot (which you preview before sending).

To file a report by hand instead, please include:

1. **System Info output**: Utilities > System Info... > Copy to Clipboard
2. **Python Console log**: Utilities > Python Console > Save to File...
3. **QuPath log**: View > Show log (copy relevant error messages)
4. **Steps to reproduce**: what you did, what you expected, what happened
5. **Image details**: image type (brightfield/fluorescence), channel count, bit depth

File issues at the [GitHub repository](https://github.com/uw-loci/qupath-extension-dl-pixel-classifier/issues).

## Diagnostic Commands

### Built-in diagnostics

Use the built-in tools (no terminal required):

| Tool | Menu path | What it shows |
|------|-----------|---------------|
| **Python Console** | Utilities > Python Console | Real-time Python output, GPU init, errors |
| **System Info** | Utilities > System Info... | PyTorch/CUDA versions, GPU details, packages |
| **QuPath log** | View > Show log | Java-side extension messages |

### Terminal GPU verification

If you suspect GPU driver issues, verify from a terminal:

```bash
# Check NVIDIA driver and GPU
nvidia-smi

# Check PyTorch GPU access with a Python that has PyTorch installed
# (the extension's own environment, under .pixi/envs/default/ in the environment root)
python -c "
import torch
print(f'PyTorch: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'CUDA version: {torch.version.cuda}')
    print(f'GPU: {torch.cuda.get_device_name(0)}')
    print(f'VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB')
"
```

> **Note:** The Python Console and System Info utilities provide the same information without requiring terminal access.
