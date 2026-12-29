# Changes

## 0.4.1

- Use the official Meta SAM 2.1 Hiera Large implementation and checkpoint for optional CPU segmentation. Verify the checkpoint and selected runtime files. Existing external masks remain supported. Generate new masks in a new run directory because raw predictions and mask numbers can change.

## 0.4.0

- Distribute this release of the independent code under the noncommercial research license. Check its notice and wheel metadata together. Prior grants remain in force.

## 0.3.0

- Added a serial LAB workflow with a separate local SAM worker, opt-in two-image annotation through Codex CLI, source checks and frame-level restart.
- Retained the manual workflow and the compact v2 observation format. External runtimes and checkpoints are not bundled.

## 0.2.0

- Observation cache version 2 stores points and text vectors without duplicating the merged image masks. The input segmentation files remain unchanged.
- Map building still reads version 1. Cache comparison checks the common mapping inputs and reports how many legacy masks were compared.

## 0.1.0

- Packaged offline exposure projection, frame-level association, object voxels, review and export as an independent Python project.
- Preserved the two reference association policies, source identifiers and legacy mask digest fields.
- Added an offline binary PNG importer for per-instance masks. The historical segmentation integration stays outside the distribution.
- Fixed the alignment of the OpenCV distance buffer for stable boundary sampling on the reference CPU. The CLI also uses one OpenCV worker for geometry.
- Added clean-package checks and an offline synthetic example that exercises missing depth and later re-observation.
