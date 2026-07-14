"""Improvement package for the Solar Filament Segmentation pipeline.

Implements the ranked advancements from ``Improvements.md`` on top of the
existing ``src`` package (nothing in ``src`` is modified):

==========================  ==================================================
Module                      Improvement
==========================  ==================================================
``preprocess``              (I) Limb-darkening flattening + disk CLAHE
``ema``                     (F) Exponential moving average of model weights
``spine``                   (B) Spine-polyline auxiliary supervision
``soft_labels``             (D) Multi-annotator consensus soft labels
``stitching``               (E) Orientation-aware fragment stitching
``station_threshold``       (H) Per-GONG-station threshold calibration
``ensemble``                (C) Multi-checkpoint probability ensembling
``train_improved``          Training entry point wiring B/D/F/I together
==========================  ==================================================

Inference-time modules (``ensemble``, ``stitching``, ``station_threshold``)
work with existing checkpoints and require **no retraining**. Training-time
modules (``spine``, ``soft_labels``, ``ema``, ``preprocess``) are enabled via
``python -m improvement.train_improved`` — see ``improvement/README.md``.
"""
