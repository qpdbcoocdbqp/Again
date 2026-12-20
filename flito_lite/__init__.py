"""Standalone inference build of FLiTo 1-step image-to-3D (pure PyTorch, runs directly on Windows, independent of the original ml-lito / ml-flito repos).

Model code is sliced out of Apple ml-flito / ml-lito (see their LICENSE), TRELLIS (MIT) and Meta DINOv2 (Apache-2.0);
only the inference path is kept, source is copied verbatim and import paths point at this package.
"""
