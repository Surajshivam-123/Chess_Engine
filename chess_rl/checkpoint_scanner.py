"""
Multi-Checkpoint Discovery and Metadata Scanner for AlphaZero Neural Network Models.
Scans model directories, extracts step/epoch/iteration indices using regex,
validates checkpoint formats, and provides natural sorting and filtering.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
import torch

# Supported model file extensions and priority
SUPPORTED_EXTENSIONS = {".pt", ".pth", ".npz", ".onnx", ".bin"}
FORMAT_PRIORITY = {".pt": 0, ".pth": 1, ".onnx": 2, ".npz": 3, ".bin": 4}

# Default regular expressions to extract iteration/step/epoch numbers
DEFAULT_PATTERNS = [
    re.compile(r"(?:model_iter|ckpt_iter|checkpoint_iter|iter)[-_]?(\d+)", re.IGNORECASE),
    re.compile(r"(?:model_step|ckpt_step|step)[-_]?(\d+)", re.IGNORECASE),
    re.compile(r"(?:checkpoint_epoch|epoch)[-_]?(\d+)", re.IGNORECASE),
    re.compile(r"(?:checkpoint|model)[-_]?(\d+)", re.IGNORECASE),
    re.compile(r"^(\d+)\.(?:pt|pth|npz|onnx|bin)$", re.IGNORECASE),
    re.compile(r"(\d+)", re.IGNORECASE),  # Fallback: any digit sequence in stem
]


@dataclass
class CheckpointInfo:
    """Represents a discovered neural network model checkpoint."""
    path: Path
    filename: str
    iteration: int
    format: str
    size_bytes: int
    modified_time: float
    is_valid: bool = True
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if isinstance(self.path, str):
            self.path = Path(self.path)

    @property
    def exists(self) -> bool:
        return self.path.is_file()

    @property
    def size_mb(self) -> float:
        return self.size_bytes / (1024 * 1024)

    @property
    def display_name(self) -> str:
        """Formatted human-readable string for UI dropdowns and tables."""
        if self.iteration == 999999999 or "latest" in self.filename.lower():
            iter_str = "Latest"
        elif self.iteration > 0:
            iter_str = f"Iter {self.iteration}"
        else:
            iter_str = "Unindexed"
        return f"{self.filename} ({iter_str} • {self.format} • {self.size_mb:.1f} MB)"

    def load_state_dict(self, device: Union[str, torch.device] = "cpu") -> Dict[str, torch.Tensor]:
        """Loads and returns the PyTorch state dict if file is a .pt or .pth."""
        if self.format not in {".pt", ".pth"}:
            raise ValueError(f"Cannot load state dict from format {self.format}")
        return torch.load(self.path, map_location=device)


class ModelDirectoryScanner:
    """
    Recursively scans a target directory for saved neural network checkpoints,
    extracts training iteration numbers, validates files, and returns naturally sorted models.
    """

    def __init__(
        self,
        directory: Union[str, Path] = "checkpoints",
        recursive: bool = True,
        custom_patterns: Optional[List[Union[str, re.Pattern]]] = None,
        allowed_extensions: Optional[set[str]] = None,
    ):
        path_dir = Path(directory)
        if not path_dir.exists():
            # Gracefully handle "checkpoints" vs "checkpoint" directory naming
            dir_str = str(directory).strip("/\\")
            if dir_str == "checkpoints" and Path("checkpoint").exists():
                path_dir = Path("checkpoint")
            elif dir_str == "checkpoint" and Path("checkpoints").exists():
                path_dir = Path("checkpoints")
        self.directory = path_dir
        self.recursive = recursive
        self.allowed_extensions = allowed_extensions or SUPPORTED_EXTENSIONS

        self.patterns: List[re.Pattern] = []
        if custom_patterns:
            for p in custom_patterns:
                self.patterns.append(re.compile(p, re.IGNORECASE) if isinstance(p, str) else p)
        self.patterns.extend(DEFAULT_PATTERNS)

    def _extract_iteration(self, filename: str) -> Optional[int]:
        """Extracts iteration or epoch number from filename using regex patterns."""
        stem = Path(filename).stem
        for pattern in self.patterns:
            match = pattern.search(stem)
            if match:
                try:
                    return int(match.group(1))
                except (IndexError, ValueError):
                    continue
        return None

    def _inspect_checkpoint(self, path: Path) -> Optional[CheckpointInfo]:
        """Examines a file and constructs CheckpointInfo if valid."""
        if not path.is_file():
            return None

        ext = path.suffix.lower()
        if ext not in self.allowed_extensions:
            return None

        # Extract iteration or handle latest / unindexed model checkpoints
        iteration = self._extract_iteration(path.name)
        if iteration is None:
            if "latest" in path.stem.lower():
                iteration = 999999999
            else:
                iteration = 0

        try:
            stat = path.stat()
            size_bytes = stat.st_size
            mtime = stat.st_mtime
            is_valid = size_bytes > 0
        except OSError:
            return None

        return CheckpointInfo(
            path=path.resolve(),
            filename=path.name,
            iteration=iteration,
            format=ext,
            size_bytes=size_bytes,
            modified_time=mtime,
            is_valid=is_valid,
        )

    def scan(self) -> List[CheckpointInfo]:
        """
        Scans the directory and returns all valid checkpoints naturally sorted
        by iteration number ascending.
        """
        if not self.directory.exists():
            return []

        glob_pattern = "**/*" if self.recursive else "*"
        raw_files = [p for p in self.directory.glob(glob_pattern) if p.is_file()]

        checkpoints: List[CheckpointInfo] = []
        seen_paths = set()

        for fpath in raw_files:
            if fpath.resolve() in seen_paths:
                continue
            info = self._inspect_checkpoint(fpath)
            if info is not None:
                checkpoints.append(info)
                seen_paths.add(fpath.resolve())

        # Sort naturally by iteration number, format priority (.pt before .npz), then filename
        checkpoints.sort(key=lambda ckpt: (ckpt.iteration, FORMAT_PRIORITY.get(ckpt.format, 99), ckpt.filename))
        return checkpoints

    def get_checkpoints(self) -> List[CheckpointInfo]:
        """Returns the list of discovered checkpoints."""
        return self.scan()

    def get_latest(self) -> Optional[CheckpointInfo]:
        """Returns the highest iteration checkpoint (ignoring synthetic latest pointers)."""
        ckpts = [c for c in self.scan() if c.iteration < 999999999]
        if not ckpts:
            # Fallback to any checkpoint if only latest exists
            all_ckpts = self.scan()
            return all_ckpts[-1] if all_ckpts else None
        return ckpts[-1]

    def filter_by_range(
        self,
        min_iter: Optional[int] = None,
        max_iter: Optional[int] = None,
        stride: int = 1,
    ) -> List[CheckpointInfo]:
        """
        Filters discovered checkpoints within [min_iter, max_iter] with step stride.
        """
        ckpts = [c for c in self.scan() if c.iteration < 999999999]
        if min_iter is not None:
            ckpts = [c for c in ckpts if c.iteration >= min_iter]
        if max_iter is not None:
            ckpts = [c for c in ckpts if c.iteration <= max_iter]
        if stride > 1:
            ckpts = ckpts[::stride]
        return ckpts

    def summary(self) -> Dict[str, Any]:
        """Returns a high-level statistical summary of the scanned directory."""
        ckpts = [c for c in self.scan() if c.iteration < 999999999]
        if not ckpts:
            return {
                "total_checkpoints": 0,
                "directory": str(self.directory),
                "min_iteration": None,
                "max_iteration": None,
                "total_size_mb": 0.0,
            }

        return {
            "total_checkpoints": len(ckpts),
            "directory": str(self.directory),
            "min_iteration": ckpts[0].iteration,
            "max_iteration": ckpts[-1].iteration,
            "total_size_mb": round(sum(c.size_mb for c in ckpts), 2),
            "iterations": [c.iteration for c in ckpts],
        }
