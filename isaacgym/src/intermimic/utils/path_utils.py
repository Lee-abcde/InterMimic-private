"""Helpers for resolving paths within the InterMimic repository."""

from __future__ import annotations

import hashlib
import os
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Iterable


def _unique(paths: Iterable[Path]) -> list[Path]:
    seen: set[str] = set()
    ordered: list[Path] = []
    for path in paths:
        resolved = path.resolve()
        key = str(resolved)
        if key in seen:
            continue
        ordered.append(resolved)
        seen.add(key)
    return ordered


def _repo_root_candidates() -> list[Path]:
    env_root = os.environ.get("INTERMIMIC_PATH")
    candidates: list[Path] = []
    if env_root:
        candidates.append(Path(env_root).expanduser())
    candidates.append(Path(__file__).resolve().parents[4])
    return _unique(candidates)


def _legacy_candidates(root: Path) -> list[Path]:
    """Legacy locations that existed before the repo cleanup."""
    return [
        root / "intermimic",
    ]


def _canonical_candidates(root: Path) -> list[Path]:
    return [
        root / "isaacgym" / "src" / "intermimic",
    ]


def resolve_repo_path(path_str: str, must_exist: bool = True) -> Path:
    """Resolve a path relative to the repository.

    Args:
        path_str: A relative path (e.g., ``intermimic/data/assets``) or absolute path.
        must_exist: Whether to raise if no candidate exists.

    Returns:
        A ``Path`` pointing to the resolved location.
    """
    path = Path(path_str)
    if path.is_absolute():
        if not must_exist or path.exists():
            return path
        raise FileNotFoundError(f"Path does not exist: {path}")

    candidates: list[Path] = []
    for root in _repo_root_candidates():
        # Direct relative path
        candidates.append((root / path).resolve())

        # If the path begins with "intermimic", also try the canonical tree
        parts = path.parts
        if parts and parts[0] == "intermimic":
            child = Path(*parts[1:]) if len(parts) > 1 else Path(".")
            candidates.append((root / "isaacgym" / "src" / "intermimic" / child).resolve())

    if not must_exist:
        return candidates[0]

    for candidate in candidates:
        if candidate.exists():
            return candidate

    raise FileNotFoundError(
        f"Could not resolve path '{path_str}'. Looked in:\n" + "\n".join(str(c) for c in candidates)
    )


def resolve_data_path(*relative_parts: str, must_exist: bool = True) -> Path:
    """Resolve a path inside ``intermimic/data`` accounting for legacy + canonical layouts."""
    relative = Path(*relative_parts)
    candidates: list[Path] = []
    for root in _repo_root_candidates():
        for base in _canonical_candidates(root):
            candidates.append((base / "data" / relative).resolve())
        for base in _legacy_candidates(root):
            candidates.append((base / "data" / relative).resolve())

    if not must_exist:
        return candidates[0]

    for candidate in candidates:
        if candidate.exists():
            return candidate

    raise FileNotFoundError(
        f"Could not find data path '{relative}'. Looked in:\n" + "\n".join(str(c) for c in candidates)
    )


def prepare_urdf_with_mesh(
    source_urdf: Path,
    object_name: str,
    mesh_file: Path,
    cache_base: Path | None = None,
) -> tuple[Path, str]:
    """Cache an InterAct URDF with a valid relative mesh reference.

    InterAct URDFs preserve the desired physical/contact properties, but some
    generated files reference a flattened OBJ layout while the released meshes
    live under ``<object>/<object>.obj``.  The cached URDF changes only its mesh
    URI and symlinks the original OBJ; the source assets are never modified.
    """
    source_urdf = source_urdf.expanduser().resolve()
    mesh_file = mesh_file.expanduser().resolve()
    if not source_urdf.is_file():
        raise FileNotFoundError(f"Object URDF not found: {source_urdf}")
    if not mesh_file.is_file():
        raise FileNotFoundError(f"Object mesh not found: {mesh_file}")

    cache_base = (
        cache_base.expanduser().resolve()
        if cache_base is not None
        else Path(tempfile.gettempdir()) / "intermimic_object_assets"
    )
    cache_key = hashlib.sha256(
        f"{source_urdf.parent}\0{mesh_file.parent.parent}".encode("utf-8")
    ).hexdigest()[:16]
    cache_root = cache_base / cache_key
    cached_mesh = cache_root / "objects" / object_name / mesh_file.name
    cached_urdf = cache_root / f"{object_name}.urdf"
    cached_mesh.parent.mkdir(parents=True, exist_ok=True)

    if cached_mesh.is_symlink() and cached_mesh.resolve() != mesh_file:
        cached_mesh.unlink()
    elif cached_mesh.exists() and not cached_mesh.is_symlink():
        raise FileExistsError(
            f"Object asset cache path is not a symlink: {cached_mesh}"
        )
    if not cached_mesh.exists():
        cached_mesh.symlink_to(mesh_file)

    tree = ET.parse(source_urdf)
    mesh_nodes = tree.getroot().findall(".//mesh")
    if not mesh_nodes:
        raise ValueError(f"URDF has no mesh elements: {source_urdf}")
    relative_mesh = Path("objects") / object_name / mesh_file.name
    for mesh_node in mesh_nodes:
        mesh_node.set("filename", relative_mesh.as_posix())
    tree.write(cached_urdf, encoding="utf-8", xml_declaration=True)
    return cache_root, cached_urdf.name
