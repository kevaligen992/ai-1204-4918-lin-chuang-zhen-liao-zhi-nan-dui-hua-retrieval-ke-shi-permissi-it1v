"""Disk-persisted, versioned conflict adjudication policy store.

Layout under the policy root (default ``<repo>/var/conflict_policy``)::

    versions/<policy_version>.json   # immutable full policy documents (digest-verified)
    active.json                      # {"active_version": ..., "digest": ..., "activated_at": ...}
    activation_log.jsonl            # append-only register/activate/rollback journal

The store is the reproducibility anchor: after a process restart a new pipeline
reads ``active.json`` and loads exactly the same policy version + calibration
parameters; ``rollback(version)`` moves the pointer (and journals the action) so
the same question reproduces the earlier caliber.
"""

from __future__ import annotations

import json
import os
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from clinical_rag_guard.core.guideline_wal_db import atomic_write_json, canonical_sha256, utc_now_iso
from clinical_rag_guard.conflict_adjudication.contracts import AdjudicationPolicy


def default_repo_root() -> Path:
    """Repository root inferred from this file: src/clinical_rag_guard/conflict_adjudication/."""
    return Path(__file__).resolve().parents[3]


def default_seed_policy_path() -> Path:
    env = os.environ.get("CLINICAL_RAG_CONFLICT_POLICY")
    if env and Path(env).is_file():
        return Path(env)
    return default_repo_root() / "configs" / "conflict_adjudication_policy.json"


def default_policy_dir() -> Path:
    env = os.environ.get("CLINICAL_RAG_CONFLICT_POLICY_DIR")
    if env:
        return Path(env)
    # Co-locate policy versions with a file-backed ledger so a container restart
    # (and the /data volume) reproduces the same policy caliber.
    db_env = os.environ.get("CLINICAL_RAG_DB", "")
    if db_env and db_env != ":memory:":
        return Path(db_env).expanduser().parent / "conflict_policy"
    return default_repo_root() / "var" / "conflict_policy"


class PolicyIntegrityError(RuntimeError):
    """Raised when an active pointer or version document fails digest verification."""


class PolicyVersionNotFound(KeyError):
    """Raised when activating/rolling back to an unknown policy version."""


@dataclass(frozen=True)
class PolicyVersionInfo:
    policy_version: str
    policy_sequence: int
    digest: str
    path: str
    active: bool
    registered_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy_version": self.policy_version,
            "policy_sequence": self.policy_sequence,
            "digest": self.digest,
            "path": self.path,
            "active": self.active,
            "registered_at": self.registered_at,
        }


class AdjudicationPolicyStore:
    """Thread-safe version registry, active-pointer management, and rollback journal."""

    def __init__(
        self,
        base_dir: str | Path | None = None,
        *,
        seed_path: str | Path | None = None,
    ) -> None:
        self._requested_root = Path(base_dir) if base_dir is not None else default_policy_dir()
        self._root = self._requested_root
        self._versions_dir = self._root / "versions"
        self._active_path = self._root / "active.json"
        self._log_path = self._root / "activation_log.jsonl"
        self._seed_path = Path(seed_path) if seed_path is not None else default_seed_policy_path()
        self._lock = threading.RLock()
        self._fallback_root: Path | None = None
        try:
            self._root.mkdir(parents=True, exist_ok=True)
            self._versions_dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            # Read-only mount (e.g. hardened container): fall back to a private
            # temp directory so the service still runs; persistence across restarts
            # then requires an explicit writable CLINICAL_RAG_CONFLICT_POLICY_DIR.
            self._fallback_root = Path(tempfile.mkdtemp(prefix="clinical_conflict_policy_"))
            self._root = self._fallback_root
            self._versions_dir = self._root / "versions"
            self._active_path = self._root / "active.json"
            self._log_path = self._root / "activation_log.jsonl"
            self._versions_dir.mkdir(parents=True, exist_ok=True)

    @property
    def root(self) -> Path:
        return self._root

    @property
    def active_pointer_path(self) -> Path:
        return self._active_path

    # ------------------------------------------------------------------ seed
    def ensure_seeded(self) -> AdjudicationPolicy:
        """Seed the immutable version registry from the shipped config on first use."""
        with self._lock:
            if self._active_path.is_file() or any(self._versions_dir.glob("*.json")):
                return self.load_active()
            if not self._seed_path.is_file():
                raise FileNotFoundError(f"Conflict policy seed not found: {self._seed_path}")
            doc = json.loads(self._seed_path.read_text(encoding="utf-8"))
            policy = AdjudicationPolicy.from_dict(doc)
            self._write_version_document(policy, doc_raw=doc)
            self._write_active_pointer(policy, reason="initial-seed")
            self._append_log(
                {
                    "action": "seed",
                    "policy_version": policy.policy_version,
                    "digest": policy.digest,
                    "reason": "shipped configs/conflict_adjudication_policy.json",
                    "recorded_at": utc_now_iso(),
                }
            )
            return policy

    # ------------------------------------------------------------- version IO
    def _version_path(self, version: str) -> Path:
        # Version strings are constrained to a safe filename charset by registration.
        safe = "".join(ch if ch.isalnum() or ch in ".-_+" else "_" for ch in version)
        return self._versions_dir / f"{safe}.json"

    def _write_version_document(self, policy: AdjudicationPolicy, *, doc_raw: dict[str, Any] | None = None) -> Path:
        path = self._version_path(policy.policy_version)
        document = doc_raw if doc_raw is not None else policy.to_dict(include_digest=False)
        payload = dict(document)
        payload["digest"] = policy.digest or policy.content_digest()
        atomic_write_json(path, payload, indent=2)
        return path

    def _write_active_pointer(self, policy: AdjudicationPolicy, *, reason: str) -> None:
        pointer = {
            "active_version": policy.policy_version,
            "digest": policy.digest or policy.content_digest(),
            "policy_sequence": policy.policy_sequence,
            "activated_at": utc_now_iso(),
            "reason": reason,
        }
        atomic_write_json(self._active_path, pointer, indent=2)

    def _append_log(self, entry: dict[str, Any]) -> None:
        entry = {"recorded_at": utc_now_iso(), **entry}
        with self._log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    def _read_version(self, version: str) -> AdjudicationPolicy:
        path = self._version_path(version)
        if not path.is_file():
            raise PolicyVersionNotFound(version)
        doc = json.loads(path.read_text(encoding="utf-8"))
        policy = AdjudicationPolicy.from_dict(doc)
        expected = policy.content_digest()
        stored_digest = str(doc.get("digest", "")) or policy.digest
        if stored_digest and stored_digest != expected and policy.digest != expected:
            raise PolicyIntegrityError(
                f"Policy version {version} digest mismatch: stored={stored_digest[:16]} computed={expected[:16]}"
            )
        object.__setattr__(policy, "digest", expected)
        return policy

    def list_versions(self) -> list[PolicyVersionInfo]:
        """List all registered policy versions ordered by sequence then version."""
        with self._lock:
            active_version = self.read_active_pointer().get("active_version", "") if self._active_path.is_file() else ""
            infos: list[PolicyVersionInfo] = []
            for path in sorted(self._versions_dir.glob("*.json")):
                try:
                    doc = json.loads(path.read_text(encoding="utf-8"))
                    policy = AdjudicationPolicy.from_dict(doc)
                except (ValueError, KeyError, json.JSONDecodeError):
                    continue
                infos.append(
                    PolicyVersionInfo(
                        policy_version=policy.policy_version,
                        policy_sequence=policy.policy_sequence,
                        digest=policy.digest or policy.content_digest(),
                        path=str(path),
                        active=policy.policy_version == active_version,
                        registered_at=str(doc.get("registered_at", "")),
                    )
                )
            infos.sort(key=lambda info: (info.policy_sequence, info.policy_version))
            return infos

    def read_active_pointer(self) -> dict[str, Any]:
        if not self._active_path.is_file():
            return {}
        return json.loads(self._active_path.read_text(encoding="utf-8"))

    def load_active(self) -> AdjudicationPolicy:
        """Load the currently active policy version, auto-seeding on first use."""
        with self._lock:
            if not self._active_path.is_file():
                return self.ensure_seeded()
            pointer = self.read_active_pointer()
            version = str(pointer.get("active_version", ""))
            if not version:
                raise PolicyIntegrityError(f"Invalid active pointer in {self._active_path}")
            policy = self._read_version(version)
            pointer_digest = str(pointer.get("digest", ""))
            if pointer_digest and pointer_digest != policy.digest:
                raise PolicyIntegrityError(
                    f"Active pointer digest {pointer_digest[:16]} does not match version {version} "
                    f"digest {policy.digest[:16]}"
                )
            return policy

    # ------------------------------------------------------------ mutations
    def register_policy_document(self, document: dict[str, Any], *, activate: bool = False) -> AdjudicationPolicy:
        """Register a new versioned policy document (idempotent for identical content).

        Re-registering an existing version with different content raises
        ``PolicyIntegrityError`` so a version never silently changes caliber.
        """
        with self._lock:
            policy = AdjudicationPolicy.from_dict(document)
            path = self._version_path(policy.policy_version)
            if path.is_file():
                existing_doc = json.loads(path.read_text(encoding="utf-8"))
                existing = AdjudicationPolicy.from_dict(existing_doc)
                if existing.content_digest() != policy.content_digest():
                    raise PolicyIntegrityError(
                        f"Policy version {policy.policy_version} already exists with different calibration/caliber"
                    )
                if activate:
                    self._activate_locked(policy, reason="register-and-activate")
                return existing
            payload = dict(policy.to_dict(include_digest=False))
            payload["registered_at"] = utc_now_iso()
            atomic_write_json(path, payload, indent=2)
            self._append_log(
                {
                    "action": "register",
                    "policy_version": policy.policy_version,
                    "digest": policy.digest,
                    "reason": "registered via API/CLI",
                }
            )
            if activate:
                self._activate_locked(policy, reason="register-and-activate")
            return policy

    def activate(self, version: str, *, reason: str = "manual-activate") -> AdjudicationPolicy:
        """Point the active pointer at an already registered version."""
        with self._lock:
            policy = self._read_version(version)
            self._activate_locked(policy, reason=reason)
            return policy

    def _activate_locked(self, policy: AdjudicationPolicy, *, reason: str) -> None:
        self._write_active_pointer(policy, reason=reason)
        self._append_log(
            {
                "action": "activate",
                "policy_version": policy.policy_version,
                "digest": policy.digest,
                "reason": reason,
            }
        )

    def rollback(self, version: str | None = None, *, reason: str = "rollback") -> AdjudicationPolicy:
        """Roll back to an explicit version or the previous activated version.

        With no explicit version the activation journal is scanned for the most
        recent earlier ``activate`` target different from the current pointer;
        otherwise the highest-sequence registered version below the current one
        is selected.
        """
        with self._lock:
            current = self.read_active_pointer().get("active_version") if self._active_path.is_file() else None
            target = version
            if target is None:
                target = self._previous_activated_version(current)
            if target is None:
                infos = self.list_versions()
                current_seq = next((i.policy_sequence for i in infos if i.policy_version == current), 0)
                candidates = [i for i in infos if i.policy_sequence < current_seq]
                if not candidates:
                    raise PolicyVersionNotFound(f"No earlier policy version to roll back to (current={current})")
                target = candidates[-1].policy_version
            policy = self._read_version(target)
            self._activate_locked(policy, reason=f"{reason}:from={current}")
            self._append_log(
                {
                    "action": "rollback",
                    "policy_version": target,
                    "digest": policy.digest,
                    "from_version": current,
                    "reason": reason,
                }
            )
            return policy

    def _previous_activated_version(self, current: str | None) -> str | None:
        if not self._log_path.is_file():
            return None
        previous: str | None = None
        try:
            lines = self._log_path.read_text(encoding="utf-8").splitlines()
        except OSError:
            return None
        for line in lines:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            if entry.get("action") in {"activate", "seed"}:
                ver = entry.get("policy_version")
                if ver and ver != current:
                    previous = str(ver)
        return previous

    def activation_log(self, limit: int = 100) -> list[dict[str, Any]]:
        if not self._log_path.is_file():
            return []
        entries: list[dict[str, Any]] = []
        for line in self._log_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                try:
                    entries.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        return entries[-max(1, int(limit)) :]

    def policy_fingerprint(self, policy: AdjudicationPolicy | None = None) -> dict[str, str]:
        active = policy or self.load_active()
        return {"policy_version": active.policy_version, "policy_digest": active.digest}
