"""Memory service node — SQLite + sqlite-vec + local ONNX embedder.

Two persistent stores, both inside a single SQLite file at
``$HOMEBOT_MEMORY_DB`` (default ``~/.local/share/homebot/memory.db``):

  - facts        canonical key/value pairs. Small, hand-curated by the
                 extractor pass (task #5). Always injected into the
                 system prompt verbatim.
  - episodes     every (user_text, reply_text) turn, embedded into a
                 sqlite-vec virtual table for top-k nearest-neighbour
                 retrieval. On each new user query we embed it and
                 return the top-k closest episodes alongside all facts,
                 letting voice_node enrich the system prompt with
                 "last time you asked about X you said Y."

The embedder is fastembed running BAAI/bge-small-en-v1.5 (384-dim) on
CPU by default — embeddings are cheap (~30 ms on this Jetson) and we
don't want to fight Parakeet for VRAM. Override via the `providers`
parameter if you want CUDA.

Topics
------
/memory/retrieve_request  (std_msgs/String, JSON)
    {"id": "...", "query": "...", "k": 5}
/memory/retrieve_response (std_msgs/String, JSON)
    {"id": "...", "ok": true,
     "facts":    [{"key": "...", "value": "..."}, ...],
     "episodes": [{"user_text": "...", "reply_text": "...",
                   "created_at": float, "distance": float}, ...]}
    or {"id": "...", "ok": false, "error": "..."}

/memory/store             (std_msgs/String, JSON)  fire-and-forget
    {"user_text": "...", "reply_text": "...", "route": "llm"|"vision"}

/memory/facts/upsert      (std_msgs/String, JSON)  fire-and-forget
    {"key": "...", "value": "...", "source_text": "..."}

/memory/facts/forget      (std_msgs/String, JSON)  fire-and-forget
    {"key": "..."}
"""

from __future__ import annotations

import base64
import json
import os
import re
import sqlite3
import threading
import time
import urllib.error
import urllib.request
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import rclpy
import sqlite_vec
from fastembed import TextEmbedding
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from std_msgs.msg import String

from .identity import FaceEmbedder, VoiceEmbedder, cosine

# Extractor prompt — kept tight so Gemini-Flash and Qwen-3B both produce
# parseable JSON. Examples cover the "do remember" and "don't bother"
# cases we've seen so far.
_EXTRACTOR_SYSTEM = (
    "You read a single turn between a user and their home robot and "
    "identify durable, personal facts about the user that should be "
    "remembered across future conversations. Output ONLY a JSON array, "
    "no markdown, no commentary. Empty array if nothing durable.\n"
    "\n"
    "DO remember: names, preferences, relationships, possessions, "
    "recurring routines, places they live or go often.\n"
    "DON'T remember: time-of-day queries, ephemeral states (\"I'm "
    "tired\"), things the user asked the robot to do, things about the "
    "robot itself, the current time/date.\n"
    "\n"
    "Each item: {\"key\": \"snake_case_id\", \"value\": \"natural-"
    "language statement starting with 'The user'\"}.\n"
    "Keep keys stable so future updates overwrite the same key "
    "(prefer user_name, user_coffee_preference, etc).\n"
    "\n"
    "Examples:\n"
    "User: \"My name is James.\" Robot: \"Nice to meet you, James.\"\n"
    "-> [{\"key\":\"user_name\",\"value\":\"The user's name is James.\"}]\n"
    "\n"
    "User: \"What time is it?\" Robot: \"It's 2:27 PM.\"\n"
    "-> []\n"
    "\n"
    "User: \"I like my coffee black.\" Robot: \"Got it.\"\n"
    "-> [{\"key\":\"user_coffee_preference\",\"value\":\"The user "
    "takes their coffee black.\"}]\n"
)


SCHEMA = [
    """
    CREATE TABLE IF NOT EXISTS facts (
        id          INTEGER PRIMARY KEY AUTOINCREMENT,
        key         TEXT NOT NULL UNIQUE,
        value       TEXT NOT NULL,
        source_text TEXT,
        created_at  REAL NOT NULL,
        updated_at  REAL NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS episodes (
        id         INTEGER PRIMARY KEY AUTOINCREMENT,
        user_text  TEXT NOT NULL,
        reply_text TEXT,
        route      TEXT,
        speaker_id INTEGER,
        created_at REAL NOT NULL
    )
    """,
    # sqlite-vec virtual table. rowid is kept in lockstep with episodes.id
    # by passing rowid=episodes.lastrowid when we insert the embedding.
    """
    CREATE VIRTUAL TABLE IF NOT EXISTS vec_episodes USING vec0(
        embedding FLOAT[{dim}]
    )
    """,
    # Identity layer ----------------------------------------------------
    """
    CREATE TABLE IF NOT EXISTS people (
        id         INTEGER PRIMARY KEY AUTOINCREMENT,
        name       TEXT NOT NULL UNIQUE,
        notes      TEXT,
        created_at REAL NOT NULL,
        updated_at REAL NOT NULL
    )
    """,
    # One row per stored face embedding. A person may have many — angles,
    # lighting — match takes the best across rows then groups by person.
    """
    CREATE TABLE IF NOT EXISTS face_embeddings (
        id             INTEGER PRIMARY KEY AUTOINCREMENT,
        person_id      INTEGER NOT NULL REFERENCES people(id) ON DELETE CASCADE,
        source_episode INTEGER,
        created_at     REAL NOT NULL
    )
    """,
    """
    CREATE VIRTUAL TABLE IF NOT EXISTS vec_faces USING vec0(
        embedding FLOAT[{face_dim}]
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS voice_embeddings (
        id             INTEGER PRIMARY KEY AUTOINCREMENT,
        person_id      INTEGER NOT NULL REFERENCES people(id) ON DELETE CASCADE,
        source_episode INTEGER,
        created_at     REAL NOT NULL
    )
    """,
    """
    CREATE VIRTUAL TABLE IF NOT EXISTS vec_voices USING vec0(
        embedding FLOAT[{voice_dim}]
    )
    """,
]


# Strict introduction patterns for passive enrollment. Both require the
# name to be Title-cased so Parakeet's PnC keeps "I'm tired" from being
# read as someone called Tired. Looser patterns ("I'm X") were rejected
# because the false-positive rate at family scale is unacceptable.
_INTRO_RE = re.compile(
    r"(?:[Mm]y name is|[Tt]his is)\s+([A-Z][a-zA-Z]{1,20})\b"
)


def _has_column(con: sqlite3.Connection, table: str, column: str) -> bool:
    """sqlite ALTER TABLE doesn't support IF NOT EXISTS for columns, so
    introspect pragma_table_info instead. Used by the speaker_id
    migration for databases that pre-date identity support."""
    rows = con.execute(f"PRAGMA table_info({table})").fetchall()
    return any(r[1] == column for r in rows)


class MemoryServiceNode(Node):
    def __init__(self) -> None:
        super().__init__("memory_service_node")

        default_db = os.path.expanduser("~/.local/share/homebot/memory.db")
        self.declare_parameter("db_path", os.environ.get("HOMEBOT_MEMORY_DB", default_db))
        self.declare_parameter("embedding_model", "BAAI/bge-small-en-v1.5")
        self.declare_parameter("embedding_dim", 384)
        # CPU by default — see module docstring.
        self.declare_parameter(
            "embedder_providers",
            ["CPUExecutionProvider"],
        )
        # fastembed defaults its cache to /tmp/fastembed_cache, which the
        # OS wipes on reboot — meaning a re-download every cold start.
        # Stash it under ~/.cache so it persists.
        self.declare_parameter(
            "embedder_cache_dir",
            os.path.expanduser("~/.cache/fastembed"),
        )
        # How many episodes to consider per retrieval. 5 is enough for a
        # household robot; bumping past 10 starts to drown the system
        # prompt in irrelevant history.
        self.declare_parameter("retrieve_k_default", 5)
        # Drop episodes whose cosine distance is above this — they are
        # not actually similar to the query and just add noise.
        self.declare_parameter("retrieve_max_distance", 1.2)

        # Identity layer. Face + voice embedders run locally on the
        # Jetson; cosine match against enrolled persons tags each stored
        # episode with a speaker_id. No raw audio or face crops leave
        # the device — only 192- to 512-d float vectors.
        self.declare_parameter("enable_identity", True)
        self.declare_parameter(
            "face_model_path",
            os.path.expanduser("~/models/insightface/w600k_r50.onnx"),
        )
        self.declare_parameter(
            "voice_model_path",
            os.path.expanduser("~/models/wespeaker/voxceleb_ECAPA512_LM.onnx"),
        )
        # GPU for both — embedders are tiny and we have a free GPU now
        # that Ollama isn't on the critical path.
        self.declare_parameter(
            "identity_providers",
            ["CUDAExecutionProvider", "CPUExecutionProvider"],
        )
        # Cosine threshold above which a candidate is treated as a match
        # rather than a new person. ArcFace cosines are typically ~0.6+
        # for same-identity, < 0.4 for different. Voice ECAPA is similar.
        # Face is the noisier modality (lighting, angle, partial frame),
        # so its individual threshold is lower. The real defence against
        # false positives is the agreement requirement in
        # _match_speaker — both modalities must point to the same
        # person, so a noisy face match is acceptable when the voice
        # corroborates it strongly.
        self.declare_parameter("face_match_threshold", 0.40)
        self.declare_parameter("voice_match_threshold", 0.55)
        # Max embeddings stored per person per modality. Bounded so we
        # don't grow forever — old ones get pruned (LRU by created_at).
        self.declare_parameter("max_embeddings_per_person", 8)

        # Surprise-memory extractor. After each stored episode we ask an
        # LLM to look at the turn and pull out durable facts about the
        # user. Runs in a worker thread so it never blocks the next user
        # turn. Gemini primary (reliable JSON), local Ollama as fallback.
        self.declare_parameter("enable_extractor", True)
        self.declare_parameter("extractor_primary", "gemini")  # or "ollama"
        self.declare_parameter("extractor_gemini_model", "gemini-2.5-flash")
        self.declare_parameter("extractor_ollama_url", "http://127.0.0.1:11434/api/generate")
        self.declare_parameter("extractor_ollama_model", "qwen2.5:3b")
        self.declare_parameter("extractor_ollama_timeout_s", 30.0)
        # Don't run the extractor for these routes — vision turns rarely
        # contain durable facts about the user, just descriptions.
        self.declare_parameter("extractor_skip_routes", ["vision"])
        # Cap how many facts a single turn can produce. Protects against
        # the model hallucinating a whole biography from one sentence.
        self.declare_parameter("extractor_max_per_turn", 3)

        gp = self.get_parameter
        self._db_path: str = gp("db_path").value
        self._model_name: str = gp("embedding_model").value
        self._dim: int = int(gp("embedding_dim").value)
        self._providers: list[str] = list(gp("embedder_providers").value)
        self._cache_dir: str = gp("embedder_cache_dir").value
        self._default_k: int = int(gp("retrieve_k_default").value)
        self._max_distance: float = float(gp("retrieve_max_distance").value)
        Path(self._cache_dir).mkdir(parents=True, exist_ok=True)

        self._enable_identity: bool = bool(gp("enable_identity").value)
        self._face_model_path: str = gp("face_model_path").value
        self._voice_model_path: str = gp("voice_model_path").value
        self._identity_providers: list[str] = list(gp("identity_providers").value)
        self._face_match_threshold: float = float(gp("face_match_threshold").value)
        self._voice_match_threshold: float = float(gp("voice_match_threshold").value)
        self._max_emb_per_person: int = int(gp("max_embeddings_per_person").value)

        # Lazy-init the embedders only if identity is enabled — they cost
        # ~25 MB (voice) + ~167 MB (face) and we don't want to load them
        # for an identity-off deployment.
        self._face_embedder: Optional[FaceEmbedder] = None
        self._voice_embedder: Optional[VoiceEmbedder] = None
        if self._enable_identity:
            try:
                self._face_embedder = FaceEmbedder(
                    self._face_model_path, providers=self._identity_providers
                )
                self.get_logger().info(
                    f"face embedder loaded: dim={self._face_embedder.dim}"
                )
            except Exception as e:
                self.get_logger().warn(f"face embedder failed to load: {e}")
            try:
                self._voice_embedder = VoiceEmbedder(
                    self._voice_model_path, providers=self._identity_providers
                )
                self.get_logger().info(
                    f"voice embedder loaded: dim={self._voice_embedder.dim}"
                )
            except Exception as e:
                self.get_logger().warn(f"voice embedder failed to load: {e}")

        self._enable_extractor: bool = bool(gp("enable_extractor").value)
        self._extractor_primary: str = gp("extractor_primary").value
        self._extractor_gemini_model: str = gp("extractor_gemini_model").value
        self._extractor_ollama_url: str = gp("extractor_ollama_url").value
        self._extractor_ollama_model: str = gp("extractor_ollama_model").value
        self._extractor_ollama_timeout: float = float(
            gp("extractor_ollama_timeout_s").value
        )
        self._extractor_skip_routes: set[str] = set(
            gp("extractor_skip_routes").value
        )
        self._extractor_max_per_turn: int = int(gp("extractor_max_per_turn").value)
        self._extractor_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="extractor"
        )
        self._gemini_client = None  # lazy

        Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._db_lock = threading.Lock()
        # Face / voice embedding dims — used to size the sqlite-vec
        # virtual tables. Default to typical values even when identity
        # is disabled so the schema is consistent across runs.
        face_dim = self._face_embedder.dim if self._face_embedder else 512
        voice_dim = self._voice_embedder.dim if self._voice_embedder else 192
        self._db = self._open_db(self._db_path, self._dim, face_dim, voice_dim)
        self.get_logger().info(f"db: {self._db_path}")

        self.get_logger().info(
            f"loading embedder {self._model_name} (providers={self._providers})"
        )
        t0 = time.monotonic()
        self._embedder = TextEmbedding(
            model_name=self._model_name,
            providers=self._providers,
            cache_dir=self._cache_dir,
        )
        # Warmup so the first user-facing retrieve isn't cold.
        try:
            _ = self._embed_one("hello")
        except Exception as e:
            self.get_logger().warn(f"embedder warmup failed: {e}")
        load_ms = int((time.monotonic() - t0) * 1000)
        self.get_logger().info(f"embedder ready in {load_ms} ms")

        # Subscriptions / publishers.
        self._retrieve_pub = self.create_publisher(
            String, "/memory/retrieve_response", 10
        )
        self.create_subscription(
            String, "/memory/retrieve_request", self._on_retrieve, 10
        )
        self.create_subscription(String, "/memory/store", self._on_store, 10)
        self.create_subscription(
            String, "/memory/facts/upsert", self._on_facts_upsert, 10
        )
        self.create_subscription(
            String, "/memory/facts/forget", self._on_facts_forget, 10
        )

        # Log current store size so we can see at startup how much we know.
        with self._db_lock:
            n_facts = self._db.execute("SELECT COUNT(*) FROM facts").fetchone()[0]
            n_ep = self._db.execute("SELECT COUNT(*) FROM episodes").fetchone()[0]
        self.get_logger().info(
            f"memory_service_node ready: {n_facts} facts, {n_ep} episodes"
        )

    # ---------- db setup ----------

    @staticmethod
    def _open_db(
        path: str, dim: int, face_dim: int, voice_dim: int
    ) -> sqlite3.Connection:
        con = sqlite3.connect(path, check_same_thread=False)
        con.enable_load_extension(True)
        sqlite_vec.load(con)
        con.enable_load_extension(False)
        con.row_factory = sqlite3.Row
        for stmt in SCHEMA:
            con.execute(stmt.format(dim=dim, face_dim=face_dim, voice_dim=voice_dim))
        # Migration: speaker_id on episodes for DBs that pre-date identity.
        if not _has_column(con, "episodes", "speaker_id"):
            con.execute("ALTER TABLE episodes ADD COLUMN speaker_id INTEGER")
        con.commit()
        return con

    # ---------- embedding ----------

    def _embed_one(self, text: str) -> np.ndarray:
        # fastembed yields generators of numpy arrays; we want one float32
        # vector of the configured dim.
        vec = next(iter(self._embedder.embed([text])))
        if vec.dtype != np.float32:
            vec = vec.astype(np.float32)
        if vec.shape[0] != self._dim:
            raise RuntimeError(
                f"embedder returned dim={vec.shape[0]}, expected {self._dim} "
                f"(model_name vs embedding_dim mismatch?)"
            )
        return vec

    # ---------- ROS callbacks ----------

    def _on_retrieve(self, msg: String) -> None:
        try:
            req = json.loads(msg.data)
            req_id = req.get("id", "")
            query = req["query"]
            k = int(req.get("k", self._default_k))
        except (json.JSONDecodeError, KeyError, ValueError, TypeError) as e:
            return self._publish_retrieve_error("", f"bad request: {e}")

        try:
            vec = self._embed_one(query)
            facts = self._fetch_all_facts()
            episodes = self._search_episodes(vec, k)
        except Exception as e:
            return self._publish_retrieve_error(req_id, f"retrieve failed: {e}")

        self._publish(
            self._retrieve_pub,
            {
                "id": req_id,
                "ok": True,
                "facts": facts,
                "episodes": episodes,
            },
        )

    def _on_store(self, msg: String) -> None:
        try:
            req = json.loads(msg.data)
            user_text = req["user_text"]
            reply_text = req.get("reply_text", "")
            route = req.get("route", "llm")
            # Optional identity artifacts — voice_node sends these when
            # the face tracker has a recent crop and an STT WAV is on
            # disk. Missing fields just mean "no identity match this turn".
            face_jpg_b64 = req.get("face_jpeg_b64")
            audio_path = req.get("audio_path")
        except (json.JSONDecodeError, KeyError, TypeError) as e:
            self.get_logger().warn(f"store: bad request: {e}")
            return

        try:
            # We embed the user_text alone — that's what future queries
            # will be matched against. Storing the reply separately keeps
            # both retrievable but doesn't dilute the embedding.
            vec = self._embed_one(user_text)
        except Exception as e:
            self.get_logger().warn(f"store: embed failed: {e}")
            return

        # Identity match: best person from face + voice independently,
        # tie-break by max cosine. Cheap (single embed + sqlite-vec NN).
        face_emb = self._embed_face_jpg(face_jpg_b64) if face_jpg_b64 else None
        voice_emb = self._embed_voice_wav(audio_path) if audio_path else None
        speaker_id = self._match_speaker(face_emb, voice_emb)

        try:
            now = time.time()
            with self._db_lock:
                cur = self._db.execute(
                    "INSERT INTO episodes (user_text, reply_text, route, speaker_id, created_at) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (user_text, reply_text, route, speaker_id, now),
                )
                rowid = cur.lastrowid
                self._db.execute(
                    "INSERT INTO vec_episodes (rowid, embedding) VALUES (?, ?)",
                    (rowid, sqlite_vec.serialize_float32(vec)),
                )
                # When the speaker is known, opportunistically stash the
                # fresh embeddings against that person — robustifies the
                # next match against lighting / tone variation. Cap per
                # person via max_emb_per_person.
                if speaker_id is not None:
                    if face_emb is not None:
                        self._add_person_embedding(
                            "face_embeddings", "vec_faces",
                            speaker_id, face_emb, rowid,
                        )
                    if voice_emb is not None:
                        self._add_person_embedding(
                            "voice_embeddings", "vec_voices",
                            speaker_id, voice_emb, rowid,
                        )
                self._db.commit()
            spk_label = f"#{speaker_id}" if speaker_id else "unknown"
            self.get_logger().info(
                f"stored episode #{rowid} ({route}) speaker={spk_label}"
            )
        except Exception as e:
            self.get_logger().warn(f"store: db insert failed: {e}")
            return

        # Authoritative introduction: a user saying "My name is X" or
        # "This is Y" overrides any face/voice match. The intro is a
        # clear signal — wrong matches (different people with similar
        # faces) get corrected here, and re-introducing a known person
        # just strengthens their stored embeddings.
        if face_emb is not None or voice_emb is not None:
            m = _INTRO_RE.search(user_text)
            if m:
                name = m.group(1)
                try:
                    pid = self.enroll_person(name, face_emb, voice_emb)
                    if speaker_id is not None and pid != speaker_id:
                        self.get_logger().info(
                            f"identity: intro '{name}' overrides matched "
                            f"speaker #{speaker_id} → #{pid}"
                        )
                    with self._db_lock:
                        self._db.execute(
                            "UPDATE episodes SET speaker_id = ? WHERE id = ?",
                            (pid, rowid),
                        )
                        self._db.commit()
                    self.get_logger().info(
                        f"enrolled '{name}' from episode #{rowid}"
                    )
                except Exception as e:
                    self.get_logger().warn(f"intro enroll failed: {e}")

        # Fire-and-forget extractor. Returns immediately; the worker
        # thread does the LLM call + upsert without blocking the
        # subscription callback (and therefore the next user turn).
        if self._enable_extractor and route not in self._extractor_skip_routes:
            self._extractor_executor.submit(
                self._extract_facts_async, user_text, reply_text, route
            )

    def _on_facts_upsert(self, msg: String) -> None:
        try:
            req = json.loads(msg.data)
            key = req["key"].strip()
            value = req["value"].strip()
            source_text = req.get("source_text")
        except (json.JSONDecodeError, KeyError, AttributeError, TypeError) as e:
            self.get_logger().warn(f"facts/upsert: bad request: {e}")
            return
        if not key or not value:
            self.get_logger().warn("facts/upsert: empty key or value")
            return

        try:
            now = time.time()
            with self._db_lock:
                self._db.execute(
                    """
                    INSERT INTO facts (key, value, source_text, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(key) DO UPDATE SET
                        value=excluded.value,
                        source_text=excluded.source_text,
                        updated_at=excluded.updated_at
                    """,
                    (key, value, source_text, now, now),
                )
                self._db.commit()
            self.get_logger().info(f"fact: {key} = {value!r}")
        except Exception as e:
            self.get_logger().warn(f"facts/upsert: db write failed: {e}")

    def _on_facts_forget(self, msg: String) -> None:
        try:
            req = json.loads(msg.data)
            key = req["key"].strip()
        except (json.JSONDecodeError, KeyError, AttributeError, TypeError) as e:
            self.get_logger().warn(f"facts/forget: bad request: {e}")
            return
        try:
            with self._db_lock:
                cur = self._db.execute("DELETE FROM facts WHERE key = ?", (key,))
                self._db.commit()
            self.get_logger().info(f"forgot: {key} (rows={cur.rowcount})")
        except Exception as e:
            self.get_logger().warn(f"facts/forget: db delete failed: {e}")

    # ---------- extractor ----------

    def _extract_facts_async(
        self, user_text: str, reply_text: str, route: str
    ) -> None:
        """Worker-thread entry point: ask an LLM to pull durable facts
        out of this turn, then upsert any results."""
        prompt = (
            f"User said: \"{user_text}\"\n"
            f"Robot replied: \"{reply_text}\"\n\n"
            "Output:"
        )
        # Try primary backend first, fall back to the other on any error.
        order = (
            ["gemini", "ollama"]
            if self._extractor_primary == "gemini"
            else ["ollama", "gemini"]
        )
        raw: Optional[str] = None
        for backend in order:
            try:
                if backend == "gemini":
                    raw = self._call_gemini_extractor(prompt)
                else:
                    raw = self._call_ollama_extractor(prompt)
                if raw is not None:
                    break
            except Exception as e:
                self.get_logger().warn(f"extractor {backend} failed: {e}")
                continue
        if raw is None:
            return

        items = self._parse_extractor_output(raw)
        if not items:
            return
        for item in items[: self._extractor_max_per_turn]:
            key = (item.get("key") or "").strip()
            value = (item.get("value") or "").strip()
            if not key or not value:
                continue
            self._upsert_fact_internal(key, value, user_text)

    def _ensure_gemini_client(self) -> Optional[str]:
        if self._gemini_client is not None:
            return None
        if not os.environ.get("GEMINI_API_KEY"):
            return "GEMINI_API_KEY not set"
        try:
            from google import genai

            self._gemini_client = genai.Client()
            return None
        except Exception as e:
            return f"gemini client init failed: {e}"

    def _call_gemini_extractor(self, prompt: str) -> Optional[str]:
        err = self._ensure_gemini_client()
        if err:
            raise RuntimeError(err)
        from google.genai import types

        resp = self._gemini_client.models.generate_content(
            model=self._extractor_gemini_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=_EXTRACTOR_SYSTEM,
                response_mime_type="application/json",
            ),
        )
        return getattr(resp, "text", None) or ""

    def _call_ollama_extractor(self, prompt: str) -> Optional[str]:
        # keep_alive=0 — extractor is offline-only fallback, do NOT pin
        # the model in VRAM between calls (the OOM-killed-STT incident
        # this whole architecture was redesigned around).
        body = json.dumps(
            {
                "model": self._extractor_ollama_model,
                "prompt": prompt,
                "system": _EXTRACTOR_SYSTEM,
                "format": "json",
                "stream": False,
                "keep_alive": 0,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            self._extractor_ollama_url,
            data=body,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(
            req, timeout=self._extractor_ollama_timeout
        ) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data.get("response") or ""

    def _parse_extractor_output(self, raw: str) -> list[dict]:
        """The extractor is prompted for a JSON array but small models
        occasionally wrap it in prose or markdown. Strip fences and
        salvage what we can; on parse failure, log and drop."""
        text = raw.strip()
        if text.startswith("```"):
            # ``` or ```json fence
            text = text.split("\n", 1)[-1] if "\n" in text else ""
            if text.endswith("```"):
                text = text.rsplit("```", 1)[0]
            text = text.strip()
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as e:
            self.get_logger().warn(
                f"extractor: unparseable output: {e}; raw={raw[:200]!r}"
            )
            return []
        # Accept both [{...}, ...] and {"facts": [...]} shapes.
        if isinstance(parsed, dict):
            for k in ("facts", "items", "result", "results"):
                if isinstance(parsed.get(k), list):
                    parsed = parsed[k]
                    break
            else:
                return []
        if not isinstance(parsed, list):
            return []
        return [item for item in parsed if isinstance(item, dict)]

    def _upsert_fact_internal(
        self, key: str, value: str, source_text: Optional[str]
    ) -> None:
        """Direct upsert from the extractor worker. Mirrors _on_facts_upsert
        but skips the JSON parse + log step."""
        try:
            now = time.time()
            with self._db_lock:
                self._db.execute(
                    """
                    INSERT INTO facts (key, value, source_text, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(key) DO UPDATE SET
                        value=excluded.value,
                        source_text=excluded.source_text,
                        updated_at=excluded.updated_at
                    """,
                    (key, value, source_text, now, now),
                )
                self._db.commit()
            self.get_logger().info(f"extracted fact: {key} = {value!r}")
        except Exception as e:
            self.get_logger().warn(f"extractor: upsert failed: {e}")

    # ---------- identity ----------

    def _embed_face_jpg(self, b64: Optional[str]) -> Optional[np.ndarray]:
        """Decode a base64 JPG face crop and return its 512-d embedding."""
        if not b64 or self._face_embedder is None:
            return None
        try:
            jpg = base64.b64decode(b64)
            arr = np.frombuffer(jpg, dtype=np.uint8)
            bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if bgr is None or bgr.size == 0:
                return None
            return self._face_embedder.embed_bgr(bgr)
        except Exception as e:
            self.get_logger().warn(f"identity: face embed failed: {e}")
            return None

    def _embed_voice_wav(self, path: Optional[str]) -> Optional[np.ndarray]:
        """Read a 16 kHz mono WAV and return its 192-d voice embedding."""
        if not path or self._voice_embedder is None or not os.path.isfile(path):
            return None
        try:
            with wave.open(path, "rb") as wf:
                if wf.getnchannels() != 1 or wf.getframerate() != 16000:
                    self.get_logger().warn(
                        f"identity: voice WAV must be 16kHz mono; got "
                        f"{wf.getframerate()} Hz / {wf.getnchannels()} ch"
                    )
                    return None
                pcm = wf.readframes(wf.getnframes())
            audio = np.frombuffer(pcm, dtype=np.int16)
            return self._voice_embedder.embed(audio)
        except Exception as e:
            self.get_logger().warn(f"identity: voice embed failed: {e}")
            return None

    def _match_speaker(
        self,
        face_emb: Optional[np.ndarray],
        voice_emb: Optional[np.ndarray],
    ) -> Optional[int]:
        """Strict identity match: BOTH modalities must be present, both
        must clear their respective thresholds, and both must agree on
        the same person. Single-modality matches are intentionally
        rejected — false positives (tagging the wrong person) are far
        worse than tagging an episode as unknown and learning later.
        Disagreement between modalities is also rejected."""
        if face_emb is None or voice_emb is None:
            return None
        face_best = self._nearest_person("vec_faces", "face_embeddings", face_emb)
        voice_best = self._nearest_person(
            "vec_voices", "voice_embeddings", voice_emb
        )
        if face_best is None or voice_best is None:
            return None
        f_cos, f_pid = face_best
        v_cos, v_pid = voice_best
        if f_pid != v_pid:
            self.get_logger().info(
                f"identity: disagreement — face says #{f_pid} (cos={f_cos:.2f}), "
                f"voice says #{v_pid} (cos={v_cos:.2f}); treating as unknown"
            )
            return None
        if (
            f_cos < self._face_match_threshold
            or v_cos < self._voice_match_threshold
        ):
            self.get_logger().info(
                f"identity: both modalities point at #{f_pid} but below "
                f"threshold (face={f_cos:.2f} ≥ {self._face_match_threshold}, "
                f"voice={v_cos:.2f} ≥ {self._voice_match_threshold}); unknown"
            )
            return None
        self.get_logger().info(
            f"identity: matched person #{f_pid} "
            f"(face={f_cos:.2f}, voice={v_cos:.2f})"
        )
        return f_pid

    def _nearest_person(
        self,
        vec_table: str,
        link_table: str,
        emb: np.ndarray,
    ) -> Optional[tuple[float, int]]:
        """Return (cosine, person_id) for the closest enrolled embedding,
        or None if no enrollments exist. Cosine on L2-normed vectors =
        1 - 0.5 * distance² for sqlite-vec's default L2."""
        blob = sqlite_vec.serialize_float32(emb)
        with self._db_lock:
            row = self._db.execute(
                f"""
                SELECT
                    v.distance      AS distance,
                    e.person_id     AS person_id
                FROM {vec_table} v
                JOIN {link_table} e ON e.id = v.rowid
                WHERE v.embedding MATCH ? AND k = 1
                ORDER BY v.distance
                LIMIT 1
                """,
                (blob,),
            ).fetchone()
        if row is None:
            return None
        # sqlite-vec default is L2; for L2-normed vectors,
        # cos = 1 - (L2² / 2). Distance returned by sqlite-vec is L2
        # squared, depending on version — we play it safe and assume
        # L2 (not squared). If wrong it's still monotonic; threshold
        # tunes against real data.
        l2 = float(row["distance"])
        cos = 1.0 - (l2 * l2) / 2.0
        return cos, int(row["person_id"])

    def _add_person_embedding(
        self,
        link_table: str,
        vec_table: str,
        person_id: int,
        emb: np.ndarray,
        source_episode: int,
    ) -> None:
        """Append a new embedding for a known person, evicting oldest if
        over the cap. Caller already holds self._db_lock."""
        now = time.time()
        cur = self._db.execute(
            f"INSERT INTO {link_table} (person_id, source_episode, created_at) "
            f"VALUES (?, ?, ?)",
            (person_id, source_episode, now),
        )
        new_id = cur.lastrowid
        self._db.execute(
            f"INSERT INTO {vec_table} (rowid, embedding) VALUES (?, ?)",
            (new_id, sqlite_vec.serialize_float32(emb)),
        )
        # Prune oldest if over the cap. Done by id so the vec table
        # stays in sync via the rowid foreign key intent.
        rows = self._db.execute(
            f"SELECT id FROM {link_table} WHERE person_id = ? "
            f"ORDER BY created_at DESC LIMIT -1 OFFSET ?",
            (person_id, self._max_emb_per_person),
        ).fetchall()
        for r in rows:
            self._db.execute(f"DELETE FROM {link_table} WHERE id = ?", (r[0],))
            self._db.execute(f"DELETE FROM {vec_table} WHERE rowid = ?", (r[0],))

    def enroll_person(
        self,
        name: str,
        face_emb: Optional[np.ndarray] = None,
        voice_emb: Optional[np.ndarray] = None,
        notes: Optional[str] = None,
    ) -> int:
        """Create a new person row (or fetch existing by name) and
        attach the given face / voice embeddings. Returns person_id.
        Called from the enrollment turn — not currently exposed as a
        ROS topic since the extractor handles it inline."""
        now = time.time()
        with self._db_lock:
            cur = self._db.execute(
                "INSERT INTO people (name, notes, created_at, updated_at) "
                "VALUES (?, ?, ?, ?) "
                "ON CONFLICT(name) DO UPDATE SET "
                "updated_at = excluded.updated_at, "
                "notes = COALESCE(excluded.notes, notes) "
                "RETURNING id",
                (name, notes, now, now),
            )
            pid = int(cur.fetchone()[0])
            if face_emb is not None:
                self._add_person_embedding(
                    "face_embeddings", "vec_faces", pid, face_emb, None
                )
            if voice_emb is not None:
                self._add_person_embedding(
                    "voice_embeddings", "vec_voices", pid, voice_emb, None
                )
            self._db.commit()
        self.get_logger().info(f"enrolled person #{pid}: {name!r}")
        return pid

    # ---------- queries ----------

    def _fetch_all_facts(self) -> list[dict]:
        with self._db_lock:
            rows = self._db.execute(
                "SELECT key, value FROM facts ORDER BY updated_at DESC"
            ).fetchall()
        return [{"key": r["key"], "value": r["value"]} for r in rows]

    def _search_episodes(self, vec: np.ndarray, k: int) -> list[dict]:
        if k <= 0:
            return []
        blob = sqlite_vec.serialize_float32(vec)
        with self._db_lock:
            rows = self._db.execute(
                """
                SELECT
                    e.user_text    AS user_text,
                    e.reply_text   AS reply_text,
                    e.created_at   AS created_at,
                    p.name         AS speaker_name,
                    v.distance     AS distance
                FROM vec_episodes v
                JOIN episodes e ON e.id = v.rowid
                LEFT JOIN people p ON p.id = e.speaker_id
                WHERE v.embedding MATCH ?
                  AND k = ?
                ORDER BY distance
                """,
                (blob, k),
            ).fetchall()
        out = []
        for r in rows:
            if r["distance"] is not None and r["distance"] > self._max_distance:
                continue
            out.append(
                {
                    "user_text": r["user_text"],
                    "reply_text": r["reply_text"],
                    "created_at": r["created_at"],
                    "speaker_name": r["speaker_name"],
                    "distance": r["distance"],
                }
            )
        return out

    # ---------- publish helpers ----------

    def _publish(self, pub, payload: dict) -> None:
        msg = String()
        msg.data = json.dumps(payload)
        pub.publish(msg)

    def _publish_retrieve_error(self, req_id: str, message: str) -> None:
        self.get_logger().warn(message)
        self._publish(
            self._retrieve_pub, {"id": req_id, "ok": False, "error": message}
        )

    def destroy_node(self) -> bool:
        try:
            # Don't wait forever on in-flight extractor calls — they can
            # be tens of seconds against Gemini, and shutdown should be
            # snappy. Workers are daemon threads via ThreadPoolExecutor's
            # default, so the process can exit even if one is mid-call.
            self._extractor_executor.shutdown(wait=False)
        except Exception:
            pass
        try:
            self._db.close()
        except Exception:
            pass
        return super().destroy_node()


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = MemoryServiceNode()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
