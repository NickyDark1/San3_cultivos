"""Almacenamiento: carpeta local o bucket de Cloud Storage con la misma interfaz.

URI:
  /data/historial             -> carpeta local
  gs://mi-bucket/history/dev  -> bucket (usa las credenciales del entorno: Cloud Run, Cloud Build,
                                 GitHub Actions autenticado o `gcloud auth application-default login`)
"""
from __future__ import annotations

import os
import random
import time
import uuid
from pathlib import Path


class LocalStorage:
    persistent_hint = None  # se decide con is_persistent()

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _p(self, key: str) -> Path:
        p = (self.root / key).resolve()
        if self.root.resolve() not in p.parents and p != self.root.resolve():
            raise KeyError(key)  # evita salir de la raíz con ../
        return p

    def put(self, key: str, data: bytes, content_type: str = "application/octet-stream") -> None:
        p = self._p(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)

    def get(self, key: str) -> bytes:
        p = self._p(key)
        if not p.is_file():
            raise KeyError(key)
        return p.read_bytes()

    def list(self, prefix: str = "") -> list[str]:
        base = self._p(prefix) if prefix else self.root
        if not base.exists():
            return []
        return [str(p.relative_to(self.root)).replace("\\", "/") for p in base.rglob("*") if p.is_file()]

    def delete_prefix(self, prefix: str) -> int:
        keys = self.list(prefix)
        for k in keys:
            self._p(k).unlink(missing_ok=True)
        d = self._p(prefix)
        if d.is_dir():
            for sub in sorted(d.rglob("*"), reverse=True):
                if sub.is_dir():
                    sub.rmdir()
            d.rmdir()
        return len(keys)

    def append_line(self, key: str, line: str) -> None:
        p = self._p(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "a", encoding="utf-8") as f:
            f.write(line.rstrip("\n") + "\n")

    def is_persistent(self) -> bool:
        if os.getenv("SAM3_HISTORY_PERSISTENT") == "1":
            return True
        # punto de montaje (volumen Docker) => sobrevive a reinicios del contenedor
        for p in [self.root, *self.root.parents]:
            if os.path.ismount(p):
                return str(p) != p.anchor
        return False

    def describe(self) -> str:
        return str(self.root)


class GCSStorage:
    def __init__(self, bucket: str, prefix: str = ""):
        from google.cloud import storage  # import diferido: solo si se usa un bucket

        self.client = storage.Client()
        self.bucket = self.client.bucket(bucket)
        self.prefix = prefix.strip("/")

    def _k(self, key: str) -> str:
        if ".." in key.split("/"):
            raise KeyError(key)
        return f"{self.prefix}/{key}" if self.prefix else key

    def put(self, key: str, data: bytes, content_type: str = "application/octet-stream") -> None:
        self.bucket.blob(self._k(key)).upload_from_string(data, content_type=content_type)

    def get(self, key: str) -> bytes:
        from google.api_core.exceptions import NotFound

        try:
            return self.bucket.blob(self._k(key)).download_as_bytes()
        except NotFound:
            raise KeyError(key)

    def list(self, prefix: str = "") -> list[str]:
        full = self._k(prefix) if prefix else (self.prefix + "/" if self.prefix else "")
        cut = len(self.prefix) + 1 if self.prefix else 0
        return [b.name[cut:] for b in self.client.list_blobs(self.bucket, prefix=full)]

    def delete_prefix(self, prefix: str) -> int:
        blobs = list(self.client.list_blobs(self.bucket, prefix=self._k(prefix.rstrip("/") + "/")))
        for b in blobs:
            b.delete()
        return len(blobs)

    def append_line(self, key: str, line: str) -> None:
        """Añade una línea a un objeto de texto.

        Los objetos de GCS son inmutables: se sube la línea como objeto temporal y se concatena
        con `compose` usando una precondición de generación (si otra petición escribió a la vez,
        se reintenta). Así varias instancias pueden escribir en el mismo archivo sin perder líneas.
        """
        from google.api_core.exceptions import NotFound, PreconditionFailed

        data = (line.rstrip("\n") + "\n").encode("utf-8")
        name = self._k(key)
        dest = self.bucket.blob(name)
        tmp = self.bucket.blob(f"{name}.part-{uuid.uuid4().hex}")
        tmp.upload_from_string(data, content_type="text/plain; charset=utf-8")
        try:
            for attempt in range(8):
                try:
                    dest.reload()
                except NotFound:
                    try:  # primera línea: crear el archivo solo si sigue sin existir
                        dest.upload_from_string(data, content_type="text/plain; charset=utf-8", if_generation_match=0)
                        return
                    except PreconditionFailed:
                        continue
                try:
                    dest.content_type = "text/plain; charset=utf-8"
                    dest.compose([dest, tmp], if_generation_match=dest.generation)
                    return
                except PreconditionFailed:
                    time.sleep(0.05 * (2 ** attempt) * random.random())
            raise RuntimeError(f"No se pudo añadir la línea a gs://{self.bucket.name}/{name}")
        finally:
            try:
                tmp.delete()
            except NotFound:
                pass

    def is_persistent(self) -> bool:
        return True

    def describe(self) -> str:
        return f"gs://{self.bucket.name}/{self.prefix}"


def from_uri(uri: str):
    if uri.startswith("gs://"):
        bucket, _, prefix = uri[5:].partition("/")
        return GCSStorage(bucket, prefix)
    return LocalStorage(uri)
