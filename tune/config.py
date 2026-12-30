import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MIB = 1024**2
MAX_FILE = 8 * MIB
MAX_IMAGE = 5 * MIB
MAX_DATASET = 80 * MIB
MAX_UPLOADS = 201
MAX_ARTIFACT_FILE = 768 * MIB
MAX_ARTIFACT = 1100 * MIB
MAX_PROJECT_STORAGE = 4096 * MIB
MAX_ACCOUNT_STORAGE = 8192 * MIB
MAX_JOBS = 20
LEASE_SECONDS = 30
RENEW_SECONDS = 10
MAX_ATTEMPTS = 3
ATTEMPT_SECONDS = 900
GPU_PREDICTION_SECONDS = 20


@dataclass(frozen=True)
class Settings:
    database_url: str = "postgresql://tune:tune@127.0.0.1:5432/tune"
    object_root: Path = ROOT / "object-store"
    base_root: Path = ROOT / ".runtime" / "bases"
    key_secret: str = ""
    cpu_token: str = ""
    gpu_token: str = ""
    serving_token: str = ""
    serving_urls: tuple[str, ...] = ()
    gpu_serving_socket: str = ""
    public_url: str = "http://127.0.0.1:5173"
    oidc_issuer: str = ""
    oidc_internal: str = ""
    oidc_client: str = "finetune"
    oidc_secret: str = ""
    dev_auth: bool = False
    neural_cpu: bool = False
    cpu_tasks: frozenset[str] = field(default_factory=frozenset)
    gpu_tasks: frozenset[str] = field(default_factory=frozenset)
    gpu_precision: str = "fp32"
    lease_seconds: int = LEASE_SECONDS
    retry_delay: int = 3
    prediction_timeout: float = 25

    @property
    def secure_cookies(self):
        return not self.dev_auth

    def check(self):
        if min(len(secret) for secret in (self.key_secret, self.cpu_token, self.gpu_token, self.serving_token)) < 24:
            raise RuntimeError("Configure independent TUNE_KEY_SECRET, TUNE_CPU_TOKEN, TUNE_GPU_TOKEN and TUNE_SERVING_TOKEN.")
        if len({self.key_secret, self.cpu_token, self.gpu_token, self.serving_token}) != 4:
            raise RuntimeError("Service tokens and the digest secret must be distinct.")
        if not self.dev_auth and (not self.oidc_issuer or not self.public_url.startswith("https://")):
            raise RuntimeError("Configure Keycloak and an HTTPS public URL, or explicitly enable local development login.")
        if self.gpu_precision not in {"fp32", "fp16"}:
            raise RuntimeError("TUNE_GPU_PRECISION must be fp32 or fp16.")

    @classmethod
    def from_env(cls):
        env = os.environ
        return cls(
            database_url=env.get("TUNE_DATABASE_URL", cls.database_url),
            object_root=Path(env.get("TUNE_OBJECT_ROOT", cls.object_root)),
            base_root=Path(env.get("TUNE_BASE_ROOT", cls.base_root)),
            key_secret=env.get("TUNE_KEY_SECRET", ""),
            cpu_token=env.get("TUNE_CPU_TOKEN", ""),
            gpu_token=env.get("TUNE_GPU_TOKEN", ""),
            serving_token=env.get("TUNE_SERVING_TOKEN", ""),
            serving_urls=tuple(url.strip().rstrip("/") for url in env.get("TUNE_SERVING_URLS", "").split(",") if url.strip()),
            gpu_serving_socket=env.get("TUNE_GPU_SERVING_SOCKET", ""),
            public_url=env.get("TUNE_PUBLIC_URL", cls.public_url).rstrip("/"),
            oidc_issuer=env.get("TUNE_OIDC_ISSUER", "").rstrip("/"),
            oidc_internal=env.get("TUNE_OIDC_INTERNAL", "").rstrip("/"),
            oidc_client=env.get("TUNE_OIDC_CLIENT", cls.oidc_client),
            oidc_secret=env.get("TUNE_OIDC_SECRET", ""),
            dev_auth=env.get("TUNE_DEV_AUTH") == "1",
            neural_cpu=env.get("TUNE_NEURAL_CPU") == "1",
            cpu_tasks=frozenset(value.strip() for value in env.get("TUNE_CPU_TASKS", "").split(",") if value.strip()),
            gpu_tasks=frozenset(value.strip() for value in env.get("TUNE_GPU_TASKS", "").split(",") if value.strip()),
            gpu_precision=env.get("TUNE_GPU_PRECISION", "fp32"),
        )
