"""Identity of model weights, tokenizer and generation configuration."""
import hashlib
import json
from pathlib import Path

def checkpoint_identity(model):
    root = Path(model)
    fixed = {"config.json", "generation_config.json", "tokenizer.json",
             "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja",
             "vocab.json", "merges.txt", "tokenizer.model",
             "model.safetensors.index.json", "pytorch_model.bin.index.json"}
    files = sorted(p for p in root.iterdir() if p.is_file() and
                   (p.name in fixed or p.suffix == ".safetensors" or
                    p.name.startswith("pytorch_model") and p.suffix == ".bin"))
    if not (root/"config.json").is_file() or not any(p.suffix in {".safetensors", ".bin"} for p in files):
        raise ValueError("checkpoint must contain full model config and weights")
    hashes = {}
    for p in files:
        digest = hashlib.sha256()
        with p.open("rb") as handle:
            for chunk in iter(lambda: handle.read(8*1024*1024), b""):
                digest.update(chunk)
        hashes[p.name] = digest.hexdigest()
    digest = hashlib.sha256(json.dumps(hashes, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return {"checkpoint_sha256": digest, "files": hashes}
