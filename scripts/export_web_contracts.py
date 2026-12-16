"""Export the running API's OpenAPI, without opening the real user datastore."""
import json
import tempfile
from pathlib import Path
from src.web.app import create_app

ROOT = Path(__file__).resolve().parents[1]


def main():
    with tempfile.TemporaryDirectory(prefix="immunorisk-contracts-") as runtime:
        document = create_app(runtime=runtime, users_file=Path(runtime) / "users.json").openapi()
    target = ROOT / "docs" / "frontend" / "api.openapi.json"
    target.write_text(json.dumps(document, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(f"Exported {len(document['paths'])} paths to docs/frontend/api.openapi.json")


if __name__ == "__main__":
    main()
