#!/usr/bin/env python3
"""Dependency-free participant CLI. Prints JSON only; validates HTTPS normally."""
import argparse
import json
import os
from pathlib import Path
import sys
import urllib.error
import urllib.request
import uuid


DEFAULT_SERVER = "https://hack-contest.hse-hack-club.ru"  # HACKCONTEST_PUBLIC_ORIGIN


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--server", default=os.environ.get("HACK_SERVER") or DEFAULT_SERVER,
                        help="Contest HTTPS origin (or set HACK_SERVER)")
    sub = parser.add_subparsers(dest="command", required=True)
    submit = sub.add_parser("submit")
    submit.add_argument("file", type=Path)
    submit.add_argument("--key", help="Reuse the same key when retrying an identical upload")
    sub.add_parser("status").add_argument("submission_id")
    sub.add_parser("problem").add_argument("problem_id")
    sub.add_parser("progress")
    sub.add_parser("problems")
    args = parser.parse_args()
    if not args.server:
        parser.error("Set --server or HACK_SERVER to the contest HTTPS origin.")
    if not args.server.startswith("https://"):
        parser.error("Use an https:// server URL.")
    token = os.environ.get("HACK_TOKEN")
    if not token:
        token_file = Path(os.environ.get("HACK_TOKEN_FILE", str(Path(__file__).parent / ".secrets/participant.token")))
        if token_file.exists():
            token = token_file.read_text().strip()
    if not token:
        parser.error("Set HACK_TOKEN or HACK_TOKEN_FILE.")
    headers = {"Authorization": "Bearer " + token}
    payload = None
    if args.command == "submit":
        if args.file.stat().st_size > 15 * 1024 * 1024:
            parser.error("Upload exceeds 15 MiB.")
        payload = args.file.read_bytes()
        headers.update({"Content-Type": "application/octet-stream", "X-Filename": args.file.name, "Idempotency-Key": args.key or str(uuid.uuid4())})
        path = "/submissions"
    elif args.command == "status":
        try:
            is_uuid = str(uuid.UUID(args.submission_id)) == args.submission_id.lower()
        except ValueError:
            is_uuid = False
        legacy = args.submission_id.startswith("sub_") and args.submission_id[4:].isascii() and args.submission_id[4:].isalnum()
        if not is_uuid and not legacy:
            parser.error("Invalid submission ID: expected a UUID or legacy sub_ ID.")
        path = "/submissions/" + args.submission_id
    elif args.command == "problem":
        if len(args.problem_id) > 16 or not all(part.isdigit() for part in args.problem_id.split("-")):
            parser.error("Invalid problem ID.")
        path = "/problems/" + args.problem_id
    else:
        path = "/" + args.command
    request = urllib.request.Request(args.server.rstrip("/") + "/api/v1" + path, data=payload, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            result = json.load(response)
    except urllib.error.HTTPError as error:
        body = error.read()
        try:
            result = json.loads(body)
        except ValueError:
            result = {"error": {"code": "HTTP_ERROR", "http_status": error.code}}
        print(json.dumps(result, ensure_ascii=False))
        return 1
    except urllib.error.URLError:
        print(json.dumps({"error": {"code": "CONNECTION_ERROR", "message": "Could not connect securely to the server."}, "idempotency_key": headers.get("Idempotency-Key")}))
        return 1
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
