from __future__ import annotations

import argparse
import inspect
import sys

from doki_rag_mcp.config import RagMcpConfig, is_loopback_host
from doki_rag_mcp.server import create_mcp_server


def main(argv: list[str] | None = None) -> int:
    config = RagMcpConfig.from_env()
    parser = argparse.ArgumentParser(prog="doki-rag-mcp")
    parser.add_argument("--transport", choices=("stdio", "streamable-http"), default=config.transport)
    parser.add_argument("--host", default=config.http_host)
    parser.add_argument("--port", type=int, default=config.http_port)
    args = parser.parse_args(argv)
    if args.transport == "streamable-http" and not is_loopback_host(args.host):
        print("streamable-http v0.1 requires a loopback host (127.0.0.1, localhost, or ::1)", file=sys.stderr)
        return 2
    mcp = create_mcp_server(config)
    run_options = {}
    run_parameters = inspect.signature(mcp.run).parameters
    if args.transport == "streamable-http" and (
        "host" in run_parameters or any(item.kind is inspect.Parameter.VAR_KEYWORD for item in run_parameters.values())
    ):
        run_options = {"host": args.host, "port": args.port}
    elif args.transport == "streamable-http":
        mcp.settings.host = args.host
        mcp.settings.port = args.port
    mcp.run(transport=args.transport, **run_options)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
