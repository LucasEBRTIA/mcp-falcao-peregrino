"""CLI entrypoint for mcp-falcao-peregrino (serve, doctor, setup, fetch-models, cache)."""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import urllib.request
from pathlib import Path

import vtracer

from mcp_falcao_peregrino.config import FalcaoSettings, resolve_models_dir
from mcp_falcao_peregrino.engines.providers import ModelHub, onnx_providers
from mcp_falcao_peregrino.utils.stdio_guard import configure_stderr_logging

MODEL_JOBS: dict[str, dict[str, object]] = {
    "ui": {
        "repo": "onnx-community/OmniParser-icon_detect_640x640",
        "dest": "ui_detector",
        "files": {"onnx/model.onnx": "icon_detect.onnx"},
    },
    "captioner": {
        "repo": "onnx-community/Florence-2-base-ft",
        "dest": "captioner",
        "files": {
            n: n
            for n in (
                "config.json",
                "generation_config.json",
                "preprocessor_config.json",
                "special_tokens_map.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "onnx/vision_encoder.onnx",
                "onnx/embed_tokens.onnx",
                "onnx/encoder_model.onnx",
                "onnx/decoder_model.onnx",
            )
        },
    },
    "open": {
        "repo": "Xenova/owlv2-base-patch16-ensemble",
        "dest": "open_detector",
        "files": {
            n: n
            for n in (
                "config.json",
                "preprocessor_config.json",
                "special_tokens_map.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "merges.txt",
                "vocab.json",
                "onnx/model.onnx",
            )
        },
    },
}


def build_mcp_config_snippet(
    transport: str = "stdio",
    host: str = "127.0.0.1",
    port: int = 8766,
) -> dict[str, object]:
    """Build a ready-to-paste `mcpServers` JSON snippet for MCP clients."""
    if transport == "streamable-http":
        return {
            "mcpServers": {
                "mcp-falcao-peregrino": {
                    "serverUrl": f"http://{host}:{port}/mcp",
                }
            }
        }
    return {
        "mcpServers": {
            "mcp-falcao-peregrino": {
                "command": sys.executable,
                "args": ["-m", "mcp_falcao_peregrino.cli", "serve", "--transport", "stdio"],
                "env": {"PYTHONIOENCODING": "utf-8"},
                "disabled": False,
            }
        }
    }


def _cmd_serve(args: argparse.Namespace) -> int:
    from mcp_falcao_peregrino.utils.stdio_guard import redirect_stdout_to_stderr

    configure_stderr_logging()
    with redirect_stdout_to_stderr():
        from mcp_falcao_peregrino.server import mcp

    if args.transport == "stdio":
        mcp.run(transport="stdio")
    else:
        mcp.run(
            transport="streamable-http",
            host=args.host,
            port=args.port,
        )
    return 0


def _cmd_doctor(args: argparse.Namespace) -> int:
    settings = FalcaoSettings()
    models_dir = resolve_models_dir(settings)
    hub = ModelHub(models_dir, idle_unload_seconds=settings.idle_unload_seconds)
    status = hub.status()
    providers = onnx_providers()

    report = {
        "system": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "python": platform.python_version(),
        "models_dir": str(models_dir),
        "models_dir_exists": models_dir.is_dir(),
        "onnx_providers": providers,
        "has_directml": "DmlExecutionProvider" in providers,
        "models": status["available"],
        "vtracer": hasattr(vtracer, "convert_raw_image_to_svg"),
        "allow_private_urls": settings.allow_private_urls,
        "max_download_bytes": settings.max_download_bytes,
    }

    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0

    print("=== mcp-falcao-peregrino doctor ===")
    print(f"Sistema      : {report['system']} | Python {report['python']}")
    print(f"Modelos      : {report['models_dir']} (existe={report['models_dir_exists']})")
    print(f"ONNX         : {providers} (DirectML={report['has_directml']})")
    avail = status["available"]
    print(
        f"Motores      : ocr={avail['ocr']} | ui_detector={avail['ui_detector']} "
        f"| florence={avail['florence']} | owl={avail['owl']}"
    )
    print(f"Vetorizador  : vtracer={report['vtracer']} (dependência padrão)")
    if sys.platform == "win32" and not report["has_directml"]:
        print(
            "AVISO        : DmlExecutionProvider ausente! Rode `uv sync --extra dev` "
            "para restaurar onnxruntime-directml."
        )
    return 0


def _cmd_setup(args: argparse.Namespace) -> int:
    snippet = build_mcp_config_snippet(
        transport=args.transport,
        host=args.host,
        port=args.port,
    )
    if args.print_mcp_config:
        print(json.dumps(snippet, indent=2, ensure_ascii=False))
        return 0

    sync_cmd = ["uv", "sync", "--extra", "dev"]
    print("=== mcp-falcao-peregrino setup ===")
    print(f"Comando sync : {' '.join(sync_cmd)}")
    print("\nConfiguração MCP (mcp_config.json):")
    print(json.dumps(snippet, indent=2, ensure_ascii=False))

    if args.apply:
        print(f"\nExecutando: {' '.join(sync_cmd)}")
        proc = subprocess.run(sync_cmd, check=False)
        return int(proc.returncode)
    return 0


def _download_file(repo: str, url_name: str, out: Path) -> None:
    if out.exists() and out.stat().st_size > 0:
        print(f"ok (já existe): {out}")
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".part")
    url = f"https://huggingface.co/{repo}/resolve/main/{url_name}"
    print(f"baixando {url_name} -> {out}", flush=True)
    with urllib.request.urlopen(url) as resp, open(tmp, "wb") as f:
        while chunk := resp.read(1 << 20):
            f.write(chunk)
    tmp.replace(out)


def _cmd_fetch_models(args: argparse.Namespace) -> int:
    settings = FalcaoSettings()
    target_dir = Path(args.dest).expanduser().resolve() if args.dest else resolve_models_dir(settings)
    wanted = [t for t in args.targets if t != "all"] or list(MODEL_JOBS)
    for name in wanted:
        job = MODEL_JOBS[name]
        repo = str(job["repo"])
        dest_sub = str(job["dest"])
        files = job["files"]
        assert isinstance(files, dict)
        for url_name, local_name in files.items():
            _download_file(repo, url_name, target_dir / dest_sub / local_name)
    print(f"pronto em {target_dir}: {', '.join(wanted)}")
    return 0


def _cmd_cache(args: argparse.Namespace) -> int:
    settings = FalcaoSettings()
    if args.cache_action == "stats":
        print(
            json.dumps(
                {
                    "cache_dir": str(settings.cache_dir),
                    "models_dir": str(resolve_models_dir(settings)),
                    "max_cached_images": settings.max_cached_images,
                },
                indent=2,
                ensure_ascii=False,
            )
        )
    elif args.cache_action == "clear":
        print("Cache em RAM de sessão só existe durante a execução do servidor MCP.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mcp-falcao-peregrino",
        description="Servidor MCP de visão ativa em 2 passadas para LLMs somente-texto.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_serve = sub.add_parser("serve", help="Inicia o servidor MCP.")
    p_serve.add_argument("--transport", choices=["stdio", "streamable-http"], default="stdio")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8766)
    p_serve.set_defaults(func=_cmd_serve)

    p_doc = sub.add_parser("doctor", help="Diagnostica DirectML, modelos ONNX e vtracer.")
    p_doc.add_argument("--json", action="store_true", help="Saída em JSON.")
    p_doc.set_defaults(func=_cmd_doctor)

    p_setup = sub.add_parser("setup", help="Gera snippet MCP e sincroniza ambiente via uv.")
    p_setup.add_argument("--apply", action="store_true", help="Executa `uv sync --extra dev`.")
    p_setup.add_argument("--print-mcp-config", action="store_true", help="Imprime apenas o JSON MCP.")
    p_setup.add_argument("--transport", choices=["stdio", "streamable-http"], default="stdio")
    p_setup.add_argument("--host", default="127.0.0.1")
    p_setup.add_argument("--port", type=int, default=8766)
    p_setup.set_defaults(func=_cmd_setup)

    p_fetch = sub.add_parser("fetch-models", help="Baixa modelos ONNX caso não compartilhe com mcp-coruja.")
    p_fetch.add_argument(
        "targets",
        nargs="*",
        choices=["all", "ui", "captioner", "open"],
        default=["all"],
    )
    p_fetch.add_argument("--dest", default=None, help="Diretório destino opcional.")
    p_fetch.set_defaults(func=_cmd_fetch_models)

    p_cache = sub.add_parser("cache", help="Exibe informações de cache e caminhos resolvidos.")
    cache_sub = p_cache.add_subparsers(dest="cache_action", required=True)
    cache_sub.add_parser("stats", help="Exibe diretórios configurados.")
    cache_sub.add_parser("clear", help="Instruções de limpeza.")
    p_cache.set_defaults(func=_cmd_cache)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
