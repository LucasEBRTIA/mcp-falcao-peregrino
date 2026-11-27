# `mcp-falcao-peregrino`

Servidor **MCP (Model Context Protocol)** de **visão ativa em 2 passadas** que permite a modelos de linguagem **somente-texto** (locais ou em nuvem) inspecionar, ler, medir cores, reconstruir layouts e interrogar imagens sob demanda — **reaproveitando integralmente os modelos ONNX + DirectML do `mcp-coruja`** (`RapidOCR`, `OmniParser YOLOv8n`, `Florence-2-base-ft` e `OWLv2`).

---

## Arquitetura em 2 Passadas

1. **Passada 0 — Triagem Determinística (`< 10 ms`):** classifica o arquétipo (`ui_screenshot`, `chart_or_table`, `diagram_or_icon`, `photo_scene`), mede nitidez/contraste e extrai a paleta real em `#RRGGBB` + CIELAB.
2. **Passada 1 — Raio-X (`inspect_image`):** gera um índice compacto (`80–450 tokens`) com texto OCR, elementos de UI ou entidades visuais ancoradas, mais `image_id` para consultas seguintes sem recarregar o `vision_encoder`.
3. **Passada 2 — Fóvea Sob Demanda:**
   - `get_spatial_map`: grade textual 2D alinhada por colunas/linhas (tabelas, IDEs, HUDs).
   - `get_scene_graph`: Grafo de Cena JSON com entidades, cores `#HEX` reais, zonas, profundidade e relações espaciais.
   - `zoom_inspect`: recorte nativo com upscale `Lanczos4` + `CLAHE` para leitura fina em telas 4K.
   - `ask_visual`: VQA via `Florence-2` com verificação cruzada anti-alucinação em `RapidOCR` e `OWLv2`.
   - `vectorize_region`: SVG semântico híbrido (`vtracer` + `<text>` do OCR) com guardrail contra fotos realistas.

---

## Instalação (via `uv`)

```powershell
# Sincroniza dependências (protegendo onnxruntime-directml no Windows)
uv sync --extra dev

# Verifica hardware, DirectML, vtracer e descoberta automática de ../mcp-coruja/models
uv run mcp-falcao-peregrino doctor
```

Para usar modelos em um diretório personalizado, defina `FALCAO_MODELS_DIR`. Sem essa variável, o servidor detecta automaticamente `./models` ou `../mcp-coruja/models`, ou permite baixar com:

```powershell
uv run mcp-falcao-peregrino fetch-models all
```

---

## Configuração no Cliente MCP

```powershell
uv run mcp-falcao-peregrino setup --print-mcp-config
```

---

## Variáveis de Ambiente (`FALCAO_*`)

| Variável | Padrão | Descrição |
| --- | --- | --- |
| `FALCAO_MODELS_DIR` | `auto` | Pasta com `ui_detector`, `captioner` e `open_detector` |
| `FALCAO_ALLOWED_DIRS` | `[]` | Lista JSON opcional de diretórios locais permitidos |
| `FALCAO_ALLOW_PRIVATE_URLS` | `false` | Permite download de URLs em IPs privados/loopback |
| `FALCAO_MAX_DOWNLOAD_BYTES` | `26214400` | Limite de download por URL (`25 MiB`) |
| `FALCAO_IDLE_UNLOAD_SECONDS` | `300` | Descarrega `Florence-2` e `OWLv2` da VRAM após ociosidade |

---

## Testes

```powershell
uv run ruff check src tests
uv run pytest -v
```
