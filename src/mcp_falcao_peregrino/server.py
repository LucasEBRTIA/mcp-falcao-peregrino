"""FastMCP / MCPServer definition exposing 6 active-vision tools for text-only LLMs."""

from __future__ import annotations

from typing import Annotated, Literal

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations
from pydantic import Field

from mcp_falcao_peregrino.config import FalcaoSettings
from mcp_falcao_peregrino.models import (
    ImageInspection,
    SceneGraphResult,
    SpatialMapResult,
    SvgResult,
    VisualAnswer,
    ZoomResult,
)
from mcp_falcao_peregrino.router import VisionRouter
from mcp_falcao_peregrino.utils.stdio_guard import configure_stderr_logging

READ_ONLY_ANNOTATIONS = ToolAnnotations(
    read_only_hint=True,
    idempotent_hint=True,
    destructive_hint=False,
    open_world_hint=False,
)

mcp = MCPServer(
    name="mcp-falcao-peregrino",
    instructions=(
        "Ponte de visão ativa em 2 passadas para modelos somente-texto. "
        "Passada 1: comece sempre por `inspect_image(source)` para obter `image_id`, arquétipo, "
        "paleta #HEX real e o Raio-X compacto. "
        "Passada 2 (somente se faltar detalhe): use `get_spatial_map` para tabelas/UI/código, "
        "`get_scene_graph` para fotos/cenas, `zoom_inspect` para ler texto minúsculo em 4K, "
        "`ask_visual` (pergunta em inglês curto) para perguntas visuais pontuais e "
        "`vectorize_region` para converter ícones/diagramas em SVG. "
        "Regiões aceitam ID ('e4', 'g1'), zona ('top-right', 'center'), 'grid:A1..D4', "
        "'norm:x0,y0,x1,y1' ou [x, y, w, h]."
    ),
)

_router: VisionRouter | None = None


def get_router() -> VisionRouter:
    """Return lazy singleton VisionRouter initialized on first tool call."""
    global _router
    if _router is None:
        configure_stderr_logging()
        _router = VisionRouter(FalcaoSettings())
    return _router


@mcp.tool(annotations=READ_ONLY_ANNOTATIONS)
def inspect_image(
    source: Annotated[
        str,
        Field(
            description=(
                "Caminho local, URL http(s)://, 'clipboard:', data:image/...;base64,... "
                "ou image_id em cache."
            )
        ),
    ],
    mode: Annotated[
        Literal["auto", "ocr", "caption", "full"],
        Field(
            description="Estratégia da Passada 1: auto (roteamento por arquétipo), ocr, caption ou full."
        ),
    ] = "auto",
    compare_to: Annotated[
        str | None,
        Field(
            description="Fonte opcional da imagem base (antes) para gerar diff visual Lab + elementos."
        ),
    ] = None,
    max_elements: Annotated[
        int,
        Field(ge=10, le=200, description="Limite máximo de elementos no resumo compacto."),
    ] = 60,
) -> ImageInspection:
    """Passada 1 (Raio-X): classifica arquétipo, extrai paleta #HEX, texto OCR/UI ou legenda e retorna image_id."""
    return get_router().inspect_image(
        source=source,
        mode=mode,
        compare_to=compare_to,
        max_elements=max_elements,
    )


@mcp.tool(annotations=READ_ONLY_ANNOTATIONS)
def get_spatial_map(
    source: Annotated[
        str,
        Field(description="image_id retornado por inspect_image, caminho local, URL, clipboard: ou base64."),
    ],
    region: Annotated[
        str | list[int] | None,
        Field(
            description="Região opcional: ID ('e4'), zona ('top-right'), 'grid:B3', 'norm:x0,y0,x1,y1' ou [x,y,w,h]."
        ),
    ] = None,
    width_chars: Annotated[
        int,
        Field(ge=40, le=200, description="Largura da grade textual ASCII em colunas."),
    ] = 100,
    include_icons: Annotated[
        bool,
        Field(description="Inclui marcadores (icon#eN) para ícones detectados sem texto."),
    ] = True,
) -> SpatialMapResult:
    """Abordagem 2: reconstrói a imagem ou região em grade espacial 2D ASCII fiel ao alinhamento visual."""
    return get_router().get_spatial_map(
        source=source,
        region=region,
        width_chars=width_chars,
        include_icons=include_icons,
    )


@mcp.tool(annotations=READ_ONLY_ANNOTATIONS)
def get_scene_graph(
    source: Annotated[
        str,
        Field(description="image_id, caminho local, URL, clipboard: ou base64."),
    ],
    region: Annotated[
        str | list[int] | None,
        Field(description="Região opcional (ID, zona, grid:A1..D4, norm:... ou [x,y,w,h])."),
    ] = None,
    extra_prompts: Annotated[
        list[str] | None,
        Field(
            description="Lista opcional de objetos em inglês curto para contagem/detecção via OWLv2 (ex.: ['mug', 'laptop'])."
        ),
    ] = None,
) -> SceneGraphResult:
    """Abordagem 3: gera Grafo de Cena JSON com entidades, cores #HEX reais, zonas, profundidade e relações espaciais."""
    return get_router().get_scene_graph(
        source=source,
        region=region,
        extra_prompts=extra_prompts,
    )


@mcp.tool(annotations=READ_ONLY_ANNOTATIONS)
def zoom_inspect(
    source: Annotated[
        str,
        Field(description="image_id, caminho local, URL, clipboard: ou base64."),
    ],
    region: Annotated[
        str | list[int],
        Field(description="Região alvo: ID ('e4', 'g2'), zona ('bottom-right'), 'grid:C3', 'norm:...' ou [x,y,w,h]."),
    ],
    focus: Annotated[
        Literal["auto", "ocr", "visual", "all"],
        Field(description="Foco da inspeção: auto (OCR fino + legenda se vazio), ocr, visual ou all."),
    ] = "auto",
    upscale: Annotated[
        bool,
        Field(description="Aplica super-resolução Lanczos4 (2x–3x) em recortes pequenos antes do OCR."),
    ] = True,
    enhance_contrast: Annotated[
        bool,
        Field(description="Aplica CLAHE no canal L para textos apagados ou baixo contraste."),
    ] = False,
) -> ZoomResult:
    """Passada 2 (Fóvea): recorta na resolução nativa com upscale Lanczos4 + CLAHE, OCR fino, cores #HEX e descrição."""
    return get_router().zoom_inspect(
        source=source,
        region=region,
        focus=focus,
        upscale=upscale,
        enhance_contrast=enhance_contrast,
    )


@mcp.tool(annotations=READ_ONLY_ANNOTATIONS)
def ask_visual(
    source: Annotated[
        str,
        Field(description="image_id, caminho local, URL, clipboard: ou base64."),
    ],
    question: Annotated[
        str,
        Field(
            description="Pergunta visual objetiva EM INGLÊS CURTO para o Florence-2 (ex.: 'What color is the mug?')."
        ),
    ],
    verify_objects: Annotated[
        list[str] | None,
        Field(
            description="Lista opcional de objetos EM INGLÊS para contagem determinística anti-alucinação via OWLv2."
        ),
    ] = None,
    region: Annotated[
        str | list[int] | None,
        Field(description="Região opcional para restringir a pergunta visual."),
    ] = None,
) -> VisualAnswer:
    """Abordagem 1 Blindada: VQA com Florence-2 (cache visual) + grounding + verificação cruzada em RapidOCR e OWLv2."""
    return get_router().ask_visual(
        source=source,
        question=question,
        verify_objects=verify_objects,
        region=region,
    )


@mcp.tool(annotations=READ_ONLY_ANNOTATIONS)
def vectorize_region(
    source: Annotated[
        str,
        Field(description="image_id, caminho local, URL, clipboard: ou base64."),
    ],
    region: Annotated[
        str | list[int] | None,
        Field(description="Região opcional (ID, zona, grid:..., norm:... ou [x,y,w,h])."),
    ] = None,
    max_tokens: Annotated[
        int,
        Field(ge=200, le=8000, description="Orçamento máximo aproximado de tokens do SVG."),
    ] = 1500,
    mode: Annotated[
        Literal["vtracer", "contours", "auto"],
        Field(description="Motor de vetorização: vtracer (padrão híbrido) ou contours (polígonos OpenCV)."),
    ] = "vtracer",
) -> SvgResult:
    """Abordagem 4: converte ícones, logos e diagramas em SVG limpo (vtracer + <text> OCR) bloqueando fotos complexas."""
    return get_router().vectorize_region(
        source=source,
        region=region,
        max_tokens=max_tokens,
        mode=mode,
    )
