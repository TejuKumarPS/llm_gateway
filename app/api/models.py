"""Models listing endpoint (`GET /v1/models`)."""

import time

from fastapi import APIRouter, Depends, Request

from app.core.auth import require_api_key
from app.core.config import ModelsConfig

router = APIRouter(tags=["models"])

_CREATED_TS = int(time.time())


@router.get("/v1/models", dependencies=[Depends(require_api_key)])
async def list_models(request: Request) -> dict[str, object]:
    """Return configured model aliases in the OpenAI `/v1/models` list format."""
    models_config: ModelsConfig = request.app.state.models_config
    return {
        "object": "list",
        "data": [
            {
                "id": alias_name,
                "object": "model",
                "created": _CREATED_TS,
                "owned_by": "llm-gateway",
            }
            for alias_name in models_config.list_aliases()
        ],
    }
