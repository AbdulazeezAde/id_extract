from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from idextract.api.dependencies import warmup_extractor
from idextract.api.routes import router


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    warmup_extractor()
    yield


app = FastAPI(title="idextract", version="0.1.0", lifespan=lifespan)
app.include_router(router)
