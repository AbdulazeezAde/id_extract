from __future__ import annotations

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile

from idextract.api.dependencies import get_extractor, is_ready
from idextract.extractor import IDExtractor

router = APIRouter()


@router.get("/health/live")
def live() -> dict[str, str]:
    return {"status": "live"}


@router.get("/health/ready")
def ready(extractor: IDExtractor = Depends(get_extractor)) -> dict[str, object]:
    return {
        "status": "ready" if is_ready() else "warming",
        "capabilities": extractor.capabilities().model_dump(),
    }


@router.get("/v1/capabilities")
def capabilities(extractor: IDExtractor = Depends(get_extractor)) -> dict[str, object]:
    return extractor.capabilities().model_dump()


@router.post("/v1/extract")
async def extract(
    image: UploadFile = File(...),
    language_hint: str | None = Form(None),
    country_hint: str | None = Form(None),
    document_type_hint: str | None = Form(None),
    return_raw_ocr: bool = Form(False),
    extractor: IDExtractor = Depends(get_extractor),
) -> dict[str, object]:
    content = await image.read()
    local = IDExtractor(extractor.config.model_copy(update={"return_raw_ocr": return_raw_ocr}))
    result = local.extract(
        content,
        language_hint=language_hint,
        country_hint=country_hint,
        document_type_hint=document_type_hint,
    )
    return result.model_dump()


@router.post("/v1/extract-document")
async def extract_document(
    front: UploadFile | None = File(None),
    back: UploadFile | None = File(None),
    language_hint: str | None = Form(None),
    country_hint: str | None = Form(None),
    document_type_hint: str | None = Form(None),
    extractor: IDExtractor = Depends(get_extractor),
) -> dict[str, object]:
    if front is None and back is None:
        raise HTTPException(status_code=400, detail={"error_code": "MISSING_DOCUMENT_SIDE"})
    result = extractor.extract_document(
        front=await front.read() if front else None,
        back=await back.read() if back else None,
        language_hint=language_hint,
        country_hint=country_hint,
        document_type_hint=document_type_hint,
    )
    return result.model_dump()
