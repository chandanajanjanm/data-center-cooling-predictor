
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.app.api.routes.model_metrics import router as model_metrics_router
from backend.app.api.routes.anomalies import router as anomalies_router
from backend.app.api.routes.predictions import router as predictions_router

app = FastAPI(
    title="ThermalWatch API",
    description=(
        "API for forecasting average data-center inlet temperatures and "
        "detecting statistical thermal anomalies. It does not predict "
        "cooling-system failures."
    ),
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(predictions_router)
app.include_router(model_metrics_router)
app.include_router(anomalies_router)


@app.exception_handler(RequestValidationError)
async def validation_error_handler(
    request: Request,
    error: RequestValidationError,
) -> JSONResponse:
    return JSONResponse(
        status_code=422,
        content={
            "path": request.url.path,
            "detail": [
                {
                    "loc": item["loc"],
                    "msg": item["msg"],
                    "type": item["type"],
                }
                for item in error.errors()
            ]
        },
    )


@app.get("/")
def home():
    return {
        "message": "Data Center Inlet-Temperature Forecasting API",
        "status": "healthy",
        "docs": "/docs",
    }


@app.get("/health")
def health_check():
    return {"status": "healthy"}
