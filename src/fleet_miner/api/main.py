"""Fleet Miner FastAPI application."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from fleet_miner import __version__
from fleet_miner.api.routes import batches, datasets, health, labeling, models, review, runs
from fleet_miner.config import Settings, get_settings


def create_app(*, application_services: object | None = None, settings: Settings | None = None) -> FastAPI:
    """Create the HTTP shell without constructing models or making network calls.

    Production application services are composed during ASGI startup, while
    tests can inject fake service objects before any startup work occurs.
    """

    configured_settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if application_services is None:
            from fleet_miner.application.bootstrap import build_application_services

            app.state.application_services = build_application_services(configured_settings)
        else:
            app.state.application_services = application_services
        app.state.settings = configured_settings
        try:
            yield
        finally:
            dispatcher = getattr(app.state.application_services, "dispatcher", None)
            if dispatcher is not None:
                dispatcher.shutdown()

    app = FastAPI(
        title="Fleet Miner API",
        version=__version__,
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=configured_settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(health.router, prefix="/api")
    app.include_router(datasets.router)
    app.include_router(models.router)
    app.include_router(runs.router)
    app.include_router(review.router)
    app.include_router(batches.router)
    app.include_router(labeling.router)

    # Serve static frontend_dist with SPA Client-Side Routing support
    import os
    from fastapi.staticfiles import StaticFiles
    from pathlib import Path
    
    class SPAStaticFiles(StaticFiles):
        async def get_response(self, path: str, scope):
            from starlette.exceptions import HTTPException
            try:
                return await super().get_response(path, scope)
            except HTTPException as ex:
                if ex.status_code == 404:
                    return await super().get_response("index.html", scope)
                raise ex

    dist_dir = Path(__file__).parent.parent.parent.parent / "frontend_dist"
    if dist_dir.is_dir():
        app.mount("/", SPAStaticFiles(directory=str(dist_dir), html=True), name="frontend")

    return app


app = create_app()
