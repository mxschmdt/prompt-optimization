from contextlib import asynccontextmanager

from fastapi import APIRouter, BackgroundTasks, FastAPI

from api import config
from api.optimization import MultiProcessOptimizer  # start optimization

router = APIRouter()
backend: MultiProcessOptimizer | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global backend
    # Load the backend (which runs models in a separate process)
    backend = MultiProcessOptimizer(debug=config.DEBUG)
    with backend:
        actions = [("/api/action/evolve", backend.optimizer.evolve)]
        for path, target in actions:
            app.add_api_route(path, target)
        app.openapi_schema = None
        app.openapi()

        yield
    # TODO somehow not all ressources are released upon uvicorn reload, need to investigate further..


@router.post("/run")
def run(num_iterations: int, background_tasks: BackgroundTasks) -> str:
    assert backend is not None
    background_tasks.add_task(backend.run_optimization, num_iterations)
    return f"Running optimization with {num_iterations} iterations."


@router.get("/status")
def get_status():
    assert backend is not None
    return {
        "running": backend._running,
        "progress": backend.get_progress(),
        "name": backend.get_run_name(),
    }
