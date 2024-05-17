from contextlib import asynccontextmanager
from fastapi import BackgroundTasks, FastAPI, Request

from api.optimization import MultiProcessOptimizer

# see https://github.com/tiangolo/fastapi/issues/3091#issuecomment-821522932 and https://github.com/encode/starlette/issues/1094#issuecomment-730346075 for heavy-load computation

DEBUG = True
backend = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global backend
    # Load the backend (which runs models in a separate process)
    backend = MultiProcessOptimizer(debug=DEBUG)
    with backend:
        # add endpoints from backend
        # TODO allow to get dynamically
        actions = [("/action/evolve", backend.optimizer.evolve)]
        for path, target in actions:
            app.add_api_route(path, target)
        app.openapi_schema = None
        app.openapi()

        yield
        # Unload the backend freeing used ressources by the separate process
        # automatically done when with block is exited
        print("Releasing resources")
    # release remaining allocations
    del backend
    # TODO somehow not all ressources are released upon uvicorn reload, need to investigate further..


app = FastAPI(debug=DEBUG, title="Prompt Optimization Backend", lifespan=lifespan)


# start optimization
@app.get("/run/start")
def run(num_iterations: int, background_tasks: BackgroundTasks) -> str:
    background_tasks.add_task(backend.run_optimization, num_iterations)
    return f"Running optimization with {num_iterations} iterations."


# get progress
@app.get("/run/progress")
def get_run_progress() -> str:
    result = backend.get_progress()
    return result


# get run state
@app.get("/run/status")
async def get_run_status() -> bool:
    return backend._running


# get current genealogy of prompts
@app.get("/family_tree/get")
async def get_family() -> dict:
    return backend.optimizer.family_tree


@app.get("/")
def main(request: Request) -> str:
    return "server running"
