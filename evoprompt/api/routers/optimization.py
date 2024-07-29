from fastapi import APIRouter, BackgroundTasks

from evoprompt.api import backend

router = APIRouter()


@router.post("/run")
def run(num_iterations: int, background_tasks: BackgroundTasks) -> str:
    assert backend.instance is not None
    background_tasks.add_task(backend.instance.run_optimization, num_iterations)
    return f"Running optimization with {num_iterations} iterations."


@router.get("/actions/evolve")
async def evolve(prompt1: str, prompt2: str, background_tasks: BackgroundTasks) -> str:
    assert backend.instance is not None
    result, usage = await backend.instance.evolve(prompt1, prompt2)
    return {
        "result": result,
        "usage": usage,
    }


@router.get("/status")
def get_status():
    assert backend.instance is not None
    return {
        "running": backend.instance._running,
        "progress": backend.instance.get_progress(),
        "name": backend.instance.get_run_name(),
    }
