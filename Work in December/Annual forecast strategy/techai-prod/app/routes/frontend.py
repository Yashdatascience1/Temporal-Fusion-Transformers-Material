from fastapi import APIRouter
from fastapi.responses import FileResponse

router = APIRouter()

@router.get("/")
async def serve_frontend():
    return FileResponse("frontend_dist/index.html")
