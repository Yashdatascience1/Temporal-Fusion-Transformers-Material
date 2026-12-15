from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.exceptions import RequestValidationError
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse
import math
import os
import random
import string
from dotenv import load_dotenv
from starlette.middleware.base import BaseHTTPMiddleware

from six import wraps

app = FastAPI()

from app.routes import chat, health, frontend, backend

load_dotenv()

def wrap_default_headers(func):
    @wraps(func)
    def default_headers(*args, **kwargs):
        return [header for header in func(*args, **kwargs) if not header.startswith('Server: ')]
    return default_headers


app = FastAPI(title="Technician AI Chatbot", docs_url=None, redoc_url=None, openapi_url=None)

def generate_nonce(length=16):
    return ''.join(random.choices(string.ascii_letters + string.digits, k=length))

class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request, call_next):
        nonce = generate_nonce()
        response = await call_next(request)
        csp_header = f"default-src 'self'; script-src 'self' 'nonce-{nonce}'; object-src 'none'; base-uri 'self';"

        # X-Frame-Options: Prevent embedding in frames
        response.headers['X-Frame-Options'] = 'SAMEORIGIN'  # or 'DENY'
        response.headers['X-Content-Type-Options'] = 'nosniff'
        response.headers['Referrer-Policy'] = 'strict-origin-when-cross-origin'
        response.headers['X-XSS-Protection'] = '1; mode=block'
        response.headers['Server'] = "test"
        response.headers['Content-Security-Policy'] = csp_header
        response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
        response.headers['Permissions-Policy'] = 'camera=(), microphone=(), geolocation=()'
        response.headers["Cache-Control"] = "no-store"

        response.headers["server"] = "test"
        response.headers["x-powered-by"] = ""
        response.headers["x-aspnet-version"] = ""
        response.headers["x-aspnetmvc-version"] = ""

        # for h in ['server', 'Server', 'x-powered-by', 'x-aspnet-version', 'x-aspnetmvc-version']:
        #     response.headers.pop(h, None)
        

        return response
    
app.add_middleware(SecurityHeadersMiddleware)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """Return 422 for invalid input, including non-finite numbers.

    FastAPI echoes the rejected value back in the error detail, and Starlette serialises
    responses with allow_nan=False. A body such as {"odometer": Infinity} is therefore
    rejected correctly, but rendering the 422 raises "Out of range float values are not
    JSON compliant" and the caller sees a 500 instead. Stringify non-finite floats so the
    error body stays JSON compliant.
    """
    def clean(value):
        if isinstance(value, float) and not math.isfinite(value):
            return str(value)
        if isinstance(value, dict):
            return {key: clean(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [clean(item) for item in value]
        return value

    return JSONResponse(status_code=422, content={"detail": clean(jsonable_encoder(exc.errors()))})


FRONTEND_DIST = os.path.join(os.path.dirname(__file__), "frontend_dist")

# Routers
app.include_router(chat.router)
app.include_router(backend.router)
app.include_router(health.router)
app.include_router(frontend.router)

if os.path.isdir(FRONTEND_DIST):
    app.mount("/", StaticFiles(directory=FRONTEND_DIST, html=True), name="frontend")

