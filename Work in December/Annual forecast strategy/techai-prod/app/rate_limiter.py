import time
from fastapi import HTTPException, Request

# In-memory dictionary to store counts
rate_limit_store = {}

class InMemoryRateLimiter:
    def __init__(self, limit: int, window_seconds: int):
        self.limit = limit
        self.window = window_seconds

    def _get_client_ip(self, request: Request) -> str:
        # X-Forwarded-For may contain multiple IPs: client, proxy1, proxy2...
        x_forwarded_for = request.headers.get("x-forwarded-for")
        if x_forwarded_for:
            # Take the first IP (original client)
            return x_forwarded_for.split(",")[0].strip()

        # Fallback to direct client IP
        return request.client.host if request.client else "unknown"

    def __call__(self, request: Request):
        ip = self._get_client_ip(request)
        current_time = int(time.time())

        if ip not in rate_limit_store:
            rate_limit_store[ip] = []

        # Remove timestamps outside the window
        rate_limit_store[ip] = [
            ts for ts in rate_limit_store[ip]
            if current_time - ts < self.window
        ]

        if len(rate_limit_store[ip]) >= self.limit:
            raise HTTPException(status_code=429, detail="Rate limit exceeded")

        rate_limit_store[ip].append(current_time)
