"""Use cases shared by the HTTP routes, the worker, and (later) assistant tools.

Routes stay thin: they parse and authorize, then call one function here. Nothing
in this package imports FastAPI routers, so a use case can run from a test or a
CLI without an HTTP request.
"""