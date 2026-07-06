from __future__ import annotations
import functools, time, json, os
from datetime import datetime, timezone
from typing import Callable, Any, Dict, Optional
from rich.console import Console
from rich.panel import Panel
from rich.pretty import Pretty

console = Console()
_client_cache: Dict[str, Any] = {}

def _get_mongo_client(mongo_uri: str):
    if mongo_uri not in _client_cache:
        try:
            import pymongo
            client = pymongo.MongoClient(mongo_uri, serverSelectionTimeoutMS=500)
            client.admin.command("ping")
        except Exception:
            import mongomock
            client = mongomock.MongoClient()
        _client_cache[mongo_uri] = client
    return _client_cache[mongo_uri]

def _safe_item(item: Any) -> Any:
    try:
        json.dumps(item)
        return item
    except TypeError:
        return f"<unserializable: {type(item).__name__}>"

def _summarize_value(value: Any, max_list_items: int = 10) -> Any:
    try:
        import numpy as np
        if isinstance(value, np.ndarray):
            return {"type": "ndarray", "shape": list(value.shape), "dtype": str(value.dtype)}
    except ImportError:
        pass
    if isinstance(value, list):
        truncated = [_safe_item(item) for item in value[:max_list_items]]
        summary = {"type": "list", "count": len(value), "items": truncated}
        if len(value) > max_list_items:
            summary["note"] = f"truncated to first {max_list_items} of {len(value)} items"
        return summary
    return _safe_item(value)

def _insert_log(record, mongo_uri, db_name, collection_name) -> None:
    client = _get_mongo_client(mongo_uri)
    client[db_name][collection_name].insert_one(dict(record))

def _print_trace(record) -> None:
    status = "[bold red]ERROR[/bold red]" if record["error"] else "[bold green]OK[/bold green]"
    header = f"[bold cyan]{record['step']}[/bold cyan]  ·  {record['duration_ms']} ms  ·  {status}"
    body = Pretty({"args": record["args"], "result": record["result_summary"], "error": record["error"]})
    console.print(Panel(body, title=header, expand=False))

def monitor_step(step_name: str, mongo_uri: Optional[str] = None, db_name: str = "monitoring", collection_name: str = "logs") -> Callable:
    resolved_uri = mongo_uri or os.environ.get("MONGO_URI", "mongodb://localhost:27017")
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            start = time.perf_counter()
            timestamp = datetime.now(timezone.utc).isoformat()
            error = None
            result = None
            try:
                result = func(*args, **kwargs)
                return result
            except Exception as e:
                error = str(e)
                raise
            finally:
                duration_ms = round((time.perf_counter() - start) * 1000, 2)
                record = {
                    "step": step_name, "timestamp": timestamp, "duration_ms": duration_ms,
                    "args": _summarize_value(list(args) + [kwargs] if kwargs else list(args)),
                    "result_summary": _summarize_value(result), "error": error,
                }
                _insert_log(record, resolved_uri, db_name, collection_name)
                _print_trace(record)
        return wrapper
    return decorator
