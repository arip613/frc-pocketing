"""Starts the local web UI (the app itself is webServer.py).

    python -I -m frcpocket.web        then open http://127.0.0.1:7861
    (Windows: double-click windows/install.bat once, then windows/start.bat.)
    Add --sketch to try the new sketch engine (windows/start-new.bat).

Worker processes import this file again when they start, so it loads nothing heavy itself:
with the CAD and ML libraries here each worker would take about 600 MB.
"""


def main():
    import argparse
    import os
    import threading

    parser = argparse.ArgumentParser(description="Plate pocketer web UI")
    parser.add_argument("--sketch", action="store_true", help="lead with the new sketch engine's designs (not rated by the expert yet)")
    sketch = parser.parse_args().sketch

    import uvicorn

    from frcpocket import pocketer, webServer

    pocketer.useSketch = pocketer.useSketch or sketch
    host, port = "127.0.0.1", 7861
    if os.environ.get("FRCPOCKET_OPEN_BROWSER") == "1":
        threading.Thread(target=webServer.openWhenReady, args=(f"http://{host}:{port}/",), daemon=True).start()
    uvicorn.run(webServer.app, host=host, port=port)


if __name__ == "__main__":
    main()
