"""
FastAPI-сервер для запуска интерполяции температурного поля.

Запуск:
    pip install fastapi uvicorn python-multipart
    uvicorn server:app --reload --port 8000

Или просто:
    python server.py
"""

import importlib.util
import io
import json
import os
import sys
import tempfile
import traceback
import zipfile
from pathlib import Path

import uvicorn
from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response

# ---------------------------------------------------------------------------
# Load the original script as a module (handles hyphens in filename)
# ---------------------------------------------------------------------------
_script_path = Path(__file__).parent / "build-temperature-field.py"
_spec = importlib.util.spec_from_file_location("build_temp_field", _script_path)
_bt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_bt)

# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
app = FastAPI(title="frost-maker interpolation server")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["POST", "GET"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/interpolate")
async def interpolate(
    svg: UploadFile = File(..., description="SVG-карта (map.svg)"),
    json_file: UploadFile = File(..., description="JSON с измерениями (data.json)"),
    nx: int = Form(50, description="Разрешение сетки по X"),
    ny: int = Form(30, description="Разрешение сетки по Y"),
    nz: int = Form(13, description="Разрешение сетки по Z (глубина)"),
    z_min: float = Form(-12.0, description="Минимальная глубина, м"),
    z_max: float = Form(0.0, description="Максимальная глубина, м"),
    rbf_epsilon: float = Form(100.0, description="Параметр RBF-интерполяции ε"),
):
    svg_bytes = await svg.read()
    json_bytes = await json_file.read()

    with tempfile.TemporaryDirectory() as tmpdir:
        svg_path = os.path.join(tmpdir, "map.svg")
        json_path = os.path.join(tmpdir, "data.json")
        bin_path = os.path.join(tmpdir, "temperature_field.bin")

        with open(svg_path, "wb") as f:
            f.write(svg_bytes)
        with open(json_path, "wb") as f:
            f.write(json_bytes)

        # Override config in the imported module before calling
        _bt.GRID_RESOLUTION = (nx, ny, nz)
        _bt.Z_MIN = z_min
        _bt.Z_MAX = z_max
        _bt.RBF_EPSILON = rbf_epsilon

        # The script writes temperature_field.bin to CWD → chdir to tmpdir
        old_cwd = os.getcwd()
        os.chdir(tmpdir)
        try:
            _bt.build_temperature_field(svg_path, json_path, "temperature_field.json")
        except Exception as e:
            tb = traceback.format_exc()
            print(tb, file=sys.stderr)
            raise HTTPException(status_code=500, detail=tb)
        finally:
            os.chdir(old_cwd)

        if not os.path.exists(bin_path):
            raise HTTPException(status_code=500, detail="Файл .bin не был создан. Проверьте данные.")

        with open(bin_path, "rb") as f:
            bin_data = f.read()
        with open(json_path, "r", encoding="utf-8") as f:
            json_data = f.read()

    # Return zip archive with both outputs
    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("temperature_field.bin", bin_data)
        zf.writestr("data.json", json_data)

    return Response(
        content=zip_buffer.getvalue(),
        media_type="application/zip",
        headers={"Content-Disposition": "attachment; filename=interpolation.zip"},
    )


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    print(f"Starting interpolation server on http://localhost:{port}")
    uvicorn.run("server:app", host="localhost", port=port, reload=False)
