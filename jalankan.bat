@echo off
cd /d "%~dp0"
python -m venv .venv || goto gagal
set PY=.venv\Scripts\python
%PY% -m pip install -r requirements.txt torch torchvision ftfy regex tqdm onnx "setuptools<81" || goto gagal
%PY% -m pip install git+https://github.com/openai/CLIP.git || goto gagal
%PY% export_model.py || goto gagal
%PY% -m streamlit run app.py
goto akhir
:gagal
echo GAGAL. Kirim screenshot jendela ini.
:akhir
pause
